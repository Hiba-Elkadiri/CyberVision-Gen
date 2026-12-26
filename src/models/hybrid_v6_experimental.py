"""Isolated A v6 critic and gradient-penalty experiments; no training runner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor, autograd, nn


class HierarchicalPort16:
    """Exact unsigned 16-bit port codec with hard-forward bit STE."""

    width = 16

    @classmethod
    def encode(cls, ports: Tensor) -> Tensor:
        if ports.ndim != 1 or not torch.isfinite(ports.to(torch.float64)).all():
            raise ValueError("ports must be a finite one-dimensional tensor")
        p = ports.to(torch.float64)
        if torch.any(p != torch.round(p)) or torch.any(p < 0) or torch.any(p > 65535):
            raise ValueError("ports must be integers in [0,65535]")
        shifts = torch.arange(15, -1, -1, device=ports.device, dtype=torch.int64)
        return ((ports.to(torch.int64).unsqueeze(-1) >> shifts) & 1).to(torch.float32)

    @classmethod
    def decode(cls, bits: Tensor) -> Tensor:
        if bits.ndim != 2 or bits.shape[1] != cls.width:
            raise ValueError("port bits must have shape [batch,16]")
        if not torch.isfinite(bits).all() or not torch.all((bits == 0) | (bits == 1)):
            raise ValueError("port bits must be finite hard binary values")
        weights = (1 << torch.arange(15, -1, -1, device=bits.device, dtype=torch.int64))
        return (bits.to(torch.int64) * weights).sum(dim=-1)

    @staticmethod
    def hard_forward_ste(logits: Tensor) -> Tensor:
        if logits.ndim != 2 or logits.shape[1] != HierarchicalPort16.width:
            raise ValueError("port logits must have shape [batch,16]")
        if not torch.isfinite(logits).all():
            raise ValueError("port logits must be finite")
        probs = torch.sigmoid(logits)
        hard = (probs >= 0.5).to(probs.dtype)
        return hard - probs.detach() + probs

    @classmethod
    def decode_logits_ste(cls, logits: Tensor) -> tuple[Tensor, Tensor]:
        bits = cls.hard_forward_ste(logits)
        # The returned integer is exact in the forward pass; its surrogate
        # gradient is the weighted sum of the 16 sigmoid bit gradients.
        shifts = torch.arange(15, -1, -1, device=logits.device, dtype=logits.dtype)
        weights = torch.pow(torch.tensor(2.0, device=logits.device, dtype=logits.dtype), shifts)
        value = (bits * weights).sum(dim=-1)
        return bits, value


class ConditionalPortBitCritic(nn.Module):
    """Small conditional critic interface that receives the 16 port bits."""

    def __init__(self, num_classes: int, other_feature_dim: int, embedding_dim: int = 8,
                 hidden_dim: int = 32) -> None:
        super().__init__()
        if num_classes <= 0 or other_feature_dim < 0 or embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("critic dimensions must be positive (other_feature_dim may be zero)")
        self.num_classes = int(num_classes)
        self.other_feature_dim = int(other_feature_dim)
        self.class_embedding = nn.Embedding(num_classes, embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(other_feature_dim + HierarchicalPort16.width + embedding_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2 or 1),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2 or 1, 1),
        )

    def forward(self, other_features: Tensor, port_bits: Tensor, labels: Tensor) -> Tensor:
        batch = port_bits.shape[0] if port_bits.ndim == 2 else -1
        if port_bits.shape != (batch, HierarchicalPort16.width):
            raise ValueError("critic expects port_bits [batch,16]")
        if other_features.shape != (batch, self.other_feature_dim):
            raise ValueError("other_features have the wrong batch or feature dimension")
        if labels.shape != (batch,) or labels.dtype not in (torch.int32, torch.int64):
            raise ValueError("critic expects one integer class index per row")
        if not torch.isfinite(other_features).all() or not torch.isfinite(port_bits).all():
            raise ValueError("critic inputs must be finite")
        if not torch.all((port_bits == 0) | (port_bits == 1)):
            raise ValueError("critic forward expects hard binary port bits")
        joined = torch.cat((other_features, port_bits, self.class_embedding(labels)), dim=-1)
        return self.network(joined).squeeze(-1)


@dataclass
class GradientPenaltyResult:
    penalty: Tensor
    global_norm: Tensor
    family_norms: dict[str, Tensor]
    interpolated: Tensor


def _validate_gp_inputs(critic, real: Tensor, fake: Tensor, labels: Tensor) -> None:
    if real.ndim != 2 or real.shape != fake.shape or real.shape[1] != 61:
        raise ValueError("E1 critic inputs must share shape [batch,61]")
    if labels.shape != (len(real),):
        raise ValueError("one fixed condition label is required per real/fake pair")
    if not torch.isfinite(real).all() or not torch.isfinite(fake).all():
        raise ValueError("real and fake critic inputs must be finite")


def _family_norms(gradient: Tensor, families: Mapping[str, Sequence[int]]) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    for name, indices in families.items():
        idx = torch.as_tensor(tuple(indices), device=gradient.device, dtype=torch.long)
        if idx.numel() == 0:
            result[name] = gradient.new_zeros(())
        else:
            result[name] = gradient.index_select(1, idx).reshape(len(gradient), -1).norm(2, dim=1).mean()
    return result


def gradient_penalty_full_e1_61d(
    critic,
    real: Tensor,
    fake: Tensor,
    labels: Tensor,
    *,
    alpha: Tensor | None = None,
    families: Mapping[str, Sequence[int]] | None = None,
) -> GradientPenaltyResult:
    """Full 61D relaxed-space WGAN-GP; labels remain fixed for each pair."""
    _validate_gp_inputs(critic, real, fake, labels)
    if alpha is None:
        alpha = torch.rand((len(real), 1), device=real.device, dtype=real.dtype)
    if alpha.shape != (len(real), 1) or not torch.isfinite(alpha).all():
        raise ValueError("alpha must be finite with shape [batch,1]")
    xhat = (alpha * real + (1.0 - alpha) * fake).detach().requires_grad_(True)
    scores = critic(xhat, labels)
    grad = autograd.grad(scores.sum(), xhat, create_graph=True, retain_graph=True)[0]
    norms = grad.norm(2, dim=1)
    penalty = (norms - 1.0).square().mean()
    family_result = _family_norms(grad, families or {"all_61d": tuple(range(61))})
    if not torch.isfinite(penalty) or not torch.isfinite(norms).all():
        raise FloatingPointError("non-finite full-space gradient penalty")
    return GradientPenaltyResult(penalty, norms, family_result, xhat)


def gradient_penalty_continuous_fixed_discrete(
    critic,
    real: Tensor,
    fake: Tensor,
    labels: Tensor,
    continuous_indices: Sequence[int],
    *,
    fixed_source: str = "real",
    continuous_mask: Tensor | None = None,
    alpha: Tensor | None = None,
    families: Mapping[str, Sequence[int]] | None = None,
) -> GradientPenaltyResult:
    """GP on an explicitly selected continuous slice.

    All coordinates outside ``continuous_indices`` are copied from the chosen
    endpoint (including integer, flag and categorical/state coordinates). A
    row-wise mask can additionally freeze an unresolved token coordinate. The
    E5 groups should be placed outside ``continuous_indices`` unless the caller
    supplies an E5-coordinate critic representation with state-compatible gaps.
    """
    _validate_gp_inputs(critic, real, fake, labels)
    if fixed_source not in {"real", "fake"}:
        raise ValueError("fixed_source must be 'real' or 'fake'")
    indices = tuple(int(i) for i in continuous_indices)
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= 61 for i in indices):
        raise ValueError("continuous_indices must be a non-empty unique subset of [0,60]")
    if alpha is None:
        alpha = torch.rand((len(real), 1), device=real.device, dtype=real.dtype)
    if alpha.shape != (len(real), 1) or not torch.isfinite(alpha).all():
        raise ValueError("alpha must be finite with shape [batch,1]")
    allowed = torch.zeros((1, 61), device=real.device, dtype=torch.bool)
    allowed[:, list(indices)] = True
    if continuous_mask is not None:
        if continuous_mask.shape not in {(len(real), 61), (1, 61)}:
            raise ValueError("continuous_mask must have shape [batch,61] or [1,61]")
        allowed = allowed & continuous_mask.to(device=real.device, dtype=torch.bool)
    base = real if fixed_source == "real" else fake
    candidate = alpha * real + (1.0 - alpha) * fake
    xhat = torch.where(allowed, candidate, base).detach().requires_grad_(True)
    scores = critic(xhat, labels)
    grad = autograd.grad(scores.sum(), xhat, create_graph=True, retain_graph=True)[0]
    masked_grad = torch.where(allowed, grad, torch.zeros_like(grad))
    norms = masked_grad.norm(2, dim=1)
    penalty = (norms - 1.0).square().mean()
    family_result = _family_norms(grad, families or {"allowed_continuous": indices})
    if not torch.isfinite(penalty) or not torch.isfinite(norms).all():
        raise FloatingPointError("non-finite continuous-slice gradient penalty")
    return GradientPenaltyResult(penalty, norms, family_result, xhat)
