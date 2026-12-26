"""New isolated conditional WGAN-GP architecture using E1/E2 representations."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import autograd, nn

from src.representations.hybrid_prototypes_61d import (
    BINARY_FLAGS,
    SignedAsinhTransform,
)


class HybridGeneratorV3(nn.Module):
    """Shared conditional MLP trunk with continuous and four Bernoulli heads."""

    def __init__(
        self,
        latent_dim: int,
        classes: Sequence[str],
        feature_names: Sequence[str],
        transform: SignedAsinhTransform,
        embedding_dim: int = 32,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.classes = tuple(classes)
        self.feature_names = tuple(feature_names)
        if len(self.feature_names) != 61 or len(set(self.feature_names)) != 61:
            raise ValueError("HybridGeneratorV3 requires 61 unique canonical features")
        if set(BINARY_FLAGS) - set(self.feature_names):
            raise ValueError("All four E2 flags must be present in the canonical vector")
        if tuple(transform.feature_names) != tuple(f for f in self.feature_names if f not in BINARY_FLAGS):
            raise ValueError("E1 scales must follow canonical non-binary feature order")
        if not self.classes or latent_dim <= 0 or hidden_dim < 4 or embedding_dim <= 0:
            raise ValueError("Invalid generator dimensions or class list")
        self.latent_dim = int(latent_dim)
        self.transform = transform
        self.continuous_features = tuple(f for f in self.feature_names if f not in BINARY_FLAGS)
        self.continuous_indices = tuple(self.feature_names.index(f) for f in self.continuous_features)
        self.binary_indices = tuple(self.feature_names.index(f) for f in BINARY_FLAGS)
        self.class_embedding = nn.Embedding(len(self.classes), embedding_dim)
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.ReLU(),
        )
        self.continuous_head = nn.Linear(hidden_dim // 2, len(self.continuous_features))
        self.binary_head = nn.Linear(hidden_dim // 2, len(BINARY_FLAGS))

    def forward_components(
        self, noise: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError("Expected noise [batch,latent_dim]")
        if labels.ndim != 1 or labels.shape[0] != noise.shape[0]:
            raise ValueError("Expected one class index per latent row")
        hidden = self.trunk(torch.cat((noise, self.class_embedding(labels)), dim=1))
        continuous = self.continuous_head(hidden)
        binary_logits = self.binary_head(hidden)
        mixed = continuous.new_zeros((len(noise), len(self.feature_names)))
        mixed[:, self.continuous_indices] = continuous
        mixed[:, self.binary_indices] = torch.sigmoid(binary_logits)
        return mixed, continuous, binary_logits

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.forward_components(noise, labels)[0]

    def native_from_components(
        self,
        continuous: torch.Tensor,
        binary_logits: torch.Tensor,
        *,
        hard_binary: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        native_continuous = self.transform.inverse_transform_torch(continuous.to(torch.float64))
        probabilities = torch.sigmoid(binary_logits.to(torch.float64))
        if hard_binary:
            draws = torch.rand(probabilities.shape, dtype=probabilities.dtype,
                               device=probabilities.device, generator=generator)
            binary_values = (draws < probabilities).to(torch.float64)
        else:
            binary_values = probabilities
        native = native_continuous.new_zeros((continuous.shape[0], len(self.feature_names)))
        native[:, self.continuous_indices] = native_continuous
        native[:, self.binary_indices] = binary_values
        return native


class HybridCriticV3(nn.Module):
    """MLP critic conditioned on class and the mixed continuous/Bernoulli vector."""

    def __init__(
        self,
        num_classes: int,
        feature_dim: int = 61,
        embedding_dim: int = 32,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if num_classes <= 0 or feature_dim != 61 or embedding_dim <= 0 or hidden_dim < 4:
            raise ValueError("Invalid critic dimensions")
        self.feature_dim = feature_dim
        self.class_embedding = nn.Embedding(num_classes, embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + embedding_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, values: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if values.ndim != 2 or values.shape[1] != self.feature_dim:
            raise ValueError("Critic expects [batch,61] mixed-space values")
        if labels.ndim != 1 or labels.shape[0] != values.shape[0]:
            raise ValueError("Critic expects one class per row")
        joined = torch.cat((values, self.class_embedding(labels)), dim=1)
        return self.network(joined).squeeze(1)


def gradient_penalty_hybrid_v3(
    critic: HybridCriticV3,
    real: torch.Tensor,
    fake: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    if real.shape != fake.shape or real.ndim != 2 or real.shape[1] != 61:
        raise ValueError("Real/fake critic inputs must share [batch,61] shape")
    alpha = torch.rand((real.shape[0], 1), dtype=real.dtype, device=real.device)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    score = critic(interpolated, labels)
    gradient = autograd.grad(
        score, interpolated, grad_outputs=torch.ones_like(score),
        create_graph=True, retain_graph=True, only_inputs=True,
    )[0]
    norm = gradient.reshape(gradient.shape[0], -1).norm(2, dim=1)
    return (norm - 1.0).square().mean()

