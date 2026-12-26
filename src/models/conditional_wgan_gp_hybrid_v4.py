"""Isolated v4 generator projections for native-domain integer and sign support.

The projections are part of the generator's forward parameterization, not a
post-generation cleanup. Straight-through rounding is used for declared integer
features. Nonnegativity is imposed only where the train_fit support audit found
no negative observations; unresolved negative-valued features stay signed.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch.nn import functional as F

from src.models.conditional_wgan_gp_hybrid_v3 import HybridGeneratorV3
from src.representations.hybrid_prototypes_61d import SignedAsinhTransform


def straight_through_round(values: torch.Tensor) -> torch.Tensor:
    rounded = torch.round(values)
    return values + (rounded - values).detach()


class HybridGeneratorV4(HybridGeneratorV3):
    """v3 architecture with train-support-aware native-domain projections."""

    def __init__(
        self, latent_dim: int, classes: Sequence[str], feature_names: Sequence[str],
        transform: SignedAsinhTransform, integer_features: Sequence[str],
        nonnegative_features: Sequence[str], embedding_dim: int = 32, hidden_dim: int = 256,
    ) -> None:
        super().__init__(latent_dim, classes, feature_names, transform, embedding_dim, hidden_dim)
        self.integer_indices = tuple(self.feature_names.index(name) for name in integer_features)
        self.nonnegative_indices = tuple(self.feature_names.index(name) for name in nonnegative_features)
        continuous_position = {feature: i for i, feature in enumerate(self.continuous_features)}
        self.integer_continuous_positions = tuple(
            continuous_position[self.feature_names[i]] for i in self.integer_indices
            if self.feature_names[i] in continuous_position
        )
        self.nonnegative_continuous_positions = tuple(
            continuous_position[self.feature_names[i]] for i in self.nonnegative_indices
            if self.feature_names[i] in continuous_position
        )

    def _project_continuous(self, continuous: torch.Tensor) -> torch.Tensor:
        native = self.transform.inverse_transform_torch(continuous.to(torch.float64))
        if self.nonnegative_continuous_positions:
            idx = torch.as_tensor(self.nonnegative_continuous_positions, device=native.device)
            native = native.clone()
            native[:, idx] = F.softplus(native[:, idx])
        if self.integer_continuous_positions:
            idx = torch.as_tensor(self.integer_continuous_positions, device=native.device)
            native = native.clone()
            native[:, idx] = straight_through_round(native[:, idx])
        transformed = self.transform.transform_torch(native)
        return transformed.to(dtype=continuous.dtype)

    def forward_components(self, noise: torch.Tensor, labels: torch.Tensor):
        mixed, continuous, logits = super().forward_components(noise, labels)
        projected = self._project_continuous(continuous)
        mixed = mixed.clone()
        mixed[:, self.continuous_indices] = projected
        return mixed, projected, logits

    def native_from_components(self, continuous, binary_logits, *, hard_binary=False, generator=None):
        native = super().native_from_components(
            continuous, binary_logits, hard_binary=hard_binary, generator=generator
        )
        if self.nonnegative_indices:
            idx = torch.as_tensor(self.nonnegative_indices, device=native.device)
            # Match the forward projection exactly; ReLU is only a numerical guard
            # against inverse-transform roundoff at zero, not an unseen repair pass.
            native = native.clone()
            native[:, idx] = torch.clamp_min(native[:, idx], 0.0)
        if self.integer_indices:
            idx = torch.as_tensor(self.integer_indices, device=native.device)
            native = native.clone()
            native[:, idx] = straight_through_round(native[:, idx])
        return native
