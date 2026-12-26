"""Independent conditional MLP WGAN-GP architecture for CyberVision Gen B v2."""
from __future__ import annotations

import torch
from torch import autograd, nn


class GeneratorV2(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int, feature_dim: int = 61,
                 label_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.label_embedding = nn.Embedding(num_classes, label_dim)
        self.network = nn.Sequential(
            nn.Linear(latent_dim + label_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, self.feature_dim),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if noise.ndim != 2 or labels.ndim != 1 or noise.shape[0] != labels.shape[0]:
            raise ValueError("Expected noise [batch, latent] and labels [batch].")
        out = self.network(torch.cat((noise, self.label_embedding(labels)), dim=1))
        if out.shape != (noise.shape[0], self.feature_dim):
            raise RuntimeError(f"Unexpected generator output shape: {tuple(out.shape)}")
        return out


class CriticV2(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int = 61,
                 label_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.label_embedding = nn.Embedding(num_classes, label_dim)
        self.network = nn.Sequential(
            nn.Linear(self.feature_dim + label_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(f"Critic expects [batch,{self.feature_dim}] features.")
        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise ValueError("Critic expects one label per row.")
        return self.network(torch.cat((features, self.label_embedding(labels)), dim=1)).squeeze(1)


def gradient_penalty_v2(critic: CriticV2, real: torch.Tensor, fake: torch.Tensor,
                        labels: torch.Tensor) -> torch.Tensor:
    if real.shape != fake.shape or real.ndim != 2:
        raise ValueError("Real and fake batches must have the same [batch,feature] shape.")
    alpha = torch.rand(real.shape[0], 1, dtype=real.dtype, device=real.device)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolated, labels)
    grads = autograd.grad(scores, interpolated, grad_outputs=torch.ones_like(scores),
                          create_graph=True, retain_graph=True, only_inputs=True)[0]
    norm = grads.reshape(grads.shape[0], -1).norm(2, dim=1)
    return ((norm - 1.0) ** 2).mean()
