"""Conditional MLP Generator and Critic for tabular WGAN-GP."""
from __future__ import annotations

import torch
from torch import nn, autograd


class Generator(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int, feature_dim: int,
                 label_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, label_dim)
        self.network = nn.Sequential(
            nn.Linear(latent_dim + label_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, feature_dim),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        condition = self.label_embedding(labels)
        return self.network(torch.cat((noise, condition), dim=1))


class Critic(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int,
                 label_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.label_embedding = nn.Embedding(num_classes, label_dim)
        self.network = nn.Sequential(
            nn.Linear(feature_dim + label_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        condition = self.label_embedding(labels)
        return self.network(torch.cat((features, condition), dim=1)).squeeze(1)


def gradient_penalty(critic: Critic, real: torch.Tensor, fake: torch.Tensor,
                     labels: torch.Tensor, device: torch.device) -> torch.Tensor:
    """WGAN-GP penalty on interpolated real and generated rows."""
    alpha = torch.rand(real.shape[0], 1, device=device)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolated, labels)
    gradients = autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    norm = gradients.reshape(gradients.shape[0], -1).norm(2, dim=1)
    return ((norm - 1.0) ** 2).mean()
