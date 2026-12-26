"""Représentation train-only, réseaux WGAN-GP conditionnels (MLP / CNN 8x8) et pénalités de plausibilité."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from src.final.data import FEATURES, IDX, INTEGER, SCHEMA, CLASSES

D, K = len(FEATURES), len(CLASSES)
NONNEG = [IDX[f] for f in SCHEMA["rules"]["hard"]["nonnegative_features"]]
FLAGS = [IDX[f] for f in ("SYN Flag Count", "Fwd PSH Flags", "PSH Flag Count", "URG Flag Count")]
TRIPLETS = [[IDX[f] for f in t] for t in SCHEMA["rules"]["hard"]["ordered_min_mean_max"]
            + [SCHEMA["rules"]["conditional"]["Flow_IAT_min_mean_max"]["triple"]]]


class Representation(nn.Module):
    """'quantile' (rang -> gaussienne) ou 'log' (asinh signé standardisé), ajustée sur train_fit seulement."""
    def __init__(self, kind="quantile", levels=1000):
        super().__init__()
        self.kind = kind; self.levels = levels
        self.register_buffer("q", torch.zeros(D, levels)); self.register_buffer("mu", torch.zeros(D)); self.register_buffer("sd", torch.ones(D))

    def fit(self, x):
        a = np.arcsinh(x.astype(np.float64))
        q = np.quantile(x.astype(np.float64), np.linspace(0, 1, self.levels), axis=0, method="nearest").T
        self.q.copy_(torch.tensor(np.arcsinh(q), dtype=torch.float32))
        self.mu.copy_(torch.tensor(a.mean(0), dtype=torch.float32)); self.sd.copy_(torch.tensor(a.std(0).clip(1e-3), dtype=torch.float32))
        return self

    def encode(self, x):
        a = np.arcsinh(np.asarray(x, np.float64))
        if self.kind == "log":
            return ((torch.tensor(a, dtype=torch.float32)) - self.mu) / self.sd
        q = self.q.numpy().astype(np.float64); p = np.linspace(0, 1, self.levels); a = a.astype(np.float32).astype(np.float64)
        u = np.stack([.5 * (np.interp(a[:, j], q[j], p) - np.interp(-a[:, j], -q[j, ::-1], -p[::-1])) for j in range(D)], 1)
        return torch.special.ndtri(torch.tensor(u.clip(1e-3, 1 - 1e-3))).float()

    def decode_asinh(self, z):
        if self.kind == "log":
            return z * self.sd + self.mu
        u = ((torch.special.ndtr(z) - 1e-3) / (1 - 2e-3)).clamp(0, 1) * (self.levels - 1)
        i = u.detach().floor().long().clamp(max=self.levels - 2)
        lo, hi = self.q.T.gather(0, i), self.q.T.gather(0, i + 1)
        return lo + (u - i) * (hi - lo)

    def decode(self, z):
        return torch.sinh(self.decode_asinh(z).double())


def residuals(a):
    """Écarts relatifs (échelle asinh) des identités comptables exactes vérifiées sur train_fit."""
    v = torch.sinh(a); g = lambda f: v[:, IDX[f]]; A = lambda f: a[:, IDX[f]]
    pk = g("Total Fwd Packets") + g("Total Backward Packets"); ln = g("Total Length of Fwd Packets") + g("Total Length of Bwd Packets")
    dur = g("Flow Duration"); ok = (dur >= 1).to(a.dtype); s = 1e6 / dur.clamp(min=1)
    return {
        "longueur_fwd=N*moy": A("Total Length of Fwd Packets") - torch.asinh(g("Total Fwd Packets") * g("Fwd Packet Length Mean")),
        "longueur_bwd=N*moy": A("Total Length of Bwd Packets") - torch.asinh(g("Total Backward Packets") * g("Bwd Packet Length Mean")),
        "variance=std^2": A("Packet Length Variance") - torch.asinh(g("Packet Length Std") ** 2),
        "paquets/s": ok * (A("Flow Packets/s") - torch.asinh(pk * s)),
        "octets/s": ok * (A("Flow Bytes/s") - torch.asinh(ln * s)),
        "debit=fwd+bwd": A("Flow Packets/s") - torch.asinh(g("Fwd Packets/s") + g("Bwd Packets/s")),
        "max=max(fwd,bwd)": A("Max Packet Length") - torch.maximum(A("Fwd Packet Length Max"), A("Bwd Packet Length Max")),
        "subflow_fwd_pkts": A("Subflow Fwd Packets") - A("Total Fwd Packets"),
        "subflow_bwd_pkts": A("Subflow Bwd Packets") - A("Total Backward Packets"),
        "subflow_fwd_bytes": A("Subflow Fwd Bytes") - A("Total Length of Fwd Packets"),
        "subflow_bwd_bytes": A("Subflow Bwd Bytes") - A("Total Length of Bwd Packets"),
    }


def penalties(a):
    v = torch.sinh(a); small = v[:, INTEGER]; m = (small.abs() < 50).to(a.dtype)
    f = v[:, FLAGS].clamp(-1, 2)
    return {
        "non_negativite": torch.relu(-a[:, NONNEG]).mean(),
        "entiers": (m * torch.sin(math.pi * small.clamp(-50, 50)) ** 2).mean(),
        "min_moy_max": sum((torch.relu(a[:, i] - a[:, j]) + torch.relu(a[:, j] - a[:, k])).mean() for i, j, k in TRIPLETS) / len(TRIPLETS),
        "drapeaux": (f * (1 - f)).abs().mean(),
        "totaux": sum(nn.functional.smooth_l1_loss(r, torch.zeros_like(r)) for r in residuals(a).values()) / 11,
    }


class MLPGenerator(nn.Module):
    def __init__(self, z=64, h=256, e=32, deep_cond=False):
        super().__init__(); self.z = z; self.deep = deep_cond; self.emb = nn.Embedding(K, e)
        c = e if deep_cond else 0
        self.l = nn.ModuleList([nn.Linear(z + e, h), nn.Linear(h + c, h), nn.Linear(h + c, h)])
        self.n = nn.ModuleList([nn.LayerNorm(h) for _ in range(3)]); self.out = nn.Linear(h + c, D)
    def forward(self, z, y):
        e = self.emb(y); h = torch.cat((z, e), 1)
        for i, (l, n) in enumerate(zip(self.l, self.n)):
            if i and self.deep: h = torch.cat((h, e), 1)
            h = nn.functional.leaky_relu(n(l(h)), .2)
        return self.out(torch.cat((h, e), 1) if self.deep else h)


class MLPCritic(nn.Module):
    def __init__(self, h=256, e=32):
        super().__init__(); self.emb = nn.Embedding(K, e)
        self.net = nn.Sequential(nn.Linear(D + e, h), nn.LeakyReLU(.2), nn.Linear(h, h), nn.LeakyReLU(.2), nn.Linear(h, 1))
    def forward(self, x, y):
        return self.net(torch.cat((x, self.emb(y)), 1)).squeeze(1)


class CNNGenerator(nn.Module):
    """Sortie 1x8x8 ; seules les 61 cellules actives du masque sont lues."""
    def __init__(self, z=64, c=48, e=32):
        super().__init__(); self.z = z; self.c = c; self.emb = nn.Embedding(K, e); self.fc = nn.Linear(z + e, 2 * c * 4)
        self.net = nn.Sequential(nn.LeakyReLU(.2), nn.ConvTranspose2d(2 * c, c, 4, 2, 1), nn.GroupNorm(8, c), nn.LeakyReLU(.2),
                                 nn.ConvTranspose2d(c, c, 4, 2, 1), nn.GroupNorm(8, c), nn.LeakyReLU(.2), nn.Conv2d(c, 1, 3, 1, 1))
    def forward(self, z, y):
        return self.net(self.fc(torch.cat((z, self.emb(y)), 1)).view(-1, 2 * self.c, 2, 2)).flatten(1)[:, :D]


class CNNCritic(nn.Module):
    """Deux canaux : valeurs (remplissage = 0) et masque de remplissage explicite."""
    def __init__(self, c=32, e=32):
        super().__init__(); self.emb = nn.Embedding(K, e); m = torch.zeros(64); m[:D] = 1
        self.register_buffer("mask", m.view(1, 1, 8, 8))
        self.conv = nn.Sequential(nn.Conv2d(2, c, 3, 1, 1), nn.LeakyReLU(.2), nn.Conv2d(c, 2 * c, 4, 2, 1), nn.LeakyReLU(.2),
                                  nn.Conv2d(2 * c, 2 * c, 4, 2, 1), nn.LeakyReLU(.2), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(8 * c + e, 128), nn.LeakyReLU(.2), nn.Linear(128, 1))
    def forward(self, x, y):
        im = nn.functional.pad(x, (0, 64 - D)).view(-1, 1, 8, 8)
        return self.fc(torch.cat((self.conv(torch.cat((im, self.mask.expand_as(im)), 1)), self.emb(y)), 1)).squeeze(1)


@torch.no_grad()
def sample(gen, rep, labels, seed):
    """Sorties natives brutes (float64), sans aucune réparation."""
    g = torch.Generator().manual_seed(seed); y = torch.as_tensor(labels, dtype=torch.long)
    return np.concatenate([rep.decode(gen(torch.randn(len(b), gen.z, generator=g), b)).numpy() for b in y.split(4096)])


def typed(x):
    """Décodage de type commun à tous les modèles : arrondi des 33 variables entières."""
    x = x.copy(); x[:, INTEGER] = np.rint(x[:, INTEGER]) + 0.; return x
