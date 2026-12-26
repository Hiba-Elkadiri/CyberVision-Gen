"""Sources d'exemples (GAN, SMOTE, réel), projection comptable et empreintes de lignes."""
from __future__ import annotations
import numpy as np
from src.final.data import FEATURES, IDX, PARAMS, CLASSES, load
from src.final.models import NONNEG, TRIPLETS, typed, sample
from src.final.train import load_model
from sklearn.neighbors import NearestNeighbors

MEAN = np.array([PARAMS["scaler_mean"][f] for f in FEATURES]); SCALE = np.array([PARAMS["scaler_scale"][f] for f in FEATURES])
_MUL = np.random.default_rng(12345).integers(1, 2**63, len(FEATURES), dtype=np.uint64) | np.uint64(1)


def row_hash(x, chunk=200000):
    """Empreinte 64 bits des 61 valeurs float32 (les -0 sont ramenés à +0)."""
    out = []
    for i in range(0, len(x), chunk):
        v = (np.asarray(x[i:i + chunk], np.float32) + 0.).view(np.uint32).astype(np.uint64)
        v = (v + np.uint64(0x9E3779B97F4A7C15)) * _MUL; v ^= v >> np.uint64(29); out.append(v.sum(1, dtype=np.uint64))
    return np.concatenate(out)


def project(x):
    """Réparation déterministe facultative, toujours rapportée séparément des sorties directes."""
    x = typed(x); g = lambda f: x[:, IDX[f]]
    def put(f, v): x[:, IDX[f]] = v
    x[:, NONNEG] = np.maximum(x[:, NONNEG], 0)
    for i, j, k in TRIPLETS:
        lo, hi = np.minimum(x[:, i], x[:, k]), np.maximum(x[:, i], x[:, k]); x[:, i], x[:, k] = lo, hi; x[:, j] = np.clip(x[:, j], lo, hi)
    for d, n, t in (("Fwd", "Total Fwd Packets", "Total Length of Fwd Packets"), ("Bwd", "Total Backward Packets", "Total Length of Bwd Packets")):
        z = g(n) == 0
        for s in ("Min", "Mean", "Max", "Std"): put(f"{d} Packet Length {s}", np.where(z, 0, g(f"{d} Packet Length {s}")))
        put(t, np.rint(g(n) * g(f"{d} Packet Length Mean"))); put(f"{d} Packet Length Mean", g(t) / np.maximum(g(n), 1))
        put(f"Subflow {d} Packets", g(n)); put(f"Subflow {d} Bytes", g(t))
    put("Max Packet Length", np.maximum(g("Fwd Packet Length Max"), g("Bwd Packet Length Max")))
    put("Min Packet Length", np.minimum(g("Min Packet Length"), g("Max Packet Length")))
    put("Packet Length Mean", np.clip(g("Packet Length Mean"), g("Min Packet Length"), g("Max Packet Length")))
    put("Packet Length Variance", g("Packet Length Std") ** 2)
    ok = g("Flow Duration") >= 1; s = 1e6 / np.maximum(g("Flow Duration"), 1)
    for f, v in (("Fwd Packets/s", g("Total Fwd Packets")), ("Bwd Packets/s", g("Total Backward Packets")),
                 ("Flow Bytes/s", g("Total Length of Fwd Packets") + g("Total Length of Bwd Packets"))):
        put(f, np.where(ok, v * s, g(f)))
    put("Flow Packets/s", g("Fwd Packets/s") + g("Bwd Packets/s"))
    return x


def smote_rows(x, y, per_class, seed, k=5):
    """SMOTE standard (k=5, voisins dans l'espace standardisé), lignes interpolées uniquement.

    Même algorithme que src/evaluation/smote.py, mais en float64 et interpolé en unités natives :
    en float32 standardisé, les zéros redevenaient de petits négatifs, ce qui pénalisait SMOTE à tort.
    """
    X, Y = [], []
    for c, n in per_class.items():
        rng = np.random.default_rng(seed * 1000 + c); r = x[y == c].astype(np.float64); z = (r - MEAN) / SCALE
        nb = NearestNeighbors(n_neighbors=min(k, len(r) - 1) + 1).fit(z).kneighbors(z, return_distance=False)[:, 1:]
        i = rng.integers(0, len(r), n); j = nb[i, rng.integers(0, nb.shape[1], n)]
        X.append(r[i] + rng.random((n, 1)) * (r[j] - r[i])); Y.append(np.full(n, c))
    return np.concatenate(X), np.concatenate(Y)


def gan_rows(tag, per_class, seed):
    y = np.concatenate([np.full(n, c) for c, n in per_class.items()]); g, r = load_model(tag); return sample(g, r, y, seed), y
