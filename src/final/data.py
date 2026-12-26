"""Cache float32 (unités natives) des partitions, lu en flux pour limiter la RAM.

Usage : python -m src.final.data fit|monitor|test
`test` exige le fichier de gel results/final/FREEZE.json (évaluation finale seulement).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/cache_final"
PARAMS = json.loads((ROOT / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((ROOT / "configs/plausibility_constraints_v2_2_proposed.json").read_text(encoding="utf-8"))
FEATURES = list(PARAMS["features"])
IDX = {f: i for i, f in enumerate(FEATURES)}
CLASSES = sorted(PARAMS["class_counts_fit"])
FIT_COUNTS = np.array([PARAMS["class_counts_fit"][c] for c in CLASSES])
INTEGER = [IDX[f] for f in PARAMS["integer_features"]]
RARE = [i for i, n in enumerate(FIT_COUNTS) if n < 5000]
SHORT = [c.replace("\ufffd", "-") for c in CLASSES]
FREEZE = ROOT / "results/final/FREEZE.json"


def build(split: str) -> None:
    import pyarrow.csv as pc
    if split == "test":
        if not FREEZE.exists():
            raise RuntimeError("Test fermé : geler d'abord modèles et protocole.")
        path = ROOT / "data/processed/test.csv"
        p = json.loads((ROOT / "data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
        n = sum(json.loads((ROOT / "data/splits/preparation_report.json").read_text(encoding="utf-8"))["test_class_counts"].values())
    else:
        path = ROOT / f"data/processed/model_b_v2/train_{split}.csv"
        p, n = PARAMS, sum(PARAMS[f"class_counts_{split}"].values())
    out, lab = CACHE / f"{split}_x.npy", CACHE / f"{split}_y.npy"
    if lab.exists():
        raise FileExistsError(lab)
    mean = np.array([p["scaler_mean"][f] for f in FEATURES]); scale = np.array([p["scaler_scale"][f] for f in FEATURES])
    x = np.lib.format.open_memmap(out, "w+", np.float32, (n, len(FEATURES)))
    y = np.empty(n, np.int8); code = {c: i for i, c in enumerate(CLASSES)}; k = 0
    reader = pc.open_csv(path, read_options=pc.ReadOptions(block_size=16 << 20),
                         convert_options=pc.ConvertOptions(include_columns=FEATURES + ["Label"]))
    for b in reader:
        m = b.num_rows
        v = np.column_stack([b.column(i).to_numpy(zero_copy_only=False).astype(np.float64) for i in range(len(FEATURES))])
        v = v * scale + mean
        r = np.rint(v)
        v = np.where(np.abs(v - r) <= 1e-6 + 1e-9 * np.abs(v), r, v)  # résidu float du scaler inversé
        x[k:k + m] = v
        y[k:k + m] = [code[c] for c in b.column(len(FEATURES)).to_pylist()]
        k += m
    if k != n or not all(np.isfinite(x[i:i + 200000]).all() for i in range(0, n, 200000)):
        raise ValueError(f"{split}: {k} lignes lues, {n} attendues, ou valeurs non finies")
    x.flush(); np.save(lab, y)
    print(split, n, np.bincount(y).tolist())


def load(split: str):
    return np.load(CACHE / f"{split}_x.npy", mmap_mode="r"), np.load(CACHE / f"{split}_y.npy")


def capped(split: str, cap: int, seed: int = 42):
    """Échantillon plafonné par classe, tiré sans remise."""
    x, y = load(split); rng = np.random.default_rng(seed)
    idx = np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:cap] for c in range(len(CLASSES))]))
    return np.array(x[idx]), y[idx].astype(np.int64)


if __name__ == "__main__":
    build(sys.argv[1])
