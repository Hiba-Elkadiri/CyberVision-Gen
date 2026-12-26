"""Prepare independent B v2 fit/monitor data from train.csv only."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "configs/plausibility_constraints_v2_1_proposed.json"
OLD_PARAMS = ROOT / "data/splits/preprocessing_parameters.json"
TRAIN = ROOT / "data/processed/train.csv"
OUT_DIR = ROOT / "data/processed/model_b_v2"
PARAM_OUT = ROOT / "data/splits/model_b_v2_preprocessing_parameters.json"
SEED = 271828
MONITOR_FRACTION = 0.10
CHUNK = 50000
ROBUST_SAMPLE_CAP = 50000


def _monitor_positions(counts: dict[str, int]) -> dict[str, np.ndarray]:
    result = {}
    for i, label in enumerate(sorted(counts)):
        n = counts[label]
        k = min(n, max(1, int(round(n * MONITOR_FRACTION))))
        rng = np.random.default_rng(SEED + 104729 * (i + 1))
        result[label] = np.sort(rng.choice(n, size=k, replace=False))
    return result


def _mask_by_class(labels: np.ndarray, offsets: dict[str, int],
                   selected: dict[str, np.ndarray]) -> np.ndarray:
    monitor = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        label = str(label)
        idx = np.flatnonzero(labels == label)
        start = offsets[label]
        occurrence = np.arange(start, start + len(idx), dtype=np.int64)
        monitor[idx] = np.isin(occurrence, selected[label], assume_unique=True)
        offsets[label] += len(idx)
    return monitor


def _load_raw_selected(chunk: pd.DataFrame, old_features: list[str],
                       new_features: list[str], old_mean: np.ndarray,
                       old_scale: np.ndarray) -> np.ndarray:
    z = chunk[old_features].to_numpy(dtype=np.float64, copy=True)
    raw_all = z * old_scale + old_mean
    columns = [old_features.index(f) for f in new_features]
    return raw_all[:, columns]


def prepare() -> dict:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    old = json.loads(OLD_PARAMS.read_text(encoding="utf-8"))
    features = schema["feature_profile"]["model_features_v2"]
    old_features = old["selected_features"]
    if len(features) != 61 or len(set(features)) != 61 or any(f not in old_features for f in features):
        raise ValueError("The proposed 61-feature profile does not match the prepared train schema.")
    aliases = schema["feature_profile"]["excluded_aliases"]
    if any(a in features for a in aliases):
        raise ValueError("A schema alias is still present in the B v2 feature vector.")
    for target in (OUT_DIR / "train_fit.csv", OUT_DIR / "train_monitor.csv", PARAM_OUT):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing B v2 artifact: {target}")

    # Pass 1: class counts only; this file is train.csv, never test.csv.
    counts: Counter[str] = Counter()
    for chunk in pd.read_csv(TRAIN, usecols=["Label"], chunksize=CHUNK, low_memory=False):
        counts.update(chunk["Label"].astype(str).tolist())
    if not counts or any(n < 2 for n in counts.values()):
        raise ValueError("Every class needs at least two train rows for fit/monitor.")
    selected = _monitor_positions(dict(counts))
    monitor_counts = {c: int(len(v)) for c, v in selected.items()}
    fit_counts_expected = {c: int(counts[c] - monitor_counts[c]) for c in counts}

    old_mean = np.asarray([old["scaler_mean"][f] for f in old_features], dtype=np.float64)
    old_scale = np.asarray([old["scaler_scale"][f] for f in old_features], dtype=np.float64)
    scaler = StandardScaler()
    class_offsets: defaultdict[str, int] = defaultdict(int)
    sentinel_counts: Counter[str] = Counter()
    rng = np.random.default_rng(SEED + 1)
    reservoir = np.empty((0, len(features)), dtype=np.float64)
    reservoir_scores = np.empty((0,), dtype=np.float64)
    saw_fit = False

    # Pass 2: inverse old train scaler once, exclude monitor rows, fit new scaler and robust scale sample.
    sentinel_j = features.index("Flow IAT Min")
    for chunk in pd.read_csv(TRAIN, usecols=old_features + ["Label"], chunksize=CHUNK, low_memory=False):
        labels = chunk["Label"].astype(str).to_numpy()
        raw = _load_raw_selected(chunk, old_features, features, old_mean, old_scale)
        for label in np.unique(labels):
            rows = labels == label
            sentinel_counts[str(label)] += int((np.abs(raw[rows, sentinel_j] + 1.0) <= 1e-6).sum())
        monitor_mask = _mask_by_class(labels, class_offsets, selected)
        fit_raw = raw[~monitor_mask]
        if not len(fit_raw):
            continue
        if not np.isfinite(fit_raw).all():
            raise ValueError("Non-finite value in train fit subset.")
        scaler.partial_fit(fit_raw)
        saw_fit = True
        scores = rng.random(len(fit_raw))
        reservoir = np.concatenate((reservoir, fit_raw), axis=0)
        reservoir_scores = np.concatenate((reservoir_scores, scores), axis=0)
        if len(reservoir) > ROBUST_SAMPLE_CAP:
            keep = np.argpartition(reservoir_scores, ROBUST_SAMPLE_CAP - 1)[:ROBUST_SAMPLE_CAP]
            reservoir, reservoir_scores = reservoir[keep], reservoir_scores[keep]
    if not saw_fit:
        raise RuntimeError("No fit rows found.")
    if any(class_offsets[c] != counts[c] for c in counts):
        raise RuntimeError("Per-class monitor indexing did not consume all train rows.")
    iqr = np.quantile(reservoir, 0.75, axis=0) - np.quantile(reservoir, 0.25, axis=0)
    robust = np.maximum.reduce((iqr, scaler.scale_, np.full(len(features), 1e-12)))
    if not np.isfinite(robust).all() or np.any(robust <= 0):
        raise ValueError("Invalid train-only robust penalty scales.")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    fit_path, monitor_path = OUT_DIR / "train_fit.csv", OUT_DIR / "train_monitor.csv"
    first_fit = first_monitor = True
    class_offsets = defaultdict(int)
    fit_counts: Counter[str] = Counter()
    actual_monitor_counts: Counter[str] = Counter()
    # Pass 3: transform both partitions with fit-only scaler and write versioned artifacts.
    for chunk in pd.read_csv(TRAIN, usecols=old_features + ["Label"], chunksize=CHUNK, low_memory=False):
        labels = chunk["Label"].astype(str).to_numpy()
        raw = _load_raw_selected(chunk, old_features, features, old_mean, old_scale)
        monitor_mask = _mask_by_class(labels, class_offsets, selected)
        transformed = scaler.transform(raw)
        fit_df = pd.DataFrame(transformed[~monitor_mask], columns=features)
        fit_df["Label"] = labels[~monitor_mask]
        mon_df = pd.DataFrame(transformed[monitor_mask], columns=features)
        mon_df["Label"] = labels[monitor_mask]
        if len(fit_df):
            fit_df.to_csv(fit_path, mode="w" if first_fit else "a", header=first_fit,
                          index=False, float_format="%.17g")
            first_fit = False
            fit_counts.update(fit_df["Label"].tolist())
        if len(mon_df):
            mon_df.to_csv(monitor_path, mode="w" if first_monitor else "a", header=first_monitor,
                          index=False, float_format="%.17g")
            first_monitor = False
            actual_monitor_counts.update(mon_df["Label"].tolist())
    if first_fit or first_monitor:
        raise RuntimeError("Fit or monitor output is empty.")
    if dict(fit_counts) != fit_counts_expected or dict(actual_monitor_counts) != monitor_counts:
        raise RuntimeError("Output class counts differ from the deterministic split.")

    metadata = {
        "schema_version": schema["schema_version"],
        "source_train": "data/processed/train.csv",
        "test_read": False,
        "seed": SEED,
        "monitor_fraction_candidate": MONITOR_FRACTION,
        "monitor_selection": "exact per-class deterministic random row positions",
        "fit_excluded_from_monitor": True,
        "monitor_excluded_from_scaler_fit": True,
        "features": features,
        "feature_count": len(features),
        "integer_features": schema["feature_profile"]["feature_types"]["integer_valued"],
        "continuous_features": schema["feature_profile"]["feature_types"]["continuous"],
        "aliases_dropped": aliases,
        "class_counts_total": dict(counts),
        "class_counts_fit": dict(fit_counts),
        "class_counts_monitor": dict(actual_monitor_counts),
        "sentinel_flow_iat_min_minus_one_counts_train": dict(sentinel_counts),
        "sentinel_total": int(sum(sentinel_counts.values())),
        "old_scaler_inverse_applied_once": True,
        "new_scaler_fit_on": "train_fit rows only",
        "scaler_type": "sklearn StandardScaler partial_fit on native-unit train_fit values",
        "scaler_mean": {f: float(v) for f, v in zip(features, scaler.mean_)},
        "scaler_scale": {f: float(v) for f, v in zip(features, scaler.scale_)},
        "robust_scales": {f: float(v) for f, v in zip(features, robust)},
        "robust_scale_definition": "max(IQR on deterministic train_fit reservoir, StandardScaler scale, 1e-12)",
        "robust_scale_sample_rows": int(len(reservoir)),
        "outputs": [str(fit_path), str(monitor_path)],
    }
    PARAM_OUT.parent.mkdir(parents=True, exist_ok=True)
    PARAM_OUT.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    result = prepare()
    print(json.dumps({
        "fit_rows": sum(result["class_counts_fit"].values()),
        "monitor_rows": sum(result["class_counts_monitor"].values()),
        "features": result["feature_count"], "classes": len(result["class_counts_fit"]),
        "sentinel_total": result["sentinel_total"], "test_read": result["test_read"],
    }, indent=2, ensure_ascii=False))
