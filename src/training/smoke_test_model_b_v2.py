"""No-optimizer B v2 smoke pass on a small train_fit batch."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_v2 import CriticV2, GeneratorV2
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2, load_schema_v2
from src.training.model_b_v2_components import (
    assert_finite_gradients, critic_objective, generator_objective, gradient_probe,
)


def checkpoint_hashes() -> dict[str, str]:
    out = {}
    for name in ("models/model_a_conditional_wgan_gp.pt", "models/model_b_conditional_wgan_gp.pt"):
        out[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return out


def read_train_batch(path: Path, classes: list[str], per_class: int = 2) -> tuple[np.ndarray, list[str]]:
    found = {c: [] for c in classes}
    features = json.loads((ROOT / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(
        encoding="utf-8"))["features"]
    for chunk in pd.read_csv(path, usecols=features + ["Label"], chunksize=50000, low_memory=False):
        for label, group in chunk.groupby("Label", sort=False):
            label = str(label)
            if label not in found or len(found[label]) >= per_class:
                continue
            need = per_class - len(found[label])
            found[label].extend(group[features].head(need).to_numpy(dtype=np.float32).tolist())
        if all(len(found[c]) == per_class for c in classes):
            break
    missing = [c for c in classes if len(found[c]) != per_class]
    if missing:
        raise RuntimeError(f"Could not sample two train-fit rows for: {missing}")
    rows, labels = [], []
    for c in classes:
        rows.extend(found[c])
        labels.extend([c] * per_class)
    return np.asarray(rows, dtype=np.float32), labels


def main() -> dict:
    torch.manual_seed(98765)
    before = checkpoint_hashes()
    expected = {
        "models/model_a_conditional_wgan_gp.pt":
            "4a10e992f7003bb829426bfd64f3ef6a09add3cbc98fcd45f626428e67851dd0",
        "models/model_b_conditional_wgan_gp.pt":
            "a7254c175c1f9bd8c5816236eafe9e9587dd82bcb8a5994fcbbdf63b2cad15a1",
    }
    if before != expected:
        raise RuntimeError("A0/B v1 checkpoint hash differs from recorded reference.")
    schema = load_schema_v2(ROOT / "configs/plausibility_constraints_v2_1_proposed.json")
    cfg = yaml.safe_load((ROOT / "configs/model_b_v2_1_experiment_proposed.yaml").read_text(encoding="utf-8"))
    params = json.loads((ROOT / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
    classes = sorted(params["class_counts_fit"])
    features = params["features"]
    if features != schema["feature_profile"]["model_features_v2"] or len(features) != 61:
        raise RuntimeError("Feature order mismatch between schema and train/scaler.")
    rows, labels = read_train_batch(ROOT / "data/processed/model_b_v2/train_fit.csv", classes)
    y = torch.tensor([classes.index(label) for label in labels], dtype=torch.long)
    real = torch.from_numpy(rows)
    gen = GeneratorV2(64, len(classes), 61, 32, 256)
    critic = CriticV2(len(classes), 61, 32, 256)
    gen.eval()
    critic.eval()

    loss_cfg = cfg["losses"]
    weights = {
        "nonnegative": loss_cfg["nonnegative"]["weight_candidate"],
        "integer": loss_cfg["integer"]["weight_candidate"],
        "bounds": loss_cfg["bounds"]["weight_candidate"],
        "min_mean_max": loss_cfg["ordered_min_mean_max"]["weight_candidate"],
        "event_count_upper_bounds": loss_cfg["event_count_upper_bounds"]["weight_candidate"],
    }
    enabled = {k: loss_cfg[k]["enabled"] for k in weights if k in loss_cfg}
    enabled["min_mean_max"] = loss_cfg["ordered_min_mean_max"]["enabled"]
    enabled["event_count_upper_bounds"] = loss_cfg["event_count_upper_bounds"]["enabled"]
    penalty = PlausibilityPenaltyV2(
        schema, params["scaler_mean"], params["scaler_scale"], params["robust_scales"],
        weights, enabled, tau=0.1, integer_gradient_floor=0.1,
    )
    noise = torch.randn(len(y), 64)
    objective = generator_objective(gen, critic, noise, y, penalty)
    critic_loss = critic_objective(critic, real, objective["generated"].detach(), y, lambda_gp=10.0)
    grad_metrics = gradient_probe(objective["penalties"], objective["weighted_penalties"],
                                  objective["adversarial"], objective["generated"], gen)
    objective["generator_total"].backward()
    gradient_result = assert_finite_gradients(gen)

    if objective["generated"].shape != (len(y), 61):
        raise RuntimeError("Generator output must be [batch,61].")
    if critic(objective["generated"], y).shape != (len(y),):
        raise RuntimeError("Critic output must be [batch].")
    all_scalars = [objective["generator_total"], *objective["penalties"].values(),
                   *objective["weighted_penalties"].values(), *critic_loss.values()]
    if not all(torch.isfinite(t).all().item() for t in all_scalars):
        raise FloatingPointError("A smoke loss is non-finite.")
    if not all(bool(v["finite"]) for v in grad_metrics.values()):
        raise FloatingPointError("A family gradient diagnostic is non-finite.")

    # Monitor rows are real train-only data and remain separate from this fit batch.
    monitor_parts = []
    remaining = {c: 10 for c in classes}
    for chunk in pd.read_csv(ROOT / "data/processed/model_b_v2/train_monitor.csv",
                             usecols=features + ["Label"], chunksize=50000, low_memory=False):
        chosen = []
        for label, group in chunk.groupby("Label", sort=False):
            label = str(label)
            need = remaining.get(label, 0)
            if need > 0:
                take = group.head(need)
                chosen.append(take)
                remaining[label] -= len(take)
        if chosen:
            monitor_parts.append(pd.concat(chosen, ignore_index=True))
        if all(v == 0 for v in remaining.values()):
            break
    if any(v != 0 for v in remaining.values()):
        raise RuntimeError("Could not sample ten monitor rows per class.")
    monitor = pd.concat(monitor_parts, ignore_index=True)
    monitor_raw = monitor.copy()
    monitor_raw[features] = monitor[features].to_numpy(dtype=np.float64) * np.asarray(
        [params["scaler_scale"][f] for f in features], dtype=np.float64
    ) + np.asarray([params["scaler_mean"][f] for f in features], dtype=np.float64)
    monitor_result = validate_frame_v2(monitor_raw, schema)
    generated_audit = penalty.audit(objective["generated"].detach(), labels)
    after = checkpoint_hashes()
    if before != after:
        raise RuntimeError("A0 or B v1 checkpoint changed during the smoke test.")

    result = {
        "status": "passed_no_optimizer_step",
        "training_or_generation_run": False,
        "optimizer_created_or_stepped": False,
        "checkpoint_hashes_before": before,
        "checkpoint_hashes_after": after,
        "feature_count": len(features),
        "feature_order_matches_schema_and_scaler": True,
        "class_count": len(classes),
        "batch_shape": list(real.shape),
        "labels_in_batch": labels,
        "generator_output_shape": list(objective["generated"].shape),
        "critic_output_shape": list(critic(objective["generated"], y).shape),
        "generator_loss": float(objective["generator_total"].detach()),
        "critic_losses": {k: float(v.detach()) for k, v in critic_loss.items()},
        "family_losses": {k: float(v.detach()) for k, v in objective["penalties"].items()},
        "weighted_family_losses": {k: float(v.detach()) for k, v in objective["weighted_penalties"].items()},
        "gradient_diagnostics": grad_metrics,
        "backward_gradients": gradient_result,
        "generated_batch_validator_audit": generated_audit,
        "train_monitor_real_probe": {
            "rows": monitor_result.rows,
            "invalid_rows": monitor_result.invalid_rows,
            "invalid_rate": monitor_result.invalid_rate,
            "sentinel_count": monitor_result.unresolved_sentinel_count,
            "no_test_read": True,
        },
        "test_read": False,
        "checkpoint_saved": False,
    }
    path = ROOT / "results/tables/model_b_v2_smoke_test.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
