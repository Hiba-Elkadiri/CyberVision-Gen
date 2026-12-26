"""Train-fit-only B v2 penalty calibration; gradient probes only, no optimizer."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SCHEMA_PATH = ROOT / "configs/plausibility_constraints_v2_1_proposed.json"
PARAM_PATH = ROOT / "data/splits/model_b_v2_preprocessing_parameters.json"
FIT_PATH = ROOT / "data/processed/model_b_v2/train_fit.csv"
OUT_PATH = ROOT / "results/tables/model_b_v2_weight_calibration_v4.csv"
SEEDS = [20261211 + i * 101 for i in range(8)]
MODEL_SEED = 7001
SAMPLE_SEED = 44117
PER_CLASS_PER_BATCH = 10
N_BATCHES = len(SEEDS)
RESERVOIR_PER_CLASS = PER_CLASS_PER_BATCH * N_BATCHES
CHUNK_SIZE = 50000
LAMBDA_GP = 10.0
TAU = 0.1
INTEGER_GRADIENT_FLOOR = 0.1
WEIGHT_GRID = {
    "integer": [1.0, 0.5, 0.2, 0.1],
    "event_count_upper_bounds": [1.0, 0.5, 0.2, 0.1, 0.05],
    "min_mean_max": [1.0, 0.5, 0.2, 0.1],
}


def _cosine(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.detach().double().reshape(-1), y.detach().double().reshape(-1)
    den = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    return float((torch.dot(x, y) / den.clamp_min(1e-30)).cpu())


def _flatten_norm(grads: tuple[torch.Tensor | None, ...]) -> float:
    values = [g.detach().double().reshape(-1) for g in grads if g is not None]
    return float(torch.linalg.vector_norm(torch.cat(values)).cpu()) if values else 0.0


def _update_reservoir(old_x: np.ndarray, old_keys: np.ndarray, new_x: np.ndarray,
                      rng: np.random.Generator, k: int) -> tuple[np.ndarray, np.ndarray]:
    if not len(new_x):
        return old_x, old_keys
    new_keys = rng.random(len(new_x))
    merged_x = np.concatenate((old_x, new_x), axis=0) if len(old_x) else new_x.copy()
    merged_keys = np.concatenate((old_keys, new_keys)) if len(old_keys) else new_keys
    if len(merged_x) > k:
        take = np.argpartition(merged_keys, k - 1)[:k]
        merged_x, merged_keys = merged_x[take], merged_keys[take]
    return merged_x, merged_keys


def read_fit_sample_and_audit(features: list[str], metadata: dict, schema: dict):
    classes = sorted(metadata["class_counts_fit"])
    old_x = {c: np.empty((0, len(features)), dtype=np.float64) for c in classes}
    old_keys = {c: np.empty((0,), dtype=np.float64) for c in classes}
    rng = np.random.default_rng(SAMPLE_SEED)
    rules = schema["rules"]["hard"]["event_count_upper_bounds"]
    global_totals = Counter()
    class_totals: dict[str, Counter] = defaultdict(Counter)
    per_class_rows = Counter()
    medge = np.asarray([metadata["scaler_mean"][f] for f in features], dtype=np.float64)
    scale = np.asarray([metadata["scaler_scale"][f] for f in features], dtype=np.float64)
    indices = {f: i for i, f in enumerate(features)}
    audit_rows = []

    for chunk in pd.read_csv(FIT_PATH, usecols=features + ["Label"],
                             chunksize=CHUNK_SIZE, low_memory=False):
        labels = chunk["Label"].astype(str).to_numpy()
        z = chunk[features].to_numpy(dtype=np.float64, copy=False)
        raw = z * scale + medge
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite value found in train_fit during calibration audit.")
        for label in np.unique(labels):
            mask = labels == label
            lab = str(label)
            per_class_rows[lab] += int(mask.sum())
            old_x[lab], old_keys[lab] = _update_reservoir(
                old_x[lab], old_keys[lab], z[mask], rng, RESERVOIR_PER_CLASS
            )
        for rule in rules:
            count = rule["count"]
            upper_fields = [v.strip() for v in rule["upper"].split("+")]
            upper = sum((raw[:, indices[f]] for f in upper_fields),
                        np.zeros(len(raw), dtype=np.float64))
            lhs = raw[:, indices[count]]
            tol = 1e-6 + 1e-9 * np.maximum.reduce((np.ones(len(raw)), np.abs(lhs), np.abs(upper)))
            bad = lhs > upper + tol
            # Track only the proposed upper-bound direction. Also retain the observed count
            # distribution and exception magnitudes to expose zero-packet/flag edge cases.
            zero_upper = upper <= tol
            global_totals[(count, "rows")] += len(raw)
            global_totals[(count, "violations")] += int(bad.sum())
            global_totals[(count, "zero_upper_rows")] += int(zero_upper.sum())
            global_totals[(count, "count_positive_when_upper_zero")] += int((zero_upper & (lhs > tol)).sum())
            if bad.any():
                global_totals[(count, "max_excess_native")] = max(
                    float(global_totals[(count, "max_excess_native")]),
                    float(np.max(lhs[bad] - upper[bad]))
                )
            for lab in np.unique(labels):
                cmask = labels == lab
                key = str(lab)
                class_totals[key][(count, "rows")] += int(cmask.sum())
                class_totals[key][(count, "violations")] += int((bad & cmask).sum())
                class_totals[key][(count, "zero_upper_rows")] += int((zero_upper & cmask).sum())
                class_totals[key][(count, "count_positive_when_upper_zero")] += int(
                    (zero_upper & (lhs > tol) & cmask).sum()
                )
        # Retain no more than the selected stratified sample for the validator audit.
    if any(len(old_x[c]) != RESERVOIR_PER_CLASS for c in classes):
        raise RuntimeError("Could not construct the requested stratified train-fit reservoirs.")

    # Randomly assign the independent per-class reservoir to eight balanced batches.
    per_class_orders = {c: rng.permutation(RESERVOIR_PER_CLASS) for c in classes}
    batches = []
    for batch_i in range(N_BATCHES):
        xs, ys = [], []
        for c in classes:
            order = per_class_orders[c]
            idx = order[batch_i * PER_CLASS_PER_BATCH:(batch_i + 1) * PER_CLASS_PER_BATCH]
            xs.extend(old_x[c][idx])
            ys.extend([c] * len(idx))
        perm = rng.permutation(len(ys))
        # Preserve the audit copy in float64 through native-unit reconstruction.
        # A float64 cast after float32 conversion cannot recover discarded bits.
        batches.append((np.asarray(xs, dtype=np.float64)[perm], [ys[i] for i in perm]))
    return batches, classes, global_totals, class_totals, per_class_rows


def inverse_train_fit_values(real_standardized: np.ndarray, features: list[str],
                             metadata: dict) -> np.ndarray:
    """Invert the train-fit scaler without silently accepting prior float32 quantization."""
    if not isinstance(real_standardized, np.ndarray) or real_standardized.dtype != np.float64:
        dtype = getattr(real_standardized, "dtype", type(real_standardized).__name__)
        raise TypeError(
            "Real-data audit requires an unquantized float64 NumPy array before scaler inversion; "
            f"received {dtype}."
        )
    if real_standardized.ndim != 2 or real_standardized.shape[1] != len(features):
        raise ValueError("Real-data audit array shape does not match the ordered feature list.")
    scale = np.asarray([metadata["scaler_scale"][f] for f in features], dtype=np.float64)
    mean = np.asarray([metadata["scaler_mean"][f] for f in features], dtype=np.float64)
    return real_standardized * scale + mean


def main(output_path: Path = OUT_PATH) -> pd.DataFrame:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite calibration output: {output_path}")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(PARAM_PATH.read_text(encoding="utf-8"))
    features = metadata["features"]
    if metadata.get("source_train") != "data/processed/train.csv" or len(features) != 61:
        raise ValueError("Expected the train-only B v2 feature profile.")
    if metadata.get("test_read") is not False:
        raise ValueError("Unexpected test access recorded in B v2 preprocessing metadata.")

    batches, classes, counter_totals, counter_by_class, fit_class_counts = read_fit_sample_and_audit(
        features, metadata, schema
    )
    torch.manual_seed(MODEL_SEED)
    generator = GeneratorV2(64, len(classes), len(features), 32, 256)
    critic = CriticV2(len(classes), len(features), 32, 256)
    generator.eval()
    critic.eval()
    families = ("nonnegative", "integer", "bounds", "min_mean_max", "event_count_upper_bounds")
    weights = {k: 1.0 for k in families}
    enabled = {k: True for k in families}
    penalty = PlausibilityPenaltyV2(
        schema, metadata["scaler_mean"], metadata["scaler_scale"], metadata["robust_scales"],
        weights, enabled, tau=TAU, integer_gradient_floor=INTEGER_GRADIENT_FLOOR,
    )
    params = tuple(p for p in generator.parameters() if p.requires_grad)
    records = []
    from src.training.model_b_v2_components import critic_objective, generator_objective, gradient_probe
    from src.evaluation.constraint_validator_v2 import validate_frame_v2

    for batch_i, ((real_audit_np, labels), seed) in enumerate(zip(batches, SEEDS), start=1):
        # Keep the real-data audit copy in float64. The separate model probe still
        # uses float32 tensors, as expected by the MLP's parameters.
        raw_real = inverse_train_fit_values(real_audit_np, features, metadata)
        y = torch.tensor([classes.index(label) for label in labels], dtype=torch.long)
        real_for_model = torch.from_numpy(real_audit_np.astype(np.float32))
        torch.manual_seed(seed)
        noise = torch.randn(len(y), 64)
        objective = generator_objective(generator, critic, noise, y, penalty)
        critic_losses = critic_objective(critic, real_for_model, objective["generated"].detach(), y, lambda_gp=LAMBDA_GP)
        probe = gradient_probe(objective["penalties"], objective["weighted_penalties"],
                               objective["adversarial"], objective["generated"], generator)

        # Validate sampled real rows after one inverse transform; this uses train_fit only.
        frame = pd.DataFrame(raw_real, columns=features)
        frame["Label"] = labels
        validation = validate_frame_v2(frame, schema)
        hard_viol = validation.records[(validation.records.group == "__all__") &
                                       validation.records.hard_constraint]
        class_hard_viol = validation.records[(validation.records.group != "__all__") &
                                             validation.records.hard_constraint &
                                             (validation.records.violation_count > 0)]
        real_rule_counts = hard_viol.set_index("variable_or_relation").violation_count.to_dict()
        native_debug = {
            f: {"min": float(np.min(raw_real[:, features.index(f)])),
                "max": float(np.max(raw_real[:, features.index(f)])),
                "mean": float(np.mean(raw_real[:, features.index(f)]))}
            for f in ["Fwd Header Length", "Bwd Header Length", "Destination Port",
                      "min_seg_size_forward", "Subflow Bwd Bytes", "Flow Duration"]
        }

        for family in families:
            raw_name = f"loss_{family}"
            raw_metric = probe[raw_name]
            family_row = {
                "record_type": "family_probe", "batch": batch_i, "batch_seed": seed,
                "model_seed": MODEL_SEED, "family": family, "weight": 1.0,
                "loss_unweighted": raw_metric["loss"],
                "loss_weighted": raw_metric["loss"],
                "gradient_output_l2_unweighted": raw_metric["grad_output_l2"],
                "gradient_generator_l2_unweighted": raw_metric["grad_generator_l2"],
                "ratio_output_unweighted": raw_metric["ratio_output_to_adversarial"],
                "ratio_generator_unweighted": raw_metric["ratio_generator_to_adversarial"],
                "cosine_output_unweighted": raw_metric["cosine_output_to_adversarial"],
                "cosine_generator_unweighted": raw_metric["cosine_generator_to_adversarial"],
                "ratio_output_weighted": raw_metric["ratio_output_to_adversarial"],
                "ratio_generator_weighted": raw_metric["ratio_generator_to_adversarial"],
                "cosine_output_weighted": raw_metric["cosine_output_to_adversarial"],
                "cosine_generator_weighted": raw_metric["cosine_generator_to_adversarial"],
                "finite": raw_metric["finite"],
                "has_nan": raw_metric["has_nan"],
                "has_inf": raw_metric["has_inf"],
                "real_batch_invalid_rows": validation.invalid_rows,
                "real_batch_rows": validation.rows,
                "real_unresolved_flow_iat_sentinel_count": validation.unresolved_sentinel_count,
                "real_native_debug": json.dumps(native_debug, ensure_ascii=True),
                "real_batch_hard_violation_rules": json.dumps(
                    hard_viol.loc[hard_viol.violation_count > 0,
                                  ["rule_type", "variable_or_relation", "violation_count"]].to_dict("records"),
                    ensure_ascii=True,
                ),
                "real_batch_hard_violations_by_class": json.dumps(
                    class_hard_viol.loc[:, ["group", "rule_type", "variable_or_relation",
                                            "violation_count"]].to_dict("records"),
                    ensure_ascii=True,
                ),
                "real_counter_rule_violations": sum(
                    int(real_rule_counts.get(rule, 0)) for rule in
                    [f"{item['count']} <= {item['upper']}" for item in schema["rules"]["hard"]["event_count_upper_bounds"]]
                ),
                "generator_probe_batch": len(y),
                "critic_wasserstein": float(critic_losses["critic_wasserstein"].detach()),
                "critic_gradient_penalty": float(critic_losses["gradient_penalty"].detach()),
                "generator_adversarial_loss": float(objective["adversarial"].detach()),
            }
            records.append(family_row)

        # Sensitivity grid for one family at a time; all other candidate weights stay at 1.
        for family, grid in WEIGHT_GRID.items():
            for weight in grid:
                metric = probe[f"loss_{family}"]
                adv_out = torch.autograd.grad(objective["adversarial"], objective["generated"],
                                              retain_graph=True)[0]
                adv_params = torch.autograd.grad(objective["adversarial"], params,
                                                 retain_graph=True, allow_unused=True)
                other_terms = [objective["weighted_penalties"][f] for f in families if f != family]
                combined = objective["adversarial"] + sum(other_terms) + weight * objective["penalties"][family]
                grad_out, *grad_params = torch.autograd.grad(
                    combined, (objective["generated"], *params), retain_graph=True, allow_unused=True
                )
                combined_output_norm = float(grad_out.detach().double().norm().cpu())
                combined_param_norm = _flatten_norm(tuple(grad_params))
                adv_output_norm = float(adv_out.detach().double().norm().cpu())
                adv_param_norm = _flatten_norm(adv_params)
                records.append({
                    "record_type": "weight_sensitivity", "batch": batch_i, "batch_seed": seed,
                    "model_seed": MODEL_SEED, "family": family, "weight": weight,
                    "loss_unweighted": metric["loss"], "loss_weighted": weight * metric["loss"],
                    "gradient_output_l2_unweighted": metric["grad_output_l2"],
                    "gradient_generator_l2_unweighted": metric["grad_generator_l2"],
                    "ratio_output_unweighted": metric["ratio_output_to_adversarial"],
                    "ratio_generator_unweighted": metric["ratio_generator_to_adversarial"],
                    "cosine_output_unweighted": metric["cosine_output_to_adversarial"],
                    "cosine_generator_unweighted": metric["cosine_generator_to_adversarial"],
                    "ratio_output_weighted": weight * metric["ratio_output_to_adversarial"],
                    "ratio_generator_weighted": weight * metric["ratio_generator_to_adversarial"],
                    "cosine_output_weighted": metric["cosine_output_to_adversarial"],
                    "cosine_generator_weighted": metric["cosine_generator_to_adversarial"],
                    "combined_ratio_output": combined_output_norm / max(adv_output_norm, 1e-12),
                    "combined_ratio_generator": combined_param_norm / max(adv_param_norm, 1e-12),
                    "combined_cosine_output": _cosine(grad_out, adv_out),
                    "combined_cosine_generator": _cosine(torch.cat([g.detach().double().flatten() for g in grad_params if g is not None]),
                                                          torch.cat([g.detach().double().flatten() for g in adv_params if g is not None])),
                    "finite": bool(torch.isfinite(combined).all().item()
                                   and torch.isfinite(grad_out).all().item()
                                   and all(g is None or torch.isfinite(g).all().item() for g in grad_params)),
                    "has_nan": bool(torch.isnan(combined).any().item()
                                    or torch.isnan(grad_out).any().item()
                                    or any(g is not None and torch.isnan(g).any().item() for g in grad_params)),
                    "has_inf": bool(torch.isinf(combined).any().item()
                                    or torch.isinf(grad_out).any().item()
                                    or any(g is not None and torch.isinf(g).any().item() for g in grad_params)),
                    "real_batch_invalid_rows": validation.invalid_rows,
                    "real_batch_rows": validation.rows,
                    "real_counter_rule_violations": sum(
                        int(real_rule_counts.get(rule, 0)) for rule in
                        [f"{item['count']} <= {item['upper']}" for item in schema["rules"]["hard"]["event_count_upper_bounds"]]
                    ),
                    "generator_probe_batch": len(y),
                })

        # Joint candidate represented in the separate v2.2 config: integer=0.1,
        # event-count family=0.5, remaining enabled families=1.0.
        joint_loss = (objective["adversarial"]
                      + objective["penalties"]["nonnegative"]
                      + 0.1 * objective["penalties"]["integer"]
                      + objective["penalties"]["bounds"]
                      + objective["penalties"]["min_mean_max"]
                      + 0.5 * objective["penalties"]["event_count_upper_bounds"])
        joint_grad_out, *joint_grad_params = torch.autograd.grad(
            joint_loss, (objective["generated"], *params), retain_graph=True, allow_unused=True
        )
        joint_weights = {
            "nonnegative": 1.0,
            "integer": 0.1,
            "bounds": 1.0,
            "min_mean_max": 1.0,
            "event_count_upper_bounds": 0.5,
        }
        joint_components: dict[str, float] = {}
        for family, weight in joint_weights.items():
            component = weight * objective["penalties"][family]
            g_out, *g_params = torch.autograd.grad(
                component, (objective["generated"], *params),
                retain_graph=True, allow_unused=True,
            )
            g_param_tuple = tuple(g_params)
            g_param_flat = [g.detach().double().reshape(-1) for g in g_param_tuple
                            if g is not None]
            total_param_flat = [g.detach().double().reshape(-1) for g in joint_grad_params
                                if g is not None]
            component_param_flat = torch.cat(g_param_flat) if g_param_flat else None
            total_param_flattened = torch.cat(total_param_flat) if total_param_flat else None
            joint_components.update({
                f"joint_{family}_loss_weighted": float(component.detach().cpu()),
                f"joint_{family}_gradient_output_l2": float(g_out.detach().double().norm().cpu())
                    if g_out is not None else 0.0,
                f"joint_{family}_gradient_generator_l2": _flatten_norm(g_param_tuple),
                f"joint_{family}_cosine_total_output": _cosine(g_out, joint_grad_out)
                    if g_out is not None else 0.0,
                f"joint_{family}_cosine_total_generator": _cosine(component_param_flat, total_param_flattened)
                    if component_param_flat is not None and total_param_flattened is not None else 0.0,
                f"joint_{family}_has_nan": bool(
                    torch.isnan(component).any().item()
                    or (g_out is not None and torch.isnan(g_out).any().item())
                    or any(g is not None and torch.isnan(g).any().item() for g in g_param_tuple)),
                f"joint_{family}_has_inf": bool(
                    torch.isinf(component).any().item()
                    or (g_out is not None and torch.isinf(g_out).any().item())
                    or any(g is not None and torch.isinf(g).any().item() for g in g_param_tuple)),
            })
        adv_out = torch.autograd.grad(objective["adversarial"], objective["generated"],
                                      retain_graph=True)[0]
        adv_params = torch.autograd.grad(objective["adversarial"], params,
                                         retain_graph=True, allow_unused=True)
        records.append({
            "record_type": "joint_candidate_sensitivity", "batch": batch_i,
            "batch_seed": seed, "model_seed": MODEL_SEED,
            "family": "integer=0.1;event_count_upper_bounds=0.5;others=1.0",
            "weight": np.nan,
            "joint_generator_loss": float(joint_loss.detach().cpu()),
            "combined_ratio_output": float(joint_grad_out.detach().double().norm().cpu())
                                      / max(float(adv_out.detach().double().norm().cpu()), 1e-12),
            "combined_ratio_generator": _flatten_norm(tuple(joint_grad_params))
                                         / max(_flatten_norm(adv_params), 1e-12),
            "combined_cosine_output": _cosine(joint_grad_out, adv_out),
            "combined_cosine_generator": _cosine(
                torch.cat([g.detach().double().flatten() for g in joint_grad_params if g is not None]),
                torch.cat([g.detach().double().flatten() for g in adv_params if g is not None]),
            ),
            "integer_loss_weighted": 0.1 * float(objective["penalties"]["integer"].detach()),
            "integer_ratio_generator_weighted": 0.1 * probe["loss_integer"]["ratio_generator_to_adversarial"],
            "event_count_loss_weighted": 0.5 * float(objective["penalties"]["event_count_upper_bounds"].detach()),
            "event_count_ratio_generator_weighted": 0.5 * probe["loss_event_count_upper_bounds"]["ratio_generator_to_adversarial"],
            "finite": bool(torch.isfinite(joint_loss).all().item()
                           and torch.isfinite(joint_grad_out).all().item()
                           and all(g is None or torch.isfinite(g).all().item() for g in joint_grad_params)),
            "has_nan": bool(torch.isnan(joint_loss).any().item()
                            or torch.isnan(joint_grad_out).any().item()
                            or any(g is not None and torch.isnan(g).any().item() for g in joint_grad_params)),
            "has_inf": bool(torch.isinf(joint_loss).any().item()
                            or torch.isinf(joint_grad_out).any().item()
                            or any(g is not None and torch.isinf(g).any().item() for g in joint_grad_params)),
            "real_batch_invalid_rows": validation.invalid_rows,
            "real_batch_rows": validation.rows,
            "real_unresolved_flow_iat_sentinel_count": validation.unresolved_sentinel_count,
            "real_batch_hard_violation_rules": json.dumps(
                hard_viol.loc[hard_viol.violation_count > 0,
                              ["rule_type", "variable_or_relation", "violation_count"]].to_dict("records"),
                ensure_ascii=True,
            ),
            "real_batch_hard_violations_by_class": json.dumps(
                class_hard_viol.loc[:, ["group", "rule_type", "variable_or_relation",
                                        "violation_count"]].to_dict("records"),
                ensure_ascii=True,
            ),
            "real_batch_invalid_rate": validation.invalid_rate,
            "generator_probe_batch": len(y),
            **joint_components,
        })

    # Add train-fit full-scan proposed counter audits as repeated metadata fields.
    for rule in schema["rules"]["hard"]["event_count_upper_bounds"]:
        count = rule["count"]
        for lab in ["__ALL__"] + classes:
            tally = counter_totals if lab == "__ALL__" else counter_by_class[lab]
            rows = int(tally[(count, "rows")])
            violations = int(tally[(count, "violations")])
            records.append({
                "record_type": "counter_rule_audit", "batch": 0, "batch_seed": 0,
                "model_seed": MODEL_SEED, "family": f"{count} <= {rule['upper']}",
                "weight": np.nan, "train_fit_class": lab, "train_fit_rows": rows,
                "counter_rule_violations": violations,
                "counter_rule_violation_rate": violations / rows if rows else np.nan,
                "zero_upper_rows": int(tally[(count, "zero_upper_rows")]),
                "count_positive_when_upper_zero": int(tally[(count, "count_positive_when_upper_zero")]),
                "max_excess_native": float(tally[(count, "max_excess_native")]) if lab == "__ALL__" else np.nan,
                "counter_scope": "directional" if count == "Fwd PSH Flags" else "global",
                "status": "proposed_rule_audited_not_promoted_without_semantic_review",
            })

    result = pd.DataFrame(records)
    result.to_csv(output_path, index=False, float_format="%.12g", encoding="utf-8")
    print(json.dumps({
        "batches": N_BATCHES, "batch_size": PER_CLASS_PER_BATCH * len(classes),
        "classes": len(classes), "fit_rows_scanned": int(sum(fit_class_counts.values())),
        "sample_rows": N_BATCHES * PER_CLASS_PER_BATCH * len(classes),
        "records": len(result), "test_read": False, "optimizer_created": False,
        "optimizer_step": False, "output": str(output_path),
    }, indent=2))
    return result


from src.models.conditional_wgan_gp_v2 import CriticV2, GeneratorV2
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2


if __name__ == "__main__":
    main()
