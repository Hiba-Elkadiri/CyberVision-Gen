"""Read-only diagnosis of A/B/C pilot outputs against train-only data.

No optimizer, training step, checkpoint write, test read, or post-generation repair.
Generated batches remain in memory; summary tables are new versioned diagnostics.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_v2 import GeneratorV2
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2, load_schema_v2


CHUNK = 25_000
N_PER_CLASS = 100
GEN_SEED_BASE = 920_261_219
PILOTS = {
    "A61": "models/pilots/model_a_61d_cpu_pilot_v1_epoch_003.pt",
    "Bv2_2": "models/pilots/model_b_v2_2_61d_cpu_pilot_v1_epoch_003.pt",
    "C61": "models/pilots/model_c_61d_cpu_pilot_v2_epoch_003.pt",
}
OUT_STEM = "diagnostic_invalid_samples_abc_61d"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inverse_standardize(z: np.ndarray, features: list[str], params: dict) -> np.ndarray:
    means = np.asarray([params["scaler_mean"][f] for f in features], dtype=np.float64)
    scales = np.asarray([params["scaler_scale"][f] for f in features], dtype=np.float64)
    return np.asarray(z, dtype=np.float64) * scales + means


def stream_real_audit(path: Path, source: str, features: list[str], classes: list[str],
                      params: dict, schema: dict, cap: int = N_PER_CLASS,
                      seed: int = 71221) -> tuple[dict, dict, dict, dict]:
    """Full partition audit plus deterministic per-class reservoir for distribution tests."""
    rng = np.random.default_rng(seed)
    reservoirs: dict[str, np.ndarray] = {}
    keys: dict[str, np.ndarray] = {}
    counts = defaultdict(int)
    invalid_rows = 0
    row_count = 0
    unresolved_sentinel_count = 0
    constraint_totals = defaultdict(int)
    constraint_unresolved = defaultdict(int)
    class_invalid = defaultdict(lambda: [0, 0])
    means = np.asarray([params["scaler_mean"][f] for f in features], dtype=np.float64)
    scales = np.asarray([params["scaler_scale"][f] for f in features], dtype=np.float64)
    for chunk in pd.read_csv(path, usecols=features + ["Label"], chunksize=CHUNK, low_memory=False):
        labels = chunk["Label"].astype(str).to_numpy()
        z = chunk[features].to_numpy(dtype=np.float64, copy=False)
        native = z * scales + means
        frame = pd.DataFrame(native, columns=features)
        frame["Label"] = labels
        val = validate_frame_v2(frame, schema)
        row_count += len(frame)
        invalid_rows += val.invalid_rows
        unresolved_sentinel_count += val.unresolved_sentinel_count
        for rec in val.records[val.records.group == "__all__"].itertuples(index=False):
            constraint_totals[(rec.rule_type, rec.variable_or_relation, bool(rec.hard_constraint))] += int(rec.violation_count)
            constraint_unresolved[(rec.rule_type, rec.variable_or_relation, bool(rec.hard_constraint))] += int(rec.unresolved_sentinel_count)
        for label in np.unique(labels):
            mask = labels == label
            counts[str(label)] += int(mask.sum())
            class_invalid[str(label)][0] += int(val.row_invalid[mask].sum())
            class_invalid[str(label)][1] += int(mask.sum())
            x = native[mask]
            new_keys = rng.random(len(x))
            old_x = reservoirs.get(str(label), np.empty((0, len(features)), dtype=np.float64))
            old_k = keys.get(str(label), np.empty(0, dtype=np.float64))
            joined_x = np.concatenate((old_x, x), axis=0)
            joined_k = np.concatenate((old_k, new_keys), axis=0)
            if len(joined_x) > cap:
                keep = np.argpartition(joined_k, cap - 1)[:cap]
                joined_x, joined_k = joined_x[keep], joined_k[keep]
            reservoirs[str(label)], keys[str(label)] = joined_x, joined_k
        del chunk, frame, z, native, val
    missing = sorted(set(classes) - set(reservoirs))
    if missing:
        raise RuntimeError(f"{source}: classes absent from source: {missing}")
    sample = np.concatenate([reservoirs[c] for c in classes], axis=0)
    sample_labels = np.repeat(np.asarray(classes, dtype=object), [len(reservoirs[c]) for c in classes])
    audit = {"source": source, "rows": row_count, "invalid_rows": invalid_rows,
             "invalid_rate": invalid_rows / row_count if row_count else 0.0,
             "unresolved_sentinel_count": unresolved_sentinel_count,
             "class_counts": dict(counts), "class_invalid": dict(class_invalid)}
    cons = [{"source": source, "group": "__all__", "rule_type": k[0], "variable_or_relation": k[1],
             "hard_constraint": k[2], "rows": row_count, "violation_count": v,
             "violation_rate": v / row_count if row_count else 0.0,
             "unresolved_sentinel_count": constraint_unresolved[k]}
            for k, v in constraint_totals.items()]
    return audit, pd.DataFrame(cons), {"values": sample, "labels": sample_labels}, reservoirs


def validate_generated(values: np.ndarray, labels: list[str], features: list[str],
                       schema: dict, source: str) -> tuple[dict, pd.DataFrame, dict]:
    frame = pd.DataFrame(values, columns=features)
    frame["Label"] = labels
    val = validate_frame_v2(frame, schema)
    all_rows = val.records[val.records.group == "__all__"].copy()
    all_rows.insert(0, "source", source)
    by_class = val.records[(val.records.group != "__all__")].copy()
    by_class.insert(0, "source", source)
    invalid_by_class = {}
    for label in sorted(set(labels)):
        mask = np.asarray(labels, dtype=object) == label
        invalid_by_class[label] = {"rows": int(mask.sum()), "invalid_rows": int(val.row_invalid[mask].sum()),
                                   "invalid_rate": float(val.row_invalid[mask].mean())}
    summary = {"source": source, "rows": val.rows, "invalid_rows": val.invalid_rows,
               "invalid_rate": val.invalid_rate, "unresolved_sentinel_count": val.unresolved_sentinel_count,
               "invalid_by_class": invalid_by_class}
    # Reproduce the validator's hard-rule masks to count simultaneous violations per row.
    hard_masks: list[tuple[str, str, np.ndarray]] = []
    x = {f: pd.to_numeric(frame[f], errors="coerce").to_numpy(dtype=np.float64) for f in features}
    finite = {f: np.isfinite(x[f]) for f in features}
    def tol(*arrs):
        scale = np.ones_like(np.asarray(arrs[0], dtype=np.float64))
        for arr in arrs: scale = np.maximum(scale, np.abs(np.asarray(arr, dtype=np.float64)))
        return 1e-6 + 1e-9 * scale
    def add(rule, name, bad):
        hard_masks.append((rule, name, np.asarray(bad, dtype=bool)))
    idx = {f: i for i, f in enumerate(features)}
    for f in features: add("nonfinite", f, ~finite[f])
    hard = schema["rules"]["hard"]
    for f in hard["nonnegative_features"]:
        add("nonnegative", f, finite[f] & (x[f] < -tol(x[f])))
    sent = schema["rules"]["conditional"]["Flow_IAT_Min_unresolved_sentinel"]
    sf, sv = sent["feature"], float(sent["value"])
    flow_mask = finite[sf] & (np.abs(x[sf] - sv) <= tol(x[sf]))
    add("nonnegative_unresolved_sentinel", sf, finite[sf] & ~flow_mask & (x[sf] < -tol(x[sf])))
    init_spec = schema["rules"]["conditional"]["init_window_sentinels"]
    init_mask = {f: finite[f] & (np.abs(x[f] - float(init_spec["value"])) <= tol(x[f]))
                 for f in init_spec["features"]}
    for f in hard["integer_valued_features"]:
        skip = flow_mask if f == sf else np.zeros(len(frame), dtype=bool)
        add("integer", f, finite[f] & ~skip & (np.abs(x[f] - np.rint(x[f])) > tol(x[f])))
    for f, bounds in hard["bounds"].items():
        lo, hi = map(float, bounds)
        add("bounds", f, finite[f] & ((x[f] < lo - tol(x[f])) | (x[f] > hi + tol(x[f]))))
    for f, spec in hard["documented_sentinel_bounds"].items():
        lo, hi = map(float, spec["allowed_values_or_range"][1])
        add("bounds_with_sentinel", f, finite[f] & ~init_mask[f] &
            ((x[f] < lo - tol(x[f])) | (x[f] > hi + tol(x[f]))))
    triples = list(hard["ordered_min_mean_max"])
    triples.append(sent.get("triple", schema["rules"]["conditional"]["Flow_IAT_min_mean_max"]["triple"]))
    for low, mean, high in triples:
        good = finite[low] & finite[mean] & finite[high]
        lower = x[low] > x[mean] + tol(x[low], x[mean])
        upper = x[mean] > x[high] + tol(x[mean], x[high])
        if low == sf: lower &= ~flow_mask
        add("ordered_min_mean_max", f"{low} <= {mean} <= {high}", good & (lower | upper))
    hard_counts = hard.get("event_count_upper_bounds", [])
    for rule in hard_counts:
        count = rule["count"]; upper_fields = [v.strip() for v in rule["upper"].split("+")]
        upper = sum((x[f] for f in upper_fields), np.zeros(len(frame)))
        good = finite[count].copy()
        for f in upper_fields: good &= finite[f]
        add("event_count_upper_bound", f"{count} <= {rule['upper']}",
            good & ((x[count] < -tol(x[count])) | (x[count] > upper + tol(x[count], upper))))
    count_per_row = np.sum(np.stack([m[2] for m in hard_masks], axis=0), axis=0)
    if not np.array_equal(count_per_row > 0, val.row_invalid):
        raise AssertionError(f"Manual hard-constraint mask diverges from validator for {source}")
    unique, freq = np.unique(count_per_row, return_counts=True)
    overlap = {"source": source, "rows": len(frame), "invalid_rows": int((count_per_row > 0).sum()),
               "rows_exactly_one_hard_violation": int((count_per_row == 1).sum()),
               "rows_multiple_hard_violations": int((count_per_row > 1).sum()),
               "mean_hard_violations_per_row": float(count_per_row.mean()),
               "max_hard_violations_on_a_row": int(count_per_row.max()),
               "hard_violation_count_distribution": {str(int(k)): int(v) for k, v in zip(unique, freq)}}
    examples = []
    row_rule_names = [[] for _ in range(len(frame))]
    for rule, name, bad in hard_masks:
        for i in np.flatnonzero(bad): row_rule_names[i].append(f"{rule}: {name}")
    chosen = np.argsort(-count_per_row)[:min(3, len(frame))]
    example_features = [f for f in ["Destination Port", "Flow IAT Min", "Flow IAT Mean", "Flow IAT Max",
        "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max", "Total Fwd Packets",
        "Total Backward Packets", "Down/Up Ratio"] if f in features]
    for i in chosen:
        if count_per_row[i] == 0: continue
        record = {"source": source, "row_index_in_diagnostic_batch": int(i), "Label": labels[i],
                  "hard_violation_count": int(count_per_row[i]),
                  "violations": " | ".join(row_rule_names[i])}
        record.update({f: float(frame.iloc[i][f]) for f in example_features})
        examples.append(record)
    return summary, pd.concat([all_rows, by_class], ignore_index=True), {
        "overlap": overlap, "examples": examples, "hard_masks": hard_masks,
        "count_per_row": count_per_row, "row_rule_names": row_rule_names}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(2)
    params_path = ROOT / "data/splits/model_b_v2_preprocessing_parameters.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    schema_path = ROOT / "configs/plausibility_constraints_v2_2_proposed.json"
    schema = load_schema_v2(schema_path)
    features = params["features"]
    schema_features = schema["feature_profile"]["model_features_v2"]
    if features != schema_features:
        raise AssertionError("Prepared feature order differs from v2.2 schema")
    classes = sorted(params["class_counts_fit"])
    protected = {name: sha256(ROOT / rel) for name, rel in PILOTS.items()}

    real_audit_rows = []
    real_constraint_rows = []
    samples = {}
    real_samplers = {}
    for source, rel, seed in [
        ("train_fit_full", "data/processed/model_b_v2/train_fit.csv", 71221),
        ("train_monitor_full", "data/processed/model_b_v2/train_monitor.csv", 81221),
    ]:
        audit, constraints, sample, reservoirs = stream_real_audit(
            ROOT / rel, source, features, classes, params, schema, N_PER_CLASS, seed)
        real_audit_rows.append(audit); real_constraint_rows.append(constraints)
        samples[source] = sample; real_samplers[source] = reservoirs

    generations = {}
    ckpt_summaries = {}
    numeric_precision = {}
    b_obj = None
    for ix, (model, rel) in enumerate(PILOTS.items()):
        ckpt = torch.load(ROOT / rel, map_location="cpu", weights_only=False)
        if ckpt["features"] != features or ckpt["classes"] != classes:
            raise AssertionError(f"{model}: checkpoint feature/class order mismatch")
        cfg = ckpt["config"]
        gen = GeneratorV2(int(cfg["latent_dim"]), len(classes), len(features),
                          int(cfg["embedding_dim"]), int(cfg["hidden_dim"]))
        gen.load_state_dict(ckpt["generator_state_dict"]); gen.eval()
        n = N_PER_CLASS * len(classes)
        ids = torch.tensor(np.repeat(np.arange(len(classes)), N_PER_CLASS), dtype=torch.long)
        torch.manual_seed(GEN_SEED_BASE + ix)
        noise = torch.randn(n, int(cfg["latent_dim"]), dtype=torch.float32)
        with torch.no_grad(): z32 = gen(noise, ids).cpu().numpy()
        generated = inverse_standardize(z32, features, params)
        gen64 = copy.deepcopy(gen).double().eval()
        with torch.no_grad(): z64 = gen64(noise.double(), ids).cpu().numpy()
        generated64 = inverse_standardize(z64, features, params)
        frame32 = pd.DataFrame(generated, columns=features)
        frame64 = pd.DataFrame(generated64, columns=features)
        label_list = np.repeat(np.asarray(classes, dtype=object), N_PER_CLASS).tolist()
        v32 = validate_frame_v2(frame32.assign(Label=label_list), schema)
        v64 = validate_frame_v2(frame64.assign(Label=label_list), schema)
        numeric_precision[model] = {
            "max_abs_standardized_fp32_vs_fp64": float(np.max(np.abs(z32.astype(np.float64) - z64))),
            "max_abs_native_fp32_vs_fp64": float(np.max(np.abs(generated - generated64))),
            "rows_whose_hard_validity_changes_fp32_vs_fp64": int(np.count_nonzero(v32.row_invalid != v64.row_invalid)),
            "invalid_rows_fp32": v32.invalid_rows, "invalid_rows_fp64": v64.invalid_rows,
            "forward_dtype_fp32": str(z32.dtype), "forward_dtype_fp64_counterfactual": str(z64.dtype),
        }
        generations[model] = {"values": generated, "labels": label_list}
        ckpt_summaries[model] = {"path": rel, "sha256_before": protected[model],
            "feature_count": len(ckpt["features"]), "class_count": len(ckpt["classes"]),
            "epoch": ckpt["epoch"], "optimizer_step_count": ckpt["optimizer_step_count"],
            "seed": ckpt["seed"], "class_frequency_reference": ckpt.get("class_frequency_reference")}
        del gen64, gen, ckpt, z64

    constraint_frames = [pd.concat(real_constraint_rows, ignore_index=True)]
    model_summaries = {}
    overlaps = []
    examples = []
    for model, sample in generations.items():
        summary, cframe, extra = validate_generated(sample["values"], sample["labels"], features, schema, model)
        model_summaries[model] = summary
        constraint_frames.append(cframe)
        overlaps.append(extra["overlap"]); examples.extend(extra["examples"])

    # Feature-level distribution summary, class-balanced and strictly train-only.
    feature_rows = []
    source_values = {"train_fit_sample_100_per_class": samples["train_fit_full"]["values"],
                     "train_monitor_sample_100_per_class": samples["train_monitor_full"]["values"]}
    source_labels = {"train_fit_sample_100_per_class": samples["train_fit_full"]["labels"],
                     "train_monitor_sample_100_per_class": samples["train_monitor_full"]["labels"]}
    for model, sample in generations.items():
        source_values[f"{model}_generated_100_per_class"] = sample["values"]
        source_labels[f"{model}_generated_100_per_class"] = np.asarray(sample["labels"], dtype=object)
    fit_vals = source_values["train_fit_sample_100_per_class"]
    monitor_vals = source_values["train_monitor_sample_100_per_class"]
    ks_agg = {}
    for source, vals in source_values.items():
        stats = {"min": np.min(vals, axis=0), "max": np.max(vals, axis=0),
                 "mean": np.mean(vals, axis=0), "median": np.median(vals, axis=0),
                 "std": np.std(vals, axis=0, ddof=1)}
        for j, feature in enumerate(features):
            row = {"source": source, "feature": feature, "n": int(len(vals)),
                   "min": float(stats["min"][j]), "max": float(stats["max"][j]),
                   "mean": float(stats["mean"][j]), "median": float(stats["median"][j]),
                   "std": float(stats["std"][j])}
            if source.endswith("generated_100_per_class"):
                row["ks_vs_train_fit_sample"] = float(ks_2samp(vals[:, j], fit_vals[:, j]).statistic)
                row["ks_vs_train_monitor_sample"] = float(ks_2samp(vals[:, j], monitor_vals[:, j]).statistic)
            else:
                row["ks_vs_train_fit_sample"] = None
                row["ks_vs_train_monitor_sample"] = None
            feature_rows.append(row)
    feature_df = pd.DataFrame(feature_rows)
    for model in generations:
        sub = feature_df[feature_df.source == f"{model}_generated_100_per_class"]
        ks_agg[model] = {
            "median_ks_vs_fit": float(sub.ks_vs_train_fit_sample.median()),
            "median_ks_vs_monitor": float(sub.ks_vs_train_monitor_sample.median()),
            "top_5_ks_vs_fit": sub.nlargest(5, "ks_vs_train_fit_sample")[
                ["feature", "ks_vs_train_fit_sample", "ks_vs_train_monitor_sample"]].to_dict("records"),
        }

    # B-only post-hoc gradient decomposition on a balanced 10/class noise batch; no optimizer.
    b_path = ROOT / PILOTS["Bv2_2"]
    bckpt = torch.load(b_path, map_location="cpu", weights_only=False)
    cfg = bckpt["config"]
    bgen = GeneratorV2(int(cfg["latent_dim"]), len(classes), len(features),
                       int(cfg["embedding_dim"]), int(cfg["hidden_dim"]))
    bcrit = __import__("src.models.conditional_wgan_gp_v2", fromlist=["CriticV2"]).CriticV2(
        len(classes), len(features), int(cfg["embedding_dim"]), int(cfg["hidden_dim"]))
    bgen.load_state_dict(bckpt["generator_state_dict"]); bcrit.load_state_dict(bckpt["critic_state_dict"])
    bgen.eval(); bcrit.eval()
    pen = PlausibilityPenaltyV2(schema, params["scaler_mean"], params["scaler_scale"], params["robust_scales"],
        bckpt["plausibility_weights"], {k: True for k in bckpt["plausibility_weights"]},
        tau=float(cfg["tau"]), integer_gradient_floor=float(cfg["integer_gradient_floor"]))
    from src.training.model_b_v2_components import generator_objective, gradient_probe
    torch.manual_seed(GEN_SEED_BASE + 777)
    grad_labels = torch.tensor(np.repeat(np.arange(len(classes)), 10), dtype=torch.long)
    grad_noise = torch.randn(len(grad_labels), int(cfg["latent_dim"]))
    obj = generator_objective(bgen, bcrit, grad_noise, grad_labels, pen)
    probe = gradient_probe(obj["penalties"], obj["weighted_penalties"], obj["adversarial"], obj["generated"], bgen)
    adv_grad = torch.autograd.grad(obj["adversarial"], tuple(bgen.parameters()), retain_graph=True, allow_unused=True)
    plaus_grad = torch.autograd.grad(obj["plausibility_total"], tuple(bgen.parameters()), retain_graph=False, allow_unused=True)
    dot_terms=[]; a_terms=[]; p_terms=[]
    for a,p in zip(adv_grad,plaus_grad):
        if a is not None and p is not None:
            aa=a.detach().double().reshape(-1); pp=p.detach().double().reshape(-1)
            dot_terms.append(torch.dot(aa,pp)); a_terms.append(torch.dot(aa,aa)); p_terms.append(torch.dot(pp,pp))
    cosine = float(torch.stack(dot_terms).sum() / (torch.stack(a_terms).sum().sqrt()*torch.stack(p_terms).sum().sqrt()).clamp_min(1e-30))
    b_gradient_summary = {"probe_rows": int(len(grad_labels)), "family_probe": {
        k: {m: v for m,v in probe[f"weighted_{k}"].items() if m in ("loss", "grad_output_l2", "grad_generator_l2", "ratio_output_to_adversarial", "ratio_generator_to_adversarial", "cosine_output_to_adversarial", "cosine_generator_to_adversarial", "finite", "has_nan", "has_inf")}
        for k in obj["weighted_penalties"]},
        "adversarial_loss": float(obj["adversarial"].detach()),
        "weighted_plausibility_total": float(obj["plausibility_total"].detach()),
        "combined_plausibility_to_adversarial_gradient_ratio_parameters": float(torch.stack(p_terms).sum().sqrt()/torch.stack(a_terms).sum().sqrt().clamp_min(1e-30)),
        "combined_plausibility_adversarial_gradient_cosine_parameters": cosine,
        "all_family_gradients_finite": all(probe[f"weighted_{k}"]["finite"] for k in obj["weighted_penalties"])}
    b_gradient_summary["unweighted_family_losses"] = {k: float(v.detach()) for k,v in obj["penalties"].items()}

    # Fixed real profiles and integer checks, computed after exact inverse-scaler conversion.
    typed_integer = schema["feature_profile"]["feature_types"]["integer_valued"]
    real_integer = {}
    for source in ("train_fit_full", "train_monitor_full"):
        vals = samples[source]["values"]
        real_integer[source] = {f: int(np.count_nonzero(np.abs(vals[:, features.index(f)] -
            np.rint(vals[:, features.index(f)])) > (1e-6 + 1e-9*np.maximum(1,np.abs(vals[:,features.index(f)])))))
            for f in typed_integer}
    feature_order = {"metadata_equals_schema": params["features"] == schema_features,
                     "checkpoint_feature_match": {m: ckpt_summaries[m]["feature_count"] == len(features) for m in PILOTS},
                     "feature_count": len(features), "features_unique": len(set(features)) == len(features)}
    sentinel_stats = {src: int(np.count_nonzero(np.isclose(samples[src]["values"][:, features.index("Flow IAT Min")], -1.0, atol=1e-6, rtol=1e-9)))
                      for src in samples}

    # Verify all pilot checkpoint hashes remained unchanged.
    after = {name: sha256(ROOT / rel) for name, rel in PILOTS.items()}
    if protected != after:
        raise RuntimeError("A pilot checkpoint hash changed during the read-only diagnostic")
    constraint_df = pd.concat(constraint_frames, ignore_index=True)
    tables = {
        "constraint_counts": ROOT / f"results/tables/{OUT_STEM}_constraint_counts.csv",
        "feature_distributions": ROOT / f"results/tables/{OUT_STEM}_feature_distributions.csv",
        "violation_overlap": ROOT / f"results/tables/{OUT_STEM}_violation_overlap.csv",
        "violation_examples": ROOT / f"results/tables/{OUT_STEM}_violation_examples.csv",
        "summary": ROOT / f"results/tables/{OUT_STEM}_summary.json",
    }
    if any(p.exists() for p in tables.values()): raise FileExistsError("Diagnostic output already exists; refusing overwrite")
    constraint_df.to_csv(tables["constraint_counts"], index=False)
    feature_df.to_csv(tables["feature_distributions"], index=False)
    pd.DataFrame(overlaps).to_csv(tables["violation_overlap"], index=False)
    pd.DataFrame(examples).to_csv(tables["violation_examples"], index=False)
    summary = {
        "diagnostic_id": OUT_STEM, "train_test_policy": {"train_fit_read": True, "train_monitor_read": True,
            "test_read": False, "training_or_optimizer_step": False, "checkpoint_modified": False,
            "post_generation_repair": False, "synthetic_dataset_exported": False},
        "sample_design": {"real_rows_per_class_per_partition": N_PER_CLASS,
            "generated_rows_per_class_per_model": N_PER_CLASS, "class_count": len(classes),
            "partition_full_audits": [x["source"] for x in real_audit_rows],
            "generated_sample_seed_base": GEN_SEED_BASE},
        "feature_order": feature_order, "pilot_checkpoints": ckpt_summaries,
        "full_real_partition_audits": real_audit_rows,
        "generated_constraint_summaries": model_summaries,
        "generated_overlap": overlaps, "real_sample_integer_violations_by_feature": real_integer,
        "unresolved_flow_iat_min_sentinel_count_in_real_samples": sentinel_stats,
        "precision_counterfactual": numeric_precision,
        "distribution_distance_summary": ks_agg,
        "B_posthoc_gradient_probe": b_gradient_summary,
        "checkpoint_hashes_after": after,
        "output_tables": {k: str(v.relative_to(ROOT)) for k,v in tables.items()},
    }
    tables["summary"].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
