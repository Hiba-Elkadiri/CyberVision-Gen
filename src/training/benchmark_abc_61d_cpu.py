"""One-update-per-component CPU benchmark using only an initial train_fit slice.

This is a throughput/stability probe, not a training run or convergence test.
It never reads train_monitor/test.csv and writes no checkpoint.
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from torch import optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.conditional_wgan_gp_v2 import CriticV2, GeneratorV2, gradient_penalty_v2
from src.models.plausibility_penalties_v2 import FAMILIES_V2, PlausibilityPenaltyV2, load_schema_v2


class PeakRss:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.min_available = psutil.virtual_memory().available
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        while not self.stop.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.min_available = min(self.min_available, psutil.virtual_memory().available)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.min_available = min(self.min_available, psutil.virtual_memory().available)


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/model_abc_61d_cpu_benchmark.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(int(cfg["torch_threads"]), torch.get_num_threads()))
    if torch.cuda.is_available():
        raise RuntimeError("This CPU benchmark config must run on CPU explicitly.")

    params = json.loads((ROOT / cfg["preprocessing_parameters"]).read_text(encoding="utf-8"))
    features = params["features"]
    classes = sorted(params["class_counts_fit"])
    if len(features) != 61:
        raise ValueError(f"Expected 61 features, got {len(features)}")
    selected = list(cfg["classes_in_benchmark"])
    if not set(selected).issubset(classes):
        raise ValueError("Benchmark class missing from train_fit metadata")
    fit_path = ROOT / cfg["fit_data"]
    # Read only the first configured rows from train_fit; no monitor/test path is opened.
    fit_read_started = time.perf_counter()
    frame = pd.read_csv(fit_path, usecols=features + ["Label"], nrows=int(cfg["read_rows"]), low_memory=False)
    fit_read_seconds = time.perf_counter() - fit_read_started
    frame["Label"] = frame["Label"].astype(str)
    parts = []
    per_class = int(cfg["batch_size"]) // len(selected)
    for label in selected:
        group = frame.loc[frame.Label == label, features]
        if len(group) < per_class:
            raise RuntimeError(f"Insufficient {label} rows in bounded train_fit slice: {len(group)}")
        parts.append(group.sample(n=per_class, random_state=seed, replace=False))
    batch_frame = pd.concat(parts, ignore_index=True)
    # Stable shuffle while retaining equal representation of the selected labels.
    batch_frame = batch_frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    y_text = np.repeat(selected, per_class).tolist()
    y_text = pd.Series(y_text).sample(frac=1, random_state=seed).tolist()
    label_ids = torch.tensor([classes.index(x) for x in y_text], dtype=torch.long)
    real = torch.tensor(batch_frame.to_numpy(dtype=np.float32), dtype=torch.float32)
    if not torch.isfinite(real).all():
        raise FloatingPointError("Nonfinite values in selected train_fit benchmark batch")

    schema = load_schema_v2(ROOT / cfg["schema_path"])
    weights = {k: 0.0 for k in FAMILIES_V2}; weights.update(cfg["b_v2_2_weights"])
    pen = PlausibilityPenaltyV2(schema, params["scaler_mean"], params["scaler_scale"],
        params["robust_scales"], weights, {k: True for k in weights},
        tau=float(cfg["tau"]), integer_gradient_floor=float(cfg["integer_gradient_floor"]))
    global_before = psutil.virtual_memory().available
    proc = psutil.Process()
    rss_start = proc.memory_info().rss
    records = []
    benchmark_b_generated = None
    benchmark_b_labels = None
    batch = int(cfg["batch_size"]); latent = int(cfg["latent_dim"]); nclasses = len(classes)
    freq = np.array([params["class_counts_fit"][c] for c in selected], dtype=np.float64)
    c_probs = freq ** (-float(cfg["c_rare_sampling_alpha"])); c_probs /= c_probs.sum()

    peak = PeakRss()
    peak.__enter__()
    for model in ("A61", "Bv2_2", "C61"):
        if psutil.virtual_memory().available < int(0.5 * 2**30):
            raise MemoryError("Benchmark stopped before a model update: available RAM below 0.5 GiB safety floor")
        seed_model = seed + {"A61": 11, "Bv2_2": 23, "C61": 37}[model]
        torch.manual_seed(seed_model)
        gen = GeneratorV2(latent, nclasses, 61, int(cfg["embedding_dim"]), int(cfg["hidden_dim"]))
        critic = CriticV2(nclasses, 61, int(cfg["embedding_dim"]), int(cfg["hidden_dim"]))
        gopt = optim.Adam(gen.parameters(), lr=float(cfg["learning_rate"]), betas=tuple(cfg["adam_betas"]))
        copt = optim.Adam(critic.parameters(), lr=float(cfg["learning_rate"]), betas=tuple(cfg["adam_betas"]))
        if model == "C61":
            rng = np.random.default_rng(seed_model)
            c_sel = rng.choice(len(selected), size=batch, p=c_probs)
            y = torch.tensor([classes.index(selected[i]) for i in c_sel], dtype=torch.long)
            real_model = torch.stack([real[i] for i in range(batch)])
            # Replace each selected class row with a real row from that class in this same slice.
            pool = {c: torch.tensor(frame.loc[frame.Label == c, features].to_numpy(dtype=np.float32)) for c in selected}
            cursors = {c: 0 for c in selected}
            for i, ci in enumerate(c_sel):
                c = selected[ci]
                rows = pool[c]
                real_model[i] = rows[cursors[c] % len(rows)]
                cursors[c] += 1
        else:
            y = label_ids.clone()
            real_model = real.clone()
        family_penalty = pen if model == "Bv2_2" else None
        def critic_update():
            copt.zero_grad(set_to_none=True)
            z = torch.randn(batch, latent)
            tic = time.perf_counter()
            with torch.no_grad(): fake_c = gen(z, y)
            sr = critic(real_model, y).mean(); sf = critic(fake_c, y).mean()
            gp_c = gradient_penalty_v2(critic, real_model, fake_c, y)
            wasserstein_c = sf - sr
            loss_c = wasserstein_c + float(cfg["lambda_gp"]) * gp_c
            loss_c.backward()
            grads_c = [p.grad for p in critic.parameters() if p.grad is not None]
            finite_c = bool(torch.isfinite(loss_c) and grads_c and all(torch.isfinite(g).all() for g in grads_c))
            if not finite_c:
                raise FloatingPointError(f"Nonfinite critic loss/gradient during {model} benchmark; step aborted")
            copt.step()
            return time.perf_counter() - tic, float(loss_c.detach()), float(wasserstein_c.detach()), float(gp_c.detach()), finite_c

        def generator_update():
            gopt.zero_grad(set_to_none=True)
            z = torch.randn(batch, latent)
            tic = time.perf_counter()
            fake_local = gen(z, y); adv_local = -critic(fake_local, y).mean()
            if family_penalty is None:
                loss_local = adv_local
                penalties_local = {}
            else:
                losses_local, _, total_local = family_penalty.compute(fake_local)
                loss_local = adv_local + total_local
                penalties_local = {f"penalty_{k}": float(v.detach()) for k, v in losses_local.items()}
            loss_local.backward()
            grads_g = [p.grad for p in gen.parameters() if p.grad is not None]
            norm_g = float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads_g))) if grads_g else 0.0
            finite_g = bool(torch.isfinite(loss_local) and grads_g and all(torch.isfinite(g).all() for g in grads_g) and np.isfinite(norm_g))
            if not finite_g or norm_g <= 0:
                raise FloatingPointError(f"Nonfinite/zero generator gradient during {model} benchmark; step aborted")
            gopt.step()
            return time.perf_counter() - tic, float(loss_local.detach()), float(adv_local.detach()), norm_g, finite_g, list(fake_local.shape), fake_local.detach(), penalties_local

        warmups = int(cfg["steps_per_model"]["warmup_updates_per_component"])
        for _ in range(warmups):
            critic_update(); generator_update()
        n_timed = int(cfg["steps_per_model"]["critic_updates"])
        c_measurements = [critic_update() for _ in range(n_timed)]
        g_measurements = [generator_update() for _ in range(n_timed)]
        critic_seconds = float(np.mean([x[0] for x in c_measurements]))
        generator_seconds = float(np.mean([x[0] for x in g_measurements]))
        c_loss = c_measurements[-1][1]; wasserstein = c_measurements[-1][2]; gp = c_measurements[-1][3]
        c_finite = all(x[4] for x in c_measurements)
        g_loss = g_measurements[-1][1]; adv = g_measurements[-1][2]; g_norm = g_measurements[-1][3]
        g_finite = all(x[4] for x in g_measurements)
        generated_shape = g_measurements[-1][5]
        fake_g = g_measurements[-1][6]
        penalty_values = g_measurements[-1][7]
        generated_shape = list(fake_g.shape)
        record = {"model": model, "selected_classes": selected,
            "class_sampling_probabilities_for_C": c_probs.tolist(),
            "critic_update_seconds_mean": critic_seconds,
            "critic_update_seconds_median": float(np.median([x[0] for x in c_measurements])),
            "critic_update_seconds_each": [x[0] for x in c_measurements],
            "generator_update_seconds_mean": generator_seconds,
            "generator_update_seconds_median": float(np.median([x[0] for x in g_measurements])),
            "generator_update_seconds_each": [x[0] for x in g_measurements],
            "warmup_updates_per_component": warmups, "timed_updates_per_component": n_timed,
            "batch_update_seconds": critic_seconds + generator_seconds,
            "critic_loss": c_loss, "wasserstein_term": wasserstein,
            "gradient_penalty": gp, "generator_loss": g_loss,
            "critic_loss_each": [x[1] for x in c_measurements],
            "generator_loss_each": [x[1] for x in g_measurements],
            "generator_gradient_l2_each": [x[3] for x in g_measurements],
            "generator_gradient_l2": g_norm, "critic_gradients_finite": c_finite,
            "generator_gradients_finite": g_finite, "generated_shape": generated_shape,
            "checkpoint_written": False, **penalty_values}
        records.append(record)
        if model == "Bv2_2":
            benchmark_b_generated = fake_g.detach().cpu().numpy().astype(np.float64)
            benchmark_b_labels = [classes[i] for i in y.detach().cpu().tolist()]
        del gen, critic, gopt, copt, fake_g, g_measurements, c_measurements
    peak.__exit__()

    # Plausibility is checked on the generated B batch only. It is diagnostic, not repaired.
    from src.evaluation.constraint_validator_v2 import validate_frame_v2
    b_record = records[1]
    check_z = benchmark_b_generated
    means = np.array([params["scaler_mean"][f] for f in features]); scales = np.array([params["scaler_scale"][f] for f in features])
    native = check_z * scales + means
    out = pd.DataFrame(native, columns=features); out["Label"] = benchmark_b_labels
    val = validate_frame_v2(out, schema)
    b_record["plausibility_batch_rows"] = val.rows
    b_record["plausibility_invalid_rows"] = val.invalid_rows
    b_record["plausibility_invalid_rate"] = val.invalid_rate
    b_record["plausibility_check_note"] = "Outputs from B microbenchmark after one warmup plus three measured generator updates; diagnostic only, no checkpoint written."

    result = {"benchmark_id": cfg["benchmark_id"], "seed": seed, "device": "cpu",
        "torch_threads": torch.get_num_threads(), "fit_path": str(cfg["fit_data"]),
        "fit_rows_read": len(frame), "batch_size": batch, "features": len(features),
        "fit_slice_read_seconds": fit_read_seconds,
        "batch_class_counts": {c: int((pd.Series(y_text) == c).sum()) for c in selected},
        "models": records, "memory": {"rss_before_models_gb": rss_start / 2**30,
            "rss_after_gb": proc.memory_info().rss / 2**30,
            "rss_peak_during_updates_gb": peak.peak / 2**30,
            "available_ram_before_gb": global_before / 2**30,
            "available_ram_after_gb": psutil.virtual_memory().available / 2**30,
            "available_ram_min_during_updates_gb": peak.min_available / 2**30,
            "available_ram_safety_floor_gb": 0.5},
        "access_contract": {"train_fit_read": True, "train_monitor_read": False,
            "test_csv_read": False, "optimizer_created": True,
            "optimizer_steps_total": 3 * 2 * (int(cfg["steps_per_model"]["warmup_updates_per_component"]) + int(cfg["steps_per_model"]["critic_updates"])),
            "optimizer_steps_measured": 3 * 2 * int(cfg["steps_per_model"]["critic_updates"]),
            "checkpoint_written": False, "synthetic_dataset_written": False},
        "caveats": ["Three measured updates per component after one warmup update; still a short and noisy throughput estimate.",
            "Only BENIGN and DDoS appear in the bounded first 50,000 train_fit rows.",
            "This is not evidence of convergence or rare-class learning."]}
    output = ROOT / cfg["output_json"]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
