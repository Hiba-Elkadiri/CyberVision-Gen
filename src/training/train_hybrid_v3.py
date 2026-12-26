"""Guarded, versioned E1/E2 Conditional WGAN-GP smoke runner.

It scans only train_fit.csv in chunks, holds a small training reservoir, and never
opens train_monitor.csv or test.csv. A/B/C variants are initialized from scratch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from torch import optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_hybrid_v3 import (
    HybridCriticV3,
    HybridGeneratorV3,
    gradient_penalty_hybrid_v3,
)
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2, load_schema_v2
from src.representations.hybrid_prototypes_61d import (
    BINARY_FLAGS,
    BinaryFlagCodec,
    SignedAsinhTransform,
)


def available_ram_gib() -> float:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                ("extended_available", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return status.available / 1024**3
    try:
        import psutil
        return psutil.virtual_memory().available / 1024**3
    except ImportError as exc:
        raise RuntimeError("Need psutil for the RAM guard on this platform") from exc


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fit_stream_samples(
    fit_path: Path,
    feature_names: list[str],
    params: dict,
    *,
    scale_sample_rows: int,
    rows_per_class: int,
    chunksize: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, int], SignedAsinhTransform]:
    """One-pass priority-key reservoirs, all sampled exclusively from train_fit."""
    if scale_sample_rows <= 0 or rows_per_class <= 0 or chunksize <= 0:
        raise ValueError("Reservoir sizes and chunksize must be positive")
    labels_rng = np.random.default_rng(seed)
    class_rng: dict[str, np.random.Generator] = {}
    class_values: dict[str, np.ndarray] = {}
    class_keys: dict[str, np.ndarray] = {}
    counts: Counter[str] = Counter()
    global_values = np.empty((0, len(feature_names)), dtype=np.float64)
    global_keys = np.empty(0, dtype=np.float64)
    means = np.asarray([params["scaler_mean"][f] for f in feature_names], dtype=np.float64)
    scales = np.asarray([params["scaler_scale"][f] for f in feature_names], dtype=np.float64)
    usecols = [*feature_names, "Label"]
    for chunk_number, chunk in enumerate(
        pd.read_csv(fit_path, usecols=usecols, chunksize=chunksize, low_memory=False), start=1
    ):
        if chunk_number % 50 == 0 and available_ram_gib() < 0.9:
            raise MemoryError("RAM safety stop during train_fit streaming; no optimizer step was started")
        labels = chunk["Label"].astype(str).to_numpy()
        standardized = chunk[feature_names].to_numpy(dtype=np.float64, copy=True)
        native = standardized * scales + means
        if not np.isfinite(native).all():
            raise FloatingPointError("Non-finite native value encountered while scanning train_fit")

        new_keys = labels_rng.random(len(chunk))
        candidate_values = np.concatenate((global_values, native), axis=0)
        candidate_keys = np.concatenate((global_keys, new_keys))
        if len(candidate_keys) > scale_sample_rows:
            keep = np.argpartition(candidate_keys, -scale_sample_rows)[-scale_sample_rows:]
            global_values, global_keys = candidate_values[keep], candidate_keys[keep]
        else:
            global_values, global_keys = candidate_values, candidate_keys

        for label in np.unique(labels):
            selected = native[labels == label]
            counts[label] += len(selected)
            rng = class_rng.setdefault(label, np.random.default_rng(seed + len(class_rng) + 1))
            new_class_keys = rng.random(len(selected))
            old_values = class_values.get(label, np.empty((0, len(feature_names)), dtype=np.float64))
            old_keys = class_keys.get(label, np.empty(0, dtype=np.float64))
            candidate_values = np.concatenate((old_values, selected), axis=0)
            candidate_keys = np.concatenate((old_keys, new_class_keys))
            cap = rows_per_class
            if len(candidate_keys) > cap:
                keep = np.argpartition(candidate_keys, -cap)[-cap:]
                candidate_values, candidate_keys = candidate_values[keep], candidate_keys[keep]
            class_values[label], class_keys[label] = candidate_values, candidate_keys

    if len(global_values) < min(scale_sample_rows, sum(counts.values())):
        raise RuntimeError("Global train_fit reservoir unexpectedly incomplete")
    continuous_names = [name for name in feature_names if name not in BINARY_FLAGS]
    continuous_indices = [feature_names.index(name) for name in continuous_names]
    transform = SignedAsinhTransform.fit(
        global_values[:, continuous_indices], continuous_names, partition="train_fit"
    )
    codec = BinaryFlagCodec()
    for label, values in class_values.items():
        flags = pd.DataFrame(values[:, [feature_names.index(f) for f in BINARY_FLAGS]], columns=BINARY_FLAGS)
        encoded_flags = codec.encode(flags)
        transformed = transform.transform(values[:, continuous_indices])
        mixed = np.zeros((len(values), len(feature_names)), dtype=np.float32)
        mixed[:, continuous_indices] = transformed.astype(np.float32)
        mixed[:, [feature_names.index(f) for f in BINARY_FLAGS]] = encoded_flags
        class_values[label] = mixed
    return class_values, dict(counts), transform


def _sample_batch(
    tensors: dict[int, torch.Tensor],
    probabilities: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    class_ids = rng.choice(len(tensors), size=batch_size, p=probabilities)
    labels = torch.as_tensor(class_ids, dtype=torch.long, device=device)
    real = torch.empty((batch_size, 61), dtype=torch.float32, device=device)
    for class_id, rows in tensors.items():
        selected = np.flatnonzero(class_ids == class_id)
        if len(selected):
            indices = torch.randint(len(rows), (len(selected),), device=device)
            real[selected] = rows[indices]
    return real, labels


def _train_variant(
    model_name: str,
    config: dict,
    classes: list[str],
    feature_names: list[str],
    train_tensors: dict[int, torch.Tensor],
    class_counts: dict[str, int],
    transform: SignedAsinhTransform,
    params: dict,
    schema: dict,
    output_dir: Path,
) -> dict:
    variant_seed = int(config["seeds"][model_name])
    random.seed(variant_seed)
    np.random.seed(variant_seed)
    torch.manual_seed(variant_seed)
    device = torch.device("cpu")
    latent_dim = int(config["latent_dim"])
    generator = HybridGeneratorV3(
        latent_dim, classes, feature_names, transform,
        int(config["embedding_dim"]), int(config["hidden_dim"]),
    ).to(device)
    critic = HybridCriticV3(
        len(classes), 61, int(config["embedding_dim"]), int(config["hidden_dim"])
    ).to(device)
    g_opt = optim.Adam(generator.parameters(), lr=float(config["learning_rate"]), betas=(0.0, 0.9))
    c_opt = optim.Adam(critic.parameters(), lr=float(config["learning_rate"]), betas=(0.0, 0.9))

    penalty = None
    if model_name == "B":
        penalty = PlausibilityPenaltyV2(
            schema,
            params["scaler_mean"], params["scaler_scale"], params["robust_scales"],
            config["b_penalty_weights"],
            {name: True for name in config["b_penalty_weights"]},
            tau=float(config["tau"]),
            integer_gradient_floor=float(config["integer_gradient_floor"]),
        )
    class_frequency = np.asarray([class_counts[name] for name in classes], dtype=np.float64)
    if model_name == "C":
        probs = class_frequency ** (-float(config["c_rare_alpha"]))
    else:
        probs = np.ones(len(classes), dtype=np.float64)
    probs /= probs.sum()
    sample_rng = np.random.default_rng(variant_seed + 100)
    steps = int(config["steps_per_epoch"])
    batch = int(config["batch_size"])
    n_critic = int(config["n_critic"])
    history = []

    scaler_mean = torch.tensor([params["scaler_mean"][f] for f in feature_names], dtype=torch.float64)
    scaler_scale = torch.tensor([params["scaler_scale"][f] for f in feature_names], dtype=torch.float64)
    continuous_indices = list(generator.continuous_indices)
    for step in range(steps):
        critic_losses, gp_values = [], []
        for _ in range(n_critic):
            real, labels = _sample_batch(train_tensors, probs, batch, sample_rng, device)
            noise = torch.randn(batch, latent_dim, device=device)
            with torch.no_grad():
                fake = generator(noise, labels)
            c_opt.zero_grad(set_to_none=True)
            wasserstein = critic(fake, labels).mean() - critic(real, labels).mean()
            gp = gradient_penalty_hybrid_v3(critic, real, fake, labels)
            c_loss = wasserstein + float(config["lambda_gp"]) * gp
            if not torch.isfinite(c_loss):
                raise FloatingPointError(f"{model_name}: non-finite critic loss")
            c_loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in critic.parameters()):
                raise FloatingPointError(f"{model_name}: non-finite critic gradient")
            c_opt.step()
            critic_losses.append(float(c_loss.detach()))
            gp_values.append(float(gp.detach()))

        _, labels = _sample_batch(train_tensors, probs, batch, sample_rng, device)
        noise = torch.randn(batch, latent_dim, device=device)
        g_opt.zero_grad(set_to_none=True)
        for parameter in critic.parameters():
            parameter.requires_grad_(False)
        mixed, continuous, binary_logits = generator.forward_components(noise, labels)
        adversarial = -critic(mixed, labels).mean()
        penalties = {}
        total = adversarial
        if penalty is not None:
            native = generator.native_from_components(continuous, binary_logits, hard_binary=False)
            old_mean = scaler_mean.to(native.device).view(1, -1)
            old_scale = scaler_scale.to(native.device).view(1, -1)
            old_standardized = ((native - old_mean) / old_scale).to(torch.float64)
            penalties, weighted, plausibility = penalty.compute(old_standardized)
            total = total + plausibility
        if not torch.isfinite(total):
            raise FloatingPointError(f"{model_name}: non-finite generator loss")
        total.backward()
        for parameter in critic.parameters():
            parameter.requires_grad_(True)
        grads = [p.grad for p in generator.parameters() if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError(f"{model_name}: non-finite or absent generator gradient")
        grad_norm = float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)))
        if not np.isfinite(grad_norm) or grad_norm <= 0:
            raise FloatingPointError(f"{model_name}: zero or non-finite generator gradient")
        g_opt.step()
        row = {
            "model": model_name, "seed": variant_seed, "step": step + 1,
            "critic_loss": float(np.mean(critic_losses)), "gradient_penalty": float(np.mean(gp_values)),
            "generator_adversarial": float(adversarial.detach()),
            "generator_total": float(total.detach()), "generator_grad_l2": grad_norm,
            "class_sampling_probabilities": {c: float(probs[i]) for i, c in enumerate(classes)},
            "penalties": {key: float(value.detach()) for key, value in penalties.items()},
        }
        history.append(row)

    checkpoint = output_dir / f"{model_name.lower()}_hybrid_v3_smoke.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite {checkpoint}")
    state = {
        "experiment_id": config["experiment_id"], "model_variant": model_name,
        "epoch": int(config["epochs"]), "feature_names": feature_names,
        "classes": classes, "config": config, "generator_state_dict": generator.state_dict(),
        "critic_state_dict": critic.state_dict(), "generator_optimizer_state_dict": g_opt.state_dict(),
        "critic_optimizer_state_dict": c_opt.state_dict(), "asinh_feature_names": transform.feature_names,
        "asinh_scales": transform.scales.tolist(), "class_counts_train_fit": class_counts,
        "scaler_mean": params["scaler_mean"], "scaler_scale": params["scaler_scale"],
        "history": history, "training_rows_per_class": {c: int(len(train_tensors[i])) for i, c in enumerate(classes)},
        "test_csv_read": False, "training_source": "train_fit only", "from_scratch": True,
    }
    torch.save(state, checkpoint)
    return {"checkpoint": str(checkpoint.relative_to(ROOT)), "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/model_hybrid_v3_smoke.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not config.get("training_enabled", False) or config.get("experiment_status") != "smoke_only":
        raise RuntimeError("Only an explicitly enabled smoke configuration is accepted by this runner")
    free_ram = available_ram_gib()
    minimum_ram = float(config["minimum_available_ram_gib"])
    if free_ram < minimum_ram:
        raise RuntimeError(f"RAM guard: {free_ram:.2f} GiB available; need {minimum_ram:.2f} GiB")
    torch.set_num_threads(int(config["torch_threads"]))
    params = json.loads((ROOT / config["preprocessing_parameters"]).read_text(encoding="utf-8"))
    feature_names = list(params["features"])
    if len(feature_names) != 61:
        raise ValueError("Expected canonical 61-feature preprocessing metadata")
    class_samples, class_counts, transform = _fit_stream_samples(
        ROOT / config["fit_data"], feature_names, params,
        scale_sample_rows=int(config["asinh_scale_sample_rows"]),
        rows_per_class=int(config["rows_per_class"]), chunksize=int(config["chunksize"]),
        seed=int(config["sample_seed"]),
    )
    classes = sorted(class_counts)
    if len(classes) != 12 or set(class_samples) != set(classes):
        raise ValueError(f"Expected 12 train_fit classes; found {len(classes)}")
    train_tensors = {i: torch.from_numpy(class_samples[c]) for i, c in enumerate(classes)}
    schema = load_schema_v2(ROOT / config["schema_path"])
    output_dir = ROOT / config["checkpoint_dir"]
    history_path = ROOT / config["history_path"]
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Smoke checkpoint directory is not empty: {output_dir}")
    if history_path.exists():
        raise FileExistsError(f"Refusing to overwrite history: {history_path}")
    protected = {str(name): file_sha256(ROOT / name) for name in config["protected_checkpoints"]}
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    started = time.time()
    for model_name in ("A", "B", "C"):
        results[model_name] = _train_variant(
            model_name, config, classes, feature_names, train_tensors, class_counts,
            transform, params, schema, output_dir,
        )
        print(json.dumps({"completed_model": model_name, "ram_available_gib": available_ram_gib()}))
    protected_after = {name: file_sha256(ROOT / name) for name in protected}
    if protected_after != protected:
        raise RuntimeError("Historical checkpoint hash changed during the smoke run")
    summary = {
        "experiment_id": config["experiment_id"], "elapsed_seconds": time.time() - started,
        "available_ram_before_gib": free_ram, "available_ram_after_gib": available_ram_gib(),
        "class_counts_train_fit": class_counts, "scale_sample_rows": int(config["asinh_scale_sample_rows"]),
        "asinh_scales": dict(zip(transform.feature_names, map(float, transform.scales))),
        "training_sampling_rows_per_class": {c: int(len(class_samples[c])) for c in classes},
        "models": results, "train_monitor_used_for_training": False,
        "protected_checkpoint_sha256": protected,
        "test_csv_read": False, "full_training": False,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"experiment_id": config["experiment_id"], "models": list(results),
                      "elapsed_seconds": summary["elapsed_seconds"], "history": str(history_path.relative_to(ROOT)),
                      "test_csv_read": False}, indent=2))


if __name__ == "__main__":
    main()

