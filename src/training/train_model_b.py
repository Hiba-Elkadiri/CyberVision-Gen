"""Train Model B, preserving the A0 reference and using train data only."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.conditional_wgan_gp import Critic, Generator, gradient_penalty
from src.models.plausibility_penalties import (
    FAMILIES, PlausibilityPenalty, load_schema, robust_scales_from_standardized_train,
)


def sample_training_rows(train_path: Path, features: list[str], cap_per_class: int,
                         chunksize: int, seed: int):
    """Same deterministic uniform reservoir protocol as A0, train only."""
    rng = np.random.default_rng(seed)
    reservoirs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chunk in pd.read_csv(train_path, chunksize=chunksize, low_memory=False):
        labels = chunk["Label"].astype(str).to_numpy()
        values = chunk[features].to_numpy(dtype=np.float32, copy=True)
        for label in np.unique(labels):
            rows = values[labels == label]
            priorities = rng.random(len(rows))
            if label in reservoirs:
                old_rows, old_priorities = reservoirs[label]
                rows = np.concatenate((old_rows, rows), axis=0)
                priorities = np.concatenate((old_priorities, priorities))
            if len(rows) > cap_per_class:
                keep = np.argpartition(priorities, cap_per_class - 1)[:cap_per_class]
                rows, priorities = rows[keep], priorities[keep]
            reservoirs[label] = (rows, priorities)
    labels = sorted(reservoirs)
    class_rows = {label: reservoirs[label][0] for label in labels}
    return class_rows, {label: len(class_rows[label]) for label in labels}


def balanced_batch(class_tensors: dict[int, torch.Tensor], batch_size: int,
                   device: torch.device, rng: np.random.Generator):
    n_classes = len(class_tensors)
    labels = torch.as_tensor(rng.integers(0, n_classes, size=batch_size),
                             device=device, dtype=torch.long)
    rows = torch.empty(batch_size, next(iter(class_tensors.values())).shape[1], device=device)
    for class_id, tensor in class_tensors.items():
        positions = torch.where(labels == class_id)[0]
        if positions.numel():
            selection = torch.randint(0, len(tensor), (positions.numel(),), device=device)
            rows[positions] = tensor[selection]
    return rows, labels


def _checkpoint(path: Path, generator, critic, config, penalty, epoch: int):
    payload = {
        "generator_state_dict": generator.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "plausibility_state_dict": penalty.state_dict(),
        "robust_scales_original_units": {
            feature: float(penalty.robust_scale[i].detach().cpu())
            for i, feature in enumerate(penalty.features)},
        "config": config,
        "epoch": epoch,
    }
    torch.save(payload, path)


def main():
    settings_path = Path("configs/model_b_experiment.yaml")
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if settings.get("dry_run_only", True):
        raise RuntimeError("Vérifications pré-entraînement requises : dry_run_only est encore true.")

    seed = int(settings["training_seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(min(int(settings["torch_threads"]), torch.get_num_threads()))
    a0_reference = json.loads(Path("results/tables/model_a_config.json").read_text(encoding="utf-8"))
    requested_device = str(a0_reference.get("device", "cpu"))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Le périphérique de référence A0 n'est pas disponible pour comparer B.")
    device = torch.device(requested_device)

    train_path = Path(settings["train_path"])
    params = json.loads(Path(settings["preprocessing_parameters"]).read_text(encoding="utf-8"))
    features = params["selected_features"]
    class_rows, sample_counts = sample_training_rows(
        train_path, features, int(settings["cap_per_class"]), int(settings["chunksize"]), seed)
    classes = sorted(class_rows)
    expected = a0_reference["classes"]
    if classes != expected:
        raise ValueError("Les classes train B ne correspondent pas à la référence A0.")
    class_to_idx = {label: i for i, label in enumerate(classes)}
    class_tensors = {class_to_idx[label]: torch.from_numpy(rows).to(device)
                     for label, rows in class_rows.items()}

    schema = load_schema(Path(settings["schema_path"]))
    if set(schema["continuous_features"]) | set(schema["integer_valued_features"]) != set(features):
        raise ValueError("Le schéma ne partitionne pas exactement les 64 features sélectionnées.")
    if set(schema["continuous_features"]) & set(schema["integer_valued_features"]):
        raise ValueError("Une feature ne peut pas être à la fois continue et entière.")
    pooled_train = np.concatenate([class_rows[label] for label in classes], axis=0)
    robust_scales = robust_scales_from_standardized_train(
        pooled_train, features, params["scaler_mean"], params["scaler_scale"],
        std_floor_fraction=float(settings["plausibility"]["robust_scale_std_floor_fraction"]))
    penalty_settings = settings["plausibility"]
    weights = {family: float(penalty_settings[family]["weight"]) for family in FAMILIES}
    enabled = {family: bool(penalty_settings[family]["enabled"]) for family in FAMILIES}
    penalty = PlausibilityPenalty(
        features, schema, params["scaler_mean"], params["scaler_scale"], robust_scales,
        weights, enabled, tau=float(penalty_settings["normalized_hinge_tau"]),
    ).to(device)

    generator = Generator(int(settings["latent_dim"]), len(classes), len(features),
                          int(settings["embedding_dim"]), int(settings["hidden_dim"])).to(device)
    critic = Critic(len(classes), len(features), int(settings["embedding_dim"]),
                    int(settings["hidden_dim"])).to(device)
    lr = float(settings["learning_rate"])
    betas = tuple(map(float, settings["adam_betas"]))
    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=betas)
    c_optimizer = optim.Adam(critic.parameters(), lr=lr, betas=betas)
    batch_size, latent_dim = int(settings["batch_size"]), int(settings["latent_dim"])
    rng = np.random.default_rng(seed + 1)
    lambda_gp = float(settings["lambda_gp"])
    epochs, steps, n_critic = (int(settings[k]) for k in ("epochs", "steps_per_epoch", "n_critic"))

    output_checkpoint = Path(settings["checkpoint_output"])
    history_path = Path(settings["history_output"])
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_config = dict(settings)
    experiment_config.update({
        "architecture": "Conditional MLP WGAN-GP + differentiable plausibility penalties",
        "classes": classes, "class_to_idx": class_to_idx, "features": features,
        "feature_dim": len(features), "embedding_dim": int(settings["embedding_dim"]),
        "hidden_dim": int(settings["hidden_dim"]), "latent_dim": latent_dim,
        "sample_counts": sample_counts, "robust_scales_source": "same deterministic capped train sample as A0",
        "robust_scale_std_floor_fraction": float(penalty_settings["robust_scale_std_floor_fraction"]),
        "schema_version": schema["schema_version"], "seed": seed,
        "device": str(device), "test_accessed": False,
        "note": "B trains from random initialization with the A0 protocol; A0 checkpoint is read-only and is not loaded.",
    })
    Path("results/tables/model_b_config.json").write_text(
        json.dumps(experiment_config, indent=2, ensure_ascii=False), encoding="utf-8")

    history: list[dict] = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        generator.train(); critic.train()
        epoch_values: dict[str, list[float]] = {}
        last_fake = last_fake_labels = None
        for _ in range(steps):
            for _ in range(n_critic):
                real, labels = balanced_batch(class_tensors, batch_size, device, rng)
                noise = torch.randn(batch_size, latent_dim, device=device)
                with torch.no_grad():
                    fake = generator(noise, labels)
                c_optimizer.zero_grad(set_to_none=True)
                real_score = critic(real, labels).mean()
                fake_score = critic(fake, labels).mean()
                gp = gradient_penalty(critic, real, fake, labels, device)
                wasserstein_c = fake_score - real_score
                c_loss = wasserstein_c + lambda_gp * gp
                c_loss.backward()
                c_optimizer.step()
                for key, value in (("critic_loss", c_loss), ("critic_wasserstein", wasserstein_c),
                                   ("gradient_penalty", gp)):
                    epoch_values.setdefault(key, []).append(float(value.detach().cpu()))

            _, gen_labels = balanced_batch(class_tensors, batch_size, device, rng)
            noise = torch.randn(batch_size, latent_dim, device=device)
            g_optimizer.zero_grad(set_to_none=True)
            generated = generator(noise, gen_labels)
            adversarial = -critic(generated, gen_labels).mean()
            penalty_losses, penalty_total = penalty.compute(generated)
            g_loss = adversarial + penalty_total
            if not torch.isfinite(g_loss):
                raise FloatingPointError(f"Loss générateur non finie à l'époque {epoch}.")
            g_loss.backward()
            grads = [p.grad for p in generator.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise FloatingPointError(f"Gradient générateur invalide à l'époque {epoch}.")
            g_optimizer.step()
            last_fake, last_fake_labels = generated.detach(), gen_labels.detach()
            for key, value in (("generator_adversarial", adversarial), ("generator_total", g_loss)):
                epoch_values.setdefault(key, []).append(float(value.detach().cpu()))
            for family, value in penalty_losses.items():
                epoch_values.setdefault(f"penalty_{family}", []).append(float(value.detach().cpu()))
                weighted = value * (weights[family] if enabled[family] else 0.0)
                epoch_values.setdefault(f"penalty_weighted_{family}", []).append(float(weighted.detach().cpu()))

        row = {"epoch": epoch}
        row.update({key: float(np.mean(values)) for key, values in epoch_values.items()})
        if last_fake is not None:
            row.update(penalty.audit_violation_rates(last_fake))
        row["elapsed_seconds"] = time.time() - started
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"B epoch {epoch}/{epochs}: G_adv={row['generator_adversarial']:.4f}, "
              f"G_total={row['generator_total']:.4f}, C={row['critic_loss']:.4f}, "
              f"GP={row['gradient_penalty']:.4f}, invalid={row.get('invalid_row_rate', float('nan')):.1%}",
              flush=True)

        if epoch % 10 == 0:
            _checkpoint(output_checkpoint.with_name(
                f"{output_checkpoint.stem}_epoch_{epoch:03d}{output_checkpoint.suffix}"),
                generator, critic, experiment_config, penalty, epoch)

    _checkpoint(output_checkpoint, generator, critic, experiment_config, penalty, epochs)
    print(f"Checkpoint B : {output_checkpoint}; historique : {history_path}", flush=True)


if __name__ == "__main__":
    main()
