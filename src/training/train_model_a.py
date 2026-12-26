"""Train a reduced CPU Conditional WGAN-GP baseline (Model A)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch import optim

from src.models.conditional_wgan_gp import Critic, Generator, gradient_penalty


SEED = 42


def sample_training_rows(train_path: Path, features: list[str], cap_per_class: int,
                         chunksize: int, seed: int):
    """Deterministic uniform reservoir sample from real train rows only."""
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
    classes = sorted(reservoirs)
    class_rows = {label: reservoirs[label][0] for label in classes}
    return class_rows, {label: len(class_rows[label]) for label in classes}


def balanced_batch(class_tensors: dict[int, torch.Tensor], batch_size: int,
                   device: torch.device, rng: np.random.Generator):
    num_classes = len(class_tensors)
    labels = torch.as_tensor(rng.integers(0, num_classes, size=batch_size),
                             device=device, dtype=torch.long)
    rows = torch.empty(batch_size, next(iter(class_tensors.values())).shape[1],
                       device=device)
    for label, tensor in class_tensors.items():
        positions = torch.where(labels == label)[0]
        if positions.numel():
            selection = torch.randint(0, len(tensor), (positions.numel(),), device=device)
            rows[positions] = tensor[selection]
    return rows, labels


def main():
    settings = yaml.safe_load(Path("configs/model_a.yaml").read_text(encoding="utf-8"))
    train_path = Path(settings["train_path"])
    params_path = Path(settings["preprocessing_parameters"])
    if not train_path.exists():
        raise FileNotFoundError(f"Jeu d'entraînement introuvable : {train_path}")
    params = json.loads(params_path.read_text(encoding="utf-8"))
    features = params["selected_features"]

    # CPU-only machine: cap the per-class training sample to fit RAM and runtime.
    cap_per_class = int(settings["cap_per_class"])
    batch_size = int(settings["batch_size"])
    epochs = int(settings["epochs"])
    steps_per_epoch = int(settings["steps_per_epoch"])
    n_critic = int(settings["n_critic"])
    latent_dim = int(settings["latent_dim"])
    lambda_gp = float(settings["lambda_gp"])
    lr = float(settings["learning_rate"])
    beta1, beta2 = map(float, settings["adam_betas"])
    torch_threads = min(int(settings["torch_threads"]), torch.get_num_threads())

    seed = int(settings.get("seed", SEED))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Périphérique : {device}; threads CPU : {torch_threads}", flush=True)

    class_rows, sample_counts = sample_training_rows(
        train_path, features, cap_per_class, chunksize=int(settings["chunksize"]), seed=seed)
    classes = sorted(class_rows)
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    class_tensors = {
        class_to_idx[label]: torch.from_numpy(rows).to(device)
        for label, rows in class_rows.items()
    }
    print(f"Échantillon réel pour le WGAN-GP : {sum(sample_counts.values()):,} flux, "
          f"{len(classes)} classes, maximum {cap_per_class:,} par classe.", flush=True)

    generator = Generator(latent_dim, len(classes), len(features)).to(device)
    critic = Critic(len(classes), len(features)).to(device)
    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(beta1, beta2))
    c_optimizer = optim.Adam(critic.parameters(), lr=lr, betas=(beta1, beta2))
    rng = np.random.default_rng(seed + 1)
    history = {"generator_loss": [], "critic_loss": [], "gradient_penalty": []}
    started = time.time()

    for epoch in range(1, epochs + 1):
        epoch_g, epoch_c, epoch_gp = [], [], []
        generator.train(); critic.train()
        for _ in range(steps_per_epoch):
            for _ in range(n_critic):
                real, labels = balanced_batch(class_tensors, batch_size, device, rng)
                noise = torch.randn(batch_size, latent_dim, device=device)
                with torch.no_grad():
                    fake = generator(noise, labels)
                c_optimizer.zero_grad(set_to_none=True)
                real_score = critic(real, labels).mean()
                fake_score = critic(fake, labels).mean()
                gp = gradient_penalty(critic, real, fake, labels, device)
                c_loss = fake_score - real_score + lambda_gp * gp
                c_loss.backward()
                c_optimizer.step()
                epoch_c.append(float(c_loss.detach()))
                epoch_gp.append(float(gp.detach()))

            _, gen_labels = balanced_batch(class_tensors, batch_size, device, rng)
            noise = torch.randn(batch_size, latent_dim, device=device)
            g_optimizer.zero_grad(set_to_none=True)
            generated = generator(noise, gen_labels)
            g_loss = -critic(generated, gen_labels).mean()
            g_loss.backward()
            g_optimizer.step()
            epoch_g.append(float(g_loss.detach()))

        history["generator_loss"].append(float(np.mean(epoch_g)))
        history["critic_loss"].append(float(np.mean(epoch_c)))
        history["gradient_penalty"].append(float(np.mean(epoch_gp)))
        print(f"Époque {epoch:03d}/{epochs} — G={history['generator_loss'][-1]:.4f}, "
              f"C={history['critic_loss'][-1]:.4f}, GP={history['gradient_penalty'][-1]:.4f}, "
              f"temps={time.time()-started:.0f}s", flush=True)

    Path("models").mkdir(exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path("models/model_a_conditional_wgan_gp.pt")
    config = {
        "architecture": "Conditional MLP WGAN-GP",
        "latent_dim": latent_dim,
        "embedding_dim": 32,
        "hidden_dim": 256,
        "feature_dim": len(features),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "features": features,
        "sample_counts": sample_counts,
        "cap_per_class": cap_per_class,
        "balanced_class_batches": True,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "batch_size": batch_size,
        "n_critic": n_critic,
        "lambda_gp": lambda_gp,
        "optimizer": "Adam",
        "learning_rate": lr,
        "betas": [beta1, beta2],
        "seed": seed,
        "device": str(device),
        "torch_threads": torch_threads,
        "elapsed_seconds": time.time() - started,
        "note": "Première expérience CPU en régime réduit; entraînement effectué uniquement avec data/processed/train.csv.",
    }
    torch.save({"generator_state_dict": generator.state_dict(), "critic_state_dict": critic.state_dict(),
                "config": config}, checkpoint_path)
    pd.DataFrame({"epoch": np.arange(1, epochs + 1), **history}).to_csv(
        "results/tables/model_a_training_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, epochs + 1), history["generator_loss"], label="Générateur")
    ax.plot(np.arange(1, epochs + 1), history["critic_loss"], label="Critique (avec GP)")
    ax.set(xlabel="Époque", ylabel="Perte", title="Conditional WGAN-GP — modèle A")
    ax.legend(); fig.tight_layout()
    fig.savefig("results/figures/model_a_training_losses.png", dpi=160)
    plt.close(fig)
    Path("results/tables/model_a_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Checkpoint : {checkpoint_path}", flush=True)
    print("Historique : results/tables/model_a_training_history.csv", flush=True)


if __name__ == "__main__":
    main()
