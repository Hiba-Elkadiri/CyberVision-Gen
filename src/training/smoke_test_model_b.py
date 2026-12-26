"""One critic/generator update using a tiny subset of train.csv only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.conditional_wgan_gp import Critic, Generator, gradient_penalty
from src.models.plausibility_penalties import (
    FAMILIES, PlausibilityPenalty, load_schema, robust_scales_from_standardized_train,
)
from src.training.train_model_b import sample_training_rows


def main():
    settings = __import__("yaml").safe_load((ROOT / "configs/model_b_experiment.yaml").read_text(encoding="utf-8"))
    params = json.loads((ROOT / settings["preprocessing_parameters"]).read_text(encoding="utf-8"))
    ref_config = json.loads((ROOT / "results/tables/model_a_config.json").read_text(encoding="utf-8"))
    classes, features = ref_config["classes"], params["selected_features"]
    class_rows, _ = sample_training_rows(
        ROOT / settings["train_path"], features, int(settings["cap_per_class"]),
        int(settings["chunksize"]), int(settings["training_seed"]))
    rows, row_labels = [], []
    for label in classes:
        part = class_rows[label][:2]
        rows.append(part)
        row_labels.extend([label] * len(part))
    if len(row_labels) < 2:
        raise RuntimeError("Le sous-ensemble initial du train ne fournit pas assez de lignes pour le smoke test.")
    x_np = np.concatenate(rows, axis=0)
    sampled_labels = sorted(set(row_labels))
    class_index = {label: i for i, label in enumerate(classes)}
    y_np = np.array([class_index[x] for x in row_labels], dtype=np.int64)
    device = torch.device("cpu")
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)

    schema = load_schema(ROOT / settings["schema_path"])
    scale_sample = np.concatenate([class_rows[label] for label in classes], axis=0)
    robust_scales = robust_scales_from_standardized_train(
        scale_sample, features, params["scaler_mean"], params["scaler_scale"],
        std_floor_fraction=float(settings["plausibility"]["robust_scale_std_floor_fraction"]))
    p = settings["plausibility"]
    weights = {f: float(p[f]["weight"]) for f in FAMILIES}
    enabled = {f: bool(p[f]["enabled"]) for f in FAMILIES}
    penalty = PlausibilityPenalty(features, schema, params["scaler_mean"], params["scaler_scale"],
                                  robust_scales, weights, enabled,
                                  tau=float(p["normalized_hinge_tau"]))
    g = Generator(int(settings["latent_dim"]), len(classes), len(features),
                  int(settings["embedding_dim"]), int(settings["hidden_dim"]))
    c = Critic(len(classes), len(features), int(settings["embedding_dim"]),
               int(settings["hidden_dim"]))
    batch = len(x)
    take = torch.arange(batch)
    real, labels = x[take], y[take]
    z = torch.randn(batch, int(settings["latent_dim"]))
    fake = g(z, labels)
    if tuple(fake.shape) != (batch, len(features)):
        raise AssertionError(f"Dimension générateur inattendue : {tuple(fake.shape)}")
    gp = gradient_penalty(c, real, fake.detach(), labels, device)
    c_loss = c(fake.detach(), labels).mean() - c(real, labels).mean() + float(settings["lambda_gp"]) * gp
    c_loss.backward()
    c_grads = [v.grad for v in c.parameters() if v.grad is not None]
    if not c_grads or not all(torch.isfinite(v).all() for v in c_grads):
        raise AssertionError("Gradient critic absent ou non fini.")
    optim.SGD(c.parameters(), lr=1e-8).step()

    g.zero_grad(set_to_none=True)
    fake = g(torch.randn(batch, int(settings["latent_dim"])), labels)
    losses, penalty_total = penalty.compute(fake)
    g_adv = -c(fake, labels).mean()
    g_loss = g_adv + penalty_total
    g_loss.backward()
    g_grads = [v.grad for v in g.parameters() if v.grad is not None]
    if not g_grads or not all(torch.isfinite(v).all() for v in g_grads):
        raise AssertionError("Gradient générateur absent ou non fini.")
    if sum(float(v.norm()) for v in g_grads) <= 0:
        raise AssertionError("Gradient générateur nul sur l'exemple technique.")
    rates = penalty.audit_violation_rates(fake)
    summary = {
        "rows_from_train_only": len(x_np), "train_rows_for_scale_estimation": len(scale_sample),
        "classes_in_smoke_batch": sampled_labels,
        "batch_shape": list(fake.shape), "critic_loss_finite": bool(torch.isfinite(c_loss)),
        "gradient_penalty_finite": bool(torch.isfinite(gp)),
        "generator_adversarial_finite": bool(torch.isfinite(g_adv)),
        "generator_total_finite": bool(torch.isfinite(g_loss)),
        "penalty_losses": {k: float(v.detach()) for k, v in losses.items()},
        "audit_rates": rates,
        "test_read": False,
    }
    out = ROOT / "results/tables/model_b_smoke_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
