from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_hybrid_v3 import (
    HybridCriticV3,
    HybridGeneratorV3,
    gradient_penalty_hybrid_v3,
)
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2, load_schema_v2
from src.representations.hybrid_prototypes_61d import BINARY_FLAGS, SignedAsinhTransform


ROOT = Path(__file__).resolve().parents[2]


def _components():
    params = json.loads((ROOT / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
    feature_names = params["features"]
    cont = tuple(name for name in feature_names if name not in BINARY_FLAGS)
    transform = SignedAsinhTransform(cont, np.ones(len(cont), dtype=np.float64))
    classes = ["BENIGN", "DDoS"]
    generator = HybridGeneratorV3(8, classes, feature_names, transform, embedding_dim=4, hidden_dim=16)
    critic = HybridCriticV3(len(classes), feature_dim=61, embedding_dim=4, hidden_dim=16)
    return params, feature_names, classes, transform, generator, critic


def test_new_conditional_generator_and_critic_shapes_and_gp():
    _, _, _, _, generator, critic = _components()
    noise = torch.randn(4, 8)
    labels = torch.tensor([0, 1, 0, 1])
    mixed, continuous, logits = generator.forward_components(noise, labels)
    assert mixed.shape == (4, 61)
    assert continuous.shape == (4, 57)
    assert logits.shape == (4, 4)
    assert torch.all((mixed[:, generator.binary_indices] > 0) & (mixed[:, generator.binary_indices] < 1))
    scores = critic(mixed, labels)
    gp = gradient_penalty_hybrid_v3(critic, torch.zeros_like(mixed), mixed, labels)
    assert scores.shape == (4,) and torch.isfinite(scores).all()
    assert torch.isfinite(gp)


def test_e1_e2_native_decoder_and_sampled_binary_values_are_finite():
    _, _, _, _, generator, _ = _components()
    noise = torch.randn(6, 8)
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    _, continuous, logits = generator.forward_components(noise, labels)
    torch.manual_seed(5)
    native = generator.native_from_components(continuous, logits)
    binary_hard = generator.native_from_components(continuous, logits, hard_binary=True)
    assert native.shape == (6, 61) and torch.isfinite(native).all()
    values = binary_hard[:, generator.binary_indices]
    assert torch.all((values == 0) | (values == 1))


def test_b_penalty_objective_connects_to_hybrid_generator_without_nonfinite_gradients():
    params, feature_names, classes, _, generator, critic = _components()
    schema = load_schema_v2(ROOT / "configs/plausibility_constraints_v2_2_proposed.json")
    weights = {"nonnegative": 1.0, "integer": 0.1, "bounds": 1.0,
               "min_mean_max": 0.2, "event_count_upper_bounds": 0.0}
    penalty = PlausibilityPenaltyV2(
        schema, params["scaler_mean"], params["scaler_scale"], params["robust_scales"],
        weights, {key: True for key in weights}, tau=0.1, integer_gradient_floor=0.1,
    )
    noise = torch.randn(4, 8)
    labels = torch.tensor([0, 0, 1, 1])
    mixed, continuous, logits = generator.forward_components(noise, labels)
    native = generator.native_from_components(continuous, logits, hard_binary=False)
    mean = torch.tensor([params["scaler_mean"][f] for f in feature_names]).view(1, -1)
    scale = torch.tensor([params["scaler_scale"][f] for f in feature_names]).view(1, -1)
    standardized = ((native - mean) / scale).to(torch.float64)
    family_losses, _, penalty_total = penalty.compute(standardized)
    total = -critic(mixed, labels).mean() + penalty_total
    total.backward()
    assert set(family_losses) == set(weights)
    assert torch.isfinite(total)
    grads = [p.grad for p in generator.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(torch.count_nonzero(g).item() for g in grads) > 0

