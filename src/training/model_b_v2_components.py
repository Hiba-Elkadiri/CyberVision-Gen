"""Loss composition and gradient diagnostics for a future B v2 training loop."""
from __future__ import annotations

from typing import Any

import torch

from src.models.conditional_wgan_gp_v2 import CriticV2, gradient_penalty_v2
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2


def critic_objective(critic: CriticV2, real: torch.Tensor, fake: torch.Tensor,
                     labels: torch.Tensor, lambda_gp: float = 10.0) -> dict[str, torch.Tensor]:
    real_score = critic(real, labels).mean()
    fake_score = critic(fake.detach(), labels).mean()
    wasserstein = fake_score - real_score
    gp = gradient_penalty_v2(critic, real, fake.detach(), labels)
    return {
        "critic_wasserstein": wasserstein,
        "gradient_penalty": gp,
        "critic_total": wasserstein + float(lambda_gp) * gp,
    }


def generator_objective(generator: torch.nn.Module, critic: CriticV2,
                        noise: torch.Tensor, labels: torch.Tensor,
                        penalties: PlausibilityPenaltyV2) -> dict[str, Any]:
    generated = generator(noise, labels)
    adversarial = -critic(generated, labels).mean()
    losses, weighted, plausibility_total = penalties.compute(generated)
    total = adversarial + plausibility_total
    return {
        "generated": generated,
        "adversarial": adversarial,
        "penalties": losses,
        "weighted_penalties": weighted,
        "plausibility_total": plausibility_total,
        "generator_total": total,
    }


def _norm_and_cosine(grads: tuple[torch.Tensor | None, ...],
                     reference: tuple[torch.Tensor | None, ...]) -> tuple[float, float]:
    xs, ys = [], []
    for x, y in zip(grads, reference):
        if x is not None and y is not None:
            xs.append(x.detach().double().reshape(-1))
            ys.append(y.detach().double().reshape(-1))
    if not xs:
        return 0.0, 0.0
    x = torch.cat(xs)
    y = torch.cat(ys)
    xn, yn = torch.linalg.vector_norm(x), torch.linalg.vector_norm(y)
    norm = float(xn.cpu())
    cosine = float(torch.dot(x, y).cpu() / (xn * yn).clamp_min(1e-30))
    return norm, cosine


def gradient_probe(losses: dict[str, torch.Tensor],
                   weighted: dict[str, torch.Tensor],
                   adversarial: torch.Tensor, generated: torch.Tensor,
                   generator: torch.nn.Module, eps: float = 1e-12) -> dict[str, dict[str, float | bool]]:
    """Measure separate raw/weighted family gradients; performs no optimizer step."""
    params = tuple(p for p in generator.parameters() if p.requires_grad)
    terms = {"adversarial": adversarial}
    terms.update({f"loss_{k}": v for k, v in losses.items()})
    terms.update({f"weighted_{k}": v for k, v in weighted.items()})
    adv_out = torch.autograd.grad(adversarial, generated, retain_graph=True, allow_unused=True)[0]
    adv_params = torch.autograd.grad(adversarial, params, retain_graph=True, allow_unused=True)
    out: dict[str, dict[str, float | bool]] = {}
    adv_out_norm = float(adv_out.detach().double().norm().cpu()) if adv_out is not None else 0.0
    adv_param_norm = _norm_and_cosine(adv_params, adv_params)[0]
    out["adversarial"] = {
        "loss": float(adversarial.detach().cpu()),
        "grad_output_l2": adv_out_norm,
        "grad_generator_l2": adv_param_norm,
        "ratio_output_to_adversarial": 1.0,
        "ratio_generator_to_adversarial": 1.0,
        "cosine_output_to_adversarial": 1.0,
        "cosine_generator_to_adversarial": 1.0,
        "finite": bool(torch.isfinite(adversarial).all().item()
                       and (adv_out is None or torch.isfinite(adv_out).all().item())
                       and all(g is None or torch.isfinite(g).all().item() for g in adv_params)),
        "has_nan": bool(torch.isnan(adversarial).any().item()
                        or (adv_out is not None and torch.isnan(adv_out).any().item())
                        or any(g is not None and torch.isnan(g).any().item() for g in adv_params)),
        "has_inf": bool(torch.isinf(adversarial).any().item()
                        or (adv_out is not None and torch.isinf(adv_out).any().item())
                        or any(g is not None and torch.isinf(g).any().item() for g in adv_params)),
    }
    for name, loss in terms.items():
        if name == "adversarial":
            continue
        grad_out = torch.autograd.grad(loss, generated, retain_graph=True, allow_unused=True)[0]
        grad_params = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        out_norm = float(grad_out.detach().double().norm().cpu()) if grad_out is not None else 0.0
        param_norm, param_cosine = _norm_and_cosine(grad_params, adv_params)
        if grad_out is not None and adv_out is not None:
            out_cosine = float(torch.nn.functional.cosine_similarity(
                grad_out.detach().double().reshape(1, -1),
                adv_out.detach().double().reshape(1, -1), dim=1, eps=1e-30).cpu())
        else:
            out_cosine = 0.0
        tensors = [g for g in grad_params if g is not None]
        finite = bool(torch.isfinite(loss).all().item()
                      and (grad_out is None or torch.isfinite(grad_out).all().item())
                      and all(torch.isfinite(g).all().item() for g in tensors))
        has_nan = bool(torch.isnan(loss).any().item()
                       or (grad_out is not None and torch.isnan(grad_out).any().item())
                       or any(torch.isnan(g).any().item() for g in tensors))
        has_inf = bool(torch.isinf(loss).any().item()
                       or (grad_out is not None and torch.isinf(grad_out).any().item())
                       or any(torch.isinf(g).any().item() for g in tensors))
        out[name] = {
            "loss": float(loss.detach().cpu()),
            "grad_output_l2": out_norm,
            "grad_generator_l2": param_norm,
            "ratio_output_to_adversarial": out_norm / (adv_out_norm + eps),
            "ratio_generator_to_adversarial": param_norm / (adv_param_norm + eps),
            "cosine_output_to_adversarial": out_cosine,
            "cosine_generator_to_adversarial": param_cosine,
            "finite": finite,
            "has_nan": has_nan,
            "has_inf": has_inf,
        }
    return out


def assert_finite_gradients(generator: torch.nn.Module) -> dict[str, float | bool]:
    grads = [p.grad for p in generator.parameters() if p.grad is not None]
    if not grads:
        raise RuntimeError("No generator gradients were produced.")
    finite = all(torch.isfinite(g).all().item() for g in grads)
    norm = float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)).cpu())
    if not finite or not torch.isfinite(torch.tensor(norm)) or norm <= 0:
        raise FloatingPointError("Generator gradients must be finite and nonzero in the smoke batch.")
    return {"finite": finite, "generator_grad_l2_after_backward": norm}
