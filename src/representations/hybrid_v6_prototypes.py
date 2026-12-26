"""Isolated A v6 representation experiments.

This module deliberately does not load datasets or historical model artifacts.
Sentinel identity is supplied as explicit metadata; it is never inferred by a
floating-point tolerance. All triplet operations are in native feature units.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from src.representations.hybrid_prototypes_61d import BINARY_FLAGS


V6_E5_TRIPLETS: Mapping[str, tuple[str, str, str]] = {
    "Forward Packet Length": (
        "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max"
    ),
    "Backward Packet Length": (
        "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Max"
    ),
    "Packet Length": ("Min Packet Length", "Packet Length Mean", "Max Packet Length"),
    "Active": ("Active Min", "Active Mean", "Active Max"),
    "Idle": ("Idle Min", "Idle Mean", "Idle Max"),
}

V6_E5_EXCLUDED = frozenset({"Fwd IAT", "Bwd IAT", "Flow IAT"})


@dataclass(frozen=True)
class SentinelEncoding:
    """A scalar value channel plus an exact, caller-supplied token indicator."""

    value_channel: Tensor
    token_mask: Tensor


class ExactSentinelCodec:
    """Keep one exact token separate from all ordinary finite values.

    The codec intentionally refuses to infer a token from ``isclose``. For
    prepared CIC data the caller must provide independently verified token
    provenance; the current inverse-scaled train_fit files do not carry it.
    """

    def __init__(self, feature_name: str, token: float = -1.0) -> None:
        if feature_name not in {
            "Flow IAT Min",
            "Init_Win_bytes_forward",
            "Init_Win_bytes_backward",
        }:
            raise ValueError(f"No v6 unresolved-token policy for {feature_name!r}")
        self.feature_name = feature_name
        self.token = float(token)

    def encode(self, values: Tensor, token_mask: Tensor) -> SentinelEncoding:
        if values.shape != token_mask.shape:
            raise ValueError("values and token_mask must have the same shape")
        if not torch.isfinite(values).all():
            raise ValueError("sentinel inputs must be finite")
        mask = token_mask.to(device=values.device, dtype=torch.bool)
        # Exact equality by design: tolerance-based token discovery is forbidden.
        if torch.any(values[mask] != self.token):
            raise ValueError("token_mask marks a value that is not exactly the token")
        if torch.any(values[~mask] == self.token):
            raise ValueError("ordinary branch contains the exact token and is ambiguous")
        channel = torch.where(mask, torch.zeros_like(values), values)
        return SentinelEncoding(channel, mask)

    def decode(self, value_channel: Tensor, token_mask: Tensor) -> Tensor:
        if value_channel.shape != token_mask.shape:
            raise ValueError("value_channel and token_mask must have the same shape")
        mask = token_mask.to(device=value_channel.device, dtype=torch.bool)
        if not torch.isfinite(value_channel).all():
            raise ValueError("sentinel branch values must be finite")
        ordinary = value_channel[~mask]
        if torch.any(ordinary == self.token):
            raise ValueError("ordinary branch decodes to the exact token")
        return torch.where(mask, torch.full_like(value_channel, self.token), value_channel)

    def forward_ste(self, ordinary_values: Tensor, selector_logits: Tensor) -> Tensor:
        """Hard token selection in forward; sigmoid straight-through backward."""
        if ordinary_values.shape != selector_logits.shape:
            raise ValueError("ordinary_values and selector_logits must have the same shape")
        if not torch.isfinite(ordinary_values).all() or not torch.isfinite(selector_logits).all():
            raise ValueError("sentinel generator inputs must be finite")
        if torch.any(ordinary_values == self.token):
            raise ValueError("ordinary branch must not emit the exact token")
        probability = torch.sigmoid(selector_logits)
        hard = (probability >= 0.5).to(probability.dtype)
        selector = hard - probability.detach() + probability
        return selector * self.token + (1.0 - selector) * ordinary_values


def conditional_token_frequencies(labels: Sequence[object], token_mask: Tensor) -> dict[object, dict[str, float | int]]:
    """Descriptive class-conditional token frequencies from supplied masks."""
    label_values = np.asarray(list(labels), dtype=object)
    mask = token_mask.detach().cpu().numpy().astype(bool).reshape(-1)
    if label_values.shape != mask.shape:
        raise ValueError("one label is required for every token indicator")
    result: dict[object, dict[str, float | int]] = {}
    for label in dict.fromkeys(label_values.tolist()):
        selected = label_values == label
        count = int(selected.sum())
        token_count = int(mask[selected].sum())
        result[label] = {
            "count": count,
            "token_count": token_count,
            "token_rate": token_count / count if count else 0.0,
        }
    return result


class V6TripletCodec:
    """Exact-state codec for only the five approved v6 triplets.

    Equality is exact in native floating-point values, not ``atol`` equality.
    State bits use v5's labels: 0=both equal, 1=min=mean, 2=mean=max,
    3=both gaps positive. Three packet groups have integer extrema; Active and
    Idle are continuous. Positive anchors are required for all retained groups.
    """

    def __init__(self, name: str, feature_scales: Sequence[float] = (1.0, 1.0, 1.0)) -> None:
        if name not in V6_E5_TRIPLETS:
            raise ValueError(f"Triplet {name!r} is excluded from v6 E5")
        scales = np.asarray(feature_scales, dtype=np.float64)
        if scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("three finite positive feature scales are required")
        self.name = name
        self.feature_names = V6_E5_TRIPLETS[name]
        self.integer_extrema = name in {
            "Forward Packet Length", "Backward Packet Length", "Packet Length"
        }
        self.scales = scales

    def encode(self, minimum: object, mean: object, maximum: object) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        low, mid, high = np.broadcast_arrays(
            np.asarray(minimum, dtype=np.float64),
            np.asarray(mean, dtype=np.float64),
            np.asarray(maximum, dtype=np.float64),
        )
        if not (np.isfinite(low).all() and np.isfinite(mid).all() and np.isfinite(high).all()):
            raise ValueError("triplet values must be finite")
        if np.any(low < 0):
            raise ValueError("v6 P triplet anchors must be non-negative")
        if self.integer_extrema and (
            np.any(low != np.rint(low)) or np.any(high != np.rint(high))
        ):
            raise ValueError("packet-length extrema must be integer-valued")
        g1, g2 = mid - low, high - mid
        if np.any(g1 < 0) or np.any(g2 < 0):
            raise ValueError("triplet violates exact min <= mean <= max")
        state = (np.where(g1 > 0, 2, 0) + np.where(g2 > 0, 1, 0)).astype(np.int64)
        return low.copy(), state, g1, g2

    def decode(
        self, anchor: object, state: object, gap_min_mean: object, gap_mean_max: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low, s, g1, g2 = np.broadcast_arrays(
            np.asarray(anchor, dtype=np.float64),
            np.asarray(state),
            np.asarray(gap_min_mean, dtype=np.float64),
            np.asarray(gap_mean_max, dtype=np.float64),
        )
        if not (np.isfinite(low).all() and np.isfinite(g1).all() and np.isfinite(g2).all()):
            raise ValueError("triplet encoding must be finite")
        if np.any(low < 0):
            raise ValueError("v6 P triplet anchors must be non-negative")
        if not np.isin(s, (0, 1, 2, 3)).all():
            raise ValueError("state must be in {0,1,2,3}")
        if np.any(g1 < 0) or np.any(g2 < 0):
            raise ValueError("triplet gaps must be non-negative")
        active1 = (s.astype(np.int64) & 2) != 0
        active2 = (s.astype(np.int64) & 1) != 0
        if np.any(active1 & (g1 <= 0)) or np.any(active2 & (g2 <= 0)):
            raise ValueError("active state gap must be strictly positive")
        if self.integer_extrema and np.any(low != np.rint(low)):
            raise ValueError("packet-length minimum must be integer-valued")
        effective1 = np.where(active1, g1, 0.0)
        effective2 = np.where(active2, g2, 0.0)
        mid = low + effective1
        high = mid + effective2
        if self.integer_extrema and np.any(high != np.rint(high)):
            raise ValueError("packet-length maximum must be integer-valued")
        return low.copy(), mid, high

    def decode_torch(
        self,
        anchor_raw: Tensor,
        state_logits: Tensor,
        raw_gap1: Tensor,
        raw_gap2: Tensor,
        *,
        temperature: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if state_logits.shape != (*anchor_raw.shape, 4):
            raise ValueError("state logits must have shape [batch,4]")
        if raw_gap1.shape != anchor_raw.shape or raw_gap2.shape != anchor_raw.shape:
            raise ValueError("anchor and gap tensors must share their batch shape")
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        probs = torch.softmax(state_logits / temperature, dim=-1)
        hard = F.one_hot(probs.argmax(dim=-1), 4).to(probs.dtype)
        state = hard - probs.detach() + probs
        s1, s2, s3 = state[..., 1], state[..., 2], state[..., 3]

        # Non-negative anchor by construction; packet extrema then have a
        # hard integer forward value. Softplus permits very small anchors to
        # round to zero while retaining an STE path.
        anchor_positive = F.softplus(anchor_raw)
        if self.integer_extrema:
            low = anchor_positive + (torch.round(anchor_positive) - anchor_positive).detach()
            delta = F.softplus(raw_gap1)
            delta = 1.0 + delta + (torch.round(delta) - delta).detach()
            ratio = torch.sigmoid(raw_gap2)
            mid = low + s2 * delta + s3 * ratio * delta
            high = low + (s1 + s2 + s3) * delta
        else:
            low = anchor_positive
            gap1 = F.softplus(raw_gap1) * self.scales[1]
            gap2 = F.softplus(raw_gap2) * self.scales[2]
            mid = low + (s2 + s3) * gap1
            high = mid + (s1 + s3) * gap2
        return low, mid, high, probs


class BinaryFlagsE2STE:
    """Hard-forward E2 bits with sigmoid straight-through gradients."""

    feature_names = BINARY_FLAGS

    @staticmethod
    def forward(logits: Tensor) -> Tensor:
        if logits.ndim != 2 or logits.shape[1] != 4:
            raise ValueError("E2 logits must have shape [batch,4]")
        if not torch.isfinite(logits).all():
            raise ValueError("E2 logits must be finite")
        probs = torch.sigmoid(logits)
        hard = (probs >= 0.5).to(probs.dtype)
        return hard - probs.detach() + probs

    @staticmethod
    def conditional_frequencies(labels: Sequence[object], bits: Tensor) -> dict[object, dict[str, object]]:
        if bits.ndim != 2 or bits.shape[1] != 4 or not torch.isfinite(bits).all():
            raise ValueError("bits must be finite [batch,4]")
        if not torch.all((bits == 0) | (bits == 1)):
            raise ValueError("forward bits must be exactly binary")
        labels_a = np.asarray(list(labels), dtype=object)
        b = bits.detach().cpu().numpy()
        if labels_a.shape[0] != b.shape[0]:
            raise ValueError("one label is required per row")
        result: dict[object, dict[str, object]] = {}
        for label in dict.fromkeys(labels_a.tolist()):
            rows = b[labels_a == label]
            result[label] = {
                "count": int(len(rows)),
                "one_count": rows.sum(axis=0).astype(int).tolist(),
                "one_rate": (rows.mean(axis=0)).tolist() if len(rows) else [0.0] * 4,
            }
        return result
