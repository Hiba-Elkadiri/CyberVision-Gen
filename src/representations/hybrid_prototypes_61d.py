"""Reversible E1/E2/E5 representation prototypes for the 61D CIC-IDS2017 data.

These utilities do not load data, models, or checkpoints. The caller is responsible
for supplying native-unit feature values and for fitting E1 only on train_fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


BINARY_FLAGS: tuple[str, ...] = (
    "SYN Flag Count",
    "Fwd PSH Flags",
    "PSH Flag Count",
    "URG Flag Count",
)

TRIPLETS: Mapping[str, tuple[str, str, str]] = {
    "Forward Packet Length": (
        "Fwd Packet Length Min",
        "Fwd Packet Length Mean",
        "Fwd Packet Length Max",
    ),
    "Backward Packet Length": (
        "Bwd Packet Length Min",
        "Bwd Packet Length Mean",
        "Bwd Packet Length Max",
    ),
    "Packet Length": (
        "Min Packet Length",
        "Packet Length Mean",
        "Max Packet Length",
    ),
    "Fwd IAT": ("Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max"),
    "Bwd IAT": ("Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max"),
    "Active": ("Active Min", "Active Mean", "Active Max"),
    "Idle": ("Idle Min", "Idle Mean", "Idle Max"),
}


def _matrix(data: object, feature_names: Sequence[str]) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        missing = [name for name in feature_names if name not in data.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        values = data.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
    else:
        values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError(
            f"Expected a 2D matrix with {len(feature_names)} columns; got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("Values must be finite; missing and infinite values are not encoded")
    return values


def _stable_asinh_numpy(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Compute asinh(x/s) without overflowing the division for large x/s."""
    absolute = np.abs(values)
    small = absolute <= scales
    result = np.empty_like(values, dtype=np.float64)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result[small] = np.arcsinh(values[small] / np.broadcast_to(scales, values.shape)[small])
        if np.any(~small):
            scale_grid = np.broadcast_to(scales, values.shape)
            ratio = scale_grid[~small] / absolute[~small]
            result[~small] = np.sign(values[~small]) * (
                np.log(absolute[~small])
                - np.log(scale_grid[~small])
                + np.log1p(np.sqrt(1.0 + ratio * ratio))
            )
    return result


def _stable_asinh_torch(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    absolute = torch.abs(values)
    small = absolute <= scales
    safe_small = torch.clamp(values, min=-scales, max=scales)
    small_result = torch.asinh(safe_small / scales)
    safe_absolute = torch.maximum(absolute, scales)
    ratio = scales / safe_absolute
    large_result = torch.sign(values) * (
        torch.log(safe_absolute)
        - torch.log(scales)
        + torch.log1p(torch.sqrt(1.0 + ratio.square()))
    )
    return torch.where(small, small_result, large_result)


@dataclass
class SignedAsinhTransform:
    """Feature-wise bijective signed asinh transform.

    The scale is the median of non-zero absolute values in each supplied fit
    column. This is robust to sign and zero mass. A column with no non-zero fit
    values is rejected instead of receiving a fabricated scale.
    """

    feature_names: tuple[str, ...]
    scales: np.ndarray

    @classmethod
    def fit(
        cls,
        train_fit_values: object,
        feature_names: Sequence[str],
        *,
        partition: str,
    ) -> "SignedAsinhTransform":
        if partition != "train_fit":
            raise ValueError("E1 scales may only be fitted with partition='train_fit'")
        names = tuple(feature_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("feature_names must be non-empty and unique")
        values = _matrix(train_fit_values, names)
        scales = []
        for column, name in enumerate(names):
            magnitudes = np.abs(values[:, column])
            nonzero = magnitudes[magnitudes > 0.0]
            if nonzero.size == 0:
                raise ValueError(f"Cannot estimate a positive asinh scale for all-zero {name!r}")
            scale = float(np.median(nonzero))
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"Estimated scale for {name!r} is not finite and positive")
            scales.append(scale)
        return cls(names, np.asarray(scales, dtype=np.float64))

    def transform(self, values: object) -> np.ndarray:
        matrix = _matrix(values, self.feature_names)
        return _stable_asinh_numpy(matrix, self.scales[None, :])

    def inverse_transform(self, transformed: object) -> np.ndarray:
        matrix = _matrix(transformed, self.feature_names)
        scales = np.broadcast_to(self.scales[None, :], matrix.shape)
        absolute = np.abs(matrix)
        result = np.empty_like(matrix, dtype=np.float64)
        small = absolute <= 20.0
        with np.errstate(over="ignore", invalid="raise"):
            result[small] = scales[small] * np.sinh(matrix[small])
            if np.any(~small):
                z = absolute[~small]
                log_abs = (
                    np.log(scales[~small])
                    + z
                    - np.log(2.0)
                    + np.log1p(-np.exp(-2.0 * z))
                )
                if np.any(log_abs > np.log(np.finfo(np.float64).max)):
                    raise OverflowError("Inverse asinh exceeds the float64 range")
                result[~small] = np.sign(matrix[~small]) * np.exp(log_abs)
        if not np.isfinite(result).all():
            raise OverflowError("Inverse asinh produced a non-finite value")
        return result

    def transform_torch(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 2 or values.shape[-1] != len(self.feature_names):
            raise ValueError(f"Expected a tensor with {len(self.feature_names)} final dimensions")
        scales = torch.as_tensor(self.scales, dtype=values.dtype, device=values.device).view(1, -1)
        return _stable_asinh_torch(values, scales)

    def inverse_transform_torch(self, transformed: torch.Tensor) -> torch.Tensor:
        if transformed.ndim != 2 or transformed.shape[-1] != len(self.feature_names):
            raise ValueError(f"Expected a tensor with {len(self.feature_names)} final dimensions")
        scales = torch.as_tensor(self.scales, dtype=transformed.dtype, device=transformed.device).view(1, -1)
        absolute = torch.abs(transformed)
        small = absolute <= 20.0
        small_z = torch.clamp(transformed, min=-20.0, max=20.0)
        small_result = scales * torch.sinh(small_z)
        large_z = torch.maximum(absolute, torch.full_like(absolute, 20.0))
        log_abs = torch.log(scales) + large_z - np.log(2.0) + torch.log1p(-torch.exp(-2.0 * large_z))
        large_result = torch.sign(transformed) * torch.exp(log_abs)
        return torch.where(small, small_result, large_result)


class BinaryFlagCodec:
    """Validate native {0,1} flags and map them to Bernoulli logits."""

    def __init__(self, feature_names: Sequence[str] = BINARY_FLAGS, atol: float = 1e-6):
        self.feature_names = tuple(feature_names)
        self.atol = float(atol)
        if len(self.feature_names) != 4 or len(set(self.feature_names)) != 4:
            raise ValueError("The E2 codec expects exactly four unique binary flag features")
        if not np.isfinite(self.atol) or self.atol < 0:
            raise ValueError("atol must be finite and non-negative")

    def encode(self, values: object) -> np.ndarray:
        matrix = _matrix(values, self.feature_names)
        near_zero = np.isclose(matrix, 0.0, atol=self.atol, rtol=0.0)
        near_one = np.isclose(matrix, 1.0, atol=self.atol, rtol=0.0)
        if not np.all(near_zero | near_one):
            raise ValueError("Binary flags contain a native value outside {0,1} within tolerance")
        return near_one.astype(np.float32)

    @staticmethod
    def relaxed_probabilities(logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits)

    @staticmethod
    def decode_logits(logits: object) -> object:
        if isinstance(logits, torch.Tensor):
            return (logits >= 0).to(dtype=torch.int64)
        values = np.asarray(logits)
        if not np.isfinite(values).all():
            raise ValueError("Binary logits must be finite")
        return (values >= 0).astype(np.int64)

    def frequencies_by_class(self, frame: pd.DataFrame, label_column: str = "Label") -> pd.DataFrame:
        if label_column not in frame.columns:
            raise ValueError(f"Missing label column {label_column!r}")
        encoded = self.encode(frame)
        data = pd.DataFrame(encoded, columns=self.feature_names, index=frame.index)
        data[label_column] = frame[label_column].to_numpy()
        rows = []
        for label, group in data.groupby(label_column, sort=True, dropna=False):
            for feature in self.feature_names:
                one = int(group[feature].sum())
                count = int(len(group))
                rows.append({
                    "class": label,
                    "feature": feature,
                    "count": count,
                    "zero_count": count - one,
                    "one_count": one,
                    "zero_percent": 100.0 * (count - one) / count,
                    "one_percent": 100.0 * one / count,
                })
        return pd.DataFrame(rows)


class ConditionalBinaryHead(nn.Module):
    """Four Bernoulli logits from an already class-conditioned shared hidden state."""

    def __init__(self, hidden_dim: int, output_dim: int = len(BINARY_FLAGS)) -> None:
        super().__init__()
        if hidden_dim <= 0 or output_dim != len(BINARY_FLAGS):
            raise ValueError("hidden_dim must be positive and output_dim must be four")
        self.projection = nn.Linear(hidden_dim, output_dim)

    def forward(self, conditioned_hidden: torch.Tensor) -> torch.Tensor:
        if conditioned_hidden.ndim != 2:
            raise ValueError("Expected [batch, hidden_dim] conditioned trunk output")
        return self.projection(conditioned_hidden)


@dataclass
class TripletEncoding:
    anchor_min: np.ndarray
    state: np.ndarray
    gap_min_mean: np.ndarray
    gap_mean_max: np.ndarray


class TripletCodec:
    """Encode/decode one of the seven approved min/mean/max triplets.

    `atol` is expressed in the units of the supplied values. Fit/evaluation on
    CIC-IDS2017 should use native units and the audit tolerance (1e-6).
    State bits are (g1_nonzero, g2_nonzero): 00=0, 01=1, 10=2, 11=3.
    """

    def __init__(self, triplet_name: str, atol: float = 1e-6):
        if triplet_name not in TRIPLETS:
            raise ValueError(f"Unknown or excluded triplet {triplet_name!r}; allowed: {tuple(TRIPLETS)}")
        if not np.isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and non-negative")
        self.triplet_name = triplet_name
        self.feature_names = TRIPLETS[triplet_name]
        self.atol = float(atol)

    def encode(self, minimum: object, mean: object, maximum: object) -> TripletEncoding:
        low, mid, high = np.broadcast_arrays(
            np.asarray(minimum, dtype=np.float64),
            np.asarray(mean, dtype=np.float64),
            np.asarray(maximum, dtype=np.float64),
        )
        if not (np.isfinite(low).all() and np.isfinite(mid).all() and np.isfinite(high).all()):
            raise ValueError("Triplet values must be finite")
        with np.errstate(over="ignore", invalid="ignore"):
            gap1 = mid - low
            gap2 = high - mid
        if not (np.isfinite(gap1).all() and np.isfinite(gap2).all()):
            raise OverflowError("Triplet gaps exceed the float64 range")
        if np.any(gap1 < -self.atol) or np.any(gap2 < -self.atol):
            raise ValueError("Triplet violates min <= mean <= max beyond the configured tolerance")
        zero1 = np.abs(gap1) <= self.atol
        zero2 = np.abs(gap2) <= self.atol
        gap1 = np.where(zero1, 0.0, gap1)
        gap2 = np.where(zero2, 0.0, gap2)
        state = (np.where(zero1, 0, 2) + np.where(zero2, 0, 1)).astype(np.int64)
        return TripletEncoding(low.copy(), state, gap1, gap2)

    @staticmethod
    def decode(
        anchor_min: object,
        state: object,
        gap_min_mean: object,
        gap_mean_max: object,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low, state_array, gap1, gap2 = np.broadcast_arrays(
            np.asarray(anchor_min, dtype=np.float64),
            np.asarray(state),
            np.asarray(gap_min_mean, dtype=np.float64),
            np.asarray(gap_mean_max, dtype=np.float64),
        )
        if not (np.isfinite(low).all() and np.isfinite(gap1).all() and np.isfinite(gap2).all()):
            raise ValueError("Triplet encoding values must be finite")
        if not np.isin(state_array, [0, 1, 2, 3]).all():
            raise ValueError("Triplet equality state must be one of {0,1,2,3}")
        if np.any(gap1 < 0) or np.any(gap2 < 0):
            raise ValueError("Encoded gaps must be non-negative")
        active1 = (state_array.astype(np.int64) & 2) != 0
        active2 = (state_array.astype(np.int64) & 1) != 0
        if np.any(active1 & (gap1 <= 0)) or np.any(active2 & (gap2 <= 0)):
            raise ValueError("A positive-gap state requires a strictly positive encoded gap")
        g1 = np.where(active1, gap1, 0.0)
        g2 = np.where(active2, gap2, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            mid = low + g1
            high = mid + g2
        if not (np.isfinite(mid).all() and np.isfinite(high).all()):
            raise OverflowError("Decoded triplet exceeds the float64 range")
        return low.copy(), mid, high

    @staticmethod
    def differentiable_from_logits(
        anchor_min: torch.Tensor,
        state_logits: torch.Tensor,
        raw_gap_min_mean: torch.Tensor,
        raw_gap_mean_max: torch.Tensor,
        *,
        temperature: float = 1.0,
        straight_through: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return min/mean/max and relaxed state probabilities.

        With straight-through enabled, the forward state is hard (thus exact gap
        zeros) while gradients follow the softmax relaxation. Softplus supplies
        positive gaps only for active state bits.
        """
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        if state_logits.shape[-1] != 4:
            raise ValueError("state_logits must have four equality-state logits")
        if not (anchor_min.shape == raw_gap_min_mean.shape == raw_gap_mean_max.shape == state_logits.shape[:-1]):
            raise ValueError("Anchor/gap tensors must match the leading state-logit dimensions")
        probabilities = torch.softmax(state_logits / temperature, dim=-1)
        if straight_through:
            hard = F.one_hot(probabilities.argmax(dim=-1), num_classes=4).to(probabilities.dtype)
            state_mix = hard - probabilities.detach() + probabilities
        else:
            state_mix = probabilities
        p_gap1 = state_mix[..., 2] + state_mix[..., 3]
        p_gap2 = state_mix[..., 1] + state_mix[..., 3]
        gap1 = F.softplus(raw_gap_min_mean) * p_gap1
        gap2 = F.softplus(raw_gap_mean_max) * p_gap2
        mean = anchor_min + gap1
        maximum = mean + gap2
        return anchor_min, mean, maximum, probabilities

    def state_frequencies_by_class(
        self,
        frame: pd.DataFrame,
        label_column: str = "Label",
    ) -> pd.DataFrame:
        missing = [name for name in (*self.feature_names, label_column) if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        encoded = self.encode(*(frame[name].to_numpy() for name in self.feature_names))
        rows = []
        labels = frame[label_column].to_numpy()
        for label in pd.unique(labels):
            mask = labels == label
            counts = np.bincount(encoded.state[mask].reshape(-1), minlength=4)
            for state, count in enumerate(counts):
                rows.append({"class": label, "state": state, "count": int(count)})
        return pd.DataFrame(rows)


def native_values_from_train_fit_sample(
    standardized: pd.DataFrame,
    preprocessing_parameters: Mapping[str, object],
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Invert the saved train_fit-fitted affine scaler for selected sample columns."""
    features = list(preprocessing_parameters["features"])
    raw_means = preprocessing_parameters["scaler_mean"]
    raw_scales = preprocessing_parameters["scaler_scale"]
    if isinstance(raw_means, Mapping) and isinstance(raw_scales, Mapping):
        if set(features) != set(raw_means) or set(features) != set(raw_scales):
            raise ValueError("Saved scaler feature keys do not match the saved feature list")
        means = {name: float(raw_means[name]) for name in features}
        scales = {name: float(raw_scales[name]) for name in features}
    else:
        mean_array = np.asarray(raw_means, dtype=np.float64)
        scale_array = np.asarray(raw_scales, dtype=np.float64)
        if len(features) != mean_array.size or mean_array.size != scale_array.size:
            raise ValueError("Saved scaler feature/parameter dimensions do not match")
        means = dict(zip(features, mean_array))
        scales = dict(zip(features, scale_array))
    index = {name: i for i, name in enumerate(features)}
    missing = [name for name in feature_names if name not in index or name not in standardized.columns]
    if missing:
        raise ValueError(f"Missing scaler or sample features: {missing}")
    result = standardized.loc[:, list(feature_names)].astype(np.float64).copy()
    for name in feature_names:
        result[name] = result[name] * scales[name] + means[name]
    return result

