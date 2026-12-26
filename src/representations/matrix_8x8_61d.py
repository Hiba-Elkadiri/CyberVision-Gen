"""Lossless canonical 61D <-> 8x8 encoding with an explicit padding mask."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import json

import numpy as np
import pandas as pd
import torch


FEATURE_COUNT = 61
SIDE = 8
PAD_COUNT = SIDE * SIDE - FEATURE_COUNT


def canonical_feature_order(path: Path) -> tuple[str, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = tuple(payload["features"])
    if len(features) != FEATURE_COUNT or len(set(features)) != FEATURE_COUNT:
        raise ValueError("Mapping requires the canonical 61 unique feature names")
    return features


def positions(feature_names: Sequence[str]) -> dict[str, tuple[int, int]]:
    names = tuple(feature_names)
    if len(names) != FEATURE_COUNT or len(set(names)) != FEATURE_COUNT:
        raise ValueError("Expected exactly 61 unique feature names")
    return {name: divmod(i, SIDE) for i, name in enumerate(names)}


def padding_mask(*, device: torch.device | None = None) -> torch.Tensor:
    """Boolean [8,8] mask: True for the 61 real features, False for padding."""
    mask = torch.zeros(SIDE * SIDE, dtype=torch.bool, device=device)
    mask[:FEATURE_COUNT] = True
    return mask.reshape(SIDE, SIDE)


def table_to_matrix(values: object, feature_names: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a feature-ordered DataFrame/array as [N,8,8] plus [8,8] mask.

    Padding cells are set to zero and are always marked False in the mask.
    The input is not modified. Feature order is the supplied canonical order.
    """
    names = tuple(feature_names)
    positions(names)
    if isinstance(values, pd.DataFrame):
        missing = [name for name in names if name not in values.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        array = values.loc[:, list(names)].to_numpy(dtype=np.float32)
    else:
        array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected [N,{FEATURE_COUNT}] input, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Matrix encoding requires finite feature values")
    padded = np.zeros((array.shape[0], SIDE * SIDE), dtype=np.float32)
    padded[:, :FEATURE_COUNT] = array
    return torch.from_numpy(padded.reshape(-1, SIDE, SIDE)), padding_mask()


def matrix_to_table(
    matrix: torch.Tensor | np.ndarray,
    feature_names: Sequence[str],
    *,
    mask: torch.Tensor | np.ndarray | None = None,
) -> pd.DataFrame:
    """Decode matrices in canonical row-major order without changing values."""
    names = tuple(feature_names)
    positions(names)
    array = matrix.detach().cpu().numpy() if isinstance(matrix, torch.Tensor) else np.asarray(matrix)
    if array.ndim != 3 or array.shape[1:] != (SIDE, SIDE):
        raise ValueError(f"Expected [N,8,8] matrix, got {array.shape}")
    expected = padding_mask().numpy()
    if mask is not None:
        observed = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        if observed.shape == (SIDE, SIDE):
            observed = np.broadcast_to(observed, (array.shape[0], SIDE, SIDE))
        if observed.shape != (array.shape[0], SIDE, SIDE) or not np.array_equal(
            observed.astype(bool), np.broadcast_to(expected, observed.shape)
        ):
            raise ValueError("Padding mask does not match the canonical 61+3 layout")
    flat = array.reshape(array.shape[0], SIDE * SIDE)
    if not np.isfinite(flat[:, :FEATURE_COUNT]).all():
        raise ValueError("Real feature cells must be finite")
    return pd.DataFrame(flat[:, :FEATURE_COUNT].copy(), columns=names)


def table_to_matrix_torch(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable canonical reshape for an already feature-ordered [N,61] tensor."""
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected [N,{FEATURE_COUNT}] tensor")
    padding = torch.zeros((values.shape[0], PAD_COUNT), dtype=values.dtype, device=values.device)
    padded = torch.cat((values, padding), dim=1)
    return padded.reshape(-1, SIDE, SIDE), padding_mask(device=values.device)


def matrix_to_table_torch(matrix: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable inverse of table_to_matrix_torch, preserving feature order."""
    if matrix.ndim != 3 or matrix.shape[1:] != (SIDE, SIDE):
        raise ValueError("Expected [N,8,8] tensor")
    if mask is not None and not torch.equal(mask.to(dtype=torch.bool), padding_mask(device=matrix.device)):
        raise ValueError("Padding mask does not match the canonical 61+3 layout")
    return matrix.reshape(matrix.shape[0], SIDE * SIDE)[:, :FEATURE_COUNT]

