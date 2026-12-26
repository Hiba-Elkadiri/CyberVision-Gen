from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.representations.matrix_8x8_61d import (
    canonical_feature_order,
    matrix_to_table,
    matrix_to_table_torch,
    padding_mask,
    positions,
    table_to_matrix,
    table_to_matrix_torch,
)


ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "data/splits/model_b_v2_preprocessing_parameters.json"


def _names():
    return canonical_feature_order(PARAMS)


def test_61d_matrix_round_trip_order_mask_and_padding():
    names = _names()
    values = np.arange(3 * 61, dtype=np.float32).reshape(3, 61)
    frame = pd.DataFrame(values, columns=names)
    matrix, mask = table_to_matrix(frame, names)
    assert matrix.shape == (3, 8, 8)
    assert mask.shape == (8, 8)
    assert int(mask.sum()) == 61 and int((~mask).sum()) == 3
    assert torch.count_nonzero(matrix.reshape(3, 64)[:, 61:]) == 0
    decoded = matrix_to_table(matrix, names, mask=mask)
    np.testing.assert_array_equal(decoded.to_numpy(), values)
    assert list(decoded.columns) == list(names)
    assert positions(names)[names[60]] == (7, 4)


def test_matrix_torch_round_trip_is_differentiable_and_keeps_mask():
    values = torch.randn(4, 61, dtype=torch.float64, requires_grad=True)
    matrix, mask = table_to_matrix_torch(values)
    decoded = matrix_to_table_torch(matrix, mask)
    assert matrix.shape == (4, 8, 8)
    assert mask.shape == (8, 8) and int(mask.sum()) == 61
    torch.testing.assert_close(decoded, values)
    decoded.square().sum().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()


def test_matrix_rejects_bad_shape_mask_and_nonfinite_data():
    names = _names()
    with pytest.raises(ValueError, match="61"):
        table_to_matrix(np.zeros((2, 60)), names)
    matrix, _ = table_to_matrix(np.zeros((2, 61)), names)
    bad_mask = padding_mask().clone()
    bad_mask.view(-1)[61] = True
    with pytest.raises(ValueError, match="mask"):
        matrix_to_table(matrix, names, mask=bad_mask)
    with pytest.raises(ValueError, match="finite"):
        table_to_matrix(np.full((1, 61), np.nan), names)

