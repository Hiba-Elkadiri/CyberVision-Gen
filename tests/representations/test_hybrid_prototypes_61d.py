from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.representations.hybrid_prototypes_61d import (
    BINARY_FLAGS,
    TRIPLETS,
    BinaryFlagCodec,
    ConditionalBinaryHead,
    SignedAsinhTransform,
    TripletCodec,
    native_values_from_train_fit_sample,
)


ROOT = Path(__file__).resolve().parents[2]
FIT_CSV = ROOT / "data/processed/model_b_v2/train_fit.csv"
PREPROCESSING = ROOT / "data/splits/model_b_v2_preprocessing_parameters.json"
SUPPORT_AUDIT = ROOT / "results/tables/feature_support_exact_61d.csv"
CLASS_AUDIT = ROOT / "results/tables/feature_support_by_class_61d.csv"


def _real_native_sample(feature_names: tuple[str, ...], rows: int = 256) -> pd.DataFrame:
    if not all(path.exists() for path in (FIT_CSV, PREPROCESSING)):
        pytest.skip("Small train_fit sample or train-only scaler metadata is unavailable")
    params = json.loads(PREPROCESSING.read_text(encoding="utf-8"))
    sample = pd.read_csv(FIT_CSV, nrows=rows, usecols=[*feature_names, "Label"])
    return native_values_from_train_fit_sample(sample, params, feature_names)


def test_e1_scale_is_positive_and_train_fit_only():
    train_fit_sample = np.array([[-2.0, 0.0], [4.0, -8.0], [8.0, 2.0]])
    fitted = SignedAsinhTransform.fit(
        train_fit_sample, ("x", "y"), partition="train_fit"
    )
    np.testing.assert_array_equal(fitted.scales, [4.0, 5.0])
    with pytest.raises(ValueError, match="train_fit"):
        SignedAsinhTransform.fit(train_fit_sample, ("x", "y"), partition="train_monitor")


def test_e1_round_trip_sign_and_extreme_real_train_fit_values():
    selected = ("Flow Bytes/s", "Fwd Header Length", "Flow Duration")
    native_sample = _real_native_sample(selected)
    fitted = SignedAsinhTransform.fit(native_sample, selected, partition="train_fit")

    # Exact native train_fit minima/maxima from the existing descriptive audit.
    audit = pd.read_csv(SUPPORT_AUDIT)
    audit = audit[(audit.source == "train_fit") & audit.feature.isin(selected)].set_index("feature")
    extremes = np.array(
        [[audit.loc[name, "min"] for name in selected],
         [audit.loc[name, "max"] for name in selected]], dtype=np.float64
    )
    recovered = fitted.inverse_transform(fitted.transform(extremes))
    np.testing.assert_allclose(recovered, extremes, rtol=2e-12, atol=1e-6)
    assert np.sign(fitted.transform(extremes)[0, 0]) == np.sign(extremes[0, 0])
    assert np.sign(fitted.transform(extremes)[1, 1]) == np.sign(extremes[1, 1])
    assert np.isfinite(fitted.transform(extremes)).all()
    assert np.all(fitted.scales > 0)


def test_e1_handles_very_large_finite_float64_values_without_clipping():
    fitted = SignedAsinhTransform.fit(np.array([[1.0], [-3.0], [5.0]]), ("x",), partition="train_fit")
    values = np.array([[-1e300], [0.0], [1e300]])
    transformed = fitted.transform(values)
    recovered = fitted.inverse_transform(transformed)
    np.testing.assert_allclose(recovered, values, rtol=2e-12, atol=0.0)
    assert transformed[0, 0] < 0 < transformed[2, 0]


def test_e1_rejects_nonfinite_and_all_zero_fit_column():
    with pytest.raises(ValueError, match="all-zero"):
        SignedAsinhTransform.fit(np.zeros((3, 1)), ("x",), partition="train_fit")
    fitted = SignedAsinhTransform.fit(np.array([[1.0], [2.0]]), ("x",), partition="train_fit")
    with pytest.raises(ValueError, match="finite"):
        fitted.transform(np.array([[np.inf]]))


def test_e1_torch_transform_and_inverse_have_finite_gradients():
    fitted = SignedAsinhTransform.fit(np.array([[-2.0], [3.0]]), ("x",), partition="train_fit")
    values = torch.tensor([[-1e10], [2.0]], dtype=torch.float64, requires_grad=True)
    output = fitted.transform_torch(values)
    restored = fitted.inverse_transform_torch(output)
    (output.square().sum() + restored.sum()).backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(restored).all()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    assert torch.count_nonzero(values.grad) == values.numel()


def test_e2_native_binary_modalities_and_logit_decoder():
    codec = BinaryFlagCodec()
    encoded = codec.encode(np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=float))
    np.testing.assert_array_equal(encoded, [[0, 1, 0, 1], [1, 0, 1, 0]])
    decoded = codec.decode_logits(np.array([[-1, 1, 0, -0.1], [2, -2, -1, 1]]))
    assert set(np.unique(decoded)) <= {0, 1}
    np.testing.assert_array_equal(decoded, [[0, 1, 1, 0], [1, 0, 0, 1]])
    with pytest.raises(ValueError, match="outside"):
        codec.encode(np.array([[0, 0.4, 0, 1]], dtype=float))


def test_e2_preserves_per_class_frequencies_and_real_train_fit_sample():
    codec = BinaryFlagCodec()
    fixture = pd.DataFrame(
        [[0, 0, 0, 0, "A"], [1, 0, 1, 0, "A"], [0, 1, 0, 1, "B"], [0, 1, 1, 1, "B"]],
        columns=[*BINARY_FLAGS, "Label"],
    )
    frequencies = codec.frequencies_by_class(fixture)
    assert len(frequencies) == 2 * len(BINARY_FLAGS)
    for label, source_rows in fixture.groupby("Label"):
        group = frequencies[frequencies["class"] == label]
        for _, row in group.iterrows():
            expected = int(source_rows[row.feature].sum())
            assert row.one_count == expected
            assert row.zero_count + row.one_count == len(source_rows)

    real = _real_native_sample(BINARY_FLAGS)
    real_encoded = codec.encode(real)
    real_decoded = codec.decode_logits(np.where(real_encoded == 1, 1.0, -1.0))
    np.testing.assert_array_equal(real_decoded, real_encoded.astype(np.int64))
    assert set(np.unique(real_encoded)) <= {0.0, 1.0}


def test_e2_exact_train_fit_class_frequency_audit_is_consistent():
    if not CLASS_AUDIT.exists() or not SUPPORT_AUDIT.exists():
        pytest.skip("Existing train_fit descriptive audit tables are unavailable")
    by_class = pd.read_csv(CLASS_AUDIT)
    by_class = by_class[(by_class.source == "train_fit") & by_class.feature.isin(BINARY_FLAGS)]
    exact = pd.read_csv(SUPPORT_AUDIT)
    exact = exact[(exact.source == "train_fit") & exact.feature.isin(BINARY_FLAGS)].set_index("feature")
    assert len(by_class) == 12 * len(BINARY_FLAGS)
    for feature, group in by_class.groupby("feature"):
        assert group["class"].nunique() == 12
        assert (group.zero_count <= group["count"]).all()
        assert int(group.zero_count.sum()) == int(exact.loc[feature, "zero_count"])
        assert int((group["count"] - group.zero_count).sum()) == int(
            exact.loc[feature, "count"] - exact.loc[feature, "zero_count"]
        )


def test_e2_conditional_head_shape_and_gradient():
    head = ConditionalBinaryHead(hidden_dim=7)
    conditioned_hidden = torch.randn(5, 7, requires_grad=True)
    logits = head(conditioned_hidden)
    probabilities = BinaryFlagCodec.relaxed_probabilities(logits)
    assert logits.shape == (5, 4)
    assert torch.all((probabilities > 0) & (probabilities < 1))
    probabilities.sum().backward()
    assert conditioned_hidden.grad is not None
    assert torch.isfinite(conditioned_hidden.grad).all()


@pytest.mark.parametrize("triplet_name", list(TRIPLETS))
def test_e5_round_trip_all_seven_triplets_on_small_real_train_fit_sample(triplet_name: str):
    names = TRIPLETS[triplet_name]
    native = _real_native_sample(names, rows=128)
    codec = TripletCodec(triplet_name, atol=1e-6)
    encoded = codec.encode(*(native[name].to_numpy() for name in names))
    decoded = codec.decode(
        encoded.anchor_min, encoded.state, encoded.gap_min_mean, encoded.gap_mean_max
    )
    for original, result in zip((native[names[0]], native[names[1]], native[names[2]]), decoded):
        np.testing.assert_allclose(result, original.to_numpy(), rtol=1e-12, atol=1e-6)
    assert np.all(decoded[0] <= decoded[1] + 1e-6)
    assert np.all(decoded[1] <= decoded[2] + 1e-6)


def test_e5_four_states_exact_equalities_zero_and_order():
    codec = TripletCodec("Forward Packet Length", atol=1e-6)
    low = np.array([0.0, 0.0, 0.0, 0.0, -5.0])
    mean = np.array([0.0, 0.0, 2.0, 2.0, -3.0])
    high = np.array([0.0, 4.0, 2.0, 7.0, 1.0])
    encoded = codec.encode(low, mean, high)
    np.testing.assert_array_equal(encoded.state, [0, 1, 2, 3, 3])
    decoded = codec.decode(encoded.anchor_min, encoded.state, encoded.gap_min_mean, encoded.gap_mean_max)
    np.testing.assert_array_equal(decoded[0][:4], low[:4])
    np.testing.assert_array_equal(decoded[1][:4], mean[:4])
    np.testing.assert_array_equal(decoded[2][:4], high[:4])
    assert decoded[0][0] == decoded[1][0] == decoded[2][0] == 0.0
    assert decoded[0][1] == decoded[1][1]
    assert decoded[1][2] == decoded[2][2]
    assert np.all(decoded[0] <= decoded[1]) and np.all(decoded[1] <= decoded[2])


def test_e5_near_equality_tolerance_is_explicit_and_invalid_inputs_rejected():
    codec = TripletCodec("Active", atol=1e-6)
    encoded = codec.encode(np.array([0.0]), np.array([5e-7]), np.array([0.0]))
    assert encoded.state.tolist() == [0]
    decoded = codec.decode(encoded.anchor_min, encoded.state, encoded.gap_min_mean, encoded.gap_mean_max)
    assert decoded[0][0] == decoded[1][0] == decoded[2][0] == 0.0
    with pytest.raises(ValueError, match="violates"):
        codec.encode([2.0], [1.0], [3.0])
    with pytest.raises(ValueError, match="finite"):
        codec.encode([0.0], [np.nan], [1.0])
    with pytest.raises(ValueError, match="Unknown or excluded"):
        TripletCodec("Flow IAT")


def test_e5_torch_relaxation_has_finite_gradients_and_hard_exact_gaps():
    anchor = torch.tensor([-3.0, 0.0], dtype=torch.float64, requires_grad=True)
    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 5.0]], dtype=torch.float64, requires_grad=True)
    raw1 = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)
    raw2 = torch.tensor([0.4, 0.8], dtype=torch.float64, requires_grad=True)
    low, mean, high, probabilities = TripletCodec.differentiable_from_logits(
        anchor, logits, raw1, raw2, straight_through=True
    )
    assert torch.all(low <= mean) and torch.all(mean <= high)
    assert mean[0] == low[0] and high[0] == mean[0]
    assert torch.all(torch.isfinite(probabilities))
    (low.sum() + mean.sum() + high.sum()).backward()
    for tensor in (anchor, logits, raw1, raw2):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad) > 0


def test_e5_state_frequency_helper_counts_all_four_states_per_class():
    codec = TripletCodec("Idle")
    frame = pd.DataFrame({
        "Idle Min": [0.0, 0.0, 0.0, 1.0],
        "Idle Mean": [0.0, 0.0, 1.0, 2.0],
        "Idle Max": [0.0, 2.0, 1.0, 3.0],
        "Label": ["A", "A", "B", "B"],
    })
    frequencies = codec.state_frequencies_by_class(frame)
    assert frequencies.groupby("class").size().eq(4).all()
    assert frequencies[frequencies["class"] == "A"].set_index("state").loc[0, "count"] == 1
    assert frequencies[frequencies["class"] == "A"].set_index("state").loc[1, "count"] == 1


def test_e5_e1_composition_preserves_signed_anchor_order_equalities_and_gradients():
    codec = TripletCodec("Forward Packet Length", atol=1e-6)
    low = torch.tensor([-5.0, 0.0, 2.0, -1.0], dtype=torch.float64, requires_grad=True)
    logits = torch.tensor([[8., 0., 0., 0.], [0., 8., 0., 0.],
                           [0., 0., 8., 0.], [0., 0., 0., 8.]], dtype=torch.float64,
                          requires_grad=True)
    raw1 = torch.tensor([0.2, 0.3, 0.4, 0.5], dtype=torch.float64, requires_grad=True)
    raw2 = torch.tensor([0.6, 0.7, 0.8, 0.9], dtype=torch.float64, requires_grad=True)
    lo, mean, hi, probs = codec.differentiable_from_logits(low, logits, raw1, raw2)
    # E5 is native-unit first; E1 is applied only after its ordered decode.
    names = codec.feature_names
    e1 = SignedAsinhTransform.fit(np.array([[-5., 0., 0.], [1., 2., 4.]]), names,
                                  partition="train_fit")
    native = torch.stack((lo, mean, hi), dim=1)
    encoded = e1.transform_torch(native)
    recovered = e1.inverse_transform_torch(encoded)
    assert torch.allclose(recovered, native, rtol=1e-10, atol=1e-8)
    assert torch.all(recovered[:, 0] <= recovered[:, 1] + 1e-8)
    assert torch.all(recovered[:, 1] <= recovered[:, 2] + 1e-8)
    assert recovered[0, 0] < 0  # signed anchor survives E5 + E1
    assert torch.isclose(recovered[0, 0], recovered[0, 1], atol=1e-8, rtol=0)
    assert torch.isclose(recovered[0, 1], recovered[0, 2], atol=1e-8, rtol=0)
    assert torch.all(torch.isfinite(probs))
    (encoded.square().sum() + probs.sum()).backward()
    for value in (low, logits, raw1, raw2):
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_e5_quantized_integer_triplet_stays_ordered_with_ste():
    from src.models.conditional_wgan_gp_hybrid_v4 import straight_through_round

    # Forward packet min/max are integer-valued; the mean is continuous.
    lo = torch.tensor([-3.6, 0.2, 4.4], dtype=torch.float64, requires_grad=True)
    logits = torch.tensor([[0., 0., 0., 9.], [0., 0., 0., 9.],
                           [0., 0., 0., 9.]], dtype=torch.float64, requires_grad=True)
    g1 = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, requires_grad=True)
    g2 = torch.tensor([0.3, 0.4, 0.5], dtype=torch.float64, requires_grad=True)
    low, mean, high, _ = TripletCodec.differentiable_from_logits(lo, logits, g1, g2)
    low_i = straight_through_round(low)
    high_i = straight_through_round(high)
    assert torch.all(low_i <= mean) and torch.all(mean <= high_i)
    assert torch.equal(low_i, low_i.round()) and torch.equal(high_i, high_i.round())
    (low_i.sum() + mean.sum() + high_i.sum()).backward()
    for value in (lo, logits, g1, g2):
        assert value.grad is not None and torch.isfinite(value.grad).all()

