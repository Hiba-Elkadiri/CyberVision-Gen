"""Export small train_monitor/generated examples as 8x8 matrices and a figure."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.representations.hybrid_prototypes_61d import BINARY_FLAGS, SignedAsinhTransform
from src.representations.matrix_8x8_61d import table_to_matrix


def first_monitor_row_per_class(path: Path, features: list[str], classes: list[str], chunksize: int = 2000):
    found: dict[str, pd.Series] = {}
    for chunk in pd.read_csv(path, usecols=[*features, "Label"], chunksize=chunksize, low_memory=False):
        for label, group in chunk.groupby("Label", sort=False):
            label = str(label)
            if label in classes and label not in found:
                found[label] = group.iloc[0]
        if len(found) == len(classes):
            break
    if len(found) != len(classes):
        raise RuntimeError(f"Could not collect one monitor row for each class; got {len(found)}/{len(classes)}")
    return pd.DataFrame([found[label] for label in classes]).reset_index(drop=True)


def to_model_space(native: pd.DataFrame, features: list[str], transform: SignedAsinhTransform) -> np.ndarray:
    continuous_names = list(transform.feature_names)
    continuous_indices = [features.index(name) for name in continuous_names]
    binary_indices = [features.index(name) for name in BINARY_FLAGS]
    output = np.zeros((len(native), 61), dtype=np.float32)
    output[:, continuous_indices] = transform.transform(native[continuous_names]).astype(np.float32)
    output[:, binary_indices] = native[list(BINARY_FLAGS)].to_numpy(dtype=np.float32)
    return output


def main() -> None:
    root = ROOT
    generation_dir = root / "data/synthetic/hybrid_v3_smoke_20261219"
    output_dir = root / "results/examples/hybrid_v3_smoke_20261219"
    figure_path = root / "results/figures/hybrid_v3_smoke_8x8_examples.png"
    if output_dir.exists() or figure_path.exists():
        raise FileExistsError("Refusing to overwrite prior smoke visualization artifacts")
    params = json.loads((root / "data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
    features = list(params["features"])
    scaler_mean = params["scaler_mean"]
    scaler_scale = params["scaler_scale"]
    model_state = torch.load(root / "models/experiments/hybrid_v3_smoke/a_hybrid_v3_smoke.pt",
                             map_location="cpu", weights_only=True)
    classes = list(model_state["classes"])
    native_monitor_scaled = first_monitor_row_per_class(
        root / "data/processed/model_b_v2/train_monitor.csv", features, classes
    )
    native_monitor = native_monitor_scaled[features].astype(np.float64).copy()
    for name in features:
        native_monitor[name] = native_monitor[name] * float(scaler_scale[name]) + float(scaler_mean[name])
    native_monitor["Label"] = classes

    output_dir.mkdir(parents=True, exist_ok=False)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    transform = SignedAsinhTransform(tuple(model_state["asinh_feature_names"]),
                                     np.asarray(model_state["asinh_scales"], dtype=np.float64))
    real_matrix, mask = table_to_matrix(to_model_space(native_monitor, features, transform), features)
    matrix_frames = []
    for idx, label in enumerate(classes):
        row = {"source": "train_monitor_real", "Label": label}
        row.update({f"cell_{r}_{c}": float(v) for r in range(8) for c, v in enumerate(real_matrix[idx, r].tolist())})
        matrix_frames.append(row)

    model_frames = {}
    for model_name in ("A", "B", "C"):
        native = pd.read_csv(generation_dir / f"{model_name.lower()}_native.csv")
        first = native.groupby("Label", sort=False).head(1).set_index("Label").reindex(classes).reset_index()
        model_matrix, model_mask = table_to_matrix(to_model_space(first[features], features, transform), features)
        if not torch.equal(mask, model_mask):
            raise RuntimeError("Real and generated 8x8 masks differ")
        model_frames[model_name] = (first, model_matrix.numpy())
        np.savez_compressed(output_dir / f"{model_name.lower()}_matrix_examples.npz",
                            matrix=model_matrix.numpy(), mask=mask.numpy(), labels=np.asarray(classes),
                            feature_names=np.asarray(features), representation="E1 coordinates + native 0/1 flags")
        for idx, label in enumerate(classes):
            row = {"source": f"generated_{model_name}", "Label": label}
            row.update({f"cell_{r}_{c}": float(v) for r in range(8) for c, v in enumerate(model_matrix[idx, r].tolist())})
            matrix_frames.append(row)

    native_monitor.to_csv(output_dir / "train_monitor_real_one_per_class_native.csv", index=False,
                          float_format="%.17g")
    pd.DataFrame(matrix_frames).to_csv(output_dir / "matrix_examples_table.csv", index=False)
    np.savez_compressed(output_dir / "train_monitor_real_matrices.npz", matrix=real_matrix.numpy(),
                        mask=mask.numpy(), labels=np.asarray(classes), feature_names=np.asarray(features),
                        representation="E1 coordinates + native 0/1 flags")

    selected = [label for label in ("BENIGN", "Bot", "DoS Hulk", "PortScan") if label in classes]
    fig, axes = plt.subplots(4, len(selected), figsize=(3.0 * len(selected), 10.0), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#d9d9d9")
    mask_array = mask.numpy()
    for col, label in enumerate(selected):
        idx = classes.index(label)
        arrays = [real_matrix[idx].numpy(), *[model_frames[m][1][idx] for m in ("A", "B", "C")]]
        titles = ["Réel · monitor", "Généré · A", "Généré · B", "Généré · C"]
        for row in range(4):
            axes[row, col].imshow(np.ma.array(arrays[row], mask=~mask_array), cmap=cmap, aspect="equal")
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(label)
            if col == 0:
                axes[row, col].set_ylabel(titles[row])
    fig.suptitle("CyberVision Gen · représentation 8×8 (61 features + 3 cases de padding)")
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    print(json.dumps({"figure": str(figure_path.relative_to(root)), "examples": len(matrix_frames),
                      "real_rows": len(classes), "generated_rows_per_model": len(classes),
                      "mask_true": int(mask.sum()), "padding_cells": int((~mask).sum()),
                      "test_csv_read": False}, indent=2))


if __name__ == "__main__":
    import json
    main()

