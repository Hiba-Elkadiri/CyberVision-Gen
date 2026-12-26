"""Generate a small, versioned smoke sample from new A/B/C hybrid checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.conditional_wgan_gp_hybrid_v3 import HybridGeneratorV3
from src.representations.hybrid_prototypes_61d import SignedAsinhTransform
from src.representations.matrix_8x8_61d import padding_mask, table_to_matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic/hybrid_v3_smoke_20261219"))
    args = parser.parse_args()
    if args.per_class <= 0:
        raise ValueError("per-class must be positive")
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite generated output {output}")
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_root = ROOT / "models/experiments/hybrid_v3_smoke"
    all_meta = {"per_class": args.per_class, "seed": args.seed, "test_csv_read": False,
                "repair_applied": False, "models": {}}

    for model_name in ("A", "B", "C"):
        checkpoint = checkpoint_root / f"{model_name.lower()}_hybrid_v3_smoke.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        names = state["feature_names"]
        classes = state["classes"]
        transform = SignedAsinhTransform(
            tuple(state["asinh_feature_names"]),
            np.asarray(state["asinh_scales"], dtype=np.float64),
        )
        config = state["config"]
        generator = HybridGeneratorV3(
            int(config["latent_dim"]), classes, names, transform,
            int(config["embedding_dim"]), int(config["hidden_dim"]),
        )
        generator.load_state_dict(state["generator_state_dict"])
        generator.eval()
        rows: list[np.ndarray] = []
        labels: list[str] = []
        with torch.no_grad():
            for class_index, label in enumerate(classes):
                local_seed = args.seed + class_index + (0 if model_name == "A" else 1000 if model_name == "B" else 2000)
                rng = torch.Generator(device="cpu").manual_seed(local_seed)
                noise = torch.randn(args.per_class, int(config["latent_dim"]), generator=rng)
                class_ids = torch.full((args.per_class,), class_index, dtype=torch.long)
                _, continuous, logits = generator.forward_components(noise, class_ids)
                native = generator.native_from_components(
                    continuous, logits, hard_binary=True, generator=rng
                )
                rows.append(native.cpu().numpy())
                labels.extend([label] * args.per_class)
        values = np.concatenate(rows, axis=0)
        frame = pd.DataFrame(values, columns=names)
        frame["Label"] = labels
        csv_path = output / f"{model_name.lower()}_native.csv"
        frame.to_csv(csv_path, index=False, float_format="%.17g")

        matrix, mask = table_to_matrix(frame[names], names)
        matrix_array = matrix.numpy()
        npz_path = output / f"{model_name.lower()}_matrices_8x8.npz"
        np.savez_compressed(npz_path, matrix=matrix_array, mask=mask.numpy(), labels=np.asarray(labels),
                            feature_names=np.asarray(names), mapping="row-major canonical 61 + 3 pad")
        flat = matrix_array.reshape(len(frame), 64)
        matrix_table = pd.DataFrame(flat, columns=[f"cell_{r}_{c}" for r in range(8) for c in range(8)])
        matrix_table.insert(0, "Label", labels)
        matrix_table.insert(0, "row_id", np.arange(len(matrix_table)))
        matrix_table.to_csv(output / f"{model_name.lower()}_matrix_table.csv", index=False)
        frame.head(min(12, len(frame))).to_csv(output / f"{model_name.lower()}_preview.csv", index=False,
                                                float_format="%.17g")
        all_meta["models"][model_name] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_epoch": int(state["epoch"]), "rows": len(frame),
            "class_counts": frame["Label"].value_counts().to_dict(),
            "native_csv": str(csv_path.relative_to(ROOT)),
            "matrix_archive": str(npz_path.relative_to(ROOT)),
            "matrix_table_csv": str((output / f"{model_name.lower()}_matrix_table.csv").relative_to(ROOT)),
            "mask_true": int(mask.sum()), "mask_false_padding": int((~mask).sum()),
        }
    (output / "metadata.json").write_text(json.dumps(all_meta, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.relative_to(ROOT)), "models": list(all_meta["models"]),
                      "rows_per_model": args.per_class * len(all_meta["models"]["A"]["class_counts"]),
                      "test_csv_read": False}, indent=2))


if __name__ == "__main__":
    main()

