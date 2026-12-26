"""Generate Model B samples in standardized and original units; never reads test."""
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
from src.models.conditional_wgan_gp import Generator  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Générer des flux synthétiques avec le modèle B.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/model_b_conditional_wgan_gp.pt"))
    parser.add_argument("--parameters", type=Path, default=Path("data/splits/preprocessing_parameters.json"))
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    params_path = args.parameters if args.parameters.is_absolute() else ROOT / args.parameters
    device = torch.device("cpu")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    config = state["config"]
    generator = Generator(config["latent_dim"], len(config["classes"]),
                          config.get("feature_dim", len(config["features"])),
                          config["embedding_dim"], config["hidden_dim"]).to(device)
    generator.load_state_dict(state["generator_state_dict"])
    generator.eval()
    params = json.loads(params_path.read_text(encoding="utf-8"))
    features = config["features"]
    mean = torch.tensor([params["scaler_mean"][c] for c in features], dtype=torch.float64)
    scale = torch.tensor([params["scaler_scale"][c] for c in features], dtype=torch.float64)
    standardized_rows, raw_rows, labels = [], [], []
    with torch.no_grad():
        for class_id, label in enumerate(config["classes"]):
            noise = torch.randn(args.per_class, config["latent_dim"],
                                generator=torch.Generator(device=device).manual_seed(args.seed + class_id),
                                device=device)
            y = torch.full((args.per_class,), class_id, dtype=torch.long, device=device)
            z = generator(noise, y)
            x = z.to(torch.float64) * scale + mean
            standardized_rows.append(z.cpu().numpy())
            raw_rows.append(x.cpu().numpy())
            labels.extend([label] * args.per_class)
    out = ROOT / "data/synthetic"
    std_frame = pd.DataFrame(np.concatenate(standardized_rows), columns=features)
    std_frame["Label"] = labels
    raw_frame = pd.DataFrame(np.concatenate(raw_rows), columns=features)
    raw_frame["Label"] = labels
    std_path, raw_path = out / "model_b_samples_standardized.csv", out / "model_b_samples.csv"
    std_frame.to_csv(std_path, index=False)
    raw_frame.to_csv(raw_path, index=False, float_format="%.17g")
    metadata = {
        "checkpoint": str(args.checkpoint), "examples_per_class": args.per_class,
        "class_counts": {c: args.per_class for c in config["classes"]}, "seed": args.seed,
        "features": features, "inverse_scaler": "float64 exactly once",
        "outputs": [str(raw_path.relative_to(ROOT)), str(std_path.relative_to(ROOT))],
        "test_read": False, "automatic_repair": False,
    }
    (out / "model_b_generation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"rows": len(raw_frame), "classes": raw_frame.Label.nunique(),
                      "per_class": args.per_class, "outputs": metadata["outputs"],
                      "test_read": False}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
