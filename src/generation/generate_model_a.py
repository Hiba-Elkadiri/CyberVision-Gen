"""Generate a small, class-conditional Model A sample in tabular form."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.conditional_wgan_gp import Generator


def main():
    parser = argparse.ArgumentParser(description="Générer des flux synthétiques avec le modèle A.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/model_a_conditional_wgan_gp.pt"))
    parser.add_argument("--parameters", type=Path, default=Path("data/splits/preprocessing_parameters.json"))
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = state["config"]
    generator = Generator(config["latent_dim"], len(config["classes"]),
                          config["feature_dim"], config["embedding_dim"],
                          config["hidden_dim"]).to(device)
    generator.load_state_dict(state["generator_state_dict"])
    generator.eval()

    params = json.loads(args.parameters.read_text(encoding="utf-8"))
    features = config["features"]
    scaler_mean = np.asarray([params["scaler_mean"][c] for c in features], dtype=np.float32)
    scaler_scale = np.asarray([params["scaler_scale"][c] for c in features], dtype=np.float32)
    labels, samples = [], []
    with torch.no_grad():
        for class_index, label in enumerate(config["classes"]):
            noise = torch.randn(args.per_class, config["latent_dim"],
                                generator=torch.Generator(device=device).manual_seed(args.seed + class_index),
                                device=device)
            class_labels = torch.full((args.per_class,), class_index, dtype=torch.long, device=device)
            generated = generator(noise, class_labels).cpu().numpy()
            samples.append(generated)
            labels.extend([label] * args.per_class)

    standardized = np.concatenate(samples, axis=0)
    raw_scale = standardized * scaler_scale + scaler_mean
    out_dir = Path("data/synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)
    std_frame = pd.DataFrame(standardized, columns=features)
    std_frame["Label"] = labels
    raw_frame = pd.DataFrame(raw_scale, columns=features)
    raw_frame["Label"] = labels
    std_frame.to_csv(out_dir / "model_a_samples_standardized.csv", index=False)
    raw_frame.to_csv(out_dir / "model_a_samples.csv", index=False)
    metadata = {"checkpoint": str(args.checkpoint), "examples_per_class": args.per_class,
                "class_counts": {c: args.per_class for c in config["classes"]},
                "seed": args.seed, "features": features,
                "outputs": [str(out_dir / "model_a_samples.csv"),
                            str(out_dir / "model_a_samples_standardized.csv")],
                "note": "Échantillons synthétiques du modèle A; aucune mesure de plausibilité ou de qualité n'est revendiquée."}
    (out_dir / "model_a_generation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Générés : {len(raw_frame)} exemples, {args.per_class} par classe, dans {out_dir}")


if __name__ == "__main__":
    main()
