"""Train and compare a real-only and SMOTE Random Forest on CIC-IDS2017."""
from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from smote import smote_balance


SEED = 42
LABEL = "Label"


def reservoir_sample(train_path: Path, features: list[str], cap: int,
                     chunksize: int, seed: int):
    """Uniformly sample up to cap training rows per class without loading all rows."""
    rng = np.random.default_rng(seed)
    reservoirs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chunk in pd.read_csv(train_path, chunksize=chunksize, low_memory=False):
        labels = chunk[LABEL].astype(str).to_numpy()
        X = chunk[features].to_numpy(dtype=np.float32, copy=True)
        for label in np.unique(labels):
            mask = labels == label
            rows = X[mask]
            priorities = rng.random(len(rows))
            if label in reservoirs:
                old_rows, old_priorities = reservoirs[label]
                rows = np.concatenate((old_rows, rows), axis=0)
                priorities = np.concatenate((old_priorities, priorities))
            if len(rows) > cap:
                keep = np.argpartition(priorities, cap - 1)[:cap]
                rows, priorities = rows[keep], priorities[keep]
            reservoirs[label] = (rows, priorities)
    labels = sorted(reservoirs)
    X_sample = np.concatenate([reservoirs[label][0] for label in labels], axis=0)
    y_sample = np.concatenate([
        np.full(len(reservoirs[label][0]), label, dtype=object) for label in labels
    ])
    counts = {label: int(len(reservoirs[label][0])) for label in labels}
    return X_sample, y_sample, counts


def evaluate_stream(model, test_path: Path, features: list[str], classes: list[str],
                    chunksize: int):
    """Evaluate all real test rows in chunks using a summed confusion matrix."""
    indices = {label: i for i, label in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    total = 0
    for chunk in pd.read_csv(test_path, chunksize=chunksize, low_memory=False):
        X = chunk[features].to_numpy(dtype=np.float32, copy=True)
        truth = chunk[LABEL].astype(str).to_numpy()
        pred = model.predict(X)
        true_i = np.fromiter((indices[v] for v in truth), dtype=np.int64, count=len(truth))
        pred_i = np.fromiter((indices[v] for v in pred), dtype=np.int64, count=len(pred))
        np.add.at(confusion, (true_i, pred_i), 1)
        total += len(truth)
    return confusion, total


def metrics_from_confusion(confusion: np.ndarray, classes: list[str],
                           train_counts: dict[str, int]):
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1).astype(float)
    predicted = confusion.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    rare = np.array([train_counts[c] < 5000 for c in classes], dtype=bool)
    summary = {
        "accuracy": float(tp.sum() / max(1, confusion.sum())),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "rare_class_recall_mean": float(recall[rare].mean()) if rare.any() else float("nan"),
        "rare_classes_used": ", ".join(c for c, is_rare in zip(classes, rare) if is_rare),
        "test_rows": int(confusion.sum()),
    }
    per_class = pd.DataFrame({
        "class": classes,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "test_support": support.astype(int),
        "train_support": [train_counts[c] for c in classes],
        "is_rare_for_summary": rare,
    })
    return summary, per_class


def save_confusion(confusion: np.ndarray, classes: list[str], title: str, path: Path):
    row_sums = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(confusion, row_sums, out=np.zeros_like(confusion, dtype=float),
                           where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=70, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title + " (normalisée par classe réelle)")
    fig.colorbar(image, ax=ax, label="Proportion")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Baseline Random Forest réelle vs SMOTE.")
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--parameters", type=Path, default=Path("data/splits/preprocessing_parameters.json"))
    parser.add_argument("--cap-per-class", type=int, default=50_000)
    parser.add_argument("--target-smote", type=int, default=50_000)
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=20)
    args = parser.parse_args()
    if not args.train.exists() or not args.test.exists():
        parser.error("Fichiers train/test préparés introuvables.")
    if args.target_smote < args.cap_per_class:
        parser.error("--target-smote doit être supérieur ou égal au plafond par classe.")

    params = json.loads(args.parameters.read_text(encoding="utf-8"))
    features = params["selected_features"]
    X_real, y_real, sampled_counts = reservoir_sample(
        args.train, features, args.cap_per_class, args.chunksize, SEED)
    classes = sorted(np.unique(y_real).tolist())
    print(f"Échantillon train réel chargé : {len(y_real):,} lignes; {len(classes)} classes.", flush=True)
    X_smote, y_smote, smote_impl = smote_balance(
        X_real, y_real, args.target_smote, random_state=SEED, k_neighbors=5)
    smote_counts = {c: int(n) for c, n in zip(*np.unique(y_smote, return_counts=True))}
    print(f"Train après SMOTE : {len(y_smote):,} lignes ({smote_impl}).", flush=True)

    Path("models").mkdir(exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    summaries = []
    rare_threshold = 5000
    rare_classes = [c for c in classes if sampled_counts[c] < rare_threshold]

    for name, X_fit, y_fit in (("reel_seul", X_real, y_real),
                               ("reel_plus_smote", X_smote, y_smote)):
        model = RandomForestClassifier(
            n_estimators=args.trees,
            max_depth=args.max_depth,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=2,
            random_state=SEED,
            class_weight=None,
        )
        print(f"Entraînement Random Forest : {name} ({len(y_fit):,} lignes).", flush=True)
        model.fit(X_fit, y_fit)
        model_path = Path("models") / f"random_forest_{name}.joblib"
        joblib.dump(model, model_path, compress=3)
        confusion, total = evaluate_stream(model, args.test, features, classes, args.chunksize)
        summary, per_class = metrics_from_confusion(confusion, classes, sampled_counts)
        summary["experiment"] = name
        summary["training_rows"] = int(len(y_fit))
        summary["model_file"] = str(model_path)
        summaries.append(summary)
        per_class.to_csv(Path("results/tables") / f"class_metrics_{name}.csv", index=False)
        pd.DataFrame(confusion, index=classes, columns=classes).to_csv(
            Path("results/tables") / f"confusion_matrix_{name}.csv")
        save_confusion(confusion, classes,
                       "Random Forest — " + ("réel seul" if name == "reel_seul" else "réel + SMOTE"),
                       Path("results/figures") / f"confusion_matrix_{name}.png")
        print(f"Évaluation terminée : {name}; test réel = {total:,} lignes; macro-F1 = {summary['macro_f1']:.4f}.", flush=True)
        del model
        gc.collect()

    pd.DataFrame(summaries).to_csv("results/tables/baseline_comparison.csv", index=False)
    real_metrics = pd.read_csv("results/tables/class_metrics_reel_seul.csv")
    smote_metrics = pd.read_csv("results/tables/class_metrics_reel_plus_smote.csv")
    per_class_comparison = real_metrics[["class", "train_support", "test_support", "precision", "recall", "f1"]].merge(
        smote_metrics[["class", "precision", "recall", "f1"]], on="class", suffixes=("_real", "_smote"))
    per_class_comparison.to_csv("results/tables/baseline_per_class_comparison.csv", index=False)
    protocol = {
        "classifier": "RandomForestClassifier",
        "parameters": {"n_estimators": args.trees, "max_depth": args.max_depth,
                       "min_samples_leaf": 2, "max_features": "sqrt", "n_jobs": 2,
                       "random_state": SEED, "class_weight": None},
        "training_protocol": "Échantillonnage aléatoire uniforme déterministe de maximum 50 000 lignes par classe, train uniquement; mêmes lignes réelles de départ pour les deux expériences.",
        "smote_implementation": smote_impl,
        "smote_neighbors": 5,
        "smote_target_per_class": args.target_smote,
        "sampled_real_class_counts": sampled_counts,
        "smote_class_counts": smote_counts,
        "rare_recall_threshold_train_examples": rare_threshold,
        "rare_classes_for_recall": rare_classes,
        "test": "Tous les flux réels de data/processed/test.csv, lus par blocs et conservés identiques entre expériences.",
        "features": features,
        "seed": SEED,
    }
    Path("results/tables/baseline_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Résultats : results/tables/baseline_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
