"""Prepare CIC-IDS2017 CSV files for later experiments.

Rows are deduplicated globally before splitting. The supplied CIC CSVs do not
contain timestamps, so the split preserves file row order as a documented
sequential proxy; it must not be described as a verified time split.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler


LABEL = "Label"
INTERNAL = ["__source_file", "__source_row", "__group_order"]
SEED = 42


def _read_csv(path: Path, chunksize: int):
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        if LABEL not in chunk.columns:
            raise ValueError(f"Colonne Label introuvable dans {path.name}")
        chunk[LABEL] = chunk[LABEL].astype("string").str.strip()
        yield chunk


def _existing_hashes(db: sqlite3.Connection, hashes: list[str]) -> set[str]:
    found: set[str] = set()
    for start in range(0, len(hashes), 900):
        group = hashes[start:start + 900]
        if not group:
            continue
        marks = ",".join("?" for _ in group)
        found.update(row[0] for row in db.execute(
            f"SELECT fingerprint FROM seen WHERE fingerprint IN ({marks})", group
        ))
    return found


def _write_first_unique_rows(files: list[Path], work_csv: Path, db_path: Path,
                             chunksize: int) -> dict:
    """Globally deduplicate exact rows and retain their source order."""
    if db_path.exists():
        db_path.unlink()
    total_rows = duplicate_rows = 0
    class_counts: Counter[str] = Counter()
    group_counts: Counter[tuple[str, str]] = Counter()
    missing: Counter[str] = Counter()
    infinite: Counter[str] = Counter()
    nonnumeric: Counter[str] = Counter()
    columns: list[str] | None = None

    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE seen (fingerprint TEXT PRIMARY KEY)")
        first_write = True
        for path in files:
            row_offset = 0
            for chunk in _read_csv(path, chunksize):
                total_rows += len(chunk)
                if columns is None:
                    columns = list(chunk.columns)
                elif list(chunk.columns) != columns:
                    raise ValueError(f"Colonnes différentes dans {path.name}")

                for col, count in chunk.isna().sum().items():
                    missing[col] += int(count)
                for col in columns:
                    if col == LABEL:
                        continue
                    numeric = pd.to_numeric(chunk[col], errors="coerce")
                    infinite[col] += int(np.isinf(numeric.to_numpy(dtype="float64", na_value=np.nan)).sum())
                    nonnumeric[col] += int((chunk[col].notna() & numeric.isna()).sum())

                row_hashes = pd.util.hash_pandas_object(chunk, index=False).astype("uint64")
                unique_hashes = [f"{int(h):016x}" for h in row_hashes.drop_duplicates().tolist()]
                already_seen = _existing_hashes(db, unique_hashes)
                first_in_chunk = ~row_hashes.duplicated(keep="first")
                hash_strings = row_hashes.map(lambda h: f"{int(h):016x}")
                keep = first_in_chunk & ~hash_strings.isin(already_seen)
                duplicate_rows += int((~keep).sum())
                new_hashes = hash_strings[keep].tolist()
                db.executemany("INSERT INTO seen(fingerprint) VALUES (?)", ((h,) for h in new_hashes))

                unique = chunk.loc[keep].copy()
                if not unique.empty:
                    unique["__source_file"] = path.name
                    unique["__source_row"] = np.arange(row_offset, row_offset + len(chunk))[keep.to_numpy()]
                    ordinals = np.empty(len(unique), dtype=np.int64)
                    for label, positions in unique.groupby(LABEL, sort=False, dropna=False).indices.items():
                        key = (path.name, "<MISSING_LABEL>" if pd.isna(label) else str(label))
                        start = group_counts[key]
                        ordinals[positions] = np.arange(start, start + len(positions))
                        group_counts[key] += len(positions)
                        class_counts[key[1]] += len(positions)
                    unique["__group_order"] = ordinals
                    unique.to_csv(work_csv, mode="w" if first_write else "a",
                                  header=first_write, index=False)
                    first_write = False
                row_offset += len(chunk)
                db.commit()
    if columns is None or not work_csv.exists():
        raise ValueError("Aucune ligne exploitable trouvée dans les CSV.")
    return {"input_rows": total_rows, "duplicate_rows_removed": duplicate_rows,
            "class_counts_after_dedup": dict(class_counts),
            "group_counts_after_dedup": {f"{f}::{c}": n for (f, c), n in group_counts.items()},
            "missing_cells_before_cleaning": dict(missing),
            "infinite_values_before_cleaning": dict(infinite),
            "nonnumeric_values_before_cleaning": dict(nonnumeric),
            "columns": columns}


def _make_splits(work_csv: Path, train_csv: Path, test_csv: Path,
                 group_counts: dict[tuple[str, str], int], excluded: set[str],
                 chunksize: int) -> tuple[Counter, Counter, int]:
    train_counts: Counter[str] = Counter()
    test_counts: Counter[str] = Counter()
    excluded_rows = 0
    first_write_train = first_write_test = True
    for chunk in pd.read_csv(work_csv, chunksize=chunksize, low_memory=False):
        labels = chunk[LABEL].astype("string")
        keys = list(zip(chunk["__source_file"], labels.fillna("<MISSING_LABEL>")))
        cuts = np.fromiter((int(group_counts[(str(f), str(label))] * 0.70)
                            for f, label in keys), dtype=np.int64, count=len(chunk))
        keep_class = labels.notna().to_numpy() & ~labels.isin(excluded).to_numpy()
        excluded_rows += int((~keep_class).sum())
        is_train = chunk["__group_order"].to_numpy(dtype=np.int64) < cuts
        for label, count in labels[keep_class & is_train].value_counts().items():
            train_counts[str(label)] += int(count)
        for label, count in labels[keep_class & ~is_train].value_counts().items():
            test_counts[str(label)] += int(count)

        columns = [c for c in chunk.columns if c not in INTERNAL]
        train_part = chunk.loc[keep_class & is_train, columns]
        test_part = chunk.loc[keep_class & ~is_train, columns]
        if not train_part.empty:
            train_part.to_csv(train_csv, mode="w" if first_write_train else "a",
                              header=first_write_train, index=False)
            first_write_train = False
        if not test_part.empty:
            test_part.to_csv(test_csv, mode="w" if first_write_test else "a",
                             header=first_write_test, index=False)
            first_write_test = False
    if first_write_train or first_write_test:
        raise ValueError("Une partition est vide après le traitement des classes rares.")
    return train_counts, test_counts, excluded_rows


def _numeric_chunk(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame[features].apply(pd.to_numeric, errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan)


def _fit_imputation_means(train_csv: Path, features: list[str], chunksize: int):
    sums = pd.Series(0.0, index=features, dtype="float64")
    counts = pd.Series(0, index=features, dtype="int64")
    for chunk in pd.read_csv(train_csv, chunksize=chunksize, low_memory=False):
        nums = _numeric_chunk(chunk, features)
        sums += nums.sum(axis=0, skipna=True)
        counts += nums.count(axis=0)
    means = sums / counts.replace(0, np.nan)
    usable = means.dropna().index.tolist()
    return means[usable].to_dict(), usable


def _selection_sample(train_csv: Path, features: list[str], means: dict,
                      chunksize: int, per_class: int = 3000):
    collected: dict[str, list[pd.DataFrame]] = defaultdict(list)
    sizes: Counter[str] = Counter()
    for chunk in pd.read_csv(train_csv, chunksize=chunksize, low_memory=False):
        nums = _numeric_chunk(chunk, features).fillna(means)
        labels = chunk[LABEL].astype(str)
        for label in labels.unique():
            remaining = per_class - sizes[label]
            if remaining <= 0:
                continue
            rows = nums.loc[labels == label].head(remaining)
            if len(rows):
                collected[label].append(rows)
                sizes[label] += len(rows)
        if all(n >= per_class for n in sizes.values()) and len(sizes) == labels.nunique():
            # A later chunk can contain an unseen class; continue scanning.
            pass
    x = pd.concat([part for group in collected.values() for part in group], ignore_index=True)
    y = np.concatenate([np.repeat(label, sum(map(len, parts))) for label, parts in collected.items()])
    return x, y


def _transform_split(source: Path, destination: Path, selected: list[str],
                     means: dict, scaler: StandardScaler, chunksize: int):
    first = True
    for chunk in pd.read_csv(source, chunksize=chunksize, low_memory=False):
        x = _numeric_chunk(chunk, selected).fillna({c: means[c] for c in selected})
        transformed = scaler.transform(x)
        out = pd.DataFrame(transformed, columns=selected)
        out[LABEL] = chunk[LABEL].astype(str).to_numpy()
        out.to_csv(destination, mode="w" if first else "a", header=first, index=False)
        first = False


def _capture_window(filename: str) -> str:
    """Describe the day/window preserved by a CIC source filename."""
    day = filename.split("-", 1)[0].capitalize()
    normalized = filename.lower()
    if "-workinghours-" in normalized:
        window = filename[normalized.index("-workinghours-") + len("-workinghours-"):]
        window = window.split(".", 1)[0].replace("-", " ")
        window = window.replace("Morning", "matin").replace("morning", "matin")
        window = window.replace("Afternoon", "après-midi").replace("afternoon", "après-midi")
    else:
        window = "journée entière"
    days = {"monday": "lundi", "tuesday": "mardi", "wednesday": "mercredi",
            "thursday": "jeudi", "friday": "vendredi"}
    return f"{days.get(day.lower(), day)} — {window}"


def main():
    parser = argparse.ArgumentParser(description="Nettoyer, partitionner et normaliser CIC-IDS2017.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--max-features", type=int, default=64)
    parser.add_argument("--rare-minimum", type=int, default=50,
                        help="Exclure les classes avec moins de N exemples après dédoublonnage.")
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        parser.error(f"Aucun CSV trouvé dans {args.input_dir.resolve()}")
    if not 1 <= args.max_features <= 64:
        parser.error("--max-features doit être compris entre 1 et 64.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    work = args.output_dir / ".deduplicated_work.csv"
    db_path = args.output_dir / ".dedup_hashes.sqlite3"
    raw_train = args.output_dir / ".train_unscaled.csv"
    raw_test = args.output_dir / ".test_unscaled.csv"

    try:
        summary = _write_first_unique_rows(files, work, db_path, args.chunksize)
        class_counts = summary["class_counts_after_dedup"]
        excluded = {label for label, count in class_counts.items()
                    if label == "<MISSING_LABEL>" or count < args.rare_minimum}
        group_counts = {}
        for key, count in summary["group_counts_after_dedup"].items():
            file_name, label = key.split("::", 1)
            group_counts[(file_name, label)] = count

        train_counts, test_counts, excluded_rows = _make_splits(
            work, raw_train, raw_test, group_counts, excluded, args.chunksize)

        candidate_features = [c for c in summary["columns"] if c != LABEL]
        means, numeric_features = _fit_imputation_means(raw_train, candidate_features, args.chunksize)
        sample_x, sample_y = _selection_sample(raw_train, numeric_features, means, args.chunksize)
        if len(np.unique(sample_y)) < 2:
            raise ValueError("La sélection supervisée requiert au moins deux classes dans le train.")
        mi = mutual_info_classif(sample_x, sample_y, random_state=SEED, n_neighbors=3)
        ranking = sorted(zip(numeric_features, mi), key=lambda item: (-float(item[1]), numeric_features.index(item[0])))
        selected = [name for name, _ in ranking[:args.max_features]]
        selected_scores = {name: float(score) for name, score in ranking[:args.max_features]}

        scaler = StandardScaler()
        for chunk in pd.read_csv(raw_train, chunksize=args.chunksize, low_memory=False):
            x = _numeric_chunk(chunk, selected).fillna({c: means[c] for c in selected})
            scaler.partial_fit(x)

        train_path = args.output_dir / "train.csv"
        test_path = args.output_dir / "test.csv"
        _transform_split(raw_train, train_path, selected, means, scaler, args.chunksize)
        _transform_split(raw_test, test_path, selected, means, scaler, args.chunksize)

        report = {
            "input_files": [p.name for p in files],
            "input_rows": summary["input_rows"],
            "exact_duplicates_removed_before_split": summary["duplicate_rows_removed"],
            "class_counts_after_dedup_before_rare_exclusion": class_counts,
            "labels_containing_replacement_character": [label for label in class_counts if "\ufffd" in label],
            "excluded_labels": {label: class_counts[label] for label in sorted(excluded)},
            "rare_class_rule": f"Exclure les classes avec moins de {args.rare_minimum} exemples après dédoublonnage; seuil choisi pour écarter les catégories de quelques dizaines d'exemples.",
            "excluded_rows_including_missing_labels": excluded_rows,
            "train_class_counts": dict(train_counts),
            "test_class_counts": dict(test_counts),
            "split": {
                "train_fraction": 0.70,
                "test_fraction": 0.30,
                "strategy": "Solution 1 : utiliser les fichiers d’origine comme référence de journée et de fenêtre de capture.",
                "source_windows": {path.name: _capture_window(path.name) for path in files},
                "grouping": "fichier source (jour/fenêtre de capture) × label",
                "basis": "Dans chaque groupe fichier source × label : premiers 70 % puis derniers 30 % selon l’ordre des lignes d’origine.",
                "temporal_order_verified": False,
                "warning": "Les noms des fichiers préservent la journée et la fenêtre de capture, mais les CSV ne contiennent pas de timestamp par flux. L’ordre chronologique à l’intérieur de chaque fichier et l’absence de fuite entre flux d’une même session ne peuvent donc pas être confirmés. Cette méthode exploite la provenance disponible et conserve les classes dans le train et le test, contrairement à une séparation par journée entière.",
            },
            "missing_cells_before_cleaning": summary["missing_cells_before_cleaning"],
            "infinite_values_before_cleaning": summary["infinite_values_before_cleaning"],
            "nonnumeric_values_before_cleaning": summary["nonnumeric_values_before_cleaning"],
            "imputation": "moyenne de chaque variable, calculée uniquement sur train après dédoublonnage et partition; ±inf remplacés par NaN",
            "feature_selection": {
                "method": "information mutuelle univariée, échantillon train déterministe plafonné à 3000 lignes par classe",
                "candidate_numeric_features": len(numeric_features),
                "maximum": args.max_features,
                "selected": selected,
                "scores": selected_scores,
            },
            "normalization": "StandardScaler ajusté progressivement sur train uniquement; appliqué sans réajustement au test",
            "seed": SEED,
            "outputs": {"train": str(train_path), "test": str(test_path)},
        }
        report_path = args.splits_dir / "preparation_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        scaler_path = args.splits_dir / "preprocessing_parameters.json"
        scaler_data = {"label_column": LABEL, "selected_features": selected,
                       "imputation_means": {k: float(means[k]) for k in selected},
                       "scaler_mean": dict(zip(selected, map(float, scaler.mean_))),
                       "scaler_scale": dict(zip(selected, map(float, scaler.scale_))),
                       "normalization": "z-score / StandardScaler", "seed": SEED}
        scaler_path.write_text(json.dumps(scaler_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Rapport : {report_path}")
        print(f"Paramètres de prétraitement : {scaler_path}")
        print(f"Train : {train_path} ({sum(train_counts.values())} lignes)")
        print(f"Test : {test_path} ({sum(test_counts.values())} lignes)")
        print(f"Doublons exacts supprimés avant partition : {summary['duplicate_rows_removed']}")
        print(f"Variables retenues : {len(selected)}")
        print("ATTENTION : partition séquentielle par ordre de fichier; chronologie non vérifiée (pas de timestamp).")
    finally:
        for path in (work, db_path, raw_train, raw_test):
            if path.exists():
                path.unlink()


if __name__ == "__main__":
    main()
