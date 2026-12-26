from pathlib import Path
import argparse
from contextlib import closing
import json
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def inspect_csv(path: Path, chunksize: int = 100_000) -> dict:
    """Stream one CSV and collect basic quality and class statistics."""
    result = {"file": str(path), "rows": 0, "columns": [], "missing": {},
              "infinite": {}, "classes": {}, "duplicate_rows": 0}
    seen_columns = None
    with tempfile.TemporaryDirectory(prefix="cybervision_hashes_") as tmp:
        db_path = Path(tmp) / "rows.sqlite3"
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("CREATE TABLE fingerprints (value TEXT PRIMARY KEY)")
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
                chunk.columns = [str(c).strip() for c in chunk.columns]
                if seen_columns is None:
                    seen_columns = list(chunk.columns)
                    result["columns"] = seen_columns
                    result["missing"] = dict.fromkeys(seen_columns, 0)
                elif list(chunk.columns) != seen_columns:
                    raise ValueError(f"Colonnes incohérentes dans {path}")

                result["rows"] += len(chunk)
                missing = chunk.isna().sum()
                for col, count in missing.items():
                    result["missing"][col] += int(count)

                numeric = chunk.select_dtypes(include=[np.number])
                if not numeric.empty:
                    inf_counts = np.isinf(numeric.to_numpy()).sum(axis=0)
                    for col, count in zip(numeric.columns, inf_counts):
                        result["infinite"][col] = result["infinite"].get(col, 0) + int(count)

                label_col = next((c for c in chunk.columns if c.strip().lower() == "label"), None)
                if label_col:
                    counts = chunk[label_col].astype("string").str.strip().value_counts(dropna=False)
                    for label, count in counts.items():
                        key = "<NA>" if pd.isna(label) else str(label)
                        result["classes"][key] = result["classes"].get(key, 0) + int(count)

                # Hash rows incrementally in SQLite to count exact duplicates without
                # retaining the dataset or all fingerprints in RAM.
                hashes = pd.util.hash_pandas_object(chunk, index=False).astype("uint64")
                unique_hashes = hashes.drop_duplicates().astype(str).tolist()
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO fingerprints(value) VALUES (?)", ((h,) for h in unique_hashes))
                inserted = db.total_changes - before
                result["duplicate_rows"] += len(chunk) - inserted
                db.commit()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspection exploratoire des CSV CIC-IDS2017.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        parser.error(f"Aucun fichier CSV trouvé dans {args.input_dir.resolve()}. Ajoutez les CSV CIC-IDS2017 puis relancez.")

    reports = [inspect_csv(path, args.chunksize) for path in files]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "dataset_inspection.json"
    output.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")

    totals = {}
    for report in reports:
        for label, count in report["classes"].items():
            totals[label] = totals.get(label, 0) + count
    if totals:
        fig, ax = plt.subplots(figsize=(11, max(4, 0.35 * len(totals))))
        pd.Series(totals).sort_values().plot.barh(ax=ax)
        ax.set(title="Distribution des classes — fichiers inspectés", xlabel="Nombre de flux", ylabel="Classe")
        fig.tight_layout()
        figure = Path("results/figures/class_distribution_before_cleaning.png")
        figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure, dpi=150)
        plt.close(fig)
        print(f"Graphique : {figure}")
    print(f"Rapport : {output}")
    print(f"Fichiers analysés : {len(reports)}")


if __name__ == "__main__":
    main()
