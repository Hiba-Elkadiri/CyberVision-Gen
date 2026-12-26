"""SMOTE wrapper with a local standard implementation as offline fallback."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _local_smote(X: np.ndarray, y: np.ndarray, target_count: int,
                random_state: int = 42, k_neighbors: int = 5):
    rng = np.random.default_rng(random_state)
    labels, counts = np.unique(y, return_counts=True)
    X_parts = [X]
    y_parts = [y]
    for label, count in zip(labels, counts):
        needed = target_count - int(count)
        if needed <= 0:
            continue
        class_rows = X[y == label]
        k = min(k_neighbors, len(class_rows) - 1)
        if k < 1:
            raise ValueError(f"SMOTE requiert au moins 2 exemples pour la classe {label!r}.")
        neighbors = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(class_rows)
        neighbor_indices = neighbors.kneighbors(class_rows, return_distance=False)[:, 1:]
        source = rng.integers(0, len(class_rows), size=needed)
        neighbor_choice = rng.integers(0, k, size=needed)
        neighbor = neighbor_indices[source, neighbor_choice]
        weight = rng.random((needed, 1), dtype=np.float32)
        synthetic = class_rows[source] + weight * (class_rows[neighbor] - class_rows[source])
        X_parts.append(synthetic.astype(np.float32, copy=False))
        y_parts.append(np.full(needed, label, dtype=y.dtype))
    X_resampled = np.concatenate(X_parts, axis=0)
    y_resampled = np.concatenate(y_parts, axis=0)
    order = rng.permutation(len(y_resampled))
    return X_resampled[order], y_resampled[order], "local_sklearn_neighbors"


def smote_balance(X: np.ndarray, y: np.ndarray, target_count: int,
                  random_state: int = 42, k_neighbors: int = 5):
    """Balance each class to target_count using imbalanced-learn when installed."""
    counts = np.unique(y, return_counts=True)[1]
    if int(counts.max()) > target_count:
        raise ValueError("target_count must be at least the largest class count.")
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        return _local_smote(X, y, target_count, random_state, k_neighbors)

    labels, class_counts = np.unique(y, return_counts=True)
    strategy = {label: target_count for label, count in zip(labels, class_counts)
                if count < target_count}
    neighbor_k = min(k_neighbors, int(class_counts.min()) - 1)
    if neighbor_k < 1:
        raise ValueError("SMOTE requiert au moins 2 exemples par classe.")
    sampler = SMOTE(sampling_strategy=strategy, random_state=random_state,
                    k_neighbors=neighbor_k)
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    return np.asarray(X_resampled, dtype=np.float32), np.asarray(y_resampled), "imbalanced_learn"
