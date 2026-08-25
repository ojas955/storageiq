"""Turning `files` rows into a numeric matrix the models can use.

One module so that clustering and cold-prediction see the *same* feature
definitions. When they drifted apart during development, a file could be
"large and cold" to one model and unremarkable to the other, and the dashboard
showed two contradictory explanations of the same row.

Every size and duration is log-scaled. File sizes on a real disk span seven
orders of magnitude, from a 12-byte lockfile to a 40 GB VM image; on a raw
scale a handful of videos dominate every centroid and every split, and the
model learns "is it a video" instead of anything useful.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.categories import is_regenerable
from ..util import now_ts

FEATURE_NAMES = (
    "log_size",
    "log_idle_days",
    "log_age_days",
    "depth",
    "regenerable",
    "staleness",
    "multi_linked",
)


@dataclass
class FeatureSet:
    X: np.ndarray            # (n, len(FEATURE_NAMES)) float64
    file_ids: list[int]
    paths: list[str]
    sizes: list[int]
    categories: list[str]
    idle_days: list[float]

    def __len__(self) -> int:
        return len(self.file_ids)


def build(rows, reference_time: float | None = None) -> FeatureSet:
    """Rows must expose id, path, size, alloc, mtime, atime, ctime, category,
    depth, nlink, staleness - i.e. a `SELECT *` from `files`."""
    now = reference_time if reference_time is not None else now_ts()

    ids: list[int] = []
    paths: list[str] = []
    sizes: list[int] = []
    categories: list[str] = []
    idles: list[float] = []
    features: list[list[float]] = []

    for r in rows:
        size = max(1, int(r["alloc"] or r["size"] or 1))
        mtime = float(r["mtime"] or 0.0)
        atime = float(r["atime"] or 0.0)
        ctime = float(r["ctime"] or 0.0)
        used = max(atime, mtime)
        idle = max(0.0, (now - used) / 86400.0) if used else 0.0
        age = max(0.0, (now - ctime) / 86400.0) if ctime else idle
        category = r["category"] or "other"

        ids.append(int(r["id"]))
        paths.append(r["path"])
        sizes.append(size)
        categories.append(category)
        idles.append(idle)
        features.append([
            math.log10(size),
            math.log1p(idle),
            math.log1p(age),
            float(r["depth"] or 0),
            1.0 if is_regenerable(category) else 0.0,
            float(r["staleness"] or 0.0) / 100.0,
            1.0 if (r["nlink"] or 1) > 1 else 0.0,
        ])

    X = np.asarray(features, dtype=np.float64) if features else np.zeros((0, len(FEATURE_NAMES)))
    return FeatureSet(X=X, file_ids=ids, paths=paths, sizes=sizes,
                      categories=categories, idle_days=idles)


def standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-mean unit-variance, with zero-variance columns left alone.

    sklearn's StandardScaler divides by a variance of 0 for a constant column
    and emits NaN, which KMeans then propagates into every centroid. A constant
    column carries no information anyway, so it is passed through as zeros.
    """
    if X.size == 0:
        return X, np.zeros(X.shape[1:]), np.ones(X.shape[1:])
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    safe = np.where(std < 1e-9, 1.0, std)
    Z = (X - mean) / safe
    Z[:, std < 1e-9] = 0.0
    return Z, mean, safe
