"""Where did the space actually go, and when did that happen?

Every disk tool draws a treemap of the *current* state. None of them answer the
question a user with a full disk is actually asking: my drive gained 40 GB this
year - what did that, and when?

Growth is bucketed per month per top-level folder, using the same insight the
forecast relies on: a file's creation timestamp records when its bytes arrived.
Anomalous months are then flagged two ways, depending on how much history
exists:

* **IsolationForest** once there are 20+ observations. It isolates points that
  are easy to separate from the rest of the distribution, and unlike a
  threshold it adapts to a series whose normal is 40 MB/day and to one whose
  normal is 4 GB/day without being told which it is looking at.
* **Modified z-score** below that, using the median and the median absolute
  deviation rather than mean and standard deviation. A single 30 GB month is
  exactly the observation we want to flag, and it drags a mean far enough to
  hide itself. The median does not move.

The output is a sentence, not a shape: a stacked chart shows that something
happened; naming the month, the folder and the file type that drove it is what
the user can act on.
"""

from __future__ import annotations

import datetime
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..util import human_bytes, now_ts

MIN_FOR_FOREST = 20
Z_THRESHOLD = 3.5          # standard cut-off for the modified z-score
CONFIRM_Z = 2.5            # second gate applied to the forest's proposals
MIN_ANOMALY_BYTES = 256 * 1024 * 1024


@dataclass
class GrowthBucket:
    month: str             # YYYY-MM
    bytes: int
    file_count: int
    top_folder: str
    top_category: str
    is_anomaly: bool = False
    score: float = 0.0

    def describe(self) -> str:
        return (f"{self.month}  {human_bytes(self.bytes):>9}  "
                f"{self.top_folder} (mostly {self.top_category})")


def growth_by_month(conn, scan_id: int, months: int = 24) -> list[GrowthBucket]:
    """Attribute growth to months and folders from one scan's timestamps."""
    rows = conn.execute(
        "SELECT ctime, mtime, alloc, size, top_dir, category FROM files WHERE scan_id=?",
        (scan_id,),
    ).fetchall()
    if not rows:
        return []

    now = now_ts()
    cutoff = now - months * 30.44 * 86400

    per_month: dict[str, int] = defaultdict(int)
    per_month_count: dict[str, int] = defaultdict(int)
    per_month_folder: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_month_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for r in rows:
        ctime = float(r["ctime"] or 0.0)
        mtime = float(r["mtime"] or 0.0)
        stamps = [t for t in (ctime, mtime) if t > 0]
        if not stamps:
            continue
        origin = min(stamps)
        if origin < cutoff or origin > now:
            continue
        key = datetime.datetime.fromtimestamp(origin).strftime("%Y-%m")
        nbytes = int(r["alloc"] or r["size"] or 0)
        per_month[key] += nbytes
        per_month_count[key] += 1
        per_month_folder[key][r["top_dir"] or "."] += nbytes
        per_month_category[key][r["category"] or "other"] += nbytes

    buckets = []
    for month in sorted(per_month):
        folders = per_month_folder[month]
        categories = per_month_category[month]
        buckets.append(GrowthBucket(
            month=month,
            bytes=per_month[month],
            file_count=per_month_count[month],
            top_folder=max(folders, key=folders.get) if folders else ".",
            top_category=max(categories, key=categories.get) if categories else "other",
        ))
    return buckets


def flag_anomalies(buckets: list[GrowthBucket]) -> tuple[list[GrowthBucket], str]:
    """Mark unusual months in place. Returns (anomalies, method used)."""
    if len(buckets) < 4:
        return [], "insufficient history"

    values = np.array([b.bytes for b in buckets], dtype=np.float64)

    if len(buckets) >= MIN_FOR_FOREST:
        try:
            from sklearn.ensemble import IsolationForest

            # log1p before fitting: growth is heavy-tailed, and on a raw scale
            # the forest spends its splits separating "large" from "very large"
            # rather than finding the outlier.
            X = np.log1p(values).reshape(-1, 1)
            forest = IsolationForest(contamination="auto", random_state=0, n_estimators=100)
            predictions = forest.fit_predict(X)
            scores = -forest.score_samples(X)
            method = "isolation-forest+mad"
            # The forest proposes, a robust statistic confirms. On its own with
            # contamination="auto" it is too eager on a tight distribution: in
            # testing it flagged a 615 MB month sitting just above a 500 MB
            # median, in the same series as a genuine 11 GB spike. Requiring the
            # modified z-score to also clear a lower bar keeps the forest's
            # ability to adapt to the scale of the series while insisting the
            # point is actually far from normal.
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            for bucket, prediction, score in zip(buckets, predictions, scores):
                z = 0.6745 * (bucket.bytes - median) / mad if mad > 0 else (
                    4.0 if bucket.bytes > median * 4 else 0.0)
                bucket.score = float(z)
                # Only ever flag growth that is *high*. The forest happily
                # isolates an unusually quiet month too, and "you used almost
                # no space in July" is not an alert.
                bucket.is_anomaly = bool(
                    prediction == -1
                    and z > CONFIRM_Z
                    and bucket.bytes >= MIN_ANOMALY_BYTES
                )
        except ImportError:
            method = "modified-z"
            _z_flag(buckets, values)
    else:
        method = "modified-z"
        _z_flag(buckets, values)

    return [b for b in buckets if b.is_anomaly], method


def _z_flag(buckets: list[GrowthBucket], values: np.ndarray) -> None:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad <= 0:
        # Every month identical, or too few distinct values for a spread.
        # Fall back to a plain multiple of the median rather than dividing by 0.
        for bucket in buckets:
            bucket.score = 0.0
            bucket.is_anomaly = bool(bucket.bytes > median * 4 and bucket.bytes >= MIN_ANOMALY_BYTES)
        return
    for bucket in buckets:
        z = 0.6745 * (bucket.bytes - median) / mad
        bucket.score = float(z)
        bucket.is_anomaly = bool(z > Z_THRESHOLD and bucket.bytes >= MIN_ANOMALY_BYTES)


def analyze(conn, scan_id: int, months: int = 24) -> dict:
    buckets = growth_by_month(conn, scan_id, months)
    anomalies, method = flag_anomalies(buckets)
    total = sum(b.bytes for b in buckets)
    peak = max(buckets, key=lambda b: b.bytes) if buckets else None
    return {
        "method": method,
        "months": [
            {"month": b.month, "bytes": b.bytes, "files": b.file_count,
             "top_folder": b.top_folder, "top_category": b.top_category,
             "anomaly": b.is_anomaly, "score": round(b.score, 3)}
            for b in buckets
        ],
        "anomalies": [
            {"month": b.month, "bytes": b.bytes, "top_folder": b.top_folder,
             "top_category": b.top_category, "human": human_bytes(b.bytes),
             "sentence": f"{b.month}: {human_bytes(b.bytes)} arrived, mostly in "
                         f"{b.top_folder} ({b.top_category})"}
            for b in anomalies
        ],
        "total_attributed": total,
        "peak_month": peak.month if peak else None,
        "peak_bytes": peak.bytes if peak else 0,
    }
