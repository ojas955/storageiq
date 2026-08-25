"""Unsupervised behaviour profiles over the files in a scan.

The value is not the partition, it is the *naming*. A cluster labelled
"cluster 2" tells a user nothing; "large, long-untouched media - 4.2 GB across
31 files" is a cleanup decision.

So the labels are derived from where each centroid actually sits relative to
the others, in the original units, rather than assigned from a fixed list. That
is a direct fix for the failure mode this approach has: with a fixed label list,
a disk whose files are all small and all cold produces four clusters that are
each described as "large and active", because the labels were never checked
against the data.

k is chosen by silhouette score over 3..6 rather than fixed at 4. A home
directory with three obvious modes should not be forced into four.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..util import human_bytes
from .features import FeatureSet, standardize


@dataclass
class Cluster:
    label: int
    name: str
    description: str
    count: int
    bytes: int
    median_size: float
    median_idle_days: float
    dominant_category: str
    file_ids: list[int]


def _describe(median_size: float, median_idle: float,
              size_ref: float, idle_ref: float, category: str) -> tuple[str, str]:
    """Name a centroid by its position relative to the *other* centroids.

    Relative, not absolute: "large" on a laptop full of source code and "large"
    on a video editing workstation are three orders of magnitude apart, and a
    fixed byte threshold would call every cluster on one machine large and none
    on the other.

    The reference is the median of the cluster medians, not the median file in
    the scan. Comparing against the file-level median makes the labels depend on
    how many files each mode happens to contain: a scan with 400 small files and
    120 large ones puts the global median inside the small mode, and a cluster
    of 41 KB source files then scores as "large". Ranking the centroids against
    each other is the question actually being asked - which of these groups is
    the big one - and it guarantees the labels spread across the quadrants
    instead of piling into one.
    """
    big = median_size > size_ref
    cold = median_idle > idle_ref

    if big and cold:
        name = "Large and dormant"
        detail = "big files nobody has touched in a long time - the best archive candidates"
    elif big and not cold:
        name = "Large and in use"
        detail = "big files still being accessed - leave these alone"
    elif not big and cold:
        name = "Small and forgotten"
        detail = "clutter: lots of files, little space, safe to sweep"
    else:
        name = "Small and active"
        detail = "working set - configs, source, current documents"
    return name, f"{detail} (mostly {category})"


def profile(features: FeatureSet, k_range: tuple[int, int] = (3, 6),
            random_state: int = 0) -> list[Cluster]:
    """Cluster files and return named, described groups sorted by bytes held."""
    n = len(features)
    if n < 20:
        # Below this, clustering is describing noise. Callers show the
        # category breakdown instead, which is always meaningful.
        return []

    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
    except ImportError:
        return []

    Z, _, _ = standardize(features.X)

    best_labels: np.ndarray | None = None
    best_score = -2.0
    lo, hi = k_range
    # Silhouette on a large scan is O(n^2) in memory; sample for the metric
    # only, while fitting on everything.
    sample = min(n, 4000)
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, size=sample, replace=False) if n > sample else np.arange(n)

    for k in range(lo, min(hi, n - 1) + 1):
        model = KMeans(n_clusters=k, n_init=4, random_state=random_state)
        labels = model.fit_predict(Z)
        if len(set(labels)) < 2:
            continue
        try:
            s = silhouette_score(Z[idx], labels[idx])
        except ValueError:
            continue
        if s > best_score:
            best_score, best_labels = s, labels

    if best_labels is None:
        return []

    sizes = np.asarray(features.sizes, dtype=np.float64)
    idles = np.asarray(features.idle_days, dtype=np.float64)

    labels_present = sorted(set(int(x) for x in best_labels))
    cluster_medians = [
        (float(np.median(sizes[best_labels == label])),
         float(np.median(idles[best_labels == label])))
        for label in labels_present
    ]
    size_ref = float(np.median([m[0] for m in cluster_medians]))
    idle_ref = float(np.median([m[1] for m in cluster_medians]))

    clusters: list[Cluster] = []
    for label in labels_present:
        mask = best_labels == label
        member_ids = [features.file_ids[i] for i in np.flatnonzero(mask)]
        member_cats = [features.categories[i] for i in np.flatnonzero(mask)]
        dominant = max(set(member_cats), key=member_cats.count) if member_cats else "other"
        median_size = float(np.median(sizes[mask]))
        median_idle = float(np.median(idles[mask]))
        name, description = _describe(median_size, median_idle, size_ref, idle_ref, dominant)
        clusters.append(Cluster(
            label=label,
            name=name,
            description=description,
            count=int(mask.sum()),
            bytes=int(sizes[mask].sum()),
            median_size=median_size,
            median_idle_days=median_idle,
            dominant_category=dominant,
            file_ids=member_ids,
        ))

    # Two centroids can land in the same quadrant and get the same name. Rather
    # than pretend they are one group, disambiguate - first by dominant
    # category, and then, if that still collides (two clusters of small active
    # images really can both exist, split on some other feature), by median
    # size. Leaving two identically-named rows on the dashboard is the failure
    # to avoid: the user cannot tell which one the numbers belong to.
    def _dedupe(key) -> None:
        counts: dict[str, int] = {}
        for cluster_item in clusters:
            counts[cluster_item.name] = counts.get(cluster_item.name, 0) + 1
        for cluster_item in clusters:
            if counts[cluster_item.name] > 1:
                cluster_item.name = key(cluster_item)

    _dedupe(lambda c: f"{c.name} - {c.dominant_category}")
    _dedupe(lambda c: f"{c.name} ({human_bytes(c.median_size)} typical)")

    clusters.sort(key=lambda c: -c.bytes)
    return clusters


def persist(conn, scan_id: int, clusters: list[Cluster]) -> None:
    from ..db import transaction
    updates = [(c.label, fid) for c in clusters for fid in c.file_ids]
    if not updates:
        return
    with transaction(conn):
        conn.executemany("UPDATE files SET cluster=? WHERE id=?", updates)


def summarize(clusters: list[Cluster]) -> str:
    if not clusters:
        return "not enough files to profile"
    top = clusters[0]
    return f"{top.name}: {top.count} files, {human_bytes(top.bytes)}"
