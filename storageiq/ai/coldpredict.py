"""Learning which files go cold, instead of asserting it with a threshold.

The staleness score in `ai.staleness` is a hand-written rule: category horizon,
exponential decay, done. It is a good rule and it is the fallback here. But it
encodes one person's opinion about how long a video stays interesting, and it
is identical on every machine. A media server and a build box have completely
different notions of a dead file, and the evidence for what *this* user's files
do is sitting in the scan already.

**The label comes from the past, not the future.** Pick T0 = now - 90 days.
Every file that already existed at T0 has a known outcome over the following 90
days: it was either touched or it was not. That outcome is the label, and no
future data is required - the window has already elapsed.

**Where this goes wrong, and what stops it.** The obvious version leaks. Any
feature computed from a timestamp that moved during the window encodes the
answer: "days since modification" for a file modified inside the window is
negative at T0, and clamping it to zero hands the model a perfect predictor
that means nothing. The training set is therefore restricted to files whose
*mtime* is at or before T0, so every feature is knowable as of T0 and the
question becomes a real one: given a file nobody has written since T0, did
anyone *read* it in the 90 days that followed?

That question is answered by atime, which drags in the other Linux caveat: on a
`noatime` mount, atime never moves and every file looks untouched. Training on
that produces a model that has learned the mount option. So the trainer refuses
to run when `atime_confidence` is 0, and the heuristic takes over - stated
plainly in the output rather than papered over. When the inotify agent has been
running, its access log supplies the labels instead and the whole problem goes
away.

Everything downstream of this is guarded: a model that cannot beat AUC 0.60 on
held-out files is discarded, and its scores are blended toward the heuristic in
proportion to how much better than a coin flip it actually is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.categories import is_regenerable
from ..util import clamp, now_ts

HORIZON_DAYS = 90
MIN_TRAINING_ROWS = 300
MIN_MINORITY_FRACTION = 0.05
MIN_USEFUL_AUC = 0.60

FEATURES = (
    "log_size",
    "log_age_days",
    "log_write_idle_days",
    "depth",
    "regenerable",
    "name_entropy",
    "sibling_count",
    "category_code",
)


@dataclass
class ColdModel:
    method: str                       # gradient-boosting | heuristic
    auc: float = 0.0
    trained_on: int = 0
    positive_rate: float = 0.0
    blend: float = 0.0                # weight given to the model vs heuristic
    importances: dict[str, float] = field(default_factory=dict)
    note: str = ""

    def explanation(self) -> str:
        if self.method == "heuristic":
            return f"category-horizon heuristic ({self.note})"
        top = sorted(self.importances.items(), key=lambda kv: -kv[1])[:3]
        drivers = ", ".join(name.replace("_", " ") for name, _ in top)
        return (f"gradient boosting on {self.trained_on:,} files "
                f"(held-out AUC {self.auc:.2f}); driven by {drivers}")


def _name_entropy(name: str) -> float:
    """Shannon entropy of the filename.

    A cheap, surprisingly effective proxy for machine-generated names.
    `IMG_20240712_183045.jpg` and `a3f9c81e2b.tmp` sit high; `notes.md` sits
    low. Files people named tend to be files people come back to.
    """
    if not name:
        return 0.0
    counts: dict[str, int] = {}
    for char in name:
        counts[char] = counts.get(char, 0) + 1
    total = len(name)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _category_codes(categories: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    """Ordinal encoding, which is fine here because the model is tree-based.

    Trees split on thresholds, so an arbitrary integer ordering costs nothing -
    a split simply separates one set of codes from another. One-hot would add
    twenty sparse columns for no gain.
    """
    mapping = {name: index for index, name in enumerate(sorted(set(categories)))}
    return np.array([mapping[c] for c in categories], dtype=np.float64), mapping


def _build_matrix(rows, reference_time: float, sibling_counts: dict[str, int]) -> tuple[np.ndarray, list[str]]:
    categories = [r["category"] or "other" for r in rows]
    codes, _ = _category_codes(categories)
    matrix = []
    for row, code in zip(rows, codes):
        size = max(1, int(row["alloc"] or row["size"] or 1))
        ctime = float(row["ctime"] or 0.0)
        mtime = float(row["mtime"] or 0.0)
        age = max(0.0, (reference_time - ctime) / 86400.0) if ctime else 0.0
        write_idle = max(0.0, (reference_time - mtime) / 86400.0) if mtime else age
        matrix.append([
            math.log10(size),
            math.log1p(age),
            math.log1p(write_idle),
            float(row["depth"] or 0),
            1.0 if is_regenerable(row["category"] or "other") else 0.0,
            _name_entropy(row["name"] or ""),
            float(sibling_counts.get(row["parent"] or "", 1)),
            float(code),
        ])
    return np.asarray(matrix, dtype=np.float64), categories


def _sibling_counts(conn, scan_id: int) -> dict[str, int]:
    rows = conn.execute(
        "SELECT parent, COUNT(*) AS n FROM files WHERE scan_id=? GROUP BY parent",
        (scan_id,),
    ).fetchall()
    return {r["parent"]: int(r["n"]) for r in rows}


def train_and_score(
    conn,
    scan_id: int,
    *,
    horizon_days: int = HORIZON_DAYS,
    atime_confidence: float = 0.75,
    random_state: int = 0,
) -> tuple[dict[int, float], ColdModel]:
    """Return {file_id: probability of staying cold} and a model description."""
    now = now_ts()
    t0 = now - horizon_days * 86400

    if atime_confidence <= 0.0:
        return {}, ColdModel(method="heuristic",
                             note="mount is noatime, so read access is unobservable")

    all_rows = conn.execute(
        "SELECT id, path, name, parent, category, size, alloc, mtime, atime, ctime, "
        "depth, staleness FROM files WHERE scan_id=?",
        (scan_id,),
    ).fetchall()
    if len(all_rows) < MIN_TRAINING_ROWS:
        return {}, ColdModel(method="heuristic",
                             note=f"only {len(all_rows)} files; too few to learn from")

    # Agent-measured accesses override atime for labelling when present.
    measured = {
        r["path"]: r["ts"]
        for r in conn.execute("SELECT path, MAX(ts) AS ts FROM access_events GROUP BY path").fetchall()
    }

    training_rows = []
    labels: list[int] = []
    for row in all_rows:
        ctime = float(row["ctime"] or 0.0)
        mtime = float(row["mtime"] or 0.0)
        # Must have existed at T0. ctime on Linux is inode-change time, not
        # birth time, so a chmod or a restore moves it forward and makes a
        # genuinely old file look new. Where mtime is older, it is the better
        # lower bound: content written two years ago certainly existed 90 days
        # ago. Taking the earlier of the two keeps files a ctime-only test
        # would have discarded - on a freshly restored home directory, that
        # test discards everything and the model never trains.
        stamps = [t for t in (ctime, mtime) if t > 0]
        existed_at = min(stamps) if stamps else 0.0
        if not existed_at or existed_at > t0:
            continue
        # ...and must not have been written during the window, or its features
        # at T0 are unknowable and its label is baked into them.
        if mtime > t0:
            continue
        atime = float(row["atime"] or 0.0)
        touched = max(atime, measured.get(row["path"], 0.0)) > t0
        training_rows.append(row)
        labels.append(0 if touched else 1)   # 1 == stayed cold

    y = np.asarray(labels, dtype=np.int8)
    positives = int(y.sum())
    minority = min(positives, len(y) - positives) / max(1, len(y))

    if len(training_rows) < MIN_TRAINING_ROWS or minority < MIN_MINORITY_FRACTION:
        # Name the binding constraint. Reporting both numbers in one sentence
        # made a row-count refusal read as a class-balance problem, which sent
        # a debugging session after the wrong thing.
        if len(training_rows) < MIN_TRAINING_ROWS:
            reason = (f"only {len(training_rows)} files existed 90 days ago and were not "
                      f"modified since; {MIN_TRAINING_ROWS} are needed to fit")
        else:
            reason = (f"{minority:.1%} of {len(training_rows)} examples are in the minority "
                      f"class - too one-sided to learn from")
        return {}, ColdModel(method="heuristic", trained_on=len(training_rows), note=reason)

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        return {}, ColdModel(method="heuristic", note="scikit-learn not installed")

    siblings = _sibling_counts(conn, scan_id)
    X, _ = _build_matrix(training_rows, t0, siblings)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    model = HistGradientBoostingClassifier(
        max_depth=4, max_iter=150, learning_rate=0.1, random_state=random_state
    )
    model.fit(X_train, y_train)

    try:
        auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    except ValueError:
        auc = 0.5

    if auc < MIN_USEFUL_AUC:
        return {}, ColdModel(
            method="heuristic", auc=auc, trained_on=len(training_rows),
            note=f"model scored AUC {auc:.2f} on held-out files - no better than the rule",
        )

    # Predict for *now*, with features measured at now rather than at T0.
    X_now, _ = _build_matrix(all_rows, now, siblings)
    probabilities = model.predict_proba(X_now)[:, 1]

    importances = _permutation_importance(model, X_test, y_test, random_state)

    # Blend toward the heuristic in proportion to demonstrated skill. AUC 0.60
    # contributes nothing, AUC 0.90 contributes almost everything. A model that
    # barely clears the bar should not be trusted to overrule a rule that has
    # been sanity-checked by a human.
    blend = clamp((auc - MIN_USEFUL_AUC) / (0.90 - MIN_USEFUL_AUC), 0.0, 1.0)

    scores: dict[int, float] = {}
    for row, probability in zip(all_rows, probabilities):
        heuristic = float(row["staleness"] or 0.0) / 100.0
        scores[int(row["id"])] = float(clamp(blend * probability + (1 - blend) * heuristic, 0.0, 1.0))

    return scores, ColdModel(
        method="gradient-boosting",
        auc=auc,
        trained_on=len(training_rows),
        positive_rate=positives / len(y),
        blend=blend,
        importances=importances,
        note=f"labels from a {horizon_days}-day window ending now",
    )


def _permutation_importance(model, X_test: np.ndarray, y_test: np.ndarray,
                            random_state: int) -> dict[str, float]:
    """Permutation importance, not impurity gain.

    Impurity-based importance is biased toward high-cardinality features - it
    would rank `sibling_count` above `log_age_days` purely because it has more
    distinct values to split on. Permutation measures what the model actually
    loses when a column is shuffled, which is the question being asked when the
    dashboard says "driven by size and age".
    """
    try:
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import roc_auc_score  # noqa: F401
    except ImportError:
        return {}
    try:
        result = permutation_importance(
            model, X_test, y_test, n_repeats=5, random_state=random_state, scoring="roc_auc"
        )
    except Exception:
        return {}
    total = float(np.sum(np.clip(result.importances_mean, 0, None))) or 1.0
    return {
        name: round(float(max(0.0, value)) / total, 4)
        for name, value in zip(FEATURES, result.importances_mean)
    }


def apply_to_scan(conn, scan_id: int, atime_confidence: float = 0.75) -> ColdModel:
    """Score every file and persist `cold_score`. Falls back silently to rules."""
    from ..db import transaction

    scores, info = train_and_score(conn, scan_id, atime_confidence=atime_confidence)
    if not scores:
        # Heuristic path: the staleness score already on the row is the answer.
        with transaction(conn):
            conn.execute(
                "UPDATE files SET cold_score = staleness / 100.0 WHERE scan_id=?",
                (scan_id,),
            )
        return info

    with transaction(conn):
        conn.executemany(
            "UPDATE files SET cold_score=? WHERE id=?",
            [(value, key) for key, value in scores.items()],
        )
    return info
