"""Storage growth forecasting, and the deadline it implies.

**The cold-start problem.** The obvious design trends a series of capacity
snapshots. It also means the first run of the tool has exactly one data point
and nothing to say, which is the run where the user decides whether the tool is
worth keeping. So there are two history sources:

1. **Measured snapshots** - real statvfs readings from prior scans and from the
   systemd agent. Preferred as soon as four distinct days exist, because they
   record the volume as it actually was, including everything this tool never
   scanned.
2. **Reconstructed history** - recovered from a *single* scan. A file created on
   2025-03-04 has been occupying its bytes from that day onward, so sorting the
   scan by creation time and taking a running total yields a genuine growth
   curve from one walk.

Reconstruction gets the *shape* right and the *level* wrong: it can only see
files that still exist, so it under-counts churn, and it only covers the tree
that was scanned rather than the whole volume. It is therefore anchored - the
curve is offset so its final point equals the measured `disk_used`, which keeps
the slope from the reconstruction and the position from statvfs.

**Model selection is a backtest, not a fit statistic.** Comparing R² on the
data the models were fitted to always rewards the more flexible model; a
quadratic can only explain more variance than a line. So the series is split
with the last portion held out, each candidate is fitted on the earlier part
and scored on the part it never saw. That is the only comparison that answers
the question being asked, which is not "which curve hugs the past" but "which
curve would have predicted the last two months".

The quadratic additionally has to be still increasing at the end of the window.
Without that guard, a series that flattens slightly extrapolates downward, and
the tool cheerfully reports a disk that will empty itself by Christmas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..util import human_bytes, now_ts

MIN_SNAPSHOT_DAYS = 4        # below this, a "trend" is two points and a hope
FULL_THRESHOLD = 0.90
MAX_REPORTED_DAYS = 3650     # display cap: past ten years, say "beyond forecast"
BUCKET_DAYS = 7


@dataclass
class Series:
    days: np.ndarray         # days since the first observation
    used: np.ndarray         # bytes
    source: str              # snapshots | reconstructed | insufficient
    start_ts: float
    note: str = ""

    def __len__(self) -> int:
        return int(self.days.size)


@dataclass
class Model:
    kind: str                # linear | quadratic | damped
    coefficients: np.ndarray
    backtest_mae: float
    residual_std: float
    r2: float
    slope_per_day: float

    def predict(self, days: np.ndarray | float) -> np.ndarray:
        d = np.atleast_1d(np.asarray(days, dtype=np.float64))
        if self.kind == "quadratic":
            return self.coefficients[0] * d ** 2 + self.coefficients[1] * d + self.coefficients[2]
        if self.kind == "damped":
            # Growth that decelerates: level + rate * log1p(days). Fits the very
            # common "filled up fast, then settled" pattern that a line
            # over-projects and a quadratic turns into a downward parabola.
            return self.coefficients[0] * np.log1p(np.maximum(d, 0.0)) + self.coefficients[1]
        return self.coefficients[0] * d + self.coefficients[1]


@dataclass
class Forecast:
    model: str
    source: str
    current_used: int
    capacity: int
    threshold: float
    days_until_full: float | None        # display value, capped
    raw_days_until_full: float | None    # uncapped; deltas must use this one
    full_date: str | None
    growth_per_day: int
    growth_per_month: int
    confidence: str
    already_over: bool = False
    points: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    note: str = ""

    def summary(self) -> str:
        if self.already_over:
            # "0 days until 90% full" is technically true and reads as a
            # countdown that just expired, when the actual situation is that the
            # threshold was passed some time ago. Different state, different
            # sentence - there is no deadline left to report.
            over = self.current_used - int(self.capacity * self.threshold)
            return (f"already past {int(self.threshold * 100)}% by {human_bytes(over)}; "
                    f"growing {human_bytes(self.growth_per_month)}/month")
        if self.days_until_full is None:
            return f"growing {human_bytes(self.growth_per_month)}/month; no capacity date in range"
        return (f"{human_bytes(self.growth_per_month)}/month - "
                f"{int(self.days_until_full)} days until {int(self.threshold * 100)}% full")


# --- history ---------------------------------------------------------------

def snapshot_series(conn, mountpoint: str) -> Series | None:
    """Measured capacity readings, collapsed to one per day."""
    rows = conn.execute(
        "SELECT ts, used FROM snapshots WHERE mountpoint=? ORDER BY ts",
        (mountpoint,),
    ).fetchall()
    if not rows:
        return None

    by_day: dict[int, tuple[float, float]] = {}
    for r in rows:
        # Last reading of each day wins: several scans in one afternoon are one
        # day of trend data, not three.
        by_day[int(r["ts"] // 86400)] = (float(r["ts"]), float(r["used"]))
    if len(by_day) < MIN_SNAPSHOT_DAYS:
        return None

    ordered = [by_day[k] for k in sorted(by_day)]
    start = ordered[0][0]
    return Series(
        days=np.array([(ts - start) / 86400.0 for ts, _ in ordered]),
        used=np.array([used for _, used in ordered]),
        source="snapshots",
        start_ts=start,
        note=f"{len(ordered)} measured readings",
    )


def reconstructed_series(conn, scan_id: int, anchor_used: int | None = None) -> Series | None:
    """Growth curve recovered from one scan's creation timestamps.

    Bucketed weekly. Daily buckets on a home directory are dominated by the
    day-of-week pattern of when someone downloads things, and the regression
    then fits noise it cannot possibly extrapolate.
    """
    rows = conn.execute(
        "SELECT ctime, mtime, alloc, size FROM files "
        "WHERE scan_id=? AND (ctime IS NOT NULL OR mtime IS NOT NULL)",
        (scan_id,),
    ).fetchall()
    if len(rows) < 30:
        return None

    now = now_ts()
    events: list[tuple[float, int]] = []
    for r in rows:
        # ctime on Linux is inode-change time, not birth time - a chmod moves
        # it. It is still the best available lower bound on when the bytes
        # arrived, but where mtime is *older* than ctime, mtime is the better
        # estimate of when the content appeared.
        ctime = float(r["ctime"] or 0.0)
        mtime = float(r["mtime"] or 0.0)
        origin = min(t for t in (ctime, mtime) if t > 0) if (ctime or mtime) else 0.0
        if origin <= 0 or origin > now:
            continue
        events.append((origin, int(r["alloc"] or r["size"] or 0)))

    if len(events) < 30:
        return None
    events.sort()

    start = events[0][0]
    span_days = (now - start) / 86400.0
    if span_days < 14:
        return None

    bucket_count = max(4, int(span_days / BUCKET_DAYS) + 1)
    totals = np.zeros(bucket_count)
    for ts, nbytes in events:
        index = min(bucket_count - 1, int((ts - start) / 86400.0 / BUCKET_DAYS))
        totals[index] += nbytes
    cumulative = np.cumsum(totals)
    days = np.arange(bucket_count, dtype=np.float64) * BUCKET_DAYS

    note = "reconstructed from file timestamps"
    if anchor_used is not None and cumulative[-1] > 0:
        # Keep the slope, take the level from statvfs. The scanned tree is a
        # subset of the volume, so the reconstruction's absolute values are not
        # disk occupancy - but its shape is real.
        cumulative = cumulative + (anchor_used - cumulative[-1])
        note += ", level anchored to measured disk usage"

    return Series(days=days, used=cumulative, source="reconstructed",
                  start_ts=start, note=note)


def build_series(conn, scan_id: int, mountpoint: str, anchor_used: int | None = None) -> Series:
    measured = snapshot_series(conn, mountpoint)
    if measured is not None:
        return measured
    rebuilt = reconstructed_series(conn, scan_id, anchor_used)
    if rebuilt is not None:
        return rebuilt
    return Series(days=np.zeros(0), used=np.zeros(0), source="insufficient",
                  start_ts=now_ts(), note="not enough history to forecast")


# --- fitting ---------------------------------------------------------------

def _fit_linear(d: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.polyfit(d, y, 1)


def _fit_quadratic(d: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.polyfit(d, y, 2)


def _fit_damped(d: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.polyfit(np.log1p(np.maximum(d, 0.0)), y, 1)


def _evaluate(kind: str, coefficients: np.ndarray, d: np.ndarray, y: np.ndarray) -> np.ndarray:
    model = Model(kind, coefficients, 0.0, 0.0, 0.0, 0.0)
    return model.predict(d)


def fit(series: Series) -> Model | None:
    """Choose a model by holding out the tail of the series and scoring on it."""
    n = len(series)
    if n < 3:
        return None
    d, y = series.days, series.used

    candidates: list[tuple[str, np.ndarray]] = [("linear", _fit_linear(d, y))]
    if n >= 6:
        candidates.append(("damped", _fit_damped(d, y)))
    if n >= 8:
        candidates.append(("quadratic", _fit_quadratic(d, y)))

    holdout = max(2, int(round(n * 0.25))) if n >= 8 else 0
    scored: list[tuple[float, str, np.ndarray]] = []

    for kind, _ in candidates:
        if holdout:
            train_d, train_y = d[:-holdout], y[:-holdout]
            test_d, test_y = d[-holdout:], y[-holdout:]
            try:
                coefficients = {"linear": _fit_linear, "quadratic": _fit_quadratic,
                                "damped": _fit_damped}[kind](train_d, train_y)
            except (np.linalg.LinAlgError, ValueError):
                continue
            mae = float(np.mean(np.abs(_evaluate(kind, coefficients, test_d, test_y) - test_y)))
        else:
            mae = float("inf")

        # Refit on everything once selected - the backtest decides *which*
        # model, not what its final coefficients are. Throwing away the most
        # recent quarter of the data in the shipped model would be perverse.
        try:
            final = {"linear": _fit_linear, "quadratic": _fit_quadratic,
                     "damped": _fit_damped}[kind](d, y)
        except (np.linalg.LinAlgError, ValueError):
            continue

        if kind == "quadratic":
            # Must still be rising at the end of the observed window, or the
            # extrapolation curves down and predicts a self-emptying disk.
            derivative = 2 * final[0] * d[-1] + final[1]
            if derivative <= 0:
                continue
        scored.append((mae, kind, final))

    if not scored:
        return None

    if holdout:
        scored.sort(key=lambda item: item[0])
        best_mae, kind, coefficients = scored[0]
        # A tie-break toward the simpler model: only prefer a curve if it beats
        # the line by more than 5%, since a marginally better backtest is not
        # evidence of a real acceleration.
        linear = next((s for s in scored if s[1] == "linear"), None)
        if linear is not None and kind != "linear" and best_mae > linear[0] * 0.95:
            best_mae, kind, coefficients = linear
    else:
        best_mae, kind, coefficients = scored[0]

    predicted = _evaluate(kind, coefficients, d, y)
    residuals = y - predicted
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    step = max(1.0, float(d[-1] - d[-2])) if len(d) > 1 else 1.0
    slope = float((_evaluate(kind, coefficients, np.array([d[-1] + step]), y)[0] - predicted[-1]) / step)

    return Model(
        kind=kind,
        coefficients=coefficients,
        backtest_mae=best_mae if math.isfinite(best_mae) else 0.0,
        residual_std=float(np.std(residuals)),
        r2=r2,
        slope_per_day=slope,
    )


# --- projection ------------------------------------------------------------

def _days_to_target(model: Model, series: Series, target: float) -> float | None:
    """First day at which the projection crosses `target` bytes.

    Solved by stepping rather than algebraically: it works identically for all
    three model shapes, and it naturally returns None for a curve that never
    gets there instead of handing back a complex root.
    """
    last_day = float(series.days[-1])
    if model.predict(np.array([last_day]))[0] >= target:
        return 0.0
    day = last_day
    step = 1.0
    while day - last_day < MAX_REPORTED_DAYS * 2:
        day += step
        if model.predict(np.array([day]))[0] >= target:
            # Bisect back into the last step for a smooth answer.
            lo, hi = day - step, day
            for _ in range(24):
                mid = (lo + hi) / 2
                if model.predict(np.array([mid]))[0] >= target:
                    hi = mid
                else:
                    lo = mid
            return hi - last_day
        if day - last_day > 400:
            step = 7.0    # past a year, weekly resolution is plenty
    return None


def project(
    series: Series,
    model: Model | None,
    *,
    capacity: int,
    current_used: int,
    threshold: float = FULL_THRESHOLD,
    horizon_days: int = 365,
    freed_bytes: int = 0,
) -> Forecast:
    """Turn a fitted model into dates, bands and a capacity deadline.

    `freed_bytes` shifts the *level* of the curve, not its slope: deleting
    files today does not change how fast new ones arrive tomorrow. That
    assumption is the whole simulation, and stating it is more useful than
    hiding it behind a second regression that would only pretend to know.
    """
    now = now_ts()
    if model is None or len(series) == 0:
        return Forecast(
            model="none", source=series.source, current_used=current_used,
            capacity=capacity, threshold=threshold, days_until_full=None,
            raw_days_until_full=None, full_date=None, growth_per_day=0,
            growth_per_month=0, confidence="none",
            note=series.note or "not enough history to forecast",
        )

    last_day = float(series.days[-1])
    target = capacity * threshold + freed_bytes
    already_over = bool(capacity and current_used >= capacity * threshold and freed_bytes == 0)

    raw_days = _days_to_target(model, series, target)
    capped = min(raw_days, MAX_REPORTED_DAYS) if raw_days is not None else None
    full_date = None
    if raw_days is not None and raw_days <= MAX_REPORTED_DAYS:
        import datetime
        full_date = (datetime.datetime.fromtimestamp(now)
                     + datetime.timedelta(days=raw_days)).strftime("%Y-%m-%d")

    # Confidence band. The residual standard deviation widens with the square
    # root of the horizon, which is the correct shape for a random-walk error
    # term and an honest admission that a 12-month projection is not as good as
    # a 2-week one.
    points: list[dict] = []
    import datetime
    for offset in range(0, horizon_days + 1, max(1, horizon_days // 60)):
        day = last_day + offset
        value = float(model.predict(np.array([day]))[0]) - freed_bytes
        spread = model.residual_std * math.sqrt(1.0 + offset / max(1.0, last_day / 4))
        points.append({
            "date": (datetime.datetime.fromtimestamp(now)
                     + datetime.timedelta(days=offset)).strftime("%Y-%m-%d"),
            "day_offset": offset,
            "projected": max(0.0, value),
            "low": max(0.0, value - 1.96 * spread),
            "high": max(0.0, value + 1.96 * spread),
        })

    history = [
        {"date": datetime.datetime.fromtimestamp(series.start_ts + day * 86400).strftime("%Y-%m-%d"),
         "used": float(used)}
        for day, used in zip(series.days.tolist(), series.used.tolist())
    ]

    if series.source == "snapshots" and len(series) >= 14:
        confidence = "high"
    elif series.source == "snapshots":
        confidence = "medium"
    else:
        confidence = "low"

    return Forecast(
        model=model.kind,
        source=series.source,
        current_used=current_used,
        capacity=capacity,
        threshold=threshold,
        days_until_full=capped,
        raw_days_until_full=raw_days,
        full_date=full_date,
        growth_per_day=int(model.slope_per_day),
        growth_per_month=int(model.slope_per_day * 30.44),
        confidence=confidence,
        already_over=already_over,
        points=points,
        history=history,
        note=series.note,
    )


def simulate_cleanup(
    series: Series,
    model: Model | None,
    *,
    capacity: int,
    current_used: int,
    freed_bytes: int,
    threshold: float = FULL_THRESHOLD,
) -> dict:
    """How many days a given cleanup buys before the volume hits `threshold`.

    The subtraction uses the *uncapped* figures. Both sides commonly sit past
    the ten-year display ceiling on a large, slowly-filling disk, and
    subtracting two capped values there reports "0 days gained" for a cleanup
    that genuinely moved the deadline by months.
    """
    before = project(series, model, capacity=capacity, current_used=current_used,
                     threshold=threshold, horizon_days=1)
    after = project(series, model, capacity=capacity, current_used=current_used,
                    threshold=threshold, horizon_days=1, freed_bytes=freed_bytes)

    gained: float | None
    if before.raw_days_until_full is None and after.raw_days_until_full is None:
        gained = None
    elif before.raw_days_until_full is None:
        gained = None
    elif after.raw_days_until_full is None:
        gained = float(MAX_REPORTED_DAYS)
    else:
        gained = after.raw_days_until_full - before.raw_days_until_full

    return {
        "freed_bytes": freed_bytes,
        "freed_human": human_bytes(freed_bytes),
        "days_before": before.days_until_full,
        "days_after": after.days_until_full,
        "days_gained": gained,
        "date_before": before.full_date,
        "date_after": after.full_date,
        "confidence": before.confidence,
    }
