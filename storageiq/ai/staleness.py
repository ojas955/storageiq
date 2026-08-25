"""How dead is this file? A score in [0, 100], and an honest error bar on it.

Two ideas do the work.

**"Old" is category-relative.** One global threshold is the standard mistake:
at 90 days it flags every family photo, and at 900 it never flags the installer
you downloaded once in March. A `.deb` in ~/Downloads is dead weight after a
month; a RAW photo is not dead after three years, it is archived. So each
category carries its own horizon, and the score is progress toward *that*.

**atime on Linux is not what it looks like.** Almost every mount runs
`relatime`, where st_atime is only rewritten when it is already over 24h stale
or older than mtime; flash-conscious setups run `noatime`, where it never moves
at all - and the field still holds a plausible-looking timestamp, which is
exactly why a naive reader trusts it. `linuxfs.Mount.atime_confidence` turns
the mount option into a weight, and the "last used" signal is a blend of atime
and mtime by that weight rather than a pick between them.

When the inotify agent has been running, its access log overrides both. That is
the real fix: a measured access beats an inferred one, and the agent exists
precisely because the kernel stopped recording them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..util import clamp, now_ts

# Days until a file of this category is considered fully stale. These are
# opinions, and the config file can override them - but they are calibrated
# opinions: the ordering follows how expensive it is to be wrong. Getting a
# build artefact wrong costs a rebuild; getting a photo wrong is unrecoverable.
HORIZON_DAYS = {
    "temp": 14,
    "build": 30,
    "log": 30,
    "cache": 30,
    "package": 60,        # installers: used once, kept forever
    "dependency": 90,     # node_modules for a project you stopped touching
    "disk_image": 180,
    "archive": 180,
    "dataset": 270,
    "document": 365,
    "video": 365,
    "code": 545,
    "model": 545,
    "audio": 730,
    "config": 900,
    "image": 900,         # photos are the thing people regret deleting
    "font": 900,
    "other": 365,
    "system": 3650,
    "trash": 7,
}
DEFAULT_HORIZON = 365


@dataclass
class StalenessResult:
    score: float          # 0-100
    idle_days: float
    horizon_days: float
    signal: str           # measured | atime | mtime | blended
    confidence: float     # 0-1, how much to trust `idle_days`


def horizon_for(category: str) -> float:
    return float(HORIZON_DAYS.get(category, DEFAULT_HORIZON))


def last_used(
    atime: float | None,
    mtime: float | None,
    ctime: float | None,
    atime_confidence: float,
    measured_access: float | None = None,
) -> tuple[float, str, float]:
    """Best estimate of when a file was last used, plus the signal and trust.

    Order of preference:

    1. A measured access from the agent's inotify log - ground truth.
    2. A blend of atime and mtime weighted by the mount's atime policy. Blending
       rather than choosing matters under relatime: atime is *usually* right and
       occasionally 24h behind, while mtime is exact but answers a different
       question (written, not read). Taking `max` - the obvious approach, and
       the one the reference implementation for Windows uses - is right for
       "has this been touched" and wrong for "is this cold", because a file
       written once and read daily reads as untouched since the write.
    3. mtime alone under noatime, where atime carries no information.
    """
    m = mtime or 0.0
    a = atime or 0.0
    c = ctime or 0.0

    if measured_access:
        return max(measured_access, m), "measured", 1.0

    if atime_confidence <= 0.0 or a <= 0:
        return max(m, c), "mtime", 0.55
    if atime_confidence >= 0.99:
        return max(a, m), "atime", 1.0

    # Weighted blend, then floored at mtime: a file cannot last have been used
    # before it was last written.
    blended = atime_confidence * a + (1.0 - atime_confidence) * m
    return max(blended, m), "blended", 0.5 + 0.5 * atime_confidence


def score(
    *,
    category: str,
    atime: float | None,
    mtime: float | None,
    ctime: float | None,
    atime_confidence: float = 0.75,
    measured_access: float | None = None,
    reference_time: float | None = None,
) -> StalenessResult:
    """Staleness in [0, 100] against the category's own horizon.

    The curve is `1 - exp(-2.5 * idle/horizon)` rather than a straight ratio.
    Linear scoring makes a file at half its horizon exactly half as urgent as
    one at the horizon, which is not how the risk behaves - most of the signal
    arrives early ("untouched for a quarter of its expected life" is already
    meaningful) and the tail flattens, because there is no useful difference
    between four years unused and five.
    """
    now = reference_time if reference_time is not None else now_ts()
    used_at, signal, confidence = last_used(atime, mtime, ctime, atime_confidence, measured_access)

    idle_days = max(0.0, (now - used_at) / 86400.0) if used_at > 0 else 0.0
    horizon = horizon_for(category)
    raw = 100.0 * (1.0 - math.exp(-2.5 * idle_days / horizon))

    # A file created moments ago cannot be stale, however its timestamps read.
    # Restored backups and rsync copies routinely arrive with a years-old mtime
    # and a ctime of now, and without this they land at 100 on their first scan.
    if ctime:
        age_days = max(0.0, (now - ctime) / 86400.0)
        if age_days < 7:
            raw *= clamp(age_days / 7.0, 0.0, 1.0)

    return StalenessResult(
        score=clamp(raw, 0.0, 100.0),
        idle_days=idle_days,
        horizon_days=horizon,
        signal=signal,
        confidence=confidence,
    )


def measured_access_map(conn, paths: list[str] | None = None) -> dict[str, float]:
    """Latest agent-observed access time per path, if the agent has run."""
    if paths is not None and not paths:
        return {}
    rows = conn.execute(
        "SELECT path, MAX(ts) AS ts FROM access_events GROUP BY path"
    ).fetchall()
    return {r["path"]: r["ts"] for r in rows}


def apply_to_scan(conn, scan_id: int, atime_confidence: float = 0.75) -> dict:
    """Score every file in a scan and write the results back in one pass."""
    from ..db import transaction

    access = measured_access_map(conn)
    rows = conn.execute(
        "SELECT id, path, category, atime, mtime, ctime FROM files WHERE scan_id=?",
        (scan_id,),
    ).fetchall()

    now = now_ts()
    updates: list[tuple] = []
    signals: dict[str, int] = {}
    for r in rows:
        result = score(
            category=r["category"] or "other",
            atime=r["atime"], mtime=r["mtime"], ctime=r["ctime"],
            atime_confidence=atime_confidence,
            measured_access=access.get(r["path"]),
            reference_time=now,
        )
        updates.append((result.score, r["id"]))
        signals[result.signal] = signals.get(result.signal, 0) + 1

    with transaction(conn):
        conn.executemany("UPDATE files SET staleness=? WHERE id=?", updates)
    return {
        "scored": len(updates),
        "signals": signals,
        "atime_confidence": atime_confidence,
        "measured_paths": len(access),
    }
