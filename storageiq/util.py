"""Small helpers shared across layers. No project imports - keep it a leaf."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone

KB = 1024
MB = 1024 ** 2
GB = 1024 ** 3
TB = 1024 ** 4


def human_bytes(n: float) -> str:
    """Format a byte count the way `du -h` would, but with one decimal.

    Negative values are kept signed because the forecast and simulation code
    reports deltas ("-2.4 GB") and swallowing the sign there would invert the
    meaning of the number on screen.
    """
    sign = "-" if n < 0 else ""
    n = abs(float(n))
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if n < 1024 or unit == "PB":
            if unit == "B":
                return f"{sign}{int(n)} B"
            return f"{sign}{n:.1f} {unit}"
        n /= 1024
    return f"{sign}{n:.1f} PB"


def human_duration(days: float | None) -> str:
    """Turn a number of days into something a human reads at a glance."""
    if days is None or (isinstance(days, float) and math.isnan(days)):
        return "unknown"
    if days < 0:
        return "already past"
    if days < 1:
        return "today"
    if days < 60:
        return f"{int(round(days))} days"
    if days < 730:
        return f"{days / 30.44:.1f} months"
    return f"{days / 365.25:.1f} years"


def now_ts() -> float:
    """Wall-clock seconds. Wrapped so tests can monkeypatch a single symbol."""
    return time.time()


def to_iso(ts: float | None) -> str | None:
    """Epoch seconds -> ISO-8601 UTC string, tolerating garbage timestamps.

    Filesystems do hand out nonsense here: a corrupted inode, a file restored
    from an archive with a year-2262 mtime, or a 0 birthtime on a filesystem
    that does not record one. Returning None beats raising three layers up in
    the middle of a scan.
    """
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def days_between(newer: float, older: float) -> float:
    """Whole and fractional days between two epoch timestamps, floored at 0."""
    return max(0.0, (newer - older) / 86400.0)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b else default


def pct(part: float, whole: float) -> float:
    """Percentage, guarded against a zero denominator (an empty scan)."""
    return 100.0 * safe_div(float(part), float(whole), 0.0)
