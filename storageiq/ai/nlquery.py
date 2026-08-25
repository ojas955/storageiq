"""Natural language over the scan: "big videos I haven't watched since last year".

Two layers again, and the same split as the advisor - deterministic first, model
second, model never trusted with anything checkable.

**A regex parser handles the query.** Storage questions have a small, regular
vocabulary: a size comparison, an age, a file type, a folder, a count. Patterns
cover it, they cost nothing, they work with no model installed, and - most
importantly - when the query says "500 MB" the parser has *seen* the string
500 MB rather than inferred it.

**The local model fills what the parser missed.** It is given the same field
schema and its output is validated field by field against allowed values and
ranges. Where both produced a value, the parser wins, because a literal match on
text the user typed beats an inference about it every time.

**The interpretation is always shown.** The user sees "videos, over 500 MB,
unused for 365+ days, in Downloads" above their results. A natural-language
interface that silently guesses wrong is worse than no natural-language
interface, and this is a tool whose next button deletes things.

The filter compiles to a parameterised SQL query. The model never emits SQL,
never sees the schema, and cannot reach a column that is not in the whitelist -
a model-authored WHERE clause against a database of the user's entire filesystem
is not a risk worth taking for the convenience of skipping a translation layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

from ..util import human_bytes

UNITS = {"b": 1, "k": 1024, "kb": 1024, "m": 1024 ** 2, "mb": 1024 ** 2,
         "g": 1024 ** 3, "gb": 1024 ** 3, "t": 1024 ** 4, "tb": 1024 ** 4}

CATEGORY_WORDS = {
    "video": "video", "videos": "video", "movie": "video", "movies": "video", "film": "video",
    "image": "image", "images": "image", "photo": "image", "photos": "image",
    "picture": "image", "pictures": "image", "screenshot": "image", "screenshots": "image",
    "document": "document", "documents": "document", "doc": "document", "docs": "document",
    "pdf": "document", "pdfs": "document", "spreadsheet": "document",
    "audio": "audio", "music": "audio", "song": "audio", "songs": "audio",
    "archive": "archive", "archives": "archive", "zip": "archive", "tarball": "archive",
    "code": "code", "source": "code", "script": "code", "scripts": "code",
    "log": "log", "logs": "log",
    "cache": "cache", "caches": "cache",
    "package": "package", "packages": "package", "installer": "package", "installers": "package",
    "iso": "disk_image", "isos": "disk_image", "vm": "disk_image", "vms": "disk_image",
    "dataset": "dataset", "datasets": "dataset",
    "model": "model", "models": "model", "checkpoint": "model", "weights": "model",
    "build": "build", "artifact": "build", "artifacts": "build",
    "backup": "temp", "backups": "temp", "temp": "temp", "temporary": "temp",
    "dependency": "dependency", "dependencies": "dependency",
}

PERIOD_DAYS = {"day": 1, "days": 1, "week": 7, "weeks": 7, "month": 30.44, "months": 30.44,
               "year": 365.25, "years": 365.25}

SORTS = {"size": "size DESC", "largest": "size DESC", "smallest": "size ASC",
         "oldest": "mtime ASC", "newest": "mtime DESC",
         "stale": "COALESCE(cold_score, staleness/100.0) DESC",
         "reclaim": "size * COALESCE(cold_score, staleness/100.0) DESC"}

MAX_LIMIT = 500

QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "categories": {"type": "array", "items": {"type": "string"}},
        "min_size_bytes": {"type": "integer"},
        "unused_days": {"type": "integer"},
        "path_contains": {"type": "string"},
        "duplicates_only": {"type": "boolean"},
        "sort": {"type": "string"},
        "limit": {"type": "integer"},
    },
}

SYSTEM_PROMPT = (
    "Convert a user's question about their disk into filter fields. Only use "
    "information present in the question. Categories must come from this list: "
    + ", ".join(sorted(set(CATEGORY_WORDS.values())))
    + ". Sizes are in bytes. unused_days is how long a file has gone untouched. "
    "Omit any field the question does not mention."
)


@dataclass
class Filter:
    categories: list[str] = field(default_factory=list)
    min_size_bytes: int | None = None
    max_size_bytes: int | None = None
    unused_days: int | None = None
    path_contains: str = ""
    duplicates_only: bool = False
    near_duplicates_only: bool = False
    sort: str = "size"
    limit: int = 50
    source: str = "rules"          # rules | rules+llm
    understood: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """The plain-English read-back shown above the results."""
        parts = list(self.understood)
        return "; ".join(parts) if parts else "everything, largest first"

    def as_dict(self) -> dict:
        return asdict(self)


def _parse_size(text: str) -> tuple[int | None, int | None]:
    minimum = maximum = None
    for match in re.finditer(
        r"(bigger|larger|greater|more|over|above|>=|>|smaller|less|under|below|<=|<)\s*(?:than\s*)?"
        r"(\d+(?:\.\d+)?)\s*(tb|gb|mb|kb|t|g|m|k|b)\b",
        text,
    ):
        word, number, unit = match.group(1), float(match.group(2)), match.group(3)
        value = int(number * UNITS.get(unit, 1))
        if word in {"bigger", "larger", "greater", "more", "over", "above", ">=", ">"}:
            minimum = value
        else:
            maximum = value
    return minimum, maximum


def _parse_age(text: str) -> int | None:
    # "not opened in a year", "unused for 6 months", "older than 90 days",
    # "untouched since last year"
    match = re.search(r"(\d+)\s*(day|days|week|weeks|month|months|year|years)", text)
    if match:
        return int(round(float(match.group(1)) * PERIOD_DAYS[match.group(2)]))
    if re.search(r"\b(a|one)\s+(year|month|week)\b", text):
        word = re.search(r"\b(a|one)\s+(year|month|week)\b", text).group(2)
        return int(round(PERIOD_DAYS[word]))
    if "last year" in text:
        return 365
    if re.search(r"\b(old|stale|dormant|unused|forgotten|untouched|never used)\b", text):
        return 180          # a soft default when the user says "old" with no number
    return None


def parse(query: str) -> Filter:
    """Deterministic parse. Always runs; never fails."""
    text = " " + query.lower().strip() + " "
    f = Filter()

    for word, category in CATEGORY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            if category not in f.categories:
                f.categories.append(category)
    if f.categories:
        f.understood.append(", ".join(f.categories) + " files")

    minimum, maximum = _parse_size(text)
    if minimum:
        f.min_size_bytes = minimum
        f.understood.append(f"over {human_bytes(minimum)}")
    if maximum:
        f.max_size_bytes = maximum
        f.understood.append(f"under {human_bytes(maximum)}")

    age = _parse_age(text)
    if age:
        f.unused_days = age
        f.understood.append(f"untouched for {age}+ days")

    # "in Downloads", "under ~/Projects", "inside my Videos folder"
    match = re.search(r"\b(?:in|under|inside|within|from)\s+(?:my\s+|the\s+)?"
                      r"([~/]?[\w./-]{2,})", text)
    if match:
        candidate = match.group(1).strip("/. ")
        if candidate and candidate not in CATEGORY_WORDS and len(candidate) > 1:
            f.path_contains = candidate
            f.understood.append(f"path containing '{candidate}'")

    if re.search(r"\bduplicat", text):
        if re.search(r"\b(near|similar|almost|nearly)\b", text):
            f.near_duplicates_only = True
            f.understood.append("near-duplicates only")
        else:
            f.duplicates_only = True
            f.understood.append("exact duplicates only")

    for word, _ in SORTS.items():
        if re.search(rf"\b{word}\b", text):
            f.sort = word
            break

    match = re.search(r"\b(?:top|first|show me)\s+(\d{1,3})\b", text)
    if match:
        f.limit = min(MAX_LIMIT, int(match.group(1)))
        f.understood.append(f"top {f.limit}")
    return f


def enrich_with_llm(query: str, base: Filter, llm) -> Filter:
    """Let a local model fill fields the parser did not find. Validated hard."""
    if llm is None or not llm.available:
        return base
    response = llm.generate_json(
        f"Question: {query}", QUERY_SCHEMA, system=SYSTEM_PROMPT, temperature=0.0
    )
    if not isinstance(response, dict):
        return base

    valid_categories = set(CATEGORY_WORDS.values())
    added: list[str] = []

    # Each field: accepted only if the parser found nothing, the type is right,
    # and the value is inside a sane range.
    if not base.categories:
        categories = [c for c in response.get("categories", [])
                      if isinstance(c, str) and c in valid_categories]
        if categories:
            base.categories = categories
            added.append(", ".join(categories) + " files")

    if base.min_size_bytes is None:
        value = response.get("min_size_bytes")
        if isinstance(value, int) and 0 < value < 1024 ** 5:
            base.min_size_bytes = value
            added.append(f"over {human_bytes(value)}")

    if base.unused_days is None:
        value = response.get("unused_days")
        if isinstance(value, int) and 0 < value <= 3650:
            base.unused_days = value
            added.append(f"untouched for {value}+ days")

    if not base.path_contains:
        value = response.get("path_contains")
        # A path fragment is only accepted if it actually occurs in the question.
        # Otherwise a model that decides "photos" implies "Pictures/" silently
        # filters out every result and the user sees an empty list with no clue why.
        if isinstance(value, str) and 1 < len(value) < 64 and value.lower() in query.lower():
            base.path_contains = value
            added.append(f"path containing '{value}'")

    if added:
        base.source = "rules+llm"
        base.understood.extend(added)
    return base


def compile_sql(f: Filter, scan_id: int) -> tuple[str, list]:
    """Build the parameterised query. Nothing here is string-interpolated."""
    where = ["scan_id = ?"]
    params: list = [scan_id]

    if f.categories:
        where.append("category IN (" + ",".join("?" for _ in f.categories) + ")")
        params.extend(f.categories)
    if f.min_size_bytes:
        where.append("size >= ?")
        params.append(int(f.min_size_bytes))
    if f.max_size_bytes:
        where.append("size <= ?")
        params.append(int(f.max_size_bytes))
    if f.unused_days:
        where.append("(strftime('%s','now') - COALESCE(MAX(atime, mtime), 0)) >= ?")
        params.append(int(f.unused_days) * 86400)
    if f.path_contains:
        where.append("path LIKE ?")
        params.append(f"%{f.path_contains}%")
    if f.duplicates_only:
        where.append("dup_group IS NOT NULL AND dup_keeper = 0")
    if f.near_duplicates_only:
        where.append("near_group IS NOT NULL")

    order = SORTS.get(f.sort, SORTS["size"])
    limit = max(1, min(MAX_LIMIT, int(f.limit)))
    sql = (f"SELECT id, path, name, category, size, mtime, atime, staleness, cold_score, "
           f"dup_group, near_group FROM files WHERE {' AND '.join(where)} "
           f"ORDER BY {order} LIMIT {limit}")
    return sql, params


def run(conn, scan_id: int, query: str, llm=None) -> dict:
    """Answer one natural-language question against a scan."""
    parsed = parse(query)
    if llm is not None:
        parsed = enrich_with_llm(query, parsed, llm)

    sql, params = compile_sql(parsed, scan_id)
    rows = conn.execute(sql, params).fetchall()
    results = [dict(r) for r in rows]
    total = sum(int(r["size"] or 0) for r in results)
    return {
        "query": query,
        "interpretation": parsed.describe(),
        "filter": parsed.as_dict(),
        "source": parsed.source,
        "count": len(results),
        "total_bytes": total,
        "total_human": human_bytes(total),
        "results": results,
    }
