"""Recommendations: computed by rules, optionally rephrased by a local model.

The split is the design, and it is deliberate about which half is allowed to be
wrong.

**The rule engine owns every number.** How many bytes duplicate groups waste,
which categories are safe to remove, what the OS caches hold, how close the
volume is to full - all arithmetic over the scan's own rows, all deterministic,
and it runs whether or not anything else is installed. The tool is fully
functional with nothing beyond the standard library and numpy.

**The model may only rewrite prose, one finding at a time.** It never creates a
finding, drops one, reorders them, assigns priority or touches a figure. That is
not timidity about model quality, it is about what the failure looks like: a
wrong sentence is a bad explanation, while a wrong byte count is a user deleting
the wrong 40 GB. Constraining generation to a JSON schema guarantees the
response parses; it does not guarantee the response is true, so the rewrite goes
through a quality gate:

  * every numeric token in the rewrite must also appear in the source text -
    a model that renders "201.0 MB" as "201.9 MB" is discarded
  * it must not simply echo the finding's title
  * it must be a plausible length, and not empty

A rewrite that fails any of these is dropped in favour of the rule engine's own
sentence, and the response records which layer produced each line.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..core import oscaches
from ..util import human_bytes, pct

GB = 1024 ** 3
MB = 1024 ** 2

PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"advice": {"type": "string"}},
    "required": ["advice"],
}

SYSTEM_PROMPT = (
    "You are a Linux storage assistant. You will be given one finding about a "
    "user's disk. Restate it in at most two sentences of plain English, "
    "addressed to the user. Keep every number exactly as given. Describe only "
    "the situation - do not say what the user should do, do not name files, and "
    "do not mention anything not present in the input."
)

# A rewrite is only attempted for findings that are already a real explanation.
# Below this length the rule engine's text is a curated fragment, and a small
# model handed a fragment fills the gap by inventing context - see polish().
#
# 120 separates the two populations with room on both sides: the curated
# one-liners this must exclude run 45-50 characters ("Downloaded checkpoints.",
# "Re-downloaded on the next build - can be slow."), while the rule engine's
# own two-sentence explanations run around 140.
MIN_BODY_FOR_REWRITE = 120


@dataclass
class Finding:
    key: str
    title: str
    body: str
    bytes: int
    priority: str
    action: str                    # trash | archive | reflink | review | command
    source: str = "rules"
    command: str = ""
    payload: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "key": self.key, "title": self.title, "body": self.body,
            "bytes": self.bytes, "human": human_bytes(self.bytes),
            "priority": self.priority, "action": self.action,
            "source": self.source, "command": self.command, "payload": self.payload,
        }


# --- layer 1: deterministic rules ------------------------------------------

def rule_findings(conn, scan_id: int, *, forecast=None, anomalies=None,
                  cache_findings=None, environment=None) -> list[Finding]:
    """Everything the tool knows, as ranked findings with exact byte figures."""
    scan = conn.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
    if scan is None:
        return []

    findings: list[Finding] = []

    # -- capacity pressure comes first: it changes how urgent everything else is
    total = int(scan["disk_total"] or 0)
    used = int(scan["disk_used"] or 0)
    free = int(scan["disk_free"] or 0)
    if total:
        used_pct = pct(used, total)
        if used_pct >= 95:
            findings.append(Finding(
                key="capacity-critical",
                title=f"Volume is {used_pct:.0f}% full",
                body=(f"Only {human_bytes(free)} remains of {human_bytes(total)}. Below about 5% "
                      f"free, ext4 and btrfs both start fragmenting badly and some desktop "
                      f"sessions fail to start. This is the finding to act on first."),
                bytes=0, priority="critical", action="review",
            ))
        elif used_pct >= 85:
            findings.append(Finding(
                key="capacity-warning",
                title=f"Volume is {used_pct:.0f}% full",
                body=f"{human_bytes(free)} free of {human_bytes(total)}. Worth acting before it gets tight.",
                bytes=0, priority="high", action="review",
            ))

    # -- exact duplicates
    dup = conn.execute(
        "SELECT COUNT(*) AS copies, COALESCE(SUM(size),0) AS wasted, "
        "COUNT(DISTINCT dup_group) AS groups "
        "FROM files WHERE scan_id=? AND dup_group IS NOT NULL AND dup_keeper=0",
        (scan_id,),
    ).fetchone()
    if dup and dup["copies"]:
        examples = conn.execute(
            "SELECT path, size FROM files WHERE scan_id=? AND dup_group IS NOT NULL "
            "AND dup_keeper=0 ORDER BY size DESC LIMIT 5",
            (scan_id,),
        ).fetchall()
        reflink_capable = bool(environment and environment.get("reflink_supported"))
        if reflink_capable:
            body = (f"{dup['copies']} redundant copies across {dup['groups']} groups are holding "
                    f"{human_bytes(dup['wasted'])}. This filesystem supports copy-on-write clones, "
                    f"so the space can be reclaimed without deleting anything: every path keeps "
                    f"working and they share one set of extents.")
            action = "reflink"
        else:
            body = (f"{dup['copies']} redundant copies across {dup['groups']} groups are holding "
                    f"{human_bytes(dup['wasted'])}. One copy of each is kept - the one in the most "
                    f"deliberate location, oldest first.")
            action = "trash"
        findings.append(Finding(
            key="duplicates", title=f"{human_bytes(dup['wasted'])} in duplicate files",
            body=body, bytes=int(dup["wasted"]), priority="high", action=action,
            payload={"groups": dup["groups"], "examples": [dict(e) for e in examples]},
        ))

    # -- OS-level caches, each with the correct reclamation command
    for cache in (cache_findings or []):
        priority = "high" if cache.bytes > 2 * GB else "medium" if cache.bytes > 300 * MB else "low"
        findings.append(Finding(
            key=cache.key, title=f"{cache.title}: {cache.human}",
            body=cache.detail, bytes=cache.bytes, priority=priority,
            action="trash" if cache.actionable else "command",
            command=cache.command,
            payload={"paths": cache.paths, "safety": cache.safety, "owner": cache.owner},
        ))

    # -- cold user data worth archiving, grouped by category so the advice is
    #    actionable ("archive last year's video") rather than a list of 400 paths
    cold = conn.execute(
        "SELECT category, COUNT(*) AS n, SUM(size) AS bytes, AVG(COALESCE(cold_score, staleness/100.0)) AS score "
        "FROM files WHERE scan_id=? AND COALESCE(cold_score, staleness/100.0) >= 0.75 "
        "AND size >= ? AND dup_group IS NULL "
        "GROUP BY category HAVING bytes > ? ORDER BY bytes DESC LIMIT 6",
        (scan_id, 8 * MB, 200 * MB),
    ).fetchall()
    from ..core.categories import compressibility, is_regenerable
    for row in cold:
        category = row["category"] or "other"
        regenerable = is_regenerable(category)
        expected = int(row["bytes"] * (1 - compressibility(category)))
        if regenerable:
            body = (f"{row['n']} {category} files totalling {human_bytes(row['bytes'])} have not been "
                    f"used in a long time, and this category regenerates itself - rebuilding or "
                    f"re-downloading is all it costs to get them back.")
            action = "trash"
        else:
            body = (f"{row['n']} {category} files totalling {human_bytes(row['bytes'])} look dormant "
                    f"({row['score']:.0%} confidence). Compressing them into one archive should "
                    f"recover about {human_bytes(expected)} while keeping every file recoverable.")
            action = "archive"
        findings.append(Finding(
            key=f"cold-{category}", title=f"{human_bytes(row['bytes'])} of dormant {category} files",
            body=body, bytes=int(row["bytes"]),
            priority="high" if row["bytes"] > 5 * GB else "medium",
            action=action, payload={"category": category, "files": row["n"]},
        ))

    # -- near duplicates: surfaced for review, never as a reclaim figure
    near = conn.execute(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT near_group) AS groups, SUM(size) AS bytes "
        "FROM files WHERE scan_id=? AND near_group IS NOT NULL",
        (scan_id,),
    ).fetchone()
    if near and near["groups"]:
        plural = "s" if near["groups"] != 1 else ""
        findings.append(Finding(
            key="near-duplicates",
            title=f"{near['groups']} set{plural} of near-identical files",
            body=(f"{near['n']} files across {near['groups']} set{plural} are visually or textually "
                  f"near-identical - photo bursts, re-encodes, document revisions - holding "
                  f"{human_bytes(near['bytes'] or 0)} between them. These are not byte-identical, "
                  f"so nothing is removed automatically; review them and keep the version you want."),
            bytes=0, priority="medium", action="review",
            payload={"groups": near["groups"], "files": near["n"]},
        ))

    # -- what the forecast implies
    if forecast is not None and getattr(forecast, "already_over", False):
        findings.append(Finding(
            key="forecast",
            title=f"Already past {int(forecast.threshold * 100)}% capacity",
            body=(f"The volume is growing at {human_bytes(forecast.growth_per_month)} per month "
                  f"({forecast.model} model on {forecast.source} history, {forecast.confidence} "
                  f"confidence). There is no deadline left to plan against - the threshold has "
                  f"already been crossed, so this is a reclaim-now situation."),
            bytes=0, priority="critical", action="review",
            payload={"confidence": forecast.confidence},
        ))
    elif forecast is not None and forecast.days_until_full is not None:
        days = int(forecast.days_until_full)
        priority = "critical" if days < 30 else "high" if days < 120 else "medium"
        findings.append(Finding(
            key="forecast",
            title=f"{int(forecast.threshold * 100)}% full in about {days} days",
            body=(f"Growing at {human_bytes(forecast.growth_per_month)} per month "
                  f"({forecast.model} model on {forecast.source} history, {forecast.confidence} "
                  f"confidence). At this rate the volume reaches {int(forecast.threshold * 100)}% "
                  f"on {forecast.full_date}."),
            bytes=0, priority=priority, action="review",
            payload={"days": days, "date": forecast.full_date, "confidence": forecast.confidence},
        ))

    # -- unusual growth months
    for anomaly in (anomalies or [])[:2]:
        findings.append(Finding(
            key=f"anomaly-{anomaly['month']}",
            title=f"Unusual growth in {anomaly['month']}",
            body=(f"{anomaly['human']} arrived during {anomaly['month']}, mostly in "
                  f"{anomaly['top_folder']} and mostly {anomaly['top_category']} files. That is far "
                  f"above the normal month for this disk - worth knowing whether it was intentional."),
            bytes=0, priority="low", action="review", payload=anomaly,
        ))

    # -- single largest files, always useful, always last
    biggest = conn.execute(
        "SELECT path, size, category FROM files WHERE scan_id=? ORDER BY size DESC LIMIT 5",
        (scan_id,),
    ).fetchall()
    if biggest and biggest[0]["size"] > 512 * MB:
        total_top = sum(int(b["size"]) for b in biggest)
        findings.append(Finding(
            key="largest-files",
            title=f"5 largest files hold {human_bytes(total_top)}",
            body=(f"The single largest is {human_bytes(biggest[0]['size'])} "
                  f"({biggest[0]['category']}). Big files are not a problem by themselves, but "
                  f"they are where a decision has the most effect."),
            bytes=0, priority="low", action="review",
            payload={"files": [dict(b) for b in biggest]},
        ))

    findings.sort(key=lambda f: (PRIORITY_ORDER.get(f.priority, 9), -f.bytes))
    return findings


# --- layer 2: the local model rewrites prose, and only prose ---------------

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers_in(text: str) -> set[str]:
    return {match.group().replace(",", "") for match in _NUMBER.finditer(text)}


def passes_quality_gate(original: str, rewrite: str, title: str) -> tuple[bool, str]:
    """Reject a rewrite that drifted. Returns (ok, reason_if_rejected)."""
    candidate = (rewrite or "").strip()
    if len(candidate) < 25:
        return False, "too short"
    if len(candidate) > 600:
        return False, "too long"
    if candidate.lower().startswith(title.lower()[:20]):
        return False, "echoes the title instead of rewriting the explanation"

    invented = _numbers_in(candidate) - _numbers_in(original)
    if invented:
        # The failure this catches in practice is not hallucinated statistics,
        # it is quiet drift: "201.9 MB" where the source said "201.0 MB". A
        # figure that did not come from the scan does not reach the user.
        return False, f"contains figures not in the source: {sorted(invented)[:3]}"
    return True, ""


def eligible_for_rewrite(finding: Finding) -> bool:
    """Whether this finding's text is safe to hand to a model at all.

    Two exclusions, both learned from reading real output rather than reasoned
    about in advance:

    **Findings carrying a command are never rewritten.** Their bodies are
    curated one-liners - "Large on Android projects; regenerated on build." -
    and a 3B model asked to expand a sentence fragment invents the missing
    context. That exact input produced "you have a large file called Large on
    your Android projects", turning an adjective into a filename. Nothing is
    gained by rephrasing a line a human already wrote to be short.

    **Short bodies are never rewritten**, for the same reason at the general
    case: the less context the model has, the more it manufactures.
    """
    return not finding.command and len(finding.body) >= MIN_BODY_FOR_REWRITE


def polish(findings: list[Finding], llm) -> list[Finding]:
    """Ask the local model to restate eligible findings. One at a time.

    One finding per request, deliberately. Given several at once, a small model
    blends them - describing the "unused for a year" finding using the installer
    finding's contents. With one finding in context there is nothing to blend it
    with.

    The prompt no longer includes the finding's action, and the system prompt
    forbids saying what to do. Given "action: trash" alongside a duplicate
    finding, the model wrote "we recommend deleting one copy" for a group of
    four where three are redundant - an instruction that is simply wrong, and
    one the numeric gate cannot see because every figure in it was correct.
    Restating a situation is a task this size of model does reliably;
    reasoning about which copies to remove is not, and it does not need to,
    because the plan already knows.
    """
    if llm is None or not llm.available:
        return findings

    for finding in findings:
        if not eligible_for_rewrite(finding):
            continue
        # The title is withheld from the prompt: given it, the model copies it
        # into the advice field instead of rewriting the explanation.
        prompt = (
            f"Finding about the user's disk:\n{finding.body}\n\n"
            "Restate this for the user in at most two sentences. "
            "Reuse every number exactly. Describe the situation only."
        )
        response = llm.generate_json(prompt, REWRITE_SCHEMA, system=SYSTEM_PROMPT)
        if not response or "advice" not in response:
            continue
        ok, _reason = passes_quality_gate(finding.body, str(response["advice"]), finding.title)
        if ok:
            finding.body = str(response["advice"]).strip()
            finding.source = "llm"
    return findings


# --- persistence -----------------------------------------------------------

def generate(conn, scan_id: int, *, forecast=None, anomalies=None,
             cache_findings=None, environment=None, llm=None,
             use_llm: bool = False) -> list[Finding]:
    """Build, optionally polish, and store the recommendations for a scan."""
    from ..db import transaction

    if cache_findings is None:
        try:
            cache_findings = oscaches.detect()
        except Exception:
            cache_findings = []

    findings = rule_findings(
        conn, scan_id, forecast=forecast, anomalies=anomalies,
        cache_findings=cache_findings, environment=environment,
    )
    if use_llm and llm is not None:
        findings = polish(findings, llm)

    with transaction(conn):
        conn.execute("DELETE FROM recommendations WHERE scan_id=?", (scan_id,))
        conn.executemany(
            "INSERT INTO recommendations (scan_id, rank, key, title, body, bytes, priority, "
            "action, source, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (scan_id, index, f.key, f.title, f.body, f.bytes, f.priority,
                 f.action, f.source, json.dumps({**f.payload, "command": f.command}))
                for index, f in enumerate(findings)
            ],
        )
    return findings


def load(conn, scan_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM recommendations WHERE scan_id=? ORDER BY rank", (scan_id,)
    ).fetchall()
    out = []
    for r in rows:
        payload = json.loads(r["payload"] or "{}")
        out.append({
            "key": r["key"], "title": r["title"], "body": r["body"],
            "bytes": r["bytes"], "human": human_bytes(r["bytes"]),
            "priority": r["priority"], "action": r["action"], "source": r["source"],
            "command": payload.pop("command", ""), "payload": payload,
        })
    return out
