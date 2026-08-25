"""SQLite storage layer - stdlib `sqlite3`, no ORM.

Two reasons for going without an ORM. First, the scan writes tens of thousands
of rows in one pass and reads them back as whole columns for numpy; an ORM adds
object materialisation to both ends of that and buys nothing, since the schema
never leaves this file. Second, the database is a user-inspectable artefact -
`sqlite3 ~/.local/state/storageiq/state.db 'select * from files limit 5'` is a
supported way to audit what the tool thinks about your disk, and that only
stays true if the schema is plain SQL.

Concurrency: the agent (a systemd timer) and an interactive scan can run at the
same time, so the connection opens in WAL mode with a busy timeout. WAL lets
the dashboard read while a scan writes, which is exactly the overlap we have.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

SCHEMA_VERSION = 1

SCHEMA = """
-- One row per scan run. `phase`/`progress` are updated live so the dashboard
-- can show a progress bar without a second channel.
CREATE TABLE IF NOT EXISTS scans (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    root            TEXT    NOT NULL,
    host            TEXT,
    started_at      REAL    NOT NULL,
    finished_at     REAL,
    status          TEXT    NOT NULL DEFAULT 'running',  -- running|done|error|cancelled
    phase           TEXT    DEFAULT 'starting',
    progress        REAL    DEFAULT 0.0,
    file_count      INTEGER DEFAULT 0,
    dir_count       INTEGER DEFAULT 0,
    total_bytes     INTEGER DEFAULT 0,
    apparent_bytes  INTEGER DEFAULT 0,   -- sum of st_size
    allocated_bytes INTEGER DEFAULT 0,   -- sum of st_blocks*512: the truth on
                                         -- sparse files, compressed btrfs and
                                         -- anything already reflinked
    disk_total      INTEGER DEFAULT 0,
    disk_used       INTEGER DEFAULT 0,
    disk_free       INTEGER DEFAULT 0,
    mountpoint      TEXT,
    fs_type         TEXT,
    device          TEXT,
    error           TEXT,
    options         TEXT                 -- JSON blob of the options used
);

-- One row per regular file seen. This is the widest table by far; every
-- analytic in `storageiq.ai` is a query over it.
CREATE TABLE IF NOT EXISTS files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id     INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    path        TEXT    NOT NULL,
    parent      TEXT    NOT NULL,
    name        TEXT    NOT NULL,
    ext         TEXT,
    category    TEXT,
    size        INTEGER NOT NULL,
    alloc       INTEGER NOT NULL DEFAULT 0,  -- st_blocks * 512
    mtime       REAL,
    atime       REAL,
    ctime       REAL,
    inode       INTEGER,
    dev         INTEGER,
    nlink       INTEGER DEFAULT 1,
    mode        INTEGER,
    uid         INTEGER,
    depth       INTEGER DEFAULT 0,
    top_dir     TEXT,                        -- first path component under root
    quick_hash  TEXT,                        -- head+tail digest (stage 2)
    full_hash   TEXT,                        -- whole-file digest (stage 3)
    dup_group   TEXT,                        -- full_hash of its duplicate set
    dup_keeper  INTEGER DEFAULT 0,           -- 1 = the copy we keep
    near_group  TEXT,                        -- perceptual/simhash cluster id
    staleness   REAL DEFAULT 0.0,            -- 0-100, see ai.staleness
    cold_score  REAL,                        -- P(not touched in horizon), ai.coldpredict
    cluster     INTEGER,                     -- KMeans behaviour profile
    reclaim     INTEGER DEFAULT 0            -- bytes recoverable if acted on
);

-- Capacity readings over time. Written by every scan and, more importantly,
-- by the agent timer - which is what turns forecasting from "extrapolate one
-- reconstructed curve" into "trend a real series".
CREATE TABLE IF NOT EXISTS snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    host        TEXT,
    mountpoint  TEXT    NOT NULL,
    ts          REAL    NOT NULL,
    total       INTEGER NOT NULL,
    used        INTEGER NOT NULL,
    free        INTEGER NOT NULL,
    source      TEXT    DEFAULT 'scan'       -- scan|agent
);

-- Real access telemetry from the inotify agent. Exists because Linux mounts
-- default to `relatime`, so st_atime is only refreshed once a day at best and
-- is worthless as a "recently used" signal on its own.
CREATE TABLE IF NOT EXISTS access_events (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    path   TEXT NOT NULL,
    ts     REAL NOT NULL,
    kind   TEXT NOT NULL                     -- open|modify|attrib
);

-- Undo journal. Every destructive action is written here BEFORE it happens
-- and updated after, so a crash mid-batch leaves a record to reconcile from.
CREATE TABLE IF NOT EXISTS actions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id    TEXT    NOT NULL,
    ts          REAL    NOT NULL,
    kind        TEXT    NOT NULL,            -- trash|archive|reflink|delete
    src         TEXT    NOT NULL,
    dst         TEXT,
    size        INTEGER DEFAULT 0,
    reclaimed   INTEGER DEFAULT 0,
    status      TEXT    NOT NULL,            -- planned|done|failed|undone
    error       TEXT,
    meta        TEXT
);

CREATE TABLE IF NOT EXISTS batches (
    id          TEXT PRIMARY KEY,
    created_at  REAL NOT NULL,
    kind        TEXT NOT NULL,
    note        TEXT,
    state       TEXT NOT NULL DEFAULT 'open', -- open|committed|undone
    file_count  INTEGER DEFAULT 0,
    bytes       INTEGER DEFAULT 0,
    reclaimed   INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS recommendations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id     INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    rank        INTEGER NOT NULL,
    key         TEXT    NOT NULL,            -- stable id, e.g. 'duplicates'
    title       TEXT    NOT NULL,
    body        TEXT    NOT NULL,
    bytes       INTEGER DEFAULT 0,
    priority    TEXT    DEFAULT 'medium',
    action      TEXT,                        -- trash|archive|reflink|review
    source      TEXT    DEFAULT 'rules',     -- rules|llm
    payload     TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_files_scan       ON files(scan_id);
CREATE INDEX IF NOT EXISTS idx_files_size       ON files(scan_id, size DESC);
CREATE INDEX IF NOT EXISTS idx_files_dupgroup   ON files(scan_id, dup_group);
CREATE INDEX IF NOT EXISTS idx_files_category   ON files(scan_id, category);
CREATE INDEX IF NOT EXISTS idx_files_path       ON files(scan_id, path);
CREATE INDEX IF NOT EXISTS idx_snapshots_mount  ON snapshots(mountpoint, ts);
CREATE INDEX IF NOT EXISTS idx_access_path      ON access_events(path, ts);
CREATE INDEX IF NOT EXISTS idx_actions_batch    ON actions(batch_id);
CREATE INDEX IF NOT EXISTS idx_recs_scan        ON recommendations(scan_id, rank);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the state database with sane pragmas."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")       # concurrent agent + dashboard
    conn.execute("PRAGMA synchronous=NORMAL")     # WAL makes full fsync overkill
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(SCHEMA_VERSION),),
    )
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Explicit transaction. `isolation_level=None` means we drive BEGIN here.

    Bulk inserts outside a transaction commit per statement, which turned a
    60k-file scan's write phase from seconds into minutes on a spinning disk.
    """
    conn.execute("BEGIN")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def insert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> int:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values()))
    return int(cur.lastrowid or 0)


def insert_many(conn: sqlite3.Connection, table: str, cols: Sequence[str],
                rows: Iterable[Sequence[Any]]) -> None:
    marks = ", ".join("?" for _ in cols)
    conn.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({marks})", rows)


def update(conn: sqlite3.Connection, table: str, row_id: int, **values: Any) -> None:
    if not values:
        return
    sets = ", ".join(f"{k}=?" for k in values)
    conn.execute(f"UPDATE {table} SET {sets} WHERE id=?", (*values.values(), row_id))


def fetchall(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    return conn.execute(sql, tuple(params)).fetchall()


def fetchone(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
    return conn.execute(sql, tuple(params)).fetchone()


def scalar(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = (), default: Any = 0) -> Any:
    row = conn.execute(sql, tuple(params)).fetchone()
    if row is None or row[0] is None:
        return default
    return row[0]


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any]:
    return dict(row) if row is not None else {}


def json_col(value: str | None, default: Any = None) -> Any:
    """Decode a JSON text column, tolerating NULL and hand-edited garbage."""
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default
