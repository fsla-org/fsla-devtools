"""THE ROUTER'S DATABASE: one SQLite file in the router's state directory (`router.db`, `path`), in WAL mode, every
writer holding a write for one statement or one short transaction under a short busy timeout (`BUSY_SECS`), so the
processes that write it never wait long on each other.

Its tables (`SCHEMA`):

- `steps`: THE STEPS' HISTORY, append-only, a row a finished attempt the placer heard end -- what the step is (Bazel's
  `RequestMetadata`, which the fork forwards: its mnemonic, its target's label, its configuration's id), its command's
  digest, its program, its executor, its seconds on its worker (`secs`, the estimates' sample), its command's own and its
  staging's seconds, its memory need, its outcome, whether its box's end cut it (`cut`: a bound, never a sample) and when.
  The router's placer is its one writer (`placement.History`).
- `estimates`: REBUILT from `steps` (SQLite has no materialized view) by the placer's upkeep thread (`rebuild`): one row
  a (level, key, executor) with its median and its count over the recent window (`WINDOW_SECS`), and a `cut` row a step
  with the longest of its cut runs. The levels (`LEVELS`), most specific first: the command's digest, the target and its
  mnemonic, the mnemonic, the program. The placer loads it into memory after each rebuild (`load`); a placement never
  queries the database.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

#: the database's file in the router's state directory
NAME = "router.db"
#: how long a writer waits for another's write before it fails: every write is one statement or a short transaction
BUSY_SECS = 2.0
#: THE ESTIMATES' LEVELS, most specific first: a step's expected run on an executor is that of the first level with
#: `MIN_SAMPLES` recent runs there (`placement.History`)
DIGEST, TARGET, MNEMONIC, PROGRAM = "digest", "target", "mnemonic", "program"
LEVELS = (DIGEST, TARGET, MNEMONIC, PROGRAM)
#: a level's key of a cut run's bound (its step's longest run its box's end killed), executor `ANY`
CUT = "cut"
ANY = "*"
#: THE RECENT WINDOW the estimates are taken over, and the samples a level needs in it on one executor
WINDOW_SECS = 3 * 86400
MIN_SAMPLES = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    mnemonic TEXT,
    target TEXT,
    configuration TEXT,
    command_digest TEXT NOT NULL,
    program TEXT NOT NULL DEFAULT '',
    executor TEXT NOT NULL,
    cpu INTEGER NOT NULL DEFAULT 0,
    secs REAL NOT NULL,
    command_s REAL,
    staging_s REAL,
    memory_mb INTEGER,
    outcome TEXT NOT NULL,
    cut INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS steps_at ON steps (at);
CREATE TABLE IF NOT EXISTS estimates (
    level TEXT NOT NULL,
    key TEXT NOT NULL,
    executor TEXT NOT NULL,
    secs REAL NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (level, key, executor)
);
"""

#: THE REBUILD: each level's key of every recent whole run (a result or a timeout, not cut), its executor's median by the
#: middle row (or the two middle rows' mean) of each group, ranked by window functions; and each step's cut bound
REBUILD = f"""
DELETE FROM estimates;
INSERT INTO estimates (level, key, executor, secs, n)
WITH recent AS (
    SELECT * FROM steps WHERE at >= :since AND cut = 0 AND outcome IN ('result', 'timeout')
), keyed AS (
    SELECT '{DIGEST}' AS level, command_digest AS key, executor, secs FROM recent WHERE command_digest != ''
    UNION ALL
    SELECT '{TARGET}', target || ' ' || mnemonic, executor, secs FROM recent
        WHERE target IS NOT NULL AND mnemonic IS NOT NULL
    UNION ALL
    SELECT '{MNEMONIC}', mnemonic, executor, secs FROM recent WHERE mnemonic IS NOT NULL
    UNION ALL
    SELECT '{PROGRAM}', program, executor, secs FROM recent WHERE program != ''
), ranked AS (
    SELECT level, key, executor, secs,
           ROW_NUMBER() OVER (PARTITION BY level, key, executor ORDER BY secs) AS rn,
           COUNT(*) OVER (PARTITION BY level, key, executor) AS n
    FROM keyed
)
SELECT level, key, executor, AVG(secs), MAX(n) FROM ranked WHERE rn IN ((n + 1) / 2, (n + 2) / 2)
    GROUP BY level, key, executor
UNION ALL
SELECT '{CUT}', command_digest, '{ANY}', MAX(secs), COUNT(*) FROM steps
    WHERE at >= :since AND cut = 1 AND command_digest != '' GROUP BY command_digest;
"""


def path(folder: Path) -> Path:
    """The router's database in its state directory `folder`."""
    return Path(folder) / NAME


def connect(folder: Path) -> sqlite3.Connection:
    """A connection to the router's database in `folder`, its tables made where they are not: WAL mode, a busy timeout
    of `BUSY_SECS`, autocommit (each statement its own write unless a `with` block holds a transaction)."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path(folder)), timeout=BUSY_SECS, isolation_level=None, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute(f"PRAGMA busy_timeout={int(BUSY_SECS * 1000)}")
    db.executescript(SCHEMA)
    return db


#: the columns of a step's row, in `insert_steps`'s order
STEP_COLUMNS = ("at", "mnemonic", "target", "configuration", "command_digest", "program", "executor", "cpu", "secs",
                "command_s", "staging_s", "memory_mb", "outcome", "cut")


#: a step's columns that are never NULL, and their value where a row names none
DEFAULTS = {"program": "", "cpu": 0, "cut": 0}


def insert_steps(db: sqlite3.Connection, rows: list[dict]) -> None:
    """Append finished steps (each a dict of `STEP_COLUMNS`), in one transaction."""
    if not rows:
        return
    names = ", ".join(STEP_COLUMNS)
    marks = ", ".join(f":{c}" for c in STEP_COLUMNS)
    with _transaction(db):
        db.executemany(f"INSERT INTO steps ({names}) VALUES ({marks})",
                       [{**{c: row.get(c) for c in STEP_COLUMNS}, **{c: row.get(c) or d for c, d in DEFAULTS.items()}}
                        for row in rows])


def rebuild(db: sqlite3.Connection, now: float) -> None:
    """The estimates rebuilt from the steps of the window ending `now`, in one transaction."""
    with _transaction(db):
        for statement in (s.strip() for s in REBUILD.split(";")):
            if statement:
                db.execute(statement, {"since": now - WINDOW_SECS})


def load(db: sqlite3.Connection) -> dict[tuple[str, str], dict[str, tuple[float, int]]]:
    """The estimates as the placer holds them: (level, key) -> executor -> (seconds, samples)."""
    out: dict[tuple[str, str], dict[str, tuple[float, int]]] = {}
    for row in db.execute("SELECT level, key, executor, secs, n FROM estimates"):
        out.setdefault((row["level"], row["key"]), {})[row["executor"]] = (float(row["secs"]), int(row["n"]))
    return out


class _transaction:
    """`BEGIN IMMEDIATE` ... `COMMIT` (a rollback on an error): a write's lock taken at its start, so a writer that
    must wait waits there, inside the busy timeout."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def __enter__(self) -> sqlite3.Connection:
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def __exit__(self, kind, *_) -> None:
        self.db.execute("ROLLBACK" if kind else "COMMIT")


def import_history(db: sqlite3.Connection, legacy: Path) -> int:
    """THE HISTORY BEFORE THE DATABASE: where `steps` is empty and the JSON history (`steps.json`) is there, its runs by
    step (the command's digest; its class lists, which repeat them, skipped) become rows with no mnemonic, target or
    program, once. The file is left as it is. The rows imported."""
    import json

    if db.execute("SELECT 1 FROM steps LIMIT 1").fetchone() is not None or not legacy.is_file():
        return 0
    try:
        data = json.loads(legacy.read_text())
    except (OSError, ValueError):
        return 0
    rows = [{"at": float(run.get("at") or 0), "command_digest": step, "program": "", "executor": str(run.get("scheduler")),
             "cpu": 0, "secs": float(run["secs"]), "outcome": "result", "cut": int(bool(run.get("cut")))}
            for step, runs in data.items() if isinstance(runs, list) and ":" not in step
            for run in runs if isinstance(run, dict) and "secs" in run]
    insert_steps(db, rows)
    return len(rows)


__all__ = ["ANY", "BUSY_SECS", "CUT", "DIGEST", "LEVELS", "MIN_SAMPLES", "MNEMONIC", "NAME", "PROGRAM", "STEP_COLUMNS",
           "TARGET", "WINDOW_SECS", "connect", "import_history", "insert_steps", "load", "path", "rebuild"]
