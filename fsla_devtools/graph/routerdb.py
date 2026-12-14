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
  with the longest of its cut runs. The levels (`LEVELS`), most specific first: the command's digest, the target (under its
  workspace) and its mnemonic, the mnemonic, the program. The placer loads it into memory after each rebuild (`load`); a
  placement never queries the database.
- `sessions` and `session_fixes`: THE MONEY'S SESSIONS (fsla_devtools.graph.spend.SessionLog): a row a session of a box
  billed as running or as stopped, opened with its rate and closed once (a trigger refuses a second close, a unique
  index a second open session of one box), and a row a fix the poll made to them with why (`spend.corrections`).
- `spend_reports`: each read of a pool's own report of its spend ever (`spend.read`), answered or not, with when it was
  read: the spend is counted from it with no router running (`spend.load_reports`).
- THE ONE WRITER of the history and the journal (`Writer`, a thread of the router's process and one connection): the
  history's flush (`steps` and the estimates' rebuild), the journal's batches, a box event (`append`) and the prune are its
  jobs, run in the order queued, so none of them waits on another inside the busy timeout.
- THE JOURNAL, a row a record the router and its box pools write, each its time `t` (and `seq`, its order among
  records of one time), its `op`, the columns its readers
  select by and the whole record (`record`, JSON): `placements` (`place`, `done`, `refused`, `routing_bug`, `reload`:
  the router's), `plans` (`schedule`, `settle`, `plan_end`, `hold`, `release`: the router's), `groups`
  (`affinity_lost`: the router's) and `box_events` (`box`, a box's lifecycle, and `start`, a start on demand: the box
  pools'). Rows past `JOURNAL_KEEP_SECS` are pruned (`prune`). The placer writes its records through `Journal`, a
  thread of its own, never on a request; a box event is one statement (`append`).
- `cold_starts`: a row a box start (`fsla_devtools.graph.boxpool.ColdStarts`), its one writer the start that made it
  and the pool that hears its first step end.
- `meta`: what was imported once (`import_journal`, `import_sessions`); the files imported (`placements.jsonl`,
  `sessions.jsonl`, `steps.json`) are renamed `<name>.imported` (`retire`), so no reader takes a frozen file for live.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
import threading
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
#: THE JOURNAL'S RETENTION: the span its two files held under their size bound (`router.LOG_MB` each: twelve days of
#: records on 2026-12-13), a row older than this pruned; the money's fixes and reports keep `spend.KEEP_SECS`
JOURNAL_KEEP_SECS = 14 * 86400
#: the journal's tables, and the table each record kind goes to (an op not named: `placements`)
PLACEMENTS, PLANS, GROUPS, BOX_EVENTS = "placements", "plans", "groups", "box_events"
JOURNAL = (PLACEMENTS, PLANS, GROUPS, BOX_EVENTS)
TABLE_OF = {"place": PLACEMENTS, "done": PLACEMENTS, "refused": PLACEMENTS, "routing_bug": PLACEMENTS,
            "reload": PLACEMENTS, "schedule": PLANS, "settle": PLANS, "plan_end": PLANS, "hold": PLANS,
            "release": PLANS, "affinity_lost": GROUPS, "box": BOX_EVENTS, "start": BOX_EVENTS}
#: each journal table's columns beside `t`, `op` and `record`, each a key of the record
COLUMNS = {PLACEMENTS: ("operation", "command"), PLANS: ("command",), GROUPS: ("affinity", "command"),
           BOX_EVENTS: ("event", "provider", "box", "command")}
#: how often the placer's journal thread writes what was queued (`Journal`)
JOURNAL_SECS = 0.2

SCHEMA = """
CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    mnemonic TEXT,
    target TEXT,
    workspace TEXT,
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
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    instance TEXT NOT NULL,
    box TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL CHECK (kind IN ('running', 'stopped')),
    start REAL NOT NULL,
    dph REAL NOT NULL CHECK (dph > 0),
    dph_source TEXT NOT NULL DEFAULT '',
    ended REAL,
    why TEXT,
    CHECK ((ended IS NULL) = (why IS NULL)),
    CHECK (ended IS NULL OR ended >= start)
);
CREATE UNIQUE INDEX IF NOT EXISTS sessions_one_open ON sessions (box) WHERE ended IS NULL;
CREATE TRIGGER IF NOT EXISTS sessions_closed_once BEFORE UPDATE ON sessions WHEN OLD.ended IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'a session is closed once');
END;
CREATE TABLE IF NOT EXISTS session_fixes (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    op TEXT NOT NULL CHECK (op IN ('open', 'close')),
    provider TEXT NOT NULL,
    box TEXT NOT NULL,
    kind TEXT NOT NULL,
    why TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS session_fixes_t ON session_fixes (t);
CREATE TABLE IF NOT EXISTS spend_reports (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    read_at REAL NOT NULL,
    dollars REAL,
    as_of REAL,
    source TEXT NOT NULL,
    why TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS spend_reports_kind ON spend_reports (kind, read_at);
CREATE TABLE IF NOT EXISTS placements (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    seq INTEGER NOT NULL,
    op TEXT NOT NULL,
    operation TEXT,
    command TEXT,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS placements_t ON placements (t);
CREATE INDEX IF NOT EXISTS placements_command ON placements (command, id);
CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    seq INTEGER NOT NULL,
    op TEXT NOT NULL,
    command TEXT,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS plans_t ON plans (t);
CREATE INDEX IF NOT EXISTS plans_op ON plans (op, id);
CREATE TABLE IF NOT EXISTS groups (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    seq INTEGER NOT NULL,
    op TEXT NOT NULL,
    affinity TEXT,
    command TEXT,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS groups_t ON groups (t);
CREATE TABLE IF NOT EXISTS box_events (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    seq INTEGER NOT NULL,
    op TEXT NOT NULL,
    event TEXT,
    provider TEXT,
    box TEXT,
    command TEXT,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS box_events_t ON box_events (t);
CREATE TABLE IF NOT EXISTS cold_starts (
    id INTEGER PRIMARY KEY,
    provider TEXT NOT NULL,
    instance TEXT NOT NULL,
    box TEXT,
    kind TEXT NOT NULL,
    release TEXT NOT NULL,
    asked REAL NOT NULL,
    billing_began REAL,
    ready REAL,
    first_step REAL,
    outcome TEXT
);
CREATE INDEX IF NOT EXISTS cold_starts_kind ON cold_starts (provider, kind, release, id);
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
    SELECT '{TARGET}', '@' || workspace || target || ' ' || mnemonic, executor, secs FROM recent
        WHERE target IS NOT NULL AND mnemonic IS NOT NULL AND workspace IS NOT NULL AND workspace != ''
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
    #: a `steps` table made before its `workspace` column keeps its rows, which name no workspace (the target level never
    #: reads them)
    if "workspace" not in {row["name"] for row in db.execute("PRAGMA table_info(steps)")}:
        with contextlib.suppress(sqlite3.OperationalError):
            db.execute("ALTER TABLE steps ADD COLUMN workspace TEXT")
    return db


def target_key(workspace: str, target: str, mnemonic: str) -> str:
    """The target level's key (`TARGET`): the step's label under its workspace's module (`@<workspace>//<label>`) and its
    mnemonic, "" where the workspace, the label or the mnemonic is not named (the rows of before the workspace was
    recorded, and a step whose front door sent none, have no target level)."""
    return f"@{workspace}{target} {mnemonic}" if workspace and target and mnemonic else ""


#: the columns of a step's row, in `insert_steps`'s order
STEP_COLUMNS = ("at", "mnemonic", "target", "workspace", "configuration", "command_digest", "program", "executor", "cpu",
                "secs", "command_s", "staging_s", "memory_mb", "outcome", "cut")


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


#: what a file of before is renamed to once its rows are in the database, so no outside reader takes a frozen file for live
IMPORTED = ".imported"


def retire(*files: Path) -> None:
    """Each of `files` that is there renamed `<name>.imported` (one the router no longer writes), where the database holds
    its rows; a file that cannot be renamed is left."""
    for f in files:
        with contextlib.suppress(OSError):
            if Path(f).is_file():
                os.replace(f, str(f) + IMPORTED)


def import_history(db: sqlite3.Connection, legacy: Path) -> int:
    """THE HISTORY BEFORE THE DATABASE: where `steps` is empty and the JSON history (`steps.json`) is there, its runs by
    step (the command's digest; its class lists, which repeat them, skipped) become rows with no mnemonic, target or
    program, once; the file is then renamed `.imported` (`retire`), as it is too where the table already holds rows. The rows
    imported."""
    import json

    if not legacy.is_file():
        return 0
    if db.execute("SELECT 1 FROM steps LIMIT 1").fetchone() is not None:
        retire(legacy)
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
    retire(legacy)
    return len(rows)


_local = threading.local()


def shared(folder: Path) -> sqlite3.Connection:
    """This thread's connection to the database in `folder`, made once a thread and a process (`connect`): what a
    writer of one statement and a reader use."""
    key = (os.getpid(), str(Path(folder).resolve()))
    found = getattr(_local, "dbs", None)
    if found is None or found[0] != os.getpid():
        found = _local.dbs = (os.getpid(), {})
    db = found[1].get(key)
    if db is None:
        db = found[1][key] = connect(folder)
    return db


class Writer:
    """THE ROUTER'S ONE WRITER of the steps' history and the journal (a thread of its own and one connection to the
    database in `folder`): every write of theirs is a job it runs in the order queued (`run`: the caller waits for its
    result), so the history's flush -- its rows and the estimates' rebuild -- and the journal's rows never wait on each
    other inside the database's busy timeout (`BUSY_SECS`): the one waits in memory, its caller not held."""

    def __init__(self, folder: Path):
        import queue

        self.folder = Path(folder)
        self.jobs: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True, name="router writer")
        self.thread.start()

    def _run(self) -> None:
        db = self.db = connect(self.folder)
        while True:
            job, done = self.jobs.get()
            try:
                done["result"] = job(db)
            except BaseException as failed:  # noqa: BLE001 -- the caller's to raise
                done["error"] = failed
            done["event"].set()

    def run(self, job):
        """`job(db)` run on the writer's thread, its result returned (its error raised); run in place where this IS the
        writer's thread (a job that writes from within a job)."""
        if threading.current_thread() is self.thread:
            return job(self.db)
        done = {"event": threading.Event()}
        self.jobs.put((job, done))
        done["event"].wait()
        if "error" in done:
            raise done["error"]
        return done.get("result")


_writers: dict[tuple[int, str], Writer] = {}
_writers_lock = threading.Lock()


def writer(folder: Path) -> Writer:
    """The writer of the database in `folder`, made once a process (a forked child makes its own)."""
    key = (os.getpid(), str(Path(folder).resolve()))
    with _writers_lock:
        found = _writers.get(key)
        if found is None:
            found = _writers[key] = Writer(folder)
        return found


def writing(folder: Path) -> bool:
    """Whether this process has a writer for the database in `folder` (the router's: where it has, a write goes through it)."""
    return (os.getpid(), str(Path(folder).resolve())) in _writers


def journal_row(op: str, record: dict, t: float, seq: int | None = None) -> tuple[str, dict]:
    """The journal's table of a record of kind `op` (`TABLE_OF`) and its row: its time, its order among records of one
    time (`seq`: the writer's clock in nanoseconds when written, its line where imported), its op, the columns its
    readers select by (`COLUMNS`) and the whole record."""
    import time

    table = TABLE_OF.get(op, PLACEMENTS)
    row = {"t": round(t, 1), "seq": time.time_ns() if seq is None else seq, "op": op,
           **{c: _text(record.get(c)) for c in COLUMNS[table]},
           "record": json.dumps({"t": round(t, 1), "op": op, **record}, default=str)}
    return table, row


def _text(value: object) -> str | None:
    return None if value is None else str(value)


def _insert(db: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    names = ("t", "seq", "op", *COLUMNS[table], "record")
    db.executemany(f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join(':' + n for n in names)})", rows)


def append(folder: Path, op: str, record: dict, t: float) -> None:
    """One record into its journal table, one statement (a box event, from whichever process writes it): through the
    process's writer where it has one (the router's), else by the caller's own connection."""
    table, row = journal_row(op, record, t)
    if writing(folder):
        writer(folder).run(lambda db: _insert(db, table, [row]))
    else:
        _insert(shared(folder), table, [row])


class Journal:
    """THE PLACER'S JOURNAL WRITER: a record is queued in memory (`put`, on the request's path, under no lock of the
    database's) and a thread of its own writes what was queued every `JOURNAL_SECS`, one transaction a batch, so a
    request never waits on the database. A write that fails keeps its rows for the next and says so once."""

    def __init__(self, folder: Path, now=None):
        import time

        self.folder, self.now = Path(folder), now or time.time
        self.queued: list[tuple[str, dict]] = []
        self.lock = threading.Lock()
        self.woken = threading.Event()
        self.failed = False
        self.thread: threading.Thread | None = None

    def put(self, op: str, record: dict) -> None:
        with self.lock:
            self.queued.append(journal_row(op, record, self.now()))
        if self.thread is None:
            self.flush()

    def start(self) -> None:
        """Its thread (a served placer's): until then each record is written as it is put (a test's placer)."""
        self.thread = threading.Thread(target=self._run, daemon=True, name="placer journal")
        self.thread.start()

    def _run(self) -> None:
        while True:
            self.woken.wait(JOURNAL_SECS)
            self.woken.clear()
            self.flush()

    def flush(self) -> None:
        with self.lock:
            rows, self.queued = self.queued, []
        if not rows:
            return

        def write(db: sqlite3.Connection) -> None:
            with _transaction(db):
                for table in JOURNAL:
                    mine = [row for t, row in rows if t == table]
                    if mine:
                        _insert(db, table, mine)

        try:
            writer(self.folder).run(write)
            self.failed = False
        except sqlite3.Error as unwritten:
            with self.lock:
                self.queued[:0] = rows
            if not self.failed:
                self.failed = True
                print(f"placer: the journal unwritten, kept to write again ({unwritten})", file=sys.stderr, flush=True)


def records(folder: Path, tables: tuple[str, ...] = JOURNAL, ops: tuple[str, ...] = (), after: dict | None = None,
            command: str | None = None, db: sqlite3.Connection | None = None) -> list[dict]:
    """THE JOURNAL READ: the records of `tables` (only `ops` where named, only those naming `command` where named; a
    box event is never cut by its command), after the row ids `after` holds by table (and `after` moved on to the last
    read), in time order (the order they were written in among equal times)."""
    db = db or shared(folder)
    out = []
    for rank, table in enumerate(tables):
        where, args = ["id > ?"], [int((after or {}).get(table, 0))]
        if ops:
            where.append(f"op IN ({', '.join('?' * len(ops))})")
            args += list(ops)
        if command is not None and table != BOX_EVENTS:
            where.append("command = ?")
            args.append(command)
        rows = db.execute(f"SELECT id, t, seq, record FROM {table} WHERE {' AND '.join(where)} ORDER BY id",
                          args).fetchall()
        for row in rows:
            try:
                out.append((float(row["t"]), int(row["seq"]), rank, json.loads(row["record"])))
            except ValueError:
                continue
        if rows and after is not None:
            after[table] = int(rows[-1]["id"])
    return [r for *_, r in sorted(out, key=lambda x: x[:3])]


def last_ids(folder: Path, tables: tuple[str, ...] = JOURNAL) -> dict[str, int]:
    """Each table's last row id now: where a reader that wants only what comes next begins."""
    db = shared(folder)
    return {t: int(db.execute(f"SELECT COALESCE(MAX(id), 0) FROM {t}").fetchone()[0]) for t in tables}


def prune(db: sqlite3.Connection, now: float, keep_secs: float = JOURNAL_KEEP_SECS) -> int:
    """The journal's rows older than its retention deleted (one statement a table); the rows deleted."""
    gone = 0
    for table in JOURNAL:
        gone += db.execute(f"DELETE FROM {table} WHERE t < ?", (now - keep_secs,)).rowcount
    return gone


def _imported(db: sqlite3.Connection, key: str) -> bool:
    return db.execute("SELECT 1 FROM meta WHERE key = ?", (key,)).fetchone() is not None


def import_journal(folder: Path, now: float, db: sqlite3.Connection | None = None) -> int:
    """THE JOURNAL BEFORE THE DATABASE: once (`meta`'s `journal_imported`), the placer's log files
    (`placements.jsonl.1`, then `placements.jsonl`) read into their tables, each record within the retention, in one
    transaction, and the files then renamed `.imported` (`retire`: they are, too, where the import was done before). The rows
    imported."""
    db = db or shared(folder)
    folder = Path(folder)
    files = (folder / "placements.jsonl.1", folder / "placements.jsonl")
    count = _import_journal(db, folder, now, files)
    retire(*files)
    return count


def _import_journal(db: sqlite3.Connection, folder: Path, now: float, files: tuple[Path, ...]) -> int:
    with _transaction(db):
        if _imported(db, "journal_imported"):
            return 0
        batch: dict[str, list[dict]] = {}
        count = 0
        for part in files:
            try:
                f = open(part, "rb")  # noqa: SIM115 -- read whole below
            except OSError:
                continue
            with f:
                for line in f:
                    try:
                        record = json.loads(line)
                        t, op = float(record.pop("t")), str(record.pop("op"))
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue
                    if t < now - JOURNAL_KEEP_SECS:
                        continue
                    table, row = journal_row(op, record, t, count)
                    batch.setdefault(table, []).append(row)
                    count += 1
                    if len(batch[table]) >= 10000:
                        _insert(db, table, batch.pop(table))
        for table, rows in batch.items():
            _insert(db, table, rows)
        db.execute("INSERT INTO meta (key, value) VALUES ('journal_imported', ?)", (str(now),))
        return count


def import_sessions(folder: Path, now: float, db: sqlite3.Connection | None = None) -> int:
    """THE SESSION LOG BEFORE THE DATABASE: once (`meta`'s `sessions_imported`), `sessions.jsonl` read into `sessions`
    (each open line a row, its close line its end) and its corrected lines into `session_fixes`; the file is then renamed
    `.imported` (`retire`, as it is too where the import was done before). The sessions imported."""
    db = db or shared(folder)
    count = _import_sessions(db, folder, now)
    retire(Path(folder) / "sessions.jsonl")
    return count


def _import_sessions(db: sqlite3.Connection, folder: Path, now: float) -> int:
    with _transaction(db):
        if _imported(db, "sessions_imported"):
            return 0
        try:
            lines = (Path(folder) / "sessions.jsonl").read_text().splitlines()
        except OSError:
            lines = []
        opened: dict[str, int] = {}
        count = 0
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("op") == "open" and float(r.get("dph") or 0) > 0:
                if r["box"] in opened:
                    db.execute("UPDATE sessions SET ended = ?, why = ? WHERE id = ?",
                               (max(float(r["start"]), _start_of(db, opened[r["box"]])), "opened again",
                                opened.pop(r["box"])))
                opened[r["box"]] = db.execute(
                    "INSERT INTO sessions (provider, instance, box, name, kind, start, dph, dph_source) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (r["provider"], r.get("instance") or r["provider"], r["box"], r.get("name") or "", r["kind"],
                     float(r["start"]), float(r["dph"]), r.get("dph_source") or "")).lastrowid
                count += 1
            elif r.get("op") == "close" and r.get("box") in opened:
                sid = opened.pop(r["box"])
                db.execute("UPDATE sessions SET ended = ?, why = ? WHERE id = ?",
                           (max(float(r["end"]), _start_of(db, sid)), str(r.get("why") or ""), sid))
            if r.get("corrected") and r.get("op") in ("open", "close"):
                db.execute("INSERT INTO session_fixes (t, op, provider, box, kind, why) VALUES (?, ?, ?, ?, ?, ?)",
                           (float(r.get("t") or 0), r["op"], str(r.get("provider") or ""), str(r.get("box")),
                            str(r.get("kind") or ""), str(r["corrected"])))
        db.execute("INSERT INTO meta (key, value) VALUES ('sessions_imported', ?)", (str(now),))
        return count


def _start_of(db: sqlite3.Connection, sid: int) -> float:
    return float(db.execute("SELECT start FROM sessions WHERE id = ?", (sid,)).fetchone()[0])


__all__ = ["ANY", "BOX_EVENTS", "BUSY_SECS", "COLUMNS", "CUT", "DIGEST", "GROUPS", "IMPORTED", "JOURNAL", "JOURNAL_KEEP_SECS",
           "JOURNAL_SECS", "LEVELS", "MIN_SAMPLES", "MNEMONIC", "NAME", "PLACEMENTS", "PLANS", "PROGRAM", "STEP_COLUMNS",
           "TABLE_OF", "TARGET", "WINDOW_SECS", "Journal", "Writer", "append", "connect", "import_history", "import_journal",
           "import_sessions", "insert_steps", "journal_row", "last_ids", "load", "path", "prune", "rebuild", "records",
           "retire", "shared", "writer", "writing"]
