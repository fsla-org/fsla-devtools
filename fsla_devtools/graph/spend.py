"""THE SPEND: what each provider has cost -- its own report of its total ever, and the router's session log for what the
report does not hold yet -- and the cap every start and every step placed on a box is held to (Blake, 2026-12-10: "Total
spend ever on that provider, and we need to keep raising it if we want to spend more"; "Before tax"; Modal's report
before its credits, "Ok"; no dollar cap of a run or a month, a box's lifetime the bound of one run, "Ok"; a Nebius entry
with no billing contract refuses starts, "Ok"; the bounded overcount of the report's lag accepted, "Ok").

THE CAP is each provider entry's `spend_cap_usd`: the provider's total spend ever it may reach, raised by hand to spend
more. A start (`refuse`), and a step the placer would place on a box (fsla_devtools.graph.placement), is refused where
    reported + unreported + held + worst > cap
- `reported`: the provider's own report of its total ever (`Provider.reported`: Nebius's contract export before tax,
  Modal's workspace report before credits), read off the dispatch path every entry's `report_secs` by the router's box
  controller (`read`, fsla_devtools.graph.boxctl) and kept in this process's memory (`REPORTS`) with when it was read,
  and each read a row of the router's database's `spend_reports` (fsla_devtools.graph.routerdb), so a process with no
  report of its own -- `bazel --gpu status` with no router running -- counts from the last read there (`load_reports`);
- `unreported`: the session log's dollars the report does not hold yet: each session's dollars an hour over its overlap
  with (the read less the entry's `report_lag_secs`, or the report's own end where that is earlier, now] -- a span the
  report may already hold is counted again, at most `report_lag_secs` at a box's rate: the safe side;
- `held`: each of the account's boxes' reservation -- the worst case of the steps placed on it and not ended and of an
  admitted plan's steps laid on it (the placer's own memory: fsla_devtools.graph.boxpool.BoxPool.reservation) -- and
  every live quote, never the asking step's own (its earlier attempt's hold, its quote at another pool of the account:
  fsla_devtools.graph.boxpool.Account);
- `worst`: this start's own worst case, or the increase this step makes to its box's reservation.
What is left under the cap less what is held (`room`) is ONE COMPUTATION: the placer's refusal of a step and `bazel --gpu
status` (`summary`) name the same dollars in the same words.
An entry with no cap refuses, as does one whose report was never read or never answered (a Nebius entry naming no
`billing_contract` among them): a box is rented against a known spend. A report that fails after one that answered
leaves the one that answered (its window grows with the time since it was read, so nothing goes uncounted).

THE SESSION LOG (`SessionLog`, the `sessions` table of the router's database, `router/router.db` in its state
directory; Blake's amendment of 2026-12-10: the one persisted fact a box's life leaves). A session is a row
`{provider, instance, box, name, kind, start, dph, dph_source}` -- `running` when the box reads RUNNING, where its billing
begins, at its price of a running hour; `stopped` at its disk's (a Nebius box's) -- opened by one insert and closed once
by one update (`ended`, `why`) at our stop, our destroy and the box gone: the table refuses a second close and a second
open session of one box. AT EACH POLL AND AT THE ROUTER'S BOOT the log is held to the provider's listing
(`SessionLog.hold`): a session open for a box the listing lacks, which the provider's status read confirms gone, is
closed; one whose box lists in the other state is closed and the other opened; a box of this router the listing has with
no open session gets one opened now. Each fix is a row of its own in `session_fixes` (why) and a line in the router's
log, and `bazel --gpu boxes` shows the day's (`corrections`): never silent, wrong by one poll at most. Its one reader is
`unreported`, from the sessions this process loaded once. At the boot the sessions ended past `KEEP_SECS` are deleted.
The JSON log of before (`router/sessions.jsonl`) is read once into the table (`routerdb.import_sessions`) and renamed
`sessions.jsonl.imported`.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: the sessions the boot's compaction keeps: those open, or ended within this (a week: past any report's lag); and the
#: fixes and the reports' reads kept as long
KEEP_SECS = 7 * 86400
#: the provider's states a session is opened for (a box billed as running, or for its disk alone)
RUNNING, STOPPED = "RUNNING", "STOPPED"


@dataclass(frozen=True)
class Report:
    """A provider's own report of its total spend ever (`dollars`, None where it did not answer, with `why`), the end of
    the time it holds (`as_of`, epoch seconds), its source, and when this process read it (`read_at`)."""

    dollars: float | None
    as_of: float | None
    source: str
    why: str = ""
    read_at: float = 0.0
    #: what the report covers (its provider's `report_scope`: a Nebius project), else its pool's kind
    scope: str = ""


#: EACH POOL'S LAST REPORT THAT ANSWERED (`read`, by the pool's kind), in this process's memory; `FAILED` the last
#: read's failure
REPORTS: dict[str, Report] = {}
FAILED: dict[str, Report] = {}
#: EACH ACCOUNT'S POOLS (their kinds), as the router made them (`boxpool.BoxPool`): an account's spend is its pools'
#: reports, each scope once, and their sessions
MEMBERS: dict[str, set[str]] = {}


#: EACH POOL'S LAST PRICE READ (its kind's `Price`: the provider's own read of a running hour, never an estimate), kept by
#: whoever reads one (`rates`, the account's price list: fsla_devtools.graph.boxpool), so a session opened by an action that
#: has read none of its own (a resume, the poll's fix) takes the one the pool last read
PRICES: dict[str, Any] = {}


def note_price(kind: str, found: Any) -> None:
    """A price read of the pool `kind`'s provider (`found`, a `boxes.Price`) is the pool's last read, unless it is an
    estimate (a read that did not answer)."""
    if found is not None and not found.source.startswith("estimate"):
        PRICES[kind] = found


def rates(provider: Any, kind: str = "") -> tuple[float, float, str]:
    """A provider's dollars an hour of a running box and of a stopped one (its disk alone; 0 where it bills none), at the
    price its provider read, else the last one read of the pool `kind` (`PRICES`), the settings' cap rates only where none
    was ever read; and where the price came from."""
    found = getattr(provider, "price_read", None)
    if found:
        note_price(kind, found)
        return float(provider.cost(60, 60)), float(provider.cost(0, 60)), found.source
    last = PRICES.get(kind)
    if last:
        return float(last.dph), float(provider.cost(0, 60)), f"{last.source}, as last read"
    return float(provider.cost(60, 60)), float(provider.cost(0, 60)), "its settings' rates (no price read)"


class SessionLog:
    """THE SESSION LOG (the module's docstring): the open sessions by box and the closed ones, loaded once from the
    router's database in `folder` (the router's state directory by default) and written through to it; every method
    holds its lock."""

    def __init__(self, folder: Path | None = None, now: Callable[[], float] = time.time):
        self._folder, self.now = folder, now
        self.lock = threading.RLock()
        self.open: dict[str, dict] = {}
        self.closed: list[dict] = []
        #: the folder the sessions in memory were read from (a router's state directory moved: read again)
        self.loaded: Path | None = None

    @property
    def folder(self) -> Path:
        if self._folder is None:
            from fsla_devtools.graph import router

            return router.state_dir()
        return self._folder

    def _db(self) -> sqlite3.Connection:
        from fsla_devtools.graph import routerdb

        return routerdb.shared(self.folder)

    def _load(self) -> None:
        from fsla_devtools.graph import routerdb

        folder = self.folder
        if self.loaded == folder:
            return
        routerdb.import_sessions(folder, self.now())
        self._reload()

    def _reload(self) -> None:
        self.loaded, self.open, self.closed = self.folder, {}, []
        for row in self._db().execute("SELECT * FROM sessions ORDER BY id"):
            session = {k: row[k] for k in ("id", "provider", "instance", "box", "name", "kind", "start", "dph",
                                           "dph_source")}
            if row["ended"] is None:
                self.open[row["box"]] = session
            else:
                self.closed.append({**session, "end": row["ended"]})

    def _fix(self, op: str, provider: str, box: str, kind: str, why: str | None) -> None:
        if why:
            self._db().execute("INSERT INTO session_fixes (t, op, provider, box, kind, why) VALUES (?, ?, ?, ?, ?, ?)",
                               (round(self.now(), 1), op, provider, box, kind, why))

    def _open(self, provider: str, instance: str, box: str, name: str, kind: str, dph: float, source: str,
              start: float, corrected: str | None) -> None:
        record = {"provider": provider, "instance": instance, "box": box, "name": name, "kind": kind,
                  "start": round(start, 1), "dph": round(dph, 4), "dph_source": source}
        record["id"] = self._db().execute(
            "INSERT INTO sessions (provider, instance, box, name, kind, start, dph, dph_source) "
            "VALUES (:provider, :instance, :box, :name, :kind, :start, :dph, :dph_source)", record).lastrowid
        self._fix("open", provider, box, kind, corrected)
        self.open[box] = record

    def _close(self, box: str, why: str, end: float, corrected: str | None = None) -> None:
        session = self.open[box]
        end = max(round(end, 1), float(session["start"]))
        self._db().execute("UPDATE sessions SET ended = ?, why = ? WHERE id = ? AND ended IS NULL",
                           (end, why, session["id"]))
        self.open.pop(box)
        self._fix("close", session["provider"], box, session["kind"], corrected)
        self.closed.append({**session, "end": end})

    def begin(self, provider: str, instance: str, box: str, name: str, kind: str, dph: float, source: str,
              corrected: str | None = None) -> bool:
        """The box reads `kind` (`running`, or `stopped`) from now: its open session of the other kind closed and one of
        this kind opened (none where it bills nothing so: a stopped box with no disk); nothing where one of this kind is
        open. Whether it changed the log."""
        from fsla_devtools.graph import routerdb

        with self.lock:
            now = self.now()
            for attempt in range(2):
                try:
                    self._load()
                    db = self._db()
                    with routerdb.Transaction(db):
                        held = self.open.get(box)
                        row = db.execute("SELECT id FROM sessions WHERE box = ? AND ended IS NULL", (box,)).fetchone()
                        if (row["id"] if row else None) != (held["id"] if held else None):
                            # The controller may already have observed the transition from another process.
                            self._reload()
                            held = self.open.get(box)
                        if held and held["kind"] == kind:
                            return False
                        if held:
                            self._close(box, f"now {kind}", now, corrected)
                        if dph > 0:
                            self._open(provider, instance, box, name, kind, dph, source, now, corrected)
                    return True
                except sqlite3.Error as error:
                    self.loaded = None
                    if attempt or not isinstance(error, sqlite3.OperationalError) or str(error) != "database is locked":
                        raise

    def end(self, box: str, why: str, corrected: str | None = None) -> bool:
        """The box's open session closed now (our destroy, the box gone); whether one was open."""
        with self.lock:
            self._load()
            if box not in self.open:
                return False
            self._close(box, why, self.now(), corrected)
            return True

    def unreported(self, provider: str, since: float, now: float | None = None) -> float:
        """The dollars of `provider`'s sessions over their overlap with (since, now]."""
        now = self.now() if now is None else now
        with self.lock:
            self._load()
            total = 0.0
            for s in [*self.closed, *self.open.values()]:
                if s["provider"] != provider:
                    continue
                begin, end = max(float(s["start"]), since), min(float(s.get("end") or now), now)
                if end > begin:
                    total += float(s["dph"]) * (end - begin) / 3600.0
            return round(total, 4)

    def compact(self, now: float | None = None) -> int:
        """The sessions ended past `KEEP_SECS` deleted (the boot's), with the fixes and the reports' reads as old; how
        many sessions were dropped."""
        now = self.now() if now is None else now
        with self.lock:
            self._load()
            db = self._db()
            dropped = db.execute("DELETE FROM sessions WHERE ended IS NOT NULL AND ended <= ?",
                                 (now - KEEP_SECS,)).rowcount
            db.execute("DELETE FROM session_fixes WHERE t < ?", (now - KEEP_SECS,))
            db.execute("DELETE FROM spend_reports WHERE read_at < ? AND id NOT IN "
                       "(SELECT MAX(id) FROM spend_reports GROUP BY kind, dollars IS NULL)", (now - KEEP_SECS,))
            self.closed = [s for s in self.closed if float(s["end"]) > now - KEEP_SECS]
            return dropped

    def hold(self, provider: str, listed: list[dict], *, confirm_gone: Callable[[str, str], bool],
             rate: Callable[[], tuple[float, float, str]], instance_of: Callable[[dict], str]) -> list[str]:
        """THE LOG HELD TO THE LISTING (the module's docstring) for `provider`, whose listing of this router's boxes is
        `listed` (one that answered); each fix a `corrected` line, said in what it returns."""
        said = []
        with self.lock:
            self._load()
            here = {i["id"]: i for i in listed}
            for box, s in list(self.open.items()):
                if s["provider"] != provider:
                    continue
                item = here.get(box)
                if item is None:
                    if confirm_gone(box, s.get("name", "")):
                        why = "its box is no longer listed and its provider says it is gone"
                        self._close(box, "gone", self.now(), why)
                        said.append(f"closed the {s['kind']} session of {provider} box {box}: {why}")
                    continue
                state = {RUNNING: "running", STOPPED: "stopped"}.get(item.get("state"))
                if state and state != s["kind"]:
                    running, stopped, source = rate()
                    why = f"its box is listed {item.get('state')}"
                    self.begin(provider, s["instance"], box, s.get("name", ""), state,
                               running if state == "running" else stopped, source, corrected=why)
                    said.append(f"the {s['kind']} session of {provider} box {box} is now {state}: {why}")
            for item in listed:
                state = {RUNNING: "running", STOPPED: "stopped"}.get(item.get("state"))
                if item["id"] in self.open or not state:
                    continue
                running, stopped, source = rate()
                why = f"its box is listed {item.get('state')} with no open session"
                if self.begin(provider, instance_of(item), item["id"], item.get("name", ""), state,
                              running if state == "running" else stopped, source, corrected=why):
                    said.append(f"opened a {state} session of {provider} box {item['id']}: {why}")
        return said


#: THE ROUTER'S SESSION LOG, this process's (its file in the router's state directory)
LOG = SessionLog()


def corrections(since: float, folder: Path | None = None) -> list[dict]:
    """The session log's fixes since `since`, from the router's database (`bazel --gpu boxes`): each `t`, `op`, `kind`,
    `box`, `provider` and `corrected` (why)."""
    from fsla_devtools.graph import routerdb

    try:
        rows = routerdb.shared(folder or LOG.folder).execute(
            "SELECT t, op, provider, box, kind, why FROM session_fixes WHERE t >= ? ORDER BY id", (since,)).fetchall()
    except sqlite3.Error:
        return []
    return [{"t": r["t"], "op": r["op"], "provider": r["provider"], "box": r["box"], "kind": r["kind"],
             "corrected": r["why"]} for r in rows]


def read(kind: str, provider: Any, now: float | None = None) -> Report:
    """The provider's report of its total spend ever read now (`Provider.reported`), kept in `REPORTS` where it
    answered, else in `FAILED` (the last report that answered stays)."""
    now = time.time() if now is None else now
    try:
        got = provider.reported()
        found = Report(got.dollars, got.as_of, got.source, got.why, now, getattr(provider, "report_scope", "") or kind)
    except (OSError, SystemExit, ValueError) as unread:
        found = Report(None, None, f"{kind}'s report", str(unread), now, kind)
    if found.dollars is None:
        FAILED[kind] = found
    else:
        REPORTS[kind] = found
        FAILED.pop(kind, None)
    try:
        from fsla_devtools.graph import routerdb

        routerdb.shared(LOG.folder).execute(
            "INSERT INTO spend_reports (kind, read_at, dollars, as_of, source, why, scope) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (kind, found.read_at, found.dollars, found.as_of, found.source, found.why, found.scope))
    except sqlite3.Error as unwritten:
        print(f"spend: {kind}'s report not written to the router's database ({unwritten})", flush=True)
    return found


def load_reports(folder: Path | None = None) -> list[str]:
    """Each pool's last report read (`spend_reports`) into this process's `REPORTS` and `FAILED` where it holds none of
    its own -- a process with no router's memory (`bazel --gpu status` with no router running); the kinds loaded."""
    from fsla_devtools.graph import routerdb

    loaded = []
    rows = routerdb.shared(folder or LOG.folder).execute(
        "SELECT * FROM spend_reports WHERE id IN (SELECT MAX(id) FROM spend_reports GROUP BY kind, dollars IS NULL) "
        "ORDER BY id").fetchall()
    for row in rows:
        kind = row["kind"]
        if kind in REPORTS or (row["dollars"] is None and kind in FAILED):
            continue
        found = Report(row["dollars"], row["as_of"], row["source"], row["why"], row["read_at"], row["scope"])
        if found.dollars is None:
            FAILED[kind] = found
        else:
            REPORTS[kind] = found
        loaded.append(kind)
    for kind in {k for k in FAILED if k in REPORTS and FAILED[k].read_at < REPORTS[k].read_at}:
        FAILED.pop(kind)
    return loaded


def members(kind: str, settings: dict) -> list[str]:
    """The pools (kinds) of the account the pool `kind` draws on (its `account` setting, else its kind; `MEMBERS`),
    `kind` among them."""
    return sorted(MEMBERS.get(settings.get("account") or kind, set()) | {kind})


def spent(kind: str, settings: dict, now: float | None = None) -> tuple[float | None, str]:
    """The account's spend ever as the router counts it now -- the reports of its pools, each scope (a Nebius project)
    once, and the session log's unreported dollars of each pool (the module's docstring) -- and how; None with why where
    a pool's report was never read or never answered."""
    now = time.time() if now is None else now
    reports: dict[str, Report] = {}
    for k in members(kind, settings):
        got = REPORTS.get(k)
        if got is None:
            failed = FAILED.get(k)
            whose = "its provider's" if k == kind else f"the account's pool {k}'s"
            return None, (f"{whose} spend did not answer ({failed.source}: {failed.why})" if failed else
                          f"{whose} spend has not been read yet (the router reads it at its start)")
        reports[k] = got
    scopes: dict[str, Report] = {}
    for k, got in reports.items():
        scopes.setdefault(got.scope or k, got)
    lag = float(settings["report_lag_secs"])
    unreported = sum(LOG.unreported(k, min(got.read_at - lag, got.as_of or got.read_at), now)
                     for k, got in reports.items())
    told = " + ".join(f"${got.dollars:.2f} reported as of "
                      f"{time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(got.as_of)) if got.as_of else 'its read'} "
                      f"({got.source}{f', {scope}' if len(scopes) > 1 else ''})" for scope, got in scopes.items())
    reported = sum(got.dollars for got in scopes.values())
    return round(reported + unreported, 4), f"{told} and ${unreported:.2f} of sessions since"


def left(kind: str, settings: dict, now: float | None = None) -> tuple[float | None, str]:
    """The dollars a provider entry may still spend under its cap (`spend_cap_usd`), and how they were counted; None with
    why where it may spend none it can count."""
    return room(kind, settings, None, now)


def room(kind: str, settings: dict, held: float | None = 0.0, now: float | None = None,
         whose: str = "") -> tuple[float | None, str]:
    """THE ROOM: what a provider entry may still spend under its cap less what its account's boxes' reservations hold
    (`held`, dollars; `whose`, what of it the asking step's own command holds; None: the cap less the spend alone,
    `left`), and how it was counted; None with why where it may spend none it can count. The one computation the placer
    refuses a step by and `bazel --gpu status` says (`summary`)."""
    cap = settings.get("spend_cap_usd")
    if cap is None:
        return None, "its entry names no spend_cap_usd (a box is rented against a cap)"
    total, how = spent(kind, settings, now)
    if total is None:
        return None, how
    holds = "" if held is None else f", ${held:.2f} held by placed steps{whose}"
    return round(float(cap) - total - (held or 0.0), 4), f"${total:.2f} spent of its ${float(cap):.2f} cap{holds}: {how}"


def refuse(kind: str, settings: dict, worst: float, now: float | None = None) -> None:
    """Refuse a start whose worst case (dollars) passes what is left under its provider's cap, or where nothing can be
    counted; nothing is rented."""
    room, how = left(kind, settings, now)
    if room is None:
        raise SystemExit(f"refused, nothing rented: {kind}: {how}")
    if worst > room:
        raise SystemExit(f"refused, nothing rented: {kind}: this box up to ${worst:.2f}, ${room:.2f} left ({how}); "
                         "its entry's spend_cap_usd is raised by hand to spend more")


def summary(kind: str, settings: dict, held: float = 0.0, now: float | None = None) -> str:
    """The provider's money as one line (`bazel --gpu status`): its `room`, `held` the dollars the placer's steps hold
    (0 where no placer runs in this process: holds live only in its memory)."""
    left_now, how = room(kind, settings, held, now)
    return f"{kind}: " + (f"${left_now:.2f} left under its spend cap ({how})" if left_now is not None
                          else f"nothing can be spent: {how}")


__all__ = ["FAILED", "KEEP_SECS", "LOG", "MEMBERS", "REPORTS", "Report", "SessionLog", "corrections", "left",
           "load_reports", "members", "rates", "read", "refuse", "room", "spent", "summary"]
