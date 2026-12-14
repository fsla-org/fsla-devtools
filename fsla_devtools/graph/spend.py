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
  controller (`read`, fsla_devtools.graph.boxctl) and kept in this process's memory (`REPORTS`) with when it was read;
- `unreported`: the session log's dollars the report does not hold yet: each session's dollars an hour over its overlap
  with (the read less the entry's `report_lag_secs`, or the report's own end where that is earlier, now] -- a span the
  report may already hold is counted again, at most `report_lag_secs` at a box's rate: the safe side;
- `held`: the placer's worst cases of the steps placed and not ended (the placer's own memory);
- `worst`: this start's or this step's own worst case.
An entry with no cap refuses, as does one whose report was never read or never answered (a Nebius entry naming no
`billing_contract` among them): a box is rented against a known spend. A report that fails after one that answered
leaves the one that answered (its window grows with the time since it was read, so nothing goes uncounted).

THE SESSION LOG (`SessionLog`, `router/sessions.jsonl` in the router's state directory; Blake's amendment of 2026-12-10:
the one persisted fact a box's life leaves): append-only, its one writer the router's process. An `open` line
`{provider, instance, box, name, kind, start, dph, dph_source}` -- `running` when the box reads RUNNING, where its billing
begins, at its price of a running hour; `stopped` at its disk's (a Nebius box's) -- and a `close` line `{box, end, why}`
at our stop, our destroy and the box gone. AT EACH POLL AND AT THE ROUTER'S BOOT the log is held to the provider's listing
(`SessionLog.hold`): a session open for a box the listing lacks, which the provider's status read confirms gone, is
closed; one whose box lists in the other state is closed and the other opened; a box of this router the listing has with
no open session gets one opened now. Each fix is a line with `corrected` (why) and a line in the router's log, and
`bazel --gpu boxes` shows the day's (`corrections`): never silent, wrong by one poll at most. Its one reader is
`unreported`. At the boot it is compacted to the sessions open or ended within `KEEP_SECS`.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: the session log's file, in the router's state directory
LOG_NAME = "sessions.jsonl"
#: the sessions the boot's compaction keeps: those open, or ended within this (a week: past any report's lag)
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


def rates(provider: Any) -> tuple[float, float, str]:
    """A provider's dollars an hour of a running box and of a stopped one (its disk alone; 0 where it bills none), at its
    price as last read (`cost`), and where the price came from."""
    found = getattr(provider, "price_read", None)
    return (float(provider.cost(60, 60)), float(provider.cost(0, 60)),
            found.source if found else "its settings' rates (no price read)")


class SessionLog:
    """THE SESSION LOG (the module's docstring): the open sessions by box, the closed ones, and the file they are kept
    in, loaded once; every method holds its lock."""

    def __init__(self, path: Path | None = None, now: Callable[[], float] = time.time):
        self._path, self.now = path, now
        self.lock = threading.RLock()
        self.open: dict[str, dict] = {}
        self.closed: list[dict] = []
        #: the file the sessions in memory were read from (a router's state directory moved: read again)
        self.loaded: Path | None = None

    @property
    def path(self) -> Path:
        if self._path is None:
            from fsla_devtools.graph import router

            return router.state_dir() / LOG_NAME
        return self._path

    def _load(self) -> None:
        path = self.path
        if self.loaded == path:
            return
        self.loaded, self.open, self.closed = path, {}, []
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("op") == "open":
                self.open[record["box"]] = record
            elif record.get("op") == "close" and record.get("box") in self.open:
                self.closed.append({**self.open.pop(record["box"]), "end": record["end"]})

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"t": round(self.now(), 1), **record}) + "\n")

    def _open(self, provider: str, instance: str, box: str, name: str, kind: str, dph: float, source: str,
              start: float, corrected: str | None) -> None:
        record = {"op": "open", "provider": provider, "instance": instance, "box": box, "name": name, "kind": kind,
                  "start": round(start, 1), "dph": round(dph, 4), "dph_source": source,
                  **({"corrected": corrected} if corrected else {})}
        self._append(record)
        self.open[box] = record

    def _close(self, box: str, why: str, end: float, corrected: str | None = None) -> None:
        session = self.open.pop(box)
        self._append({"op": "close", "box": box, "kind": session["kind"], "end": round(end, 1), "why": why,
                      **({"corrected": corrected} if corrected else {})})
        self.closed.append({**session, "end": end})

    def begin(self, provider: str, instance: str, box: str, name: str, kind: str, dph: float, source: str,
              corrected: str | None = None) -> bool:
        """The box reads `kind` (`running`, or `stopped`) from now: its open session of the other kind closed and one of
        this kind opened (none where it bills nothing so: a stopped box with no disk); nothing where one of this kind is
        open. Whether it changed the log."""
        with self.lock:
            self._load()
            now = self.now()
            held = self.open.get(box)
            if held and held["kind"] == kind:
                return False
            if held:
                self._close(box, f"now {kind}", now, corrected)
            if dph > 0:
                self._open(provider, instance, box, name, kind, dph, source, now, corrected)
            return True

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
        """The file rewritten to the sessions open or ended within `KEEP_SECS` (the boot's), through a renamed temporary
        file; how many were dropped."""
        now = self.now() if now is None else now
        with self.lock:
            self._load()
            kept = [s for s in self.closed if float(s["end"]) > now - KEEP_SECS]
            dropped = len(self.closed) - len(kept)
            lines = []
            for s in kept:
                lines.append({"op": "open", **{k: v for k, v in s.items() if k not in ("op", "end")}})
                lines.append({"op": "close", "box": s["box"], "kind": s["kind"], "end": round(float(s["end"]), 1),
                              "why": "kept by the boot's compaction"})
            lines += list(self.open.values())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text("".join(json.dumps(line) + "\n" for line in lines))
            tmp.replace(self.path)
            self.closed = kept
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


def corrections(since: float, path: Path | None = None) -> list[dict]:
    """The session log's fixes (`corrected` lines) since `since`, read from its file (`bazel --gpu boxes`)."""
    try:
        lines = (path or LOG.path).read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("corrected") and float(record.get("t") or 0) >= since:
            out.append(record)
    return out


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
    return found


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
    cap = settings.get("spend_cap_usd")
    if cap is None:
        return None, "its entry names no spend_cap_usd (a box is rented against a cap)"
    total, how = spent(kind, settings, now)
    if total is None:
        return None, how
    return round(float(cap) - total, 4), f"${total:.2f} spent of its ${float(cap):.2f} cap: {how}"


def refuse(kind: str, settings: dict, worst: float, now: float | None = None) -> None:
    """Refuse a start whose worst case (dollars) passes what is left under its provider's cap, or where nothing can be
    counted; nothing is rented."""
    room, how = left(kind, settings, now)
    if room is None:
        raise SystemExit(f"refused, nothing rented: {kind}: {how}")
    if worst > room:
        raise SystemExit(f"refused, nothing rented: {kind}: this box up to ${worst:.2f}, ${room:.2f} left ({how}); "
                         "its entry's spend_cap_usd is raised by hand to spend more")


def summary(kind: str, settings: dict, now: float | None = None) -> str:
    """The provider's spend as one line (`bazel --gpu status`)."""
    room, how = left(kind, settings, now)
    return f"{kind}: " + (f"${room:.2f} left: {how}" if room is not None else f"nothing can be spent: {how}")


__all__ = ["FAILED", "KEEP_SECS", "LOG", "LOG_NAME", "MEMBERS", "REPORTS", "Report", "SessionLog", "corrections", "left",
           "members", "rates", "read", "refuse", "spent", "summary"]
