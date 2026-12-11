"""THE BOX CONTROLLER: the router's knowledge of its boxes, read live from each provider's own listing (Blake,
2026-12-10: "How can spare rule only count existing boxes, and why do we even need to track and state locally"; "anything
that is related to life state is live queried, potentially with in memory cache"). It lives in the placer's process,
the router's long-lived one (`placement.serve` makes it), and keeps each provider's listing in memory, read every
`POLL_SECS` by its own thread (`Controller.poll`).

WHOSE BOX: a box is this router's where its provider lists it labelled with the router's id (`boxes.ROUTER_LABEL`,
`router.ident`), and it is the executor instance its `boxes.INSTANCE_LABEL` names. A box the provider does not list is no
box at all, and a listed box without this router's label is never touched, only flagged (`found`).

THE SPARE RULE (`Controller.ranked`, Blake 2026-12-03: the box holding the freshest copies of the staged inputs is the
one kept), for each provider: its listed boxes of this router, ranked by their last use -- a running box is in use now;
else the placer's memory of its instance's last step's end, or its `boxes.LAST_USED_LABEL` (written at each of our
stops), the later; a tie to the newer-created. The first is KEPT; every other is EXTRA (`extra`): one the minder ends at
its idle hold is destroyed, not stopped, and one already stopped is destroyed at the next poll (`expired`). The kept box,
once stopped longer than its entry's `stopped_keep_secs`, is destroyed too. A stopped box is stopped since its `stop`
event in the box log, else since the poll first saw it so.

THE POLL (`Controller.poll`, every `POLL_SECS` = 60 s: one listing call a provider, no money; the minute a box can run
unlogged is under the 195 s at which a box is called abandoned, `boxlog.SLACK_SECS`), per provider whose listing answered
(one that did not is skipped, never read as empty):
- the labels' backfill, once after the router's start (`backfill`): each listed box a state of this machine names that
  carries no router label is given its labels;
- the provider's own resources kept to what it needs (its `reconcile`: Modal's older apps stopped);
- the box log reconciled with the listing (`reconcile`): a box the log has up that the listing lacks, and that the
  provider's own status read confirms gone, is recorded `end` (`by` `poll`) -- booked in the spend book where a state of
  this machine names it (`gpu.settle_gone`), else at the provider's rate over its minutes (`estimated`); a box the
  listing has that the log never knew, seen in two polls running, is recorded as a `start` with `found`;
- the spare rule's destroys (`expired`, each by `gpu.destroy` with its reason: under the box's lock, only while two reads
  still say STOPPED)."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from fsla_devtools.graph import boxes, boxlog

POLL_SECS = 60
#: the polls an unknown box is seen in before it is recorded
UNKNOWN_POLLS = 2
#: a provider's states of a box that is up (in use now, for the spare rule)
UP_STATES = ("RUNNING", "STARTING")


def reconcile(records: list[dict], listed: dict[str, list[dict] | None], now: float, *,
              confirm_gone: Callable[[str, str, str], bool], booked_by: Callable[[str, str], str | None],
              settle: Callable[[str, str, str], bool], estimate: Callable[[str, dict, float], dict],
              strikes: dict[tuple[str, str], int]) -> list[dict]:
    """The events (each `{"event", "provider", "box", "name", ...}`) the log lacks, from its `records`, each provider's
    `listed` boxes (None where it did not answer), and the provider's reads: `confirm_gone(provider, box, name)` its own
    status read of a box the listing lacks, `booked_by(provider, box)` the instance whose state of this machine names
    `box` (its session is booked from it), `settle(provider, box, instance)` that booking (it writes the `end` itself),
    `estimate(provider, box, now)` the `end`'s minutes and dollars. `strikes` carries the unknown boxes' polls between
    calls."""
    out: list[dict] = []
    known = {(r.get("provider"), r.get("box")) for r in records if r.get("event")}
    for b in boxlog.current(records, now):
        found = listed.get(b["provider"])
        if found is None or b["box"] in {i["id"] for i in found}:
            continue
        if not confirm_gone(b["provider"], b["box"], b.get("name", "")):
            continue
        instance = booked_by(b["provider"], b["box"])
        if instance:
            #: booked in the spend book and its state cleared, which writes the `end` itself (a box not yet settled is
            #: read again at the next poll)
            settle(b["provider"], b["box"], instance)
            continue
        out.append({"event": "end", "provider": b["provider"], "box": b["box"], "name": b.get("name", ""), "gone": True,
                    "by": "poll", "estimated": True, **estimate(b["provider"], b, now)})
    for kind, found in listed.items():
        if found is None:
            continue
        here = {i["id"] for i in found}
        for gone in [k for k in strikes if k[0] == kind and k[1] not in here]:
            del strikes[gone]
        for item in found:
            key = (kind, item["id"])
            if key in known:
                strikes.pop(key, None)
                continue
            strikes[key] = strikes.get(key, 0) + 1
            if strikes[key] >= UNKNOWN_POLLS:
                del strikes[key]
                out.append({"event": "start", "provider": kind, "box": item["id"], "name": item.get("name", ""),
                            "command": None, "pid": None, "found": True, "state": item.get("state")})
                known.add(key)
    return out


class Controller:
    """The router's boxes as its providers list them (`listed`, by kind; None where a listing did not answer), the spare
    rule over them and the poll that keeps them (the module's docstring). `placer`, where given, is the placer it lives
    beside: its memory of each instance's last step's end (`last_end`) is a box's last use."""

    def __init__(self, placer: Any = None, kinds: list[str] | None = None, now: Callable[[], float] = time.time):
        self.placer, self.kinds, self.now = placer, kinds, now
        self.listed: dict[str, list[dict] | None] = {}
        self.cache: dict[str, tuple[dict, Any]] = {}
        self.strikes: dict[tuple[str, str], int] = {}
        #: the boxes first seen listed STOPPED, by the poll's clock (`expired`)
        self.stopped_seen: dict[tuple[str, str], float] = {}
        #: the kinds whose listed boxes the labels' backfill has read (`backfill`)
        self.backfilled: set[str] = set()
        #: the destroy of a box the spare rule ends (`gpu.destroy`); a seam for tests
        self.destroyer: Callable[..., int] | None = None
        self.lock = threading.Lock()

    # -- the providers -----------------------------------------------------------------------------------------------

    def served(self) -> list[str]:
        from fsla_devtools.graph import router

        if self.kinds is not None:
            return self.kinds
        routing = router.settings()
        return list(dict.fromkeys(e["kind"] for e in (router.providers(routing) if routing else [])))

    def provider(self, kind: str) -> tuple[dict, Any]:
        """A provider kind's settings (filled) and its provider."""
        from fsla_devtools.graph import gpu

        if kind not in self.cache:
            _, settings, _, _ = gpu._served(kind)
            self.cache[kind] = (settings, boxes.provider(kind, settings))
        return self.cache[kind]

    def names(self, kind: str) -> list[str]:
        """The instances the router's entry of `kind` runs (`router.instance_name`), the first the kind's."""
        from fsla_devtools.graph import router

        routing = router.settings()
        return [e["name"] for e in (router.providers(routing) if routing else []) if e["kind"] == kind] or [kind]

    # -- the boxes ---------------------------------------------------------------------------------------------------

    @staticmethod
    def labelled(item: dict) -> dict:
        return item.get("labels") or {}

    def ours(self, kind: str) -> list[dict]:
        """The boxes of `kind` the provider lists labelled with this router's id (none where its listing did not
        answer)."""
        from fsla_devtools.graph import router

        ident = router.ident()
        return [i for i in self.listed.get(kind) or [] if self.labelled(i).get(boxes.ROUTER_LABEL) == ident]

    def box_of(self, name: str) -> dict | None:
        """The listed box of this router that instance `name` (`router.instance_name`) is, or None."""
        from fsla_devtools.graph import router

        return next((i for i in self.ours(router.kind_of_name(name))
                     if self.labelled(i).get(boxes.INSTANCE_LABEL) == name), None)

    def last_use(self, item: dict, now: float) -> float:
        """A box's last use: a box up is in use now; else the placer's memory of its instance's last step's end or its
        `boxes.LAST_USED_LABEL`, the later."""
        if item.get("state") in UP_STATES:
            return now
        labels = self.labelled(item)
        remembered = (getattr(self.placer, "last_end", None) or {}).get(labels.get(boxes.INSTANCE_LABEL), 0.0)
        try:
            marked = float(labels.get(boxes.LAST_USED_LABEL) or 0.0)
        except ValueError:
            marked = 0.0
        return max(float(remembered or 0.0), marked)

    def ranked(self, kind: str, now: float | None = None) -> list[dict]:
        """THE SPARE RULE's order: this router's listed boxes of `kind`, the most recently used first, a tie to the
        newer-created; the first is kept."""
        now = self.now() if now is None else now
        return sorted(self.ours(kind), key=lambda i: (self.last_use(i, now), float(i.get("created") or 0.0)),
                      reverse=True)

    def extra(self, name: str) -> bool | None:
        """Whether instance `name`'s box is EXTRA (another box of its provider is kept: `ranked`); None where the
        listing names no box of this router for it (the minder then stops its box, the safe side)."""
        from fsla_devtools.graph import router

        mine = self.box_of(name)
        if mine is None:
            return None
        return self.ranked(router.kind_of_name(name))[0]["id"] != mine["id"]

    def expired(self, now: float, stopped_at: dict[tuple[str, str], float]) -> list[tuple[str, dict, str]]:
        """THE SPARE RULE's destroys, each `(kind, box, why)`: a stopped box that is not kept, and the kept one stopped
        longer than its entry's `stopped_keep_secs` (`stopped_at`: each box's `stop` in the box log; one the log does
        not know stopped since the poll first saw it so). A box up is never in it."""
        out = []
        for kind in self.listed:
            if self.listed[kind] is None:
                continue
            here = {i["id"] for i in self.listed[kind] if i.get("state") == "STOPPED"}
            for gone in [k for k in self.stopped_seen if k[0] == kind and k[1] not in here]:
                del self.stopped_seen[gone]
            order = self.ranked(kind, now)
            keep = self.provider(kind)[0].get("stopped_keep_secs")
            for n, item in enumerate(order):
                if item.get("state") != "STOPPED":
                    continue
                since = stopped_at.get((kind, item["id"]), self.stopped_seen.setdefault((kind, item["id"]), now))
                if n:
                    out.append((kind, item, "stopped and extra: another box of its provider was used more recently"))
                elif keep is not None and now - since > keep:
                    out.append((kind, item, f"the provider's last box, stopped past its keep ({keep} s)"))
        return out

    # -- the poll ----------------------------------------------------------------------------------------------------

    def read(self) -> dict[str, list[dict] | None]:
        """Each served provider's listing read now and kept (`listed`); a listing that fails is None, never empty."""
        listed: dict[str, list[dict] | None] = {}
        for kind in dict.fromkeys(self.served()):
            try:
                listed[kind] = self.provider(kind)[1].listing()
            except (SystemExit, Exception) as error:  # noqa: BLE001 -- a poll never fails the router, nor reads a failure as empty
                print(f"router: the {kind} listing was not read: {error}", file=sys.stderr, flush=True)
                listed[kind] = None
        with self.lock:
            self.listed = listed
        return listed

    def poll(self, now: float | None = None) -> list[dict]:
        """One poll (the module's docstring): the listings read, the labels' backfill, the providers' own resources,
        the box log reconciled and its events written, the spare rule's destroys; returns the events."""
        from fsla_devtools.graph import gpu

        now = self.now() if now is None else now
        listed = self.read()
        self.backfill(listed)
        for kind in listed:
            tidy = getattr(self.provider(kind)[1], "reconcile", None)
            if tidy:
                try:
                    tidy()
                except (SystemExit, Exception) as error:  # noqa: BLE001 -- never fails the poll
                    print(f"router: the {kind} reconcile failed: {error}", file=sys.stderr, flush=True)

        def confirm(kind: str, box: str, name: str) -> bool:
            seen = self.provider(kind)[1].status(boxes.Box(kind=kind, id=box, name=name))
            return seen.state == "GONE" and seen.verified

        def settle(kind: str, box: str, instance: str) -> bool:
            settings, provider = self.provider(kind)
            return gpu.settle_gone(instance, provider, settings, box)

        def estimate(kind: str, b: dict, at: float) -> dict:
            _, provider = self.provider(kind)
            minutes = max(0.0, (at - b["started"]) / 60.0)
            if getattr(provider, "ends_at_cap", False) and b.get("minutes"):
                minutes = min(minutes, b["minutes"] + 1)
            return {"minutes": round(minutes, 1), "running_minutes": round(minutes, 1),
                    "dollars": provider.cost(minutes, minutes)}

        records = boxlog.read()
        events = reconcile(records, listed, now, confirm_gone=confirm, booked_by=self.booked_by, settle=settle,
                           estimate=estimate, strikes=self.strikes)
        for e in map(dict, events):
            what, kind, box, name = e.pop("event"), e.pop("provider"), e.pop("box"), e.pop("name", "")
            boxlog.event(what, kind, box, name, **e)
            print(f"router: the poll recorded the {'FOUND start' if e.get('found') else what} of {kind} box {box} "
                  f"({name})", flush=True)
        stopped_at = {(b["provider"], b["box"]): b["stopped_at"] for b in boxlog.current(records, now)
                      if b["state"] == "stopped" and b.get("stopped_at")}
        self.destroy_expired(now, stopped_at)
        return events

    def booked_by(self, kind: str, box: str) -> str | None:
        """The instance whose state of this machine names `box`: its session is booked from that state."""
        from fsla_devtools.graph import gpu

        for name in self.names(kind):
            state = gpu.read_state(name)
            if state and (state.get("box") or {}).get("id") == box:
                return name
        return None

    def backfill(self, listed: dict[str, list[dict] | None]) -> list[str]:
        """THE LABELS' BACKFILL, once for each kind whose listing answered: each listed box a state of this machine names
        and that carries no router label (`boxes.ROUTER_LABEL`) labelled (`gpu.label`); the box ids labelled."""
        from fsla_devtools.graph import gpu

        done = []
        for kind, found in listed.items():
            if found is None or kind in self.backfilled:
                continue
            self.backfilled.add(kind)
            bare = {i["id"] for i in found if boxes.ROUTER_LABEL not in (i.get("labels") or {})}
            for name in self.names(kind):
                state = gpu.read_state(name)
                if not state or not state.get("box") or state["box"].get("id") not in bare:
                    continue
                record = state["box"]
                box = boxes.Box(kind=kind, id=str(record["id"]), name=record.get("name", ""),
                                created=float(record.get("created") or 0.0))
                minutes = state.get("minutes") or self.provider(kind)[0].get("minutes")
                end = box.created + minutes * 60 if box.created and minutes else None
                stopped = state.get("state") == "stopped"
                used = state.get("last_used") or state.get("registered_at") or box.created
                marks = boxes.labels(name, state.get("command"), end=end, recipe=state.get("recipe"),
                                     last_used=used if stopped else None)
                if gpu.label(self.provider(kind)[1], box, marks):
                    done.append(box.id)
                    print(f"router: labelled the {kind} box {box.id} ({name}) as this router's: {marks}", flush=True)
        return done

    def destroy_expired(self, now: float, stopped_at: dict[tuple[str, str], float]) -> list[str]:
        """The spare rule's destroys (`expired`), each by `gpu.destroy` of the box's instance with its reason (it books
        the box, writes its `end`, `by` `stopped_expiry`, and leaves its image alone); a destroy that fails is tried
        again at the next poll. Returns the box ids destroyed."""
        from fsla_devtools.graph import gpu

        done = []
        for kind, item, why in self.expired(now, stopped_at):
            name = self.labelled(item).get(boxes.INSTANCE_LABEL) or kind
            print(f"router: the {kind} box {item['id']} ({name}) is {why}: destroying it", flush=True)
            try:
                if (self.destroyer or gpu.destroy)(name, expired=why, found=item) == 0:
                    done.append(item["id"])
                    self.stopped_seen.pop((kind, item["id"]), None)
            except (SystemExit, Exception) as error:  # noqa: BLE001 -- never fails the poll; tried again at the next
                print(f"router: the destroy of the {kind} box {item['id']} failed: {error}", file=sys.stderr, flush=True)
        return done

    def run(self, stop: threading.Event) -> None:
        while True:
            try:
                self.poll()
            except Exception as error:  # noqa: BLE001 -- a poll that fails is tried again at the next
                print(f"router: the box poll failed: {error!r}", file=sys.stderr, flush=True)
            if stop.wait(POLL_SECS):
                return

    def start(self) -> threading.Event:
        stop = threading.Event()
        threading.Thread(target=self.run, args=(stop,), daemon=True, name="box-control").start()
        return stop


__all__ = ["POLL_SECS", "UNKNOWN_POLLS", "UP_STATES", "Controller", "reconcile"]
