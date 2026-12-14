"""THE BOX CONTROLLER: the router's one owner of its boxes (Blake, 2026-12-10: "How can spare rule only count existing
boxes, and why do we even need to track and state locally"; "anything that is related to life state is live queried,
potentially with in memory cache"). One a box pool (`boxpool.BoxPool.controller`), it lives in the placer's process, the
router's long-lived one (`placement.serve` makes each), and holds in that process's memory what the router knows of its
boxes: its provider's listing, read every `POLL_SECS` by its own thread (`Controller.poll`), and each instance's box as
the router last made it (`MEMORY`: its id, its address, its tunnels, what its host agent offers). No box's life is a
file: what a restart loses, the next boot reads again from the listing (`Controller.boot`).

EVERY ACTION ON A BOX RUNS HERE (`run_op`): a start on demand (the placer's), a start, stop, destroy, prepare, image or
status by hand (`bazel --gpu ...`, which asks the placer's socket: `box_run`), each a thread of this process whose output
is its instance's log (`router/box-<instance>.log`), and each running box's minder a thread too (`arm_minder`,
`gpu.mind`). One instance's actions hold its memory's lock (`Memory.lock`), so two never interleave.

WHOSE BOX: a box is this router's where its provider lists it labelled with the router's id (`boxes.ROUTER_LABEL`,
`router.ident`), and it is the executor instance its `boxes.INSTANCE_LABEL` names. A box the provider does not list is no
box at all, and a listed box without this router's label is never touched, only flagged (`found`).

THE BOOT (`Controller.boot`, once, before the first poll): the box states an older router kept as files (`gpu/*.json` in
the router's state directory, and its images' notes beside them) are removed, each said; each provider's listing is read,
every box labelled for one of this router's instances is taken into memory (`gpu.listed_box`), and a running one is
ADOPTED: the tunnels an earlier process of this router left to it are ended (`gpu.stray_tunnels`) and a start reaches it
again (its tunnels, its worker, what its agent offers, its minder).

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
- the provider's own resources kept to what it needs (its `reconcile`: Modal's older apps stopped);
- the box log reconciled with the listing (`reconcile`): a box the log has up that the listing lacks, and that the
  provider's own status read confirms gone, is recorded `end` (`by` `poll`) -- its session closed and its memory
  cleared where this router's memory names it (`gpu.settle_gone`), else at the provider's rate over its minutes
  (`estimated`); a box the listing has that the log never knew, seen in two polls running, is recorded as a `start`
  with `found`;
- the session log held to the listing (fsla_devtools.graph.spend: `SessionLog.hold`), each fix said;
- the spare rule's destroys (`expired`, each by `gpu.destroy` with its reason: under the box's lock, only while two reads
  still say STOPPED).

THE SPEND (fsla_devtools.graph.spend): the controller reads each provider's report of its spend ever in a thread of its
own (`Controller.report`, every entry's `report_secs`: a Nebius export can take minutes, so it never holds the poll),
and at its boot compacts the session log."""

from __future__ import annotations

import itertools
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fsla_devtools.graph import boxes, boxlog, spend

POLL_SECS = 60
#: how often the report thread looks whether a provider's report is due (its entry's `report_secs`)
REPORT_LOOK_SECS = 30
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
    `box` (its session is closed from it), `settle(provider, box, instance)` that close (it writes the `end` itself),
    `estimate(provider, box, now)` the `end`'s minutes and dollars. `strikes` carries the unknown boxes' polls between
    calls."""
    out: list[dict] = []
    known = {(r.get("provider"), r.get("box")) for r in records if r.get("event")}
    for b in boxlog.current(records, now):
        found = listed.get(b["provider"])
        if found is None:
            continue
        item = next((i for i in found if i["id"] == b["box"]), None)
        if item is not None:
            #: A BOX THE LISTING HAS STOPPED that the log still has up (its own guard powered it off, or a stop of ours
            #: not yet logged): recorded as a stop, by the poll, so `bazel --gpu boxes` never shows it idle past its hold
            if item.get("state") == "STOPPED" and b.get("state") != "stopped":
                out.append({"event": "stop", "provider": b["provider"], "box": b["box"], "name": b.get("name", ""),
                            "by": "poll"})
            continue
        if not confirm_gone(b["provider"], b["box"], b.get("name", "")):
            continue
        instance = booked_by(b["provider"], b["box"])
        if instance:
            #: its session closed and its state cleared, which writes the `end` itself (a box not yet settled is read
            #: again at the next poll)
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
        #: the destroy of a box the spare rule ends (`gpu.destroy`); a seam for tests
        self.destroyer: Callable[..., int] | None = None
        #: when each provider's report of its spend was last read (`report`)
        self.reported_at: dict[str, float] = {}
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
        """One poll (the module's docstring): the listings read, the providers' own resources,
        the box log reconciled and its events written, the spare rule's destroys; returns the events."""
        from fsla_devtools.graph import gpu

        now = self.now() if now is None else now
        listed = self.read()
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
        for kind, found in listed.items():
            if found is None:
                continue
            provider = self.provider(kind)[1]
            for line in spend.LOG.hold(kind, self.ours(kind), confirm_gone=lambda box, name, k=kind: confirm(k, box, name),
                                       rate=lambda p=provider, k=kind: spend.rates(p, k),
                                       instance_of=lambda i, k=kind: self.labelled(i).get(boxes.INSTANCE_LABEL) or k):
                print(f"router: the session log {line}", flush=True)
        stopped_at = {(b["provider"], b["box"]): b["stopped_at"] for b in boxlog.current(records, now)
                      if b["state"] == "stopped" and b.get("stopped_at")}
        self.destroy_expired(now, stopped_at)
        return events

    def booked_by(self, kind: str, box: str) -> str | None:
        """The instance whose memory (`MEMORY`) names `box`: its session is closed from it."""
        for name in self.names(kind):
            state = MEMORY.get(name)
            if state and (state.get("box") or {}).get("id") == box:
                return name
        return None

    def boot(self, folder: Path | None = None) -> list[str]:
        """THE BOOT (the module's docstring): the box states of files removed (`gpu/*.json`, each said), each provider's
        listed boxes of this router taken into memory (`gpu.listed_box`), and each running one adopted: the tunnels an
        earlier process of this router left ended (`gpu.stray_tunnels`), and a start on it (`run_op`) reaches it again.
        Returns the instances adopted."""
        from fsla_devtools.graph import gpu, router

        folder = folder or router.state_dir()
        dropped = spend.LOG.compact(self.now())
        if dropped:
            print(f"router: the session log compacted ({dropped} sessions ended past {spend.KEEP_SECS} s dropped)",
                  flush=True)
        for old in sorted((folder / "gpu").glob("*.json")):
            old.unlink(missing_ok=True)
            print(f"router: removed {old}: a box's life is read from its provider's listing, never a file", flush=True)
        adopted = []
        for kind, found in self.read().items():
            if found is None:
                continue
            settings, provider = self.provider(kind)
            for name in self.names(kind):
                state = gpu.listed_box(provider, kind, settings, name, gpu._served(name)[2], None, listed=found)
                if not state or state.get("state") != "running":
                    continue
                for pid in gpu.stray_tunnels(name):
                    gpu.end_process(pid)
                    print(f"router: ended the tunnel {pid} an earlier router left to the {name} box", flush=True)
                run_op(name, [["--provider", name, "start", "--command", ADOPT_COMMAND]], folder / f"box-{name}.log")
                adopted.append(name)
                print(f"router: adopting the running {kind} box {state['box']['id']} as {name}", flush=True)
        return adopted

    def destroy_expired(self, now: float, stopped_at: dict[tuple[str, str], float]) -> list[str]:
        """The spare rule's destroys (`expired`), each by `gpu.destroy` of the box's instance with its reason (it closes
        the box's session, writes its `end`, `by` `stopped_expiry`, and leaves its image alone); a destroy that fails is tried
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

    def report(self, now: float | None = None) -> list[str]:
        """Each served provider's report of its spend ever read where its entry's `report_secs` passed since the last
        (`spend.read`); a line a read."""
        now = self.now() if now is None else now
        said = []
        for kind in dict.fromkeys(self.served()):
            settings, provider = self.provider(kind)
            last = self.reported_at.get(kind)
            if last is not None and now - last < float(settings["report_secs"]):
                continue
            self.reported_at[kind] = now
            got = spend.read(kind, provider, now)
            said.append(f"{kind}'s spend ever ${got.dollars:.2f} ({got.source})" if got.dollars is not None else
                        f"{kind}'s spend was not read ({got.source}: {got.why})")
        return said

    def report_loop(self, stop: threading.Event) -> None:
        while True:
            try:
                for line in self.report():
                    print(f"router: {line}", flush=True)
            except Exception as error:  # noqa: BLE001 -- a read that fails is tried again at the next
                print(f"router: the spend read failed: {error!r}", file=sys.stderr, flush=True)
            if stop.wait(REPORT_LOOK_SECS):
                return

    def run(self, stop: threading.Event) -> None:
        try:
            self.boot()
        except Exception as error:  # noqa: BLE001 -- a boot that fails adopts nothing; each start finds its box by its labels
            print(f"router: the box boot failed: {error!r}", file=sys.stderr, flush=True)
        while True:
            try:
                self.poll()
            except Exception as error:  # noqa: BLE001 -- a poll that fails is tried again at the next
                print(f"router: the box poll failed: {error!r}", file=sys.stderr, flush=True)
            if stop.wait(POLL_SECS):
                return

    def start(self) -> threading.Event:
        """Its poll and its report, each a thread of its own; it is the controller of each kind it serves
        (`CONTROLLERS`)."""
        kinds = self.served()
        CONTROLLERS.update(dict.fromkeys(kinds, self))
        stop = threading.Event()
        label = ",".join(kinds)
        threading.Thread(target=self.run, args=(stop,), daemon=True, name=f"box-control {label}").start()
        threading.Thread(target=self.report_loop, args=(stop,), daemon=True, name=f"spend-report {label}").start()
        return stop


#: THE CONTROLLER OF EACH PROVIDER KIND this process runs (`Controller.start`: one a box pool, `boxpool.BoxPool.controller`),
#: which the minders ask (`extra`, `controller_of`); none in a process that runs none
CONTROLLERS: dict[str, Controller] = {}


def controller_of(kind: str) -> Controller | None:
    """The controller of provider kind `kind` in this process, or None."""
    return CONTROLLERS.get(kind)


#: the command a box is adopted for at the boot (its start's `--command`)
ADOPT_COMMAND = "router"


class Memory:
    """THE ROUTER'S MEMORY OF ITS BOXES: each instance's box as its last action left it (`gpu.read_state` and
    `gpu.write_state` read and write it, a copy each way), the recipe each kind's newest saved image was prepared by
    (`images`), and one lock an instance (`lock`), which every action on its box holds."""

    def __init__(self) -> None:
        self.states: dict[str, dict] = {}
        self.images: dict[str, str] = {}
        self.locks: dict[str, threading.RLock] = {}
        self.guard = threading.Lock()

    def get(self, name: str) -> dict | None:
        with self.guard:
            state = self.states.get(name)
            return json.loads(json.dumps(state)) if state is not None else None

    def put(self, name: str, state: dict | None) -> None:
        """Instance `name`'s box as it now is; the change told to its box pool, which tells the router
        (`boxpool.memory_changed`: a `UnitEvent`)."""
        with self.guard:
            old = self.states.get(name)
            if state is None:
                self.states.pop(name, None)
            else:
                self.states[name] = json.loads(json.dumps(state))
        from fsla_devtools.graph import boxpool

        boxpool.memory_changed(name, old, state)

    def names(self) -> list[str]:
        with self.guard:
            return list(self.states)

    def lock(self, name: str) -> threading.RLock:
        with self.guard:
            return self.locks.setdefault(name, threading.RLock())

    def clear(self) -> None:
        with self.guard:
            self.states.clear()
            self.images.clear()


MEMORY = Memory()

#: the file a thread's output goes to (`_Routed`): an action's log, a minder's
_OUT = threading.local()


class _Routed:
    """This process's standard output or error, routed by thread: a thread that set `_OUT.file` writes there, every
    other thread to the stream it replaced, so each action's and minder's prints are its own log's."""

    def __init__(self, base: Any) -> None:
        self.base = base

    def write(self, text: str) -> int:
        (getattr(_OUT, "file", None) or self.base).write(text)
        return len(text)

    def flush(self) -> None:
        out = getattr(_OUT, "file", None)
        (out or self.base).flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)


def route_output() -> None:
    """Route this process's standard output and error by thread (`_Routed`), once."""
    if not isinstance(sys.stdout, _Routed):
        sys.stdout = _Routed(sys.stdout)
    if not isinstance(sys.stderr, _Routed):
        sys.stderr = _Routed(sys.stderr)


class Op:
    """ONE ACTION ON AN INSTANCE'S BOX, a thread of this process (`run_op`): the `bazel --gpu` words of each of its
    commands, run in turn (`gpu.run`) until one fails; its output its log; `returncode` None while it runs, then the
    exit of its last command (`poll`, as a process's); then each of `ended` is called."""

    def __init__(self, ident: int, name: str, argvs: list[list[str]], log: Path) -> None:
        self.id, self.name, self.argvs, self.log = ident, name, argvs, log
        self.returncode: int | None = None
        #: what is called once it has ended (its box pool's word to the router: `boxpool.BoxPool.start_failed`)
        self.ended: list[Callable[[], None]] = []
        self.thread = threading.Thread(target=self.run, daemon=True, name=f"box {name}: {' '.join(argvs[-1])}")

    def poll(self) -> int | None:
        return self.returncode

    def run(self) -> None:
        from fsla_devtools.graph import boxes, gpu

        code = 1
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", buffering=1) as out:
            _OUT.file = out
            try:
                for argv in self.argvs:
                    print(f"gpu: {' '.join(argv)} (action {self.id}, {time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
                    try:
                        code = gpu.run(argv)
                    except boxes.Preempted as gone:
                        print(f"gpu: {gone}", file=sys.stderr)
                        code = boxes.PREEMPTED_EXIT
                    except SystemExit as said:
                        if isinstance(said.code, int) or said.code is None:
                            code = int(said.code or 0)
                        else:
                            print(said.code, file=sys.stderr)
                            code = 1
                    except Exception:  # noqa: BLE001 -- an action's failure is its exit, never the router's
                        traceback.print_exc()
                        code = 1
                    if code:
                        break
                print(f"gpu: action {self.id} exit {code}", flush=True)
            finally:
                _OUT.file = None
                self.returncode = code
        for then in list(self.ended):
            try:
                then()
            except Exception:  # noqa: BLE001 -- what waits on its end never fails the action
                traceback.print_exc()


#: every action run in this process, by its id (`box_op`), and each instance's last (`starting`)
OPS: dict[int, Op] = {}
LAST: dict[str, Op] = {}
_IDS = itertools.count(1)


def run_op(name: str, argvs: list[list[str]], log: Path) -> Op:
    """Run an action on instance `name`'s box (`Op`) in a thread of this process; returns it at once."""
    route_output()
    op = Op(next(_IDS), name, argvs, log)
    OPS[op.id] = op
    LAST[name] = op
    op.thread.start()
    return op


#: each instance's minder (`arm_minder`): the thread that minds its box, and the token it minds by
MINDERS: dict[str, object] = {}


def arm_minder(name: str, log: Path) -> object:
    """THE MINDER of instance `name`'s box (`gpu.mind`), a thread of this process whose output is `log`; a minder armed
    again replaces the one before it, which ends at its next look (`minding`)."""
    from fsla_devtools.graph import gpu

    route_output()
    token = object()
    MINDERS[name] = token

    def mind() -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", buffering=1) as out:
            _OUT.file = out
            try:
                gpu.mind(name, token=token)
            except (SystemExit, Exception):  # noqa: BLE001 -- a minder's end is its own log's
                traceback.print_exc()
            finally:
                _OUT.file = None

    threading.Thread(target=mind, daemon=True, name=f"minder {name}").start()
    return token


def minding(name: str, token: object | None) -> bool:
    """Whether the minder of `token` is still instance `name`'s (no token: a minder no one replaces)."""
    return token is None or MINDERS.get(name) is token


__all__ = ["CONTROLLERS", "MEMORY", "POLL_SECS", "REPORT_LOOK_SECS", "UNKNOWN_POLLS", "UP_STATES", "Controller", "Memory",
           "Op", "arm_minder", "minding", "reconcile", "route_output", "run_op"]
