"""THE BOX POOL, one provider of the router's (docs/specs/router/providers.md#providers): a provider entry's boxes
(Nebius, Modal: one implementation, each vendor a `boxes.BoxApi`), each instance a unit (`router.providers`: its
scheduler `<KIND>_<i>`, its worker API port, its memory and minder) up to the entry's `max_boxes`. It quotes a step on
each of its units by the rules of [placement](placement.md#placement): its platforms must offer every need the step
declares, its health (its key file, no failed start in `FAULT_SECS` unless warm since), the life a step fits (a warm
box's end, a fresh one's `minutes`, `boxes.END_MARGIN_SECS`), no second box for a short queue behind a starting one, its
spend cap's room -- the cap less the spend, less each of its account's boxes' RESERVATION (the worst case of the steps
on it, `reservation`) and every live quote but the step's own -- for the step's worst case, the increase it makes to
its box's reservation (`Account.increase`), and the money: a warm box's marginal idle end, a cold one's start and run,
at its price (`Prices`, refreshed off the dispatch path).
Placed where its unit must start, it starts the box on demand (`bazel --gpu --provider <instance> start --for-secs`, a
thread of the router's process: `boxctl.run_op`) and logs the start for its command.

THE POOL TELLS THE ROUTER WHAT BECOMES OF ITS UNITS (`providers.UnitEvent`, `Provider.tell`): `starting` when it starts
a box on demand; `start_failed` when that start fails (a fault, or none for a preemption past its retries), and at its end the
box it left; and every change of an instance's box in the router's memory (`boxctl.Memory.put`, `memory_changed`): `up`
(running, its tunnel open: `gpu.up`), `stopped` (a box kept but not up) and `lost` (no box any more). A box's minder that
finds its tunnel closed says so the same way (`box_changed`). So `gpu.start`'s success, `gpu.settle_gone`, a destroy, a
preemption and the minder's stop each reach the router as the memory write they make."""
from __future__ import annotations

import sqlite3
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fsla_devtools.graph import boxlog, queue, spend
from fsla_devtools.graph.providers import QUEUED_LOGGED, Option, Provider, Reserved, Step, UnitEvent

#: a provider whose start failed is not placed on for this long
FAULT_SECS = 600
#: how long a price holds before it is read again
PRICE_SECS = 86400
#: the command a box started on demand is named for where its step carried no command id
ROUTER_COMMAND = "router"
#: the needs of a plan's need set that ask every GPU slot of a unit (`Account.laid`), and every slot of every kind
#: (fsla_devtools.graph.platforms.GRANTS')
EXCLUSIVE, QUIET = "gpu_exclusive", "host_quiet"
#: how stale the pool's reading of a box's state may be
LOOK_SECS = 0.5
#: each provider kind's box pool the router's placer holds in this process (`placement.Placer`, kept across a reload): a
#: box's minder reads its pool's memory (`book_of`)
POOLS: dict[str, BoxPool] = {}


class BoxPool(Provider):
    """One provider entry's boxes (the module docstring): `starts` the starts it made (each instance's `boxctl.Op`),
    `ready` when each start under way should have its worker ready, `faults` each instance's last failed start, and
    `last_end` each instance's last step's end (its marginal money's idle end, and the spare rule's last use)."""

    def __init__(self, entries: list[dict], copy_rate: float, now: Callable[[], float] = time.time,
                 folder: Path | None = None, starter: Callable[[str, list[str], Path], Any] | None = None,
                 log: Callable[[str, dict], None] | None = None, account: Account | None = None):
        self.kind = entries[0]["kind"]
        self.folder = folder or Path(".")
        self.starter = starter or self.spawn
        self.log = log or (lambda what, record: None)
        #: THE ACCOUNT it draws on (`Account`, shared by every pool of that account): its money and its price list
        self.account = account if account is not None else Account(self.kind)
        self.account.pools.append(self)
        spend.MEMBERS.setdefault(self.account.ident, set()).add(self.kind)
        self.starts: dict[str, Any] = {}
        self.ready: dict[str, float] = {}
        self.faults: dict[str, tuple[float, str]] = {}
        self.last_end: dict[str, float] = {}
        self.boxes: dict[str, tuple[float, dict | None, bool]] = {}
        #: what the router told it that its minders keep a box by (`boxlog.PlanBook`): its boxes' minders read it
        self.book = boxlog.PlanBook()
        #: one start's end is told once, from its thread or from a quote, whichever looks first
        self.guard = threading.Lock()
        #: the pool's box controller (`boxctl.Controller`): its listing, poll and spend report, started by the router
        self.controller: Any = None
        super().__init__(entries, copy_rate, now)

    def refuses(self, entry: dict, s: Step) -> str | None:
        why = self.box_refuses(entry, s) if not s.cpu else None
        return why or self.healthy(entry)

    def queue_wait(self, entry: dict, s: Step, ready: float, card: dict | None = None) -> float:
        """A box's queue's wait after `ready` (`queue.wait`, over the steps placed on the pool's boxes)."""
        return queue.wait(entry, s, ready, self.holds, card)

    def lacks(self, entry: dict, properties: dict) -> str:
        return "none by its entry: its box's agent offers less than its platforms grant"

    def place(self, quote_id: str, held: Reserved, offer: Option | None = None, s: Step | None = None) -> None:
        """The step placed on one of the pool's units; where the unit's box is neither up nor starting it is STARTED ON
        DEMAND for the step (a box too short-lived replaced, destroyed first), and the start logged for its command."""
        super().place(quote_id, held, offer, s)
        if s is not None:
            #: an admitted plan's step laid out for it is its own now: its hold holds that money
            self.account.consume(s)
        name = self.entries[held.scheduler]["name"]
        if offer is None or s is None or offer.warm or self.starting(name):
            return
        from fsla_devtools.graph import boxes

        #: a box too short-lived is DESTROYED, never stopped: a stopped box resumes with its own creation and
        #: `minutes` (its watchdog's cap, `gpu.start`'s end), so a stop and a start would hand back the same short
        #: life and every step after would replace it again (live, T143 2026-11-29: four resumes of one box)
        replace = "destroy" if offer.replace else None
        self.starts[name] = self.starter(name, start_command(name, s.timeout, replace, s.command, s.pid, s.idle_hold),
                                         self.folder / f"box-{name}.log")
        self.ready[name] = self.now() + offer.start_wait
        self.unit_event(name, "starting")
        op = self.starts[name]
        ended = getattr(op, "ended", None)
        if ended is not None:
            ended.append(lambda: self.start_failed(name))
            if op.poll() is not None:
                self.start_failed(name)
        from fsla_devtools.graph import placement

        self.log("start", {"command": s.command, "provider": self.kind, "step": s.digest, "program": s.program,
                           "needs": placement.needs_of(s.properties, s.cpu), "instance": name,
                           "box": boxes.box_name(self.kind, "<time>", s.command, name)})

    def on(self, event: Any) -> None:
        """Every event into its memory (`book`); a step of one of its units ended: its hold let go and its instance's
        last step's end noted; a plan's progress and its end: its steps laid out on the account kept to those left
        (`Account.trim`), let go (`Account.drop`)."""
        from fsla_devtools.graph.providers import CommandEnded, PlanProgress, StepEnded

        super().on(event)
        self.book.on(event)
        if isinstance(event, PlanProgress):
            #: its steps done (Bazel's report, the router's own end): no more of them laid out than are left
            self.account.trim(event.command, event.remaining)
        elif isinstance(event, CommandEnded):
            self.account.drop(event.command)
        if isinstance(event, StepEnded) and event.unit in self.entries:
            self.last_end[self.entries[event.unit]["name"]] = self.now()
            if event.worker_start_at:
                #: THE FIRST STEP OF ITS UNIT'S LAST START (its row of `cold_starts`), off the router's lock
                threading.Thread(target=cold_first_step, args=(self.entries[event.unit]["name"],
                                                               float(event.worker_start_at)),
                                 daemon=True, name="cold start's first step").start()

    def reconfigure(self, entries: list[dict], copy_rate: float) -> None:
        super().reconfigure(entries, copy_rate)
        self.boxes.clear()

    def box(self, name: str) -> tuple[dict | None, bool]:
        """A provider's box's (`name`: its kind, or `<kind>-<n>` for its other boxes, `router.instance_name`) state and
        whether its worker is warm (up: running, its tunnel open), looked at at most every `LOOK_SECS`."""
        from fsla_devtools.graph import gpu

        held = self.boxes.get(name)
        now = time.monotonic()
        if held is None or now - held[0] >= LOOK_SECS:
            state = gpu.read_state(name)
            held = (now, state, gpu.up(state))
            self.boxes[name] = held
        return held[1], held[2]

    @staticmethod
    def start_estimate(entry: dict, state: dict | None) -> tuple[float, float, str]:
        """THE START THE PLACER WOULD MAKE, its wait and billed part, its entry's configured seconds of its kind
        (`boxes.start_secs`, Blake 2026-12-10: "any constants of the provider is part of its configuration we need to
        tune properly"): a resume where the box is stopped and the provider resumes, else a create; a rebuild of the
        image where one is owed (`gpu.rebuild_owed`: the image or the box was prepared by another recipe than the one
        now) and the provider names one."""
        from fsla_devtools.graph import boxes, gpu

        stopped = bool(state and state.get("state") == "stopped")
        secs, kind = boxes.start_secs(entry["settings"], stopped, gpu.rebuild_owed(entry, state))
        #: ITS OWN STARTS' TIMES, where its kind has `COLD_MIN` complete ones under the present release (amendment 2)
        measured = COLD.get((entry["kind"], kind))
        if measured is not None and measured[2] >= COLD_MIN:
            return measured[0], measured[1], kind
        return secs, secs, kind

    def starting(self, name: str) -> bool:
        proc = self.starts.get(name)
        return proc is not None and proc.poll() is None

    def start_failed(self, name: str) -> str | None:
        """Why the box's last start failed, or None; where it has ended, its end told to the router: `up` where its box is
        up, else `start_failed` (a fault recorded unless it was preempted past its retries, or ended with no box up)."""
        with self.guard:
            proc = self.starts.get(name)
            if proc is None or proc.poll() is None:
                return None
            del self.starts[name]
            self.ready.pop(name, None)
        from fsla_devtools.graph import boxes

        state, warm = self.box(name)
        if proc.returncode == 0:
            self.said(name, state, warm)
            return None
        log = self.folder / f"box-{name}.log"
        tail = log.read_text(errors="replace").strip().splitlines()[-3:] if log.exists() else []
        why = f"its start failed (exit {proc.returncode}): {' / '.join(tail)[-300:]}"
        #: A PREEMPTION IS NO FAULT (T373): a start that ended preempted past its retries holds no provider unhealthy; the
        #: step's next placement starts again
        fault = proc.returncode != boxes.PREEMPTED_EXIT
        if fault:
            self.faults[name] = (self.now(), why)
        self.unit_event(name, "start_failed", why=why, fault=fault)
        if not warm:
            #: the box the failed start left (none, or one not up): the router's view names it
            self.said(name, state, warm)
        return why

    def unit_event(self, name: str, what: str, box: str | None = None, why: str = "", fault: bool = True) -> None:
        """A `UnitEvent` about instance `name`'s unit, told to the router."""
        unit = next((u for u, e in self.entries.items() if e["name"] == name), None)
        if unit is not None:
            self.tell(UnitEvent(unit, what, box, why, fault, self.now()))

    def box_changed(self, name: str, state: dict | None) -> None:
        """Instance `name`'s box as the router's memory now holds it, told to the router (`said`); while a start of the
        pool's runs, only its box up is told, and the rest at the start's end (`start_failed`): a box stopped by a
        preemption it retries, or destroyed before its replacement, is still a start under way."""
        from fsla_devtools.graph import gpu

        self.boxes.pop(name, None)
        warm = gpu.up(state)
        if warm or not self.starting(name):
            self.said(name, state, warm)

    def said(self, name: str, state: dict | None, warm: bool) -> None:
        """The box `state` (`warm`: up) told to the router: `up`, `stopped` (a box not up), `lost` (none)."""
        ident = str(((state or {}).get("box") or {}).get("id") or "") or None
        self.unit_event(name, "lost" if state is None else "up" if warm else "stopped", ident)

    def healthy(self, entry: dict) -> str | None:
        """Why the unit is unhealthy, or None: its key file not usable, or a start of it failed within `FAULT_SECS`
        and no box of it is warm since."""
        kind = entry["kind"]
        why = self.key_row(f"{kind}'s key file", entry["settings"]["key_file"])
        if why:
            return why
        name = entry["name"]
        self.start_failed(name)
        fault = self.faults.get(name)
        if fault and not self.starting(name) and self.box(name)[1]:
            #: a failed start leaves no warm box (`gpu.start` closes the tunnel when its worker fails), so a warm one is a
            #: later start's, whose worker is up: the fault is past
            del self.faults[name]
            fault = None
        if fault and self.now() - fault[0] < FAULT_SECS:
            return f"unhealthy for {FAULT_SECS} s after a fault {self.now() - fault[0]:.0f} s ago: {fault[1]}"
        return None

    @staticmethod
    def hold(entry: dict) -> float:
        """A warm box's idle hold, seconds: its entry's `idle_secs` (the minder's, `gpu.mind`)."""
        from fsla_devtools.graph import boxes

        return float(boxes.hold(entry["settings"]))

    # -- one executor's answer -------------------------------------------------------------------------------------

    @staticmethod
    def box_refuses(entry: dict, s: Step) -> str | None:
        """Why a box does not take the GPU step, or None: one of its platforms offers every need the step declares --
        its architecture and each grant (the one capability match, `fsla_devtools.needs.unmet`). The router's routes
        match a step by a subset of its properties, so this is the guarantee that a need beyond the route's is served
        (the router the first layer, the worker's refusal the second)."""
        from fsla_devtools import needs
        from fsla_devtools.graph import platforms, router

        props = s.properties
        if router.ARCH_PROPERTY not in props:
            return None
        asked = [props[router.ARCH_PROPERTY]] + [g for g in platforms.GRANTS if props.get(g) == router.GRANTED]
        best = None
        for p in entry.get("platforms") or []:
            offers = [p["properties"].get(router.ARCH_PROPERTY)] + [k for k, v in p["properties"].items()
                                                                    if v == router.GRANTED]
            lacking = needs.unmet(asked, offers)
            if not lacking:
                return None
            best = lacking if best is None or len(lacking) < len(best) else best
        return f"none of its platforms offers {', '.join(best or asked)}, which the step needs"

    def price(self, entry: dict, s: Step, out: Option) -> Option:
        from fsla_devtools.graph import boxes

        kind, settings, provider = entry["kind"], entry["settings"], entry["provider"]
        name = entry["name"]
        timeout = s.timeout
        now = self.now()
        state, warm = self.box(name)
        if s.cpu and not warm:
            out.why = "its box is not up: CPU work goes to a box already up, never one started for it"
            return out
        lifetime = settings["minutes"] * 60.0
        wait, billed, out.start_kind = self.start_estimate(entry, state)
        #: the steps placed on this box; its account's spend cap is held by every box's (`Account.holding`)
        held = list(self.holds.by_scheduler.get(entry["scheduler"], {}).values())
        #: WHEN ITS WORKER IS READY: now where it is warm; where its start is under way, when that start should end
        #: (its money already held by the step that began it); else after a cold start of its own
        if warm:
            ready = now
        elif self.starting(name):
            ready = max(now, self.ready.get(name, now + wait))
        else:
            ready, out.start_billed = now + wait, billed
        out.start_wait = ready - now
        if not warm and not self.starting(name):
            #: NO SECOND BOX FOR A SHORT QUEUE BEHIND A STARTING ONE (Blake, 2026-12-10, "Your your fixes seem fine"): where
            #: another box of its provider is still starting, a step whose only wait there is its queue behind the steps
            #: placed on it starts no box of its own unless that queue is longer than a box's start: two cold boxes
            #: started together save no start (14.9 s of queue bought a box billing 0.055 dollars of start)
            for other in self.entries.values():
                if other is entry or other["kind"] != kind or not self.starting(other["name"]):
                    continue
                behind = self.queue_wait(other, s, max(now, self.ready.get(other["name"], now)))
                if behind <= out.start_wait:
                    out.why = (f"{other['name']} of its provider is still starting and the step's queue there, "
                               f"{behind:.0f} s, is no longer than this box's start, {out.start_wait:.0f} s: no second "
                               "box for it")
                    return out
        #: THE QUEUE: until the slots that fit the step free, by the steps placed on it and their expected ends (the
        #: operations it counts logged beside it: GPU session 4's queue grew to 41,987 s, which no replay reproduces)
        out.queue_wait = self.queue_wait(entry, s, ready)
        #: the last `QUEUED_LOGGED` of them and the count: a line of every one made a burst's log lines grow with it
        queued = list(self.holds.by_scheduler.get(entry["scheduler"], {}))
        out.queued, out.queued_total = queued[-QUEUED_LOGGED:], len(queued)
        begin = ready + out.queue_wait
        if warm and s.clock and "lock_clock" not in ((state.get("agent") or {}).get("offers") or []):
            #: a step that locks the clock runs only where the box's host agent offers the clock lock
            out.why = "its box's host agent offers no clock lock (gpu_clock_lock)"
            return out
        #: THE LIFE A STEP FITS (T140): its expected run within the box's end, less the margin its kill and its
        #: result's upload take (`boxes.END_MARGIN_SECS`); its timeout is the kill bound and the money's worst case, and
        #: a step whose timeout runs past the box's end is killed there (`cut_at`, the entrypoint's `boxes.DEADLINE`)
        margin = float(boxes.END_MARGIN_SECS)
        if warm:
            end = state["box"]["created"] + (state.get("minutes") or settings["minutes"]) * 60.0
            if begin + out.expected <= end - margin:
                out.warm = True
                out.cut_at = end - margin if begin + timeout > end - margin else 0.0
            elif held or s.cpu:
                out.why = (f"its box ends in {end - now:.0f} s (its start's cap), before this step's expected run "
                           f"could end ({begin - now:.0f} s to begin, its expected run {out.expected:.0f} s, "
                           f"{margin:.0f} s before the end)"
                           + (f", and {len(held)} step(s) are placed on it" if held else ""))
                return out
            else:
                #: a fresh box replaces it: its own start, then the step
                out.replace, out.queue_wait = True, 0.0
                out.start_wait, out.start_billed = wait, billed
        if not out.warm and out.start_wait + out.queue_wait + out.expected > lifetime - margin:
            out.why = (f"a fresh box lives {lifetime:.0f} s (minutes {settings['minutes']}), short of its start "
                       f"{out.start_wait:.0f} s, its queue {out.queue_wait:.0f} s, this step's expected run "
                       f"{out.expected:.0f} s and {margin:.0f} s before its end")
            return out
        if not out.warm and out.start_wait + out.queue_wait + timeout > lifetime - margin:
            out.cut_at = now + lifetime - margin
        #: THE WORST CASE (Blake, 2026-12-15: "Per box reservation is fine"): the increase the step makes to its
        #: account's reservations -- its box's, the worst case of every step on it laid out with this one's timeout
        #: (`reservation`), less an admitted plan's step laid out for it (`Account.increase`)
        out.worst = max(0.0, self.account.increase(self, entry, s, fresh=out.replace))
        if s.joins:
            #: A GROUP NEVER SPLITS FOR MONEY (T402): the rounds of a timing session are placed in one burst and run
            #: one at a time, each with a timeout of 30 minutes (worst case $2.64 on Modal) that the real run (a minute)
            #: never nears; summed, they passed the box's $7 cap at the third round, which moved the group to
            #: another box with two rounds already running on this one. The first member was held to the money; the
            #: rest ride the same box, never refused for it: each is laid in its reservation, which bills no further
            #: than the box's end, its cap (`cut_at`)
            out.worst = 0.0
        else:
            #: THE SPEND CAP (fsla_devtools.graph.spend; Blake, 2026-12-10: "Total spend ever on that provider"): what is
            #: left under it, less its account's boxes' reservations and every live quote -- never the step's own
            #: (`Account.room`)
            room, how = self.account.room(settings, now, s)
            if room is None:
                out.why = how
                return out
            if out.worst > room:
                room, how = self.account.room(settings, now, s, own=True)
                out.why = (f"its provider has ${room:.2f} left under its spend cap, this step's worst case "
                           f"${out.worst:.2f} ({how})")
                return out
        out.price_dph, out.price_source = self.account.prices.get(kind, settings, provider, now)
        if out.warm:
            #: MARGINAL MONEY (Blake, 2026-11-29): a box already up costs only the time the step extends its life -- its
            #: idle end after the step less its idle end before it. Its idle end is when it last works (its steps'
            #: expected ends, else its last step's end, else its worker's start) plus its idle hold, never past its cap;
            #: one that has passed (its minder stops it at its next look) is now. The minder restarts the hold after the
            #: step's end, so a step inside the idle window still moves the end (T118's finding): it is charged that
            #: extension, never 0 -- a stream of steps keeping a box up pays for every hold it keeps
            box = state["box"]
            busy = max([self.last_end.get(name, state.get("registered_at") or box["created"]),
                        *(r.end for r in held)])
            cap_end = box["created"] + (state.get("minutes") or settings["minutes"]) * 60.0
            hold = self.hold(entry)
            idle_end = min(max(now, busy + hold), cap_end)
            new_end = min(max(idle_end, begin + out.expected + hold), cap_end)
            out.extends = max(0.0, new_end - idle_end)
            out.money = out.price_dph / 3600.0 * out.extends
        else:
            out.money = out.price_dph / 3600.0 * (out.start_billed + out.expected)
        out.ok = True
        return out

    def reservation(self, entry: dict, placed: dict, laid: dict | None = None, fresh: bool = False) -> float:
        """A BOX'S RESERVATION, dollars (Blake, 2026-12-15: "Per box reservation is fine"; then "Ok"): the steps on the
        unit `entry` (`queue.shape_of`'s, counted: `placed`, the steps placed on it, and `laid`, an admitted plan's steps
        laid on it), each run to its full timeout, their latest end over every order its worker may run them in
        (`queue.worst_span`), at the provider's price (`cost`), plus a start where its box is not warm (`fresh`: a warm
        box a fresh one replaces), the start's billed part. The placed steps are billed no further than the box's end
        (a warm one's, else a fresh one's life), where its watchdog ends it and kills them; a plan's steps laid after
        them run on, a start more for every life they fill past it. A true upper bound: what the box, and the boxes
        that replace it, can bill for them."""
        alone = queue.worst_span(entry["capacities"], placed)
        span = queue.worst_span(entry["capacities"], placed + Counter(laid or {})) if laid else alone
        if span <= 0:
            return 0.0
        settings = entry["settings"]
        life = settings["minutes"] * 60.0
        state, warm = self.box(entry["name"])
        _, billed, _ = self.start_estimate(entry, state)
        if warm and not fresh:
            left = max(0.0, state["box"]["created"] + (state.get("minutes") or settings["minutes"]) * 60.0 - self.now())
            starts = 0
        else:
            left, starts = life, 1
        ran = min(alone, left) + (span - alone)
        if ran > left:
            #: a plan's steps past the box's end: a fresh box each life
            starts += -int(-(ran - left) // life) if life > 0 else 0
        secs = ran + starts * billed
        return float(entry["provider"].cost(secs / 60.0, secs / 60.0))

    def refresh(self) -> list[str]:
        """The pool's price read again where a day passed (off the dispatch path: the placer's refresh thread); what was
        done, one line."""
        said = []
        for entry in self.entries.values():
            if entry["name"] != entry["kind"]:
                continue
            kind, settings, provider = entry["kind"], entry["settings"], entry["provider"]
            try:
                price = self.account.prices.refresh(kind, settings, provider, self.now())
                said.append(f"{kind}: price {'from the machine config' if price is None else price}")
            except (OSError, SystemExit, ValueError) as unread:
                said.append(f"{kind}: price unread ({unread})")
        try:
            cold_load()
        except sqlite3.Error as unread:
            said.append(f"{self.kind}: the cold starts unread ({unread})")
        return said

    def spawn(self, kind: str, argv: list[str], log: Path) -> Any:
        """A start on demand, run in this process (`boxctl.run_op`): the words of each `bazel --gpu` action, `&&` between
        them."""
        from fsla_devtools.graph import boxctl

        print(f"placer: starting the {kind} box on demand: {' '.join(argv)}", file=sys.stderr, flush=True)
        argvs: list[list[str]] = [[]]
        for word in argv:
            if word == "&&":
                argvs.append([])
            else:
                argvs[-1].append(word)
        return boxctl.run_op(kind, argvs, log)


@dataclass(eq=False)
class Laid:
    """ONE STEP OF AN ADMITTED PLAN still to come (`Account.lay`): the unit the plan was laid on, its need set, its
    timeout, seconds, and its shape there (`queue.shape_of`'s)."""

    unit: str
    need_set: str
    secs: float
    shape: tuple


class Account:
    """ONE PROVIDER ACCOUNT, shared by every box pool that draws on it (composition: each pool holds a reference, and
    keeps what is its own -- its boxes, minders, box log and `max_boxes`): the MONEY (the provider's report of the
    account's spend ever, the session log's unreported dollars and the one spend cap, `spend.left`, against what is held:
    each of its boxes' reservation -- the worst case of the steps placed on it and of the admitted plans' steps laid on
    it, `BoxPool.reservation` -- and every live quote, `held`) and the PRICE LIST (`Prices`, read once). A quote of any of
    its pools reads the account's room under the router's lock, so two pools never hold the same dollars. The router
    makes one an account and keeps it across a reload (`providers.build`'s `accounts`); today an account is a provider
    kind's, one pool each. `planned` is each admitted plan's steps still to come (`Laid`, by command), `consumed` the
    operations that took one."""

    def __init__(self, ident: str) -> None:
        self.ident = ident
        self.pools: list[BoxPool] = []
        self.prices = Prices()
        self.planned: dict[str, list[Laid]] = {}
        self.consumed: dict[str, set[str]] = {}

    # -- what is held ---------------------------------------------------------------------------------------------

    def unit_of(self, unit: str) -> tuple[BoxPool, dict] | None:
        """The pool of the account that owns `unit`, and the unit's entry."""
        for pool in list(self.pools):
            if unit in pool.entries:
                return pool, pool.entries[unit]
        return None

    def shapes(self, pool: BoxPool, unit: str, operation: str = "", command: str = "") -> tuple[Counter, Counter]:
        """The steps a unit's reservation lays out (`queue.shape_of`, counted): the steps placed on it, and the admitted
        plans' steps laid on it -- NEVER THE ASKING STEP'S OWN hold (`operation`: its earlier attempt, which its
        placement replaces) and, where `command` is named, none of that command's (what its own command holds)."""
        #: each read whole at once (`dict`, under the interpreter's lock): `bazel --gpu status` reads it from a thread of
        #: its own while the placer places
        placed = Counter(dict(pool.holds.shapes.get(unit) or {}))
        own = pool.holds.get(operation) if operation else None
        if own is not None and own.scheduler == unit:
            placed[queue.shape_of(own)] -= 1
        if command:
            for op, r in list(pool.holds.by_scheduler.get(unit, {}).items()):
                if r.command == command and op != operation:
                    placed[queue.shape_of(r)] -= 1
        laid: Counter = Counter()
        for planned, mine in list(self.planned.items()):
            if planned != command:
                for one in list(mine):
                    if one.unit == unit:
                        laid[one.shape] += 1
        return +placed, laid

    def held(self, operation: str = "", command: str = "") -> float:
        """THE DOLLARS HELD against the account: each of its pools' units' reservation (`BoxPool.reservation`: the worst
        case of the steps placed on it and the plans' steps laid on it) and every live quote, priced the same way (the
        increase its step makes) -- NEVER THE ASKING STEP'S OWN (`operation`): its earlier attempt's hold, which its
        placement replaces, and its quote at another pool of the account, which it is never placed on as well (the
        placer quotes under its lock, so a live quote is only ever the step it is pricing). A step is never refused for
        money its own placement holds. `command`: what is held without that command's steps."""
        total = 0.0
        for pool in list(self.pools):
            for unit, entry in list(pool.entries.items()):
                placed, laid = self.shapes(pool, unit, operation, command)
                if placed or laid:
                    total += pool.reservation(entry, placed, laid)
            total += sum(worst for _, worst, op, cmd in list(pool.quotes.values())
                         if (not operation or op != operation) and (not command or cmd != command))
        return total

    def holding(self, operation: str = "") -> float:
        """The dollars held against the account (`held`), but the asking step's own (`operation`)."""
        return self.held(operation)

    def room(self, settings: dict, now: float, s: Step | None = None, own: bool = False) -> tuple[float | None, str]:
        """What is left under the account's spend cap less what is held against it (`spend.room`, the one computation
        `bazel --gpu status` says too), but the asking step's own (`s`), and how it was counted; `own`: the part of the
        held dollars its own command's other steps hold named (a refusal's words)."""
        operation = s.operation if s is not None else ""
        total = self.held(operation)
        whose = ""
        if own and s is not None and s.command:
            mine = total - self.held(operation, s.command)
            count = sum(1 for pool in list(self.pools) for op, r in list(pool.holds.by_kind.get(pool.kind, {}).items())
                        if r.command == s.command and op != operation) + len(self.planned.get(s.command, ()))
            if count and mine > 0.005:
                whose = f", ${mine:.2f} of it by {count} step(s) of this step's own command"
        return spend.room(self.ident, settings, total, now, whose)

    # -- one step's worst case --------------------------------------------------------------------------------------

    @staticmethod
    def shape(entry: dict, s: Step) -> tuple:
        """The shape the step takes on the unit `entry` (`queue.shape_of` of the hold `placement.Placer._place` makes):
        its timeout, the GPU slots it asks (every one, a quiet step), the CPU slots, and whether it is quiet."""
        caps = entry["capacities"]
        gpu = caps["gpu"] if s.quiet else (0 if s.cpu else s.need)
        cpu = caps.get("cpu", 0) if s.quiet else (1 if s.cpu else 0)
        return float(s.timeout), int(gpu), int(cpu), bool(s.quiet)

    def increase(self, pool: BoxPool, entry: dict, s: Step, fresh: bool = False) -> float:
        """THE STEP'S WORST CASE on a unit, dollars: the increase it makes to the account's reservations -- its unit's
        with it laid out among the steps placed there (`fresh`: priced as a box started for it), less where it takes
        an admitted plan's step laid out for it (`match`), that one let go from the unit it was laid on."""
        unit = entry["scheduler"]
        placed, laid = self.shapes(pool, unit, s.operation)
        after, left = placed.copy(), laid.copy()
        after[self.shape(entry, s)] += 1
        taken = self.match(s)
        moved = 0.0
        if taken is not None and taken.unit == unit:
            left[taken.shape] -= 1
        elif taken is not None and self.unit_of(taken.unit) is not None:
            other, there = self.unit_of(taken.unit)
            was, was_laid = self.shapes(other, taken.unit, s.operation)
            now_laid = was_laid.copy()
            now_laid[taken.shape] -= 1
            moved = other.reservation(there, was, +now_laid) - other.reservation(there, was, was_laid)
        return pool.reservation(entry, after, +left, fresh) - pool.reservation(entry, placed, laid, fresh) + moved

    # -- a command's plan, checked whole ----------------------------------------------------------------------------

    @staticmethod
    def laid(entry: dict, need_set: str, timeouts: list[float]) -> list[Laid]:
        """A plan's steps of one need set laid on the unit `entry`: each a step of its timeout asking a GPU slot, every
        GPU slot where the set needs `gpu_exclusive`, every slot of every kind where it needs a quiet host."""
        caps = entry["capacities"]
        needs = need_set.split("+")
        quiet = QUIET in needs
        gpu = caps["gpu"] if quiet or EXCLUSIVE in needs else 1
        cpu = caps.get("cpu", 0) if quiet else 0
        return [Laid(entry["scheduler"], need_set, float(t), (float(t), int(gpu), int(cpu), quiet)) for t in timeouts]

    def lay(self, command: str, laid: list[Laid]) -> None:
        """An admitted plan's steps laid out (`laid`; `placement.Placer.schedule`): held until each is placed, done or
        its plan gone."""
        self.planned.setdefault(command, []).extend(laid)

    def laid_increase(self, pool: BoxPool, entry: dict, laid: list[Laid]) -> float:
        """What laying a plan's steps (`laid`) on the unit `entry` adds to the account's reservations, dollars."""
        placed, before = self.shapes(pool, entry["scheduler"])
        after = before + Counter(one.shape for one in laid)
        return pool.reservation(entry, placed, after) - pool.reservation(entry, placed, before)

    def match(self, s: Step) -> Laid | None:
        """The admitted plan's step laid out that the GPU step `s` takes, or None: of its command's steps still to come,
        one of a need set its platform offers (the most specific such set), its own timeout, else the shortest longer,
        else the longest; none where the operation already took one (its next attempt)."""
        laid = self.planned.get(s.command) if s.command and not s.cpu else None
        if not laid or s.operation in self.consumed.get(s.command, ()):
            return None
        from fsla_devtools import needs
        from fsla_devtools.graph import placement

        offers = [o for o in placement.offers_of(s.properties) if o]
        fits = [one for one in laid if not needs.unmet([n for n in one.need_set.split("+") if n], offers)]
        if not fits:
            return None
        most = max(len(one.need_set.split("+")) for one in fits)
        fits = [one for one in fits if len(one.need_set.split("+")) == most]
        exact = [one for one in fits if one.secs == float(s.timeout)]
        longer = [one for one in fits if one.secs > float(s.timeout)]
        return exact[0] if exact else min(longer, key=lambda one: one.secs) if longer else max(fits, key=lambda one: one.secs)

    def consume(self, s: Step) -> None:
        """The step `s` placed: the plan's step laid out for it (`match`) is taken, its money now its hold's."""
        laid = self.match(s)
        if laid is not None:
            self.planned[s.command].remove(laid)
            self.consumed.setdefault(s.command, set()).add(s.operation)

    def trim(self, command: str, remaining: dict) -> None:
        """A plan's progress (`providers.PlanProgress`): each need set's steps laid out kept to its steps not yet done,
        the shortest let go first."""
        laid = self.planned.get(command)
        if not laid:
            return
        for need_set in {one.need_set for one in laid}:
            mine = sorted((one for one in laid if one.need_set == need_set), key=lambda one: one.secs)
            for one in mine[:max(0, len(mine) - int(remaining.get(need_set, 0)))]:
                laid.remove(one)

    def drop(self, command: str) -> None:
        """A plan gone (its command ended, its front door gone, refused): its steps laid out let go."""
        self.planned.pop(command, None)
        self.consumed.pop(command, None)


def summary(kind: str, settings: dict, now: float | None = None) -> str:
    """The provider's money as one line, `bazel --gpu status`'s (`spend.summary`): what is left under its account's cap
    less what its boxes' reservations hold in this process (`Account.holding`; the router's placer and `bazel --gpu
    status` run in one process), by the computation the placer refuses a step by (`Account.room`)."""
    pool = POOLS.get(kind)
    return spend.summary(kind, settings, pool.account.holding() if pool is not None else 0.0, now)


class Prices:
    """THE PROVIDERS' PRICES, in the placer's memory with when each was read, read again after `PRICE_SECS` (`BoxPool.refresh`,
    off the dispatch path); the machine config's `price_dph` replaces a provider's own."""

    def __init__(self) -> None:
        self.data: dict[str, dict] = {}

    def get(self, kind: str, settings: dict, provider: Any, now: float) -> tuple[float, str]:
        """Its price in dollars a running hour and its source: the config's, else the last one read (its refresh reads it
        again when it is old), else the provider's own rate (`cost` of an hour: its settings') where none was ever read."""
        if settings.get("price_dph") is not None:
            return float(settings["price_dph"]), "the machine config (price_dph)"
        held = self.data.get(kind)
        if held:
            when = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(held["at"]))
            return float(held["dph"]), f"{held['source']}, as of {when}"
        return float(provider.cost(60, 60)), "its settings' rate (no price read yet)"

    def refresh(self, kind: str, settings: dict, provider: Any, now: float) -> dict | None:
        if settings.get("price_dph") is not None:
            return None
        held = self.data.get(kind)
        if held and now - held.get("at", 0) < PRICE_SECS:
            return held
        found = provider.price()
        spend.note_price(kind, found)
        if found.source.startswith("estimate") and held:
            #: a read that did not answer leaves the one that did (its age says when it is read again)
            return held
        self.data[kind] = {"dph": found.dph, "source": found.source, "at": now}
        return self.data[kind]


def start_command(kind: str, timeout: float, replace: str | None, command: str = "", pid: str = "",
                   idle_hold: int | None = None) -> list[str]:
    """The start of a provider's box for a step of `timeout` (`bazel --gpu start --for-secs`'s words, which the router
    runs in its own process: `boxctl.run_op`), for the requesting command `command` (its id and process, for the box's
    name and the router's log), after ending a box too short-lived (`replace`: its stop or destroy; the two joined by
    `&&`, the start only where it succeeded)."""
    gpu = ["--provider", kind]
    #: a step that came with no command id (a client that is no front door's command) is the router's own start, named so
    #: (`ROUTER_COMMAND`), never `hand`: no hand started it
    start = [*gpu, "start", "--for-secs", str(int(timeout)), "--command", command or ROUTER_COMMAND,
             *(["--pid", pid] if pid.isdigit() else []),
             *(["--idle-hold", str(idle_hold)] if idle_hold is not None else [])]
    return start if not replace else [*gpu, replace, "&&", *start]


#: THE COLD STARTS (Blake, 2026-12-13: "With proper state management I'm ok to bring back tracking cold start times as long
#: as it's done reliably and correctly"; the router's database's `cold_starts`, fsla_devtools.graph.routerdb): a row a
#: start, its one writer the start that made it (`cold_begin`, `cold_mark`, `cold_finish`: `gpu.start`) -- its pool,
#: instance and box, its kind (`boxes.START_KINDS`), the worker's release (`cold_release`), when it was asked, its
#: billing began (the box RUNNING), its worker was ready and its outcome (`up`, `preempted`, a failure's words) -- and its
#: first step's worker start (the fork's `done`, `worker_start_at`) filled by the pool that hears that step end
#: (`cold_first_step`). A start whose box ends before a step is marked so (`cold_ended`) and never priced; the poll writes
#: no row. A pool prices a start of a kind by the median of its last `COLD_LAST` complete rows under the present release
#: (`cold_load`, the refresh thread's, into `COLD`), its configured seconds under `COLD_MIN` (`BoxPool.start_estimate`)
COLD_LAST, COLD_MIN = 5, 3
COLD: dict[tuple[str, str], tuple[float, float, int]] = {}
#: the medians of each pool's kinds of start: the last `COLD_LAST` complete rows of each under its pool's release
COLD_MEDIANS = f"""
WITH complete AS (
    SELECT provider, kind, first_step - asked AS wait, first_step - COALESCE(billing_began, asked) AS billed,
           ROW_NUMBER() OVER (PARTITION BY provider, kind ORDER BY id DESC) AS recent
    FROM cold_starts WHERE provider = :provider AND release = :release AND outcome = 'up' AND first_step IS NOT NULL
), last AS (
    SELECT * FROM complete WHERE recent <= {COLD_LAST}
), ranked AS (
    SELECT provider, kind, wait, billed,
           ROW_NUMBER() OVER (PARTITION BY provider, kind ORDER BY wait) AS by_wait,
           ROW_NUMBER() OVER (PARTITION BY provider, kind ORDER BY billed) AS by_billed,
           COUNT(*) OVER (PARTITION BY provider, kind) AS n
    FROM last
)
SELECT provider, kind,
       AVG(CASE WHEN by_wait IN ((n + 1) / 2, (n + 2) / 2) THEN wait END) AS wait,
       AVG(CASE WHEN by_billed IN ((n + 1) / 2, (n + 2) / 2) THEN billed END) AS billed,
       MAX(n) AS n
FROM ranked GROUP BY provider, kind
"""


def _cold_db() -> sqlite3.Connection:
    from fsla_devtools.graph import router, routerdb

    return routerdb.shared(router.state_dir())


def cold_release(pool: str = "") -> str:
    """THE RELEASE A START IS A POPULATION OF: the NativeLink release pinned (`pins/nativelink_pin.json`'s version) and the
    digest of the recipe that prepares the pool `pool`'s box image (`gpu.recipe_digest_of` its platforms' grants: a new
    recipe is a new start kind's population, its start the first of it), joined by `+`; the version alone where the
    recipe cannot be read."""
    from fsla_devtools import pinned

    try:
        version = str(pinned.read_pin("nativelink")["version"])
    except (OSError, ValueError, KeyError):
        version = ""
    recipe = _recipe(pool)
    return f"{version}+{recipe}" if recipe else version


def _recipe(pool: str) -> str:
    """The digest of the recipe the pool `pool`'s platforms' grants prepare a box image by, or "" where there is none."""
    from fsla_devtools.graph import gpu, router

    try:
        routing = router.settings()
        entry = next((e for e in (router.providers(routing) if routing else []) if e["kind"] == pool), None)
        if entry is None:
            return ""
        names = [p["name"] for p in entry.get("platforms") or [] if isinstance(p, dict) and "name" in p]
        return gpu.recipe_digest_of(gpu.grants_of(names))
    except (OSError, ValueError, KeyError, IndexError, SystemExit):
        return ""


def cold_begin(pool: str, instance: str, kind: str, asked: float) -> int | None:
    """A start's row, at its ask: its id, or None where the database refused (the start goes on, unrecorded)."""
    try:
        return int(_cold_db().execute(
            "INSERT INTO cold_starts (provider, instance, kind, release, asked) VALUES (?, ?, ?, ?, ?)",
            (pool, instance, kind, cold_release(pool), asked)).lastrowid)
    except sqlite3.Error as unwritten:
        print(f"gpu: the start's row not written ({unwritten})", file=sys.stderr)
        return None


def cold_mark(row: int | None, **columns: object) -> None:
    """The start's row's `billing_began` (with its `box`), `ready` or `outcome`, one statement; a column once set is
    kept."""
    if row is None:
        return
    names = [c for c in columns if c in ("box", "billing_began", "ready", "outcome")]
    try:
        _cold_db().execute(f"UPDATE cold_starts SET {', '.join(f'{c} = COALESCE({c}, :{c})' for c in names)} "
                           "WHERE id = :id", {**{c: columns[c] for c in names}, "id": row})
    except sqlite3.Error as unwritten:
        print(f"gpu: the start's row not marked ({unwritten})", file=sys.stderr)


def cold_finish(row: int | None, outcome: str) -> None:
    """The start's outcome where it has none yet (a failure, a preemption, a start that ended unready)."""
    cold_mark(row, outcome=outcome)


def cold_first_step(instance: str, at: float) -> None:
    """A step of the unit `instance` ended whose worker began it at `at` (the fork's `worker_start_at`): its last start's
    row, up, ready before `at` and with no earlier first step, takes it -- one statement -- and the medians are read
    again."""
    try:
        changed = _cold_db().execute(
            "UPDATE cold_starts SET first_step = :at WHERE id = (SELECT MAX(id) FROM cold_starts WHERE instance = :i) "
            "AND outcome = 'up' AND ready IS NOT NULL AND ready <= :at AND (first_step IS NULL OR first_step > :at)",
            {"at": at, "i": instance}).rowcount
        if changed:
            cold_load()
    except sqlite3.Error as unwritten:
        print(f"placer: the cold start's first step not written ({unwritten})", file=sys.stderr, flush=True)


def cold_ended(box: str) -> None:
    """The box `box` stopped or ended: its start that reached no first step is marked so, never priced."""
    try:
        _cold_db().execute("UPDATE cold_starts SET outcome = 'ended before a step' WHERE box = ? AND outcome = 'up' "
                           "AND first_step IS NULL", (box,))
    except sqlite3.Error as unwritten:
        print(f"gpu: the start's end not marked ({unwritten})", file=sys.stderr)


def cold_load(db: sqlite3.Connection | None = None) -> dict[tuple[str, str], tuple[float, float, int]]:
    """Each pool's kinds of start's medians under the present release into `COLD` (`COLD_MEDIANS`)."""
    db = db or _cold_db()
    rows = [r for (pool,) in db.execute("SELECT DISTINCT provider FROM cold_starts").fetchall()
            for r in db.execute(COLD_MEDIANS, {"provider": pool, "release": cold_release(pool)}).fetchall()]
    found = {(r["provider"], r["kind"]): (float(r["wait"]), float(r["billed"]), int(r["n"])) for r in rows}
    COLD.clear()
    COLD.update(found)
    return found


__all__ = ["COLD", "COLD_LAST", "COLD_MIN", "EXCLUSIVE", "FAULT_SECS", "PRICE_SECS", "QUIET", "ROUTER_COMMAND", "Account",
           "BoxPool", "Laid", "Prices", "cold_begin", "cold_ended", "cold_finish", "cold_first_step", "cold_load",
           "cold_mark", "cold_release", "start_command"]


def memory_changed(name: str, old: dict | None, new: dict | None) -> None:
    """A change of instance `name`'s box in the router's memory (`boxctl.Memory.put`), told by its pool to the router."""
    if old is None and new is None:
        return
    box_changed(name, new)


def box_changed(name: str, state: dict | None) -> None:
    """Instance `name`'s box as it now is, told to the router by its kind's pool (`BoxPool.box_changed`); nothing where
    this process runs no pool of that kind."""
    from fsla_devtools.graph import router

    pool = POOLS.get(router.kind_of_name(name))
    if pool is not None:
        pool.box_changed(name, state)


def book_of(kind: str) -> boxlog.PlanBook:
    """The memory of `kind`'s box pool in this process (`BoxPool.book`), which its boxes' minders read; an empty one
    where this process runs no pool of that kind."""
    pool = POOLS.get(kind)
    return pool.book if pool is not None else boxlog.PlanBook()
