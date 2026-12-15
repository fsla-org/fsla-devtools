"""THE PROVIDERS (docs/specs/router/providers.md#providers; Blake, 2026-12-13: "a provider being anything that can
genericaly take router work, the router only knows about providers, and providers know how to do the work"). The router
(fsla_devtools.graph.placement) knows only providers: for each step it asks every provider that owns a candidate for a
QUOTE (`Provider.quote`, an `Ask`: the step, the provider's candidate units, the router's expected run on each), places
the step with the cheapest offer (`Provider.place`), lets the other quotes go (`Provider.release`) and tells every
provider what it learns (`Provider.on`, an event: a step ended). A provider tells the router what becomes of its units
(`Provider.tell`, a `UnitEvent`: a box starting, up, stopped, lost, or a start that failed), and the router keeps its
view of each unit from those alone (`UnitView`, `view_after`): it never reads a provider's box state. A UNIT is one
NativeLink child scheduler the provider runs steps on (`DESK`, `BUILDBUDDY`, a box's `<KIND>_<i>`), so the router's
answer to the fork is the unit and the fork forwards the step to that scheduler.

An OFFER (`Option`) is one unit's answer: whether it takes the step and why not, and its parts -- the start's wait, the
queue's wait, the data movement, the money, the worst case it holds; the router adds the time value's term
(`Option.time_cost`, `Option.total`) and compares every offer of every provider by one formula. A provider answers
from memory, under the router's lock: no file, no call to its vendor. Each provider keeps its own queue model (its
units' capacities and the steps placed on them, fsla_devtools.graph.queue) and its own health. `on` is called under the
router's lock too and only updates memory; a provider's slow work runs on threads of its own.

The desk (fsla_devtools.graph.desk), BuildBuddy (fsla_devtools.graph.buildbuddy) and each provider entry's boxes
(fsla_devtools.graph.boxpool) are providers."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fsla_devtools.graph.queue import Held

#: the executors that are no box: the desk (its one worker, its cards in it) and BuildBuddy
#: (fsla_devtools.graph.router.placed)
DESK, BUILDBUDDY = "desk", "buildbuddy"
HERE = (DESK, BUILDBUDDY)
#: how long a key file's row is kept before it is read again
KEY_SECS = 10
#: the placed steps' operations an offer lists as queued ahead (the rest as their count)
QUEUED_LOGGED = 40
#: a reservation neither placed nor released this long after its quote is let go by the provider's next quote
QUOTE_TTL_SECS = 5.0


@dataclass
class Step:
    """One step as the placer weighs it: its timeout, its command's digest, the time value, the slots it asks (GPU, and
    CPU), whether it locks the clock, whether it is CPU work (Bazel's host platform's, or a test's XML spawn)
    or needs a quiet host, and what each candidate's reads lack of its inputs (the fork's survey, by scheduler)."""

    timeout: float
    digest: str
    value: float
    need: int = 1
    clock: bool = False
    cpu: bool = False
    quiet: bool = False
    absent: dict = field(default_factory=dict)
    #: its platform's properties (a desk card's filter, `router.card_serves`), and whether it asks the card to itself
    #: (its platform grants `gpu_exclusive`: one action at a time on the device)
    properties: dict = field(default_factory=dict)
    exclusive: bool = False
    #: its command's id (`COMMAND_HEADER`) and its program, for the start's announcement
    command: str = ""
    pid: str = ""
    #: its command's own idle hold (`IDLE_HOLD_HEADER`), seconds, or None
    idle_hold: int | None = None
    program: str = ""
    #: its memory need, MB (`EstimatedMemory`, fsla_devtools.needs.MEMORY), or None: it states none, or it is a test's
    #: XML spawn (which carries its test's properties and needs no more than a slot's share)
    memory_mb: int | None = None
    #: it JOINS its affinity group's box, where earlier members of the group are placed or finished: its worst case adds
    #: no money of its own (the group's first member held it; the box's end, its start's cap, bounds the group's cost)
    joins: bool = False
    #: WHAT BAZEL NAMES IT (the fork's place request, from Bazel's `RequestMetadata`; "" from a fork that sends none):
    #: its history's keys (`placement.History.keys`)
    mnemonic: str = ""
    target: str = ""
    #: its workspace's module name (`WORKSPACE_HEADER`): the target level of its history's keys is under it
    workspace: str = ""
    configuration: str = ""
    #: its expected run on each candidate and where that came from (`placement.History.expected_all`, once a place)
    expected: dict = field(default_factory=dict)
    #: its operation (the fork's): a hold of its earlier attempt and a quote of its own are never held against it
    #: (`boxpool.Account.held`)
    operation: str = ""


@dataclass
class Option:
    """One provider's answer to one step: whether it takes it and why not, and its cost."""

    scheduler: str
    kind: str
    ok: bool = False
    why: str = ""
    warm: bool = False
    #: the start this step would wait for, seconds (0 warm), and its billed part (0 where another step began it)
    start_wait: float = 0.0
    #: the start the wait is of (`_start_estimate`): its kind (`boxes.START_KINDS`)
    start_kind: str = ""
    start_billed: float = 0.0
    #: the wait for a slot that fits it, after the worker is ready
    queue_wait: float = 0.0
    #: the operations placed on its executor that its queue counts (a box's: the log's evidence of what holds it)
    queued: list = field(default_factory=list)
    queued_total: int = 0
    #: a warm box that ends before the step would: a fresh one replaces it
    replace: bool = False
    #: the desk's card a GPU step queues on (`router.desk_gpus`' index: the serving card that frees first), else -1
    card: int = -1
    #: where the step's expected run fits the box's life and its timeout does not: when the box's end kills it (its end
    #: less `boxes.END_MARGIN_SECS`), else 0
    cut_at: float = 0.0
    #: THE DATA MOVEMENT: the inputs its reads lack (the fork's survey), the copy's seconds and its transfer's money
    absent_bytes: int = 0
    transfer: float = 0.0
    transfer_money: float = 0.0
    #: a warm box: how long the step extends its life past its idle end (the marginal money's seconds)
    extends: float = 0.0
    expected: float = 0.0
    #: the level the expected run came from (`History.expected_all`): `digest`, `target`, `mnemonic`, `program`, another
    #: executor's scaled, or its timeout
    expected_from: str = ""
    price_dph: float = 0.0
    price_source: str = ""
    worst: float = 0.0
    time_cost: float = 0.0
    money: float = 0.0
    total: float = 0.0


@dataclass
class Reserved:
    """A step placed and not yet ended: it is laid in its box's reservation of its provider's budget (`worst`, the
    increase it made to it when placed: `boxpool.Account.increase`)."""

    operation: str
    scheduler: str
    kind: str
    worst: float
    until: float
    attempt: int
    at: float = field(default_factory=time.time)
    #: the GPU slots and the CPU slots it holds and when it should begin and end (its expected run), the queue's model
    slots: int = 1
    begin: float = 0.0
    end: float = 0.0
    cpu: int = 0
    #: the memory it holds of a desk worker's part, `MEMORY_UNIT_MB` units (0 elsewhere)
    memory: int = 0
    #: the desk's card whose GPU slots it holds (`Option.card`; -1: none), and whether it holds its executor whole (a
    #: quiet host)
    card: int = -1
    quiet: bool = False
    #: its timeout, and when its box's end kills it where that comes first (`Option.cut_at`, else 0)
    timeout: float = 0.0
    cut_at: float = 0.0
    #: its exec properties, its needs: what a routing bug names (`Placer.done`)
    properties: dict = field(default_factory=dict)
    #: its program, and what Bazel names the step (its mnemonic, its target, its configuration) and its memory need, MB:
    #: its row of the steps' history when it ends (`History.record`)
    program: str = ""
    mnemonic: str = ""
    target: str = ""
    workspace: str = ""
    configuration: str = ""
    memory_mb: int | None = None
    #: its Bazel client's front door process (`PID_HEADER`), 0 where none was named: the hold goes with it; its command
    pid: int = 0
    command: str = ""
    #: its affinity key (`router.AFFINITY`), "" where it states none, and its group's epoch when it was placed
    affinity: str = ""
    epoch: int = 0
    #: its step (its command's digest): what a plan counts a device action by (`Plan.ran`)
    step: str = ""


@dataclass(frozen=True)
class Ask:
    """The router's question to one provider about one step: the step, the provider's candidate units (cut to an
    affinity group's), and the router's expected run of the step on each unit (its history, which stays the router's)."""

    step: Step
    units: tuple[str, ...]
    expected: dict[str, float]
    #: where each unit's expected run came from (`Option.expected_from`)
    expected_from: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Quote:
    """A provider's answer: one offer a candidate unit (`Option`, taken or refused with why), and the reservation the
    offers hold until the step is placed or the quote released (`id`)."""

    id: str
    provider: str
    offers: tuple[Option, ...]


@dataclass(frozen=True)
class StepEnded:
    """An event: a step placed on `unit` ended -- the fork's `done` (its outcome), or a hold the router let go
    (`released`: `client_gone`, `expired`)."""

    operation: str
    unit: str
    outcome: str
    released: str | None = None
    #: when the unit's worker began it (the fork's `done`: `worker_start_at`, epoch seconds), else None
    worker_start_at: float | None = None


@dataclass(frozen=True)
class StepPlaced:
    """An event: a step placed on `unit` (`box`, the unit's name the place record logs) at `at`, for `command`'s front
    door; `idle_hold`, the idle hold it asked (`--gpu_idle_hold_min`), or None."""

    operation: str
    unit: str
    box: str
    command: str
    cpu: bool
    idle_hold: int | None
    at: float


@dataclass(frozen=True)
class CommandPlanned:
    """An event: a command's plan of its GPU steps (`schedule`): its front door's process, its steps by need set and the
    units serving each (`served`, the placer's capability match)."""

    command: str
    pid: int
    steps: dict
    served: dict


@dataclass(frozen=True)
class PlanProgress:
    """An event: a command's planned steps not yet done, by need set (after Bazel's report or the router's own end)."""

    command: str
    remaining: dict


@dataclass(frozen=True)
class CommandEnded:
    """An event: a command's plan let go (`ended`, `client_gone`, `expired`)."""

    command: str
    why: str


@dataclass(frozen=True)
class UnitEvent:
    """A provider's word to the router about one of its units: `starting` (a start of its own under way), `up` (`box` is
    up: running, its worker reachable), `stopped` (`box` is not up but kept: it resumes), `lost` (no box: destroyed,
    ended, gone) or `start_failed` (`why`; `fault` False for one that is no fault: a preemption past its retries, a start
    that ended with no box up), at `at`."""

    unit: str
    what: str
    box: str | None = None
    why: str = ""
    fault: bool = True
    at: float = 0.0


@dataclass(frozen=True)
class UnitView:
    """The router's view of a unit, from its provider's `UnitEvent`s alone (`view_after`): its `state` (the last event's
    word, "" before any), its box (None where none is known) and its last failed start's time and why."""

    state: str = ""
    box: str | None = None
    fault_at: float = 0.0
    fault_why: str = ""


def view_after(view: UnitView, event: UnitEvent) -> UnitView:
    """A unit's view after `event`: its word the state, the box it names (none once `lost`; `start_failed` keeps the box
    known), a failed start's time and why kept until another fails."""
    if event.what == "start_failed":
        return UnitView("start_failed", view.box, event.at, event.why)
    box = view.box if event.what == "starting" else None if event.what == "lost" else event.box
    return UnitView(event.what, box, view.fault_at, view.fault_why)


class Provider:
    """One provider (the module docstring): its units (`entries`, each a unit's executor entry, `router.placed`), the
    steps placed on them and not ended (`holds`), its quotes' reservations, and its key files' rows."""

    kind = ""

    def __init__(self, entries: list[dict], copy_rate: float, now: Callable[[], float] = time.time):
        self.now = now
        self.entries: dict[str, dict] = {}
        self.copy_rate = copy_rate
        self.holds = Held()
        #: each quote's reservation: when it was quoted, its money held (0 for a provider that holds none), and the
        #: operation and the command of the step it quoted
        self.quotes: dict[str, tuple[float, float, str, str]] = {}
        self.keys: dict[str, tuple[float, str | None]] = {}
        #: where the provider's `UnitEvent`s go: the router's `Placer.unit_event`, set by the router
        self.tell: Callable[[UnitEvent], None] = lambda event: None
        self.reconfigure(entries, copy_rate)

    @property
    def units(self) -> tuple[str, ...]:
        return tuple(self.entries)

    def reconfigure(self, entries: list[dict], copy_rate: float) -> None:
        """The machine config read again: its units' entries replaced, the steps placed kept."""
        self.entries = {e["scheduler"]: e for e in entries}
        self.copy_rate = copy_rate
        self.holds.indexes.clear()
        self.keys.clear()

    # -- the quote -----------------------------------------------------------------------------------------------

    def quote(self, ask: Ask) -> Quote:
        """An offer a candidate unit; the quote's reservation held until `place` or `release`."""
        now = self.now()
        for stale in [q for q, (at, *_) in self.quotes.items() if now - at > QUOTE_TTL_SECS]:
            del self.quotes[stale]
        offers = tuple(self.assess(unit, ask) for unit in ask.units)
        ident = uuid.uuid4().hex
        self.quotes[ident] = (now, max((o.worst for o in offers if o.ok), default=0.0), ask.step.operation,
                              ask.step.command)
        return Quote(ident, self.kind, offers)

    def assess(self, unit: str, ask: Ask) -> Option:
        """One unit's offer: its own filter (`refuses`), the reach of its reads (the fork's survey), the data movement
        and the expected run, then its own waits and money (`price`)."""
        entry = self.entries[unit]
        s = ask.step
        out = Option(unit, entry["kind"])
        why = self.refuses(entry, s)
        if why:
            out.why = why
            return out
        lacking = s.absent.get(unit) or {}
        if lacking and not lacking.get("reads_up", True):
            out.why = "none of the tiers it reads is up"
            return out
        if lacking.get("blobs") and not lacking.get("copy_to_up", True):
            out.why = f"it lacks {lacking['blobs']} inputs and no tier it reads is up to copy them into"
            return out
        out.absent_bytes = int(lacking.get("bytes") or 0)
        out.transfer = out.absent_bytes / (self.copy_rate * 1e6)
        out.expected = ask.expected[unit]
        out.expected_from = ask.expected_from.get(unit, "")
        return self.price(entry, s, out)

    def refuses(self, entry: dict, s: Step) -> str | None:
        """Why the unit does not take the step, or None."""
        raise NotImplementedError

    def price(self, entry: dict, s: Step, out: Option) -> Option:
        """The unit's waits and money for the step (`out`, filtered and its expected run set)."""
        raise NotImplementedError

    def key_row(self, what: str, path: str) -> str | None:
        """A key file's row (`router.key_file_row`), read again after `KEY_SECS`: why it is not usable, or None."""
        from fsla_devtools.graph import router

        held = self.keys.get(path)
        if held is None or self.now() - held[0] >= KEY_SECS:
            ok, said, fix = router.key_file_row(what, path)
            held = (self.now(), None if ok else f"{said} ({fix})")
            self.keys[path] = held
        return held[1]

    def lacks(self, entry: dict, properties: dict) -> str:
        """A routing bug's explanation (the worker refused a step this provider took): what of the step's needs the
        unit cannot serve."""
        return "none by its entry"

    # -- the place, the release, the events ----------------------------------------------------------------------

    def place(self, quote_id: str, held: Reserved, offer: Option | None = None, s: Step | None = None) -> None:
        """The step `s` placed on the unit of one of the quote's offers (`offer`): its reservation becomes the step's
        hold."""
        self.quotes.pop(quote_id, None)
        self.holds[held.operation] = held

    def release(self, quote_id: str) -> None:
        """A quote whose step went elsewhere (or nowhere): its reservation let go."""
        self.quotes.pop(quote_id, None)

    def on(self, event: Any) -> None:
        """An event the router tells every provider: a step of one of its units that ended lets its hold go."""
        if isinstance(event, StepEnded) and event.unit in self.entries:
            self.holds.pop(event.operation, None)


def build(placed: list[dict], copy_rate: float, now: Callable[[], float] = time.time,
          accounts: dict[str, Any] | None = None, **pool: Any) -> list[Provider]:
    """The providers of the router's executors (`router.placed`, the placer's entries): the desk, BuildBuddy, and a box
    pool a provider entry (its instances its units; `pool`: its state folder, its starter and its log), in the entries'
    order. A box pool draws on its provider account's `boxpool.Account`, one an account in `accounts` (made where
    missing, and kept there by the caller), today one a provider kind."""
    from fsla_devtools.graph import boxes, boxpool, buildbuddy, desk

    kinds: dict[str, list[dict]] = {}
    for e in placed:
        kinds.setdefault(e["kind"], []).append(e)
    out: list[Provider] = []
    for kind, mine in kinds.items():
        if kind == DESK:
            out.append(desk.DeskProvider(mine, copy_rate, now))
        elif kind == BUILDBUDDY:
            out.append(buildbuddy.BuildBuddyProvider(mine, copy_rate, now))
        else:
            name = boxes.account(kind, mine[0]["settings"])
            account = (accounts if accounts is not None else {}).setdefault(name, boxpool.Account(name))
            out.append(boxpool.BoxPool(mine, copy_rate, now, account=account, **pool))
    return out


__all__ = ["BUILDBUDDY", "DESK", "HERE", "KEY_SECS", "QUEUED_LOGGED", "QUOTE_TTL_SECS", "Ask", "Option", "Provider",
           "Quote", "Reserved", "Step", "StepEnded", "UnitEvent", "UnitView", "build", "view_after"]
