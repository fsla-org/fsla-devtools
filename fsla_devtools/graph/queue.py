"""THE QUEUE MODEL every provider's units are placed by (docs/specs/router/placement.md#placement): the steps placed on a
unit and not ended, indexed as they come and go (`Held`), and the wait until the slots a step asks of a unit are free
(`wait`), by the expected ends of the steps placed there -- a CPU slot, a box's GPU slots, a desk card's slots, a desk
worker's memory (`memory_units`), every slot for a quiet step. The desk, BuildBuddy and the box pool each keep their own
`Held` of the steps placed on their units, and the router keeps one of every step it placed."""
from __future__ import annotations

import bisect
import itertools
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fsla_devtools.graph.providers import Reserved

#: A DESK WORKER'S MEMORY is counted in these, as its slots are (its part of the machine's memory budget is whole ones:
#: fsla_devtools.graph.build_limit.UNIT_MB, which a test holds this to)
MEMORY_UNIT_MB = 256


def overdue_ends(capacity: int, held: list[tuple[float, float, int]], ready: float) -> list[tuple[float, int]]:
    """THE PLACED STEPS' ENDS AS THE QUEUE SEES THEM at `ready` (`held`: each step placed on an executor and not ended,
    its expected begin, its expected end and its slots there): a step whose expected end is still ahead ends then; A STEP
    PAST ITS EXPECTED END STILL HOLDS ITS SLOTS (T258, 2026-12-01: the desk's worker had 150 steps placed and queued
    whose 1.7 s expected runs had passed, its real wait 326 s, and the queue read 0 s): it ran long or never began, so it
    is queued again, in the order the steps were placed, for its expected run on the first slots free -- after the
    steps still within their runs -- never freeing a slot it has not given back."""
    within = sorted((end, slots) for _, end, slots in held if end > ready and slots)
    late = sorted((begin, end - begin, slots) for begin, end, slots in held if end <= ready and slots)
    if not late or capacity <= 0:
        return within
    #: each slot free at the last end placed on it: the latest ends of the steps within their runs, else now
    ends = sorted([end for end, slots in within for _ in range(slots)] + [ready] * capacity)[-capacity:]
    out = list(within)
    for _, run, slots in late:
        take = min(slots, capacity)
        start = max(ends[:take])
        end = start + max(run, 0.0)
        ends = sorted([*ends[take:], *([end] * take)])
        out.append((end, slots))
    return sorted(out)


def queue_wait_held(capacity: int, need: int, ends: list[tuple[float, int, str]], begin_of: Callable[[str], float],
                    ready: float) -> float:
    """`queue_wait` after `overdue_ends`, over the holders' standing order (`Held.ends`, sorted by expected end): those
    ending after `ready` are the tail of it, read in place; only a step past its end (`begin_of`: an operation's expected
    begin) is queued again, and the answer is the same as `queue_wait(capacity, need, overdue_ends(...))`."""
    at = bisect.bisect_right(ends, (ready, float("inf")))
    if not at or capacity <= 0:
        return queue_wait_sorted(capacity, need, ends[at:], ready)
    within = ends[at:]
    #: each slot free at the last end placed on it: the latest ends of the steps within their runs, else now
    last: list[float] = []
    for end, slots, _ in reversed(within):
        last.extend([end] * min(slots, capacity - len(last)))
        if len(last) >= capacity:
            break
    free = sorted([ready] * (capacity - len(last)) + last)
    again = []
    for _, run, slots in sorted((begin_of(op), end - begin_of(op), slots) for end, slots, op in ends[:at]):
        take = min(slots, capacity)
        stop = max(free[:take]) + max(run, 0.0)
        free = sorted([*free[take:], *([stop] * take)])
        again.append((stop, slots, ""))
    merged = list(within)
    for item in again:
        bisect.insort(merged, item)
    return queue_wait_sorted(capacity, need, merged, ready)


def card_key(card: dict) -> str:
    """A desk card's slots' key among the desk's capacities (`router.desk_gpus`' entry)."""
    return card_key_of(card["index"])


def card_key_of(index: int) -> str:
    return f"gpu{index}"


def queue_wait(capacity: int, need: int, held: list[tuple[float, int]], ready: float) -> float:
    """THE QUEUE WAIT, seconds after `ready`: until `need` of a box's `capacity` slots are free, the steps placed on it
    (`held`: each its expected end and its slots) freeing theirs at their ends; 0 where a fitting slot is free."""
    need = max(1, min(need, capacity))
    running = sorted((end, slots) for end, slots in held if end > ready)
    used = sum(slots for _, slots in running)
    if capacity - used >= need:
        return 0.0
    #: the steps end in order, each freeing its slots: the first end after which enough are free (one pass, so the
    #: dispatch path stays fast with a whole executor's steps placed)
    for end, slots in running:
        used -= slots
        if capacity - used >= need:
            return end - ready
    return 0.0


class Held(dict):
    """THE STEPS PLACED AND NOT ENDED (`Placer.reserved`, operation -> `Reserved`), indexed as they come and go so a
    place reads what it needs without a pass over every step in flight (T342: 2,900 placed in two seconds, each place's
    passes over all of them, the 2,900th 3 ms and its client's 10 s deadline passed): by executor and by box kind, the
    earliest end of any hold's worst case (`next_until`), and, for each executor and kind of slot a step asks, its
    holders sorted by expected end (`ends`)."""

    def __init__(self) -> None:
        super().__init__()
        self.by_scheduler: dict[str, dict[str, Reserved]] = {}
        self.by_kind: dict[str, dict[str, Reserved]] = {}
        self.next_until = float("inf")
        #: (executor, kind of slot) -> (what a hold of that kind holds, its holders sorted by (end, slots, operation))
        self.indexes: dict[tuple[str, str], tuple[Callable[[Reserved], int], list[tuple[float, int, str]]]] = {}
        #: each executor's steps by their `shape_of` (timeout and slots asked), counted: its worst case (`worst_span`)
        #: reads the few shapes, never a pass over every step
        self.shapes: dict[str, Counter] = {}

    def __setitem__(self, operation: str, held: Reserved) -> None:
        if operation in self:
            del self[operation]
        super().__setitem__(operation, held)
        self.by_scheduler.setdefault(held.scheduler, {})[operation] = held
        self.by_kind.setdefault(held.kind, {})[operation] = held
        self.shapes.setdefault(held.scheduler, Counter())[shape_of(held)] += 1
        self.next_until = min(self.next_until, held.until)
        for (scheduler, _), (holds, ends) in self.indexes.items():
            if scheduler == held.scheduler and holds(held):
                bisect.insort(ends, (held.end, holds(held), operation))

    def __delitem__(self, operation: str) -> None:
        held = self[operation]
        super().__delitem__(operation)
        self.by_scheduler[held.scheduler].pop(operation, None)
        self.by_kind[held.kind].pop(operation, None)
        shapes = self.shapes[held.scheduler]
        shapes[shape_of(held)] -= 1
        if shapes[shape_of(held)] <= 0:
            del shapes[shape_of(held)]
        for (scheduler, _), (holds, ends) in self.indexes.items():
            if scheduler == held.scheduler and holds(held):
                at = bisect.bisect_left(ends, (held.end, holds(held), operation))
                if at < len(ends) and ends[at][2] == operation:
                    del ends[at]

    def pop(self, operation, *default):
        if operation in self:
            held = self[operation]
            del self[operation]
            return held
        if default:
            return default[0]
        raise KeyError(operation)

    def clear(self) -> None:
        for operation in list(self):
            del self[operation]

    def ends(self, scheduler: str, key: str, holds: Callable[[Reserved], int]) -> list[tuple[float, int, str]]:
        """The executor's holders of `key` slots sorted by expected end, built once and kept as holds come and go."""
        found = self.indexes.get((scheduler, key))
        if found is None:
            found = (holds, sorted((r.end, holds(r), r.operation) for r in self.by_scheduler.get(scheduler, {}).values()
                                   if holds(r)))
            self.indexes[(scheduler, key)] = found
        return found[1]


def queue_wait_sorted(capacity: int, need: int, ends: list[tuple[float, int, str]], ready: float) -> float:
    """`queue_wait` over holders already sorted by end, all of them ending after `ready`: the slots used are their sum
    and the first end after which enough are free is one search in the running sum, never a pass in Python."""
    need = max(1, min(need, capacity))
    used = sum(slots for _, slots, _ in ends)
    if capacity - used >= need:
        return 0.0
    freed = bisect.bisect_left(list(itertools.accumulate(slots for _, slots, _ in ends)), used - (capacity - need))
    return ends[freed][0] - ready if freed < len(ends) else 0.0


def shape_of(r: Any) -> tuple[float, int, int, bool]:
    """A placed step's SHAPE, what its unit's worst case reads of it (`worst_span`): its timeout, the GPU slots and the
    CPU slots it asks there, and whether it needs a quiet host (every slot of every kind)."""
    return float(r.timeout), int(r.slots), int(r.cpu), bool(r.quiet)


def worst_span(capacities: dict, shapes: dict) -> float:
    """THE WORST CASE OF A UNIT'S SCHEDULE, seconds from when its worker is ready (Blake, 2026-12-15: "Per box reservation
    is fine ... how does it account for like locks"; then "Ok"): every step placed on it (`shapes`: each `shape_of` and
    how many) run to its full timeout, laid on the unit's slots as this queue model lays them -- each kind of slot
    (`capacities`' GPU and CPU slots) its own queue; a step asking every slot of a kind (a `gpu_exclusive` step asks all
    the GPU slots) runs alone in that kind and the others wait; a quiet step asks every slot of every kind; the rest side
    by side up to the slots. It is the latest end over EVERY ORDER the unit may run them in, whether a step that fits
    starts past one waiting ahead of it or waits behind it -- never the one order they were placed in, which a worker
    may not keep -- so the money it prices is a true upper bound.

    Per kind of `cap` slots (`kind_span`): its alone steps' timeouts summed (`E`, `m` of them), each with a drain before
    it of at most the longest shared timeout (`T`: the shared steps it waits for began before); and every instant a
    shared step waits for slots, at least `k` = `cap` - (the largest shared ask) + 1 slots are busy, so the shared steps'
    slot-seconds (`A`, but the waiting step's own) over `k` bound that wait. A shared step `j` ends by `E` + `m`T +
    (`A` - its own)/`k` + its timeout, an alone one by `E` + `m`T + (`A` - the smallest shared step's)/`k` + `T`; where
    every shared step fits at once none waits for slots. The kinds are independent queues, so the unit's span is the
    longest kind's; a quiet step joins them: its timeout added whole, and each kind's span with a drain of the longest
    shared timeout of any kind for each quiet step."""
    kinds = [k for k in ("gpu", "cpu") if capacities.get(k)]
    quiet = [(secs, n) for (secs, _, _, q), n in shapes.items() if q and n > 0]
    spans, longest = [], 0.0
    for k in kinds:
        cap = int(capacities[k])
        alone, shared = [], []
        for (secs, gpu, cpu, q), n in shapes.items():
            asks = gpu if k == "gpu" else cpu
            if q or n <= 0 or asks <= 0:
                continue
            (alone if asks >= cap else shared).append((max(0.0, secs), min(asks, cap), n))
        longest = max([longest, *(secs for secs, _, _ in shared)])
        spans.append(kind_span(cap, alone, shared))
    if not quiet:
        return max(spans, default=0.0)
    drains = sum(n for _, n in quiet) * longest
    return sum(max(0.0, secs) * n for secs, n in quiet) + sum(span + drains for span in spans if span > 0)


def kind_span(cap: int, alone: list[tuple[float, int, int]], shared: list[tuple[float, int, int]]) -> float:
    """One kind of slot's worst case (`worst_span`): `alone`, the steps asking all its `cap` slots, and `shared`, the rest,
    each (timeout, slots asked, how many)."""
    ran_alone = sum(secs * n for secs, _, n in alone)
    lone = sum(n for _, _, n in alone)
    if not shared:
        return ran_alone
    longest = max(secs for secs, _, _ in shared)
    if sum(slots * n for _, slots, n in shared) <= cap:
        #: every shared step fits at once: none ever waits for slots
        shared_end = alone_end = longest
    else:
        area = sum(secs * slots * n for secs, slots, n in shared)
        k = cap - max(slots for _, slots, _ in shared) + 1
        shared_end = max((area - secs * slots) / k + secs for secs, slots, _ in shared)
        alone_end = (area - min(secs * slots for secs, slots, _ in shared)) / k + longest
    return ran_alone + lone * longest + max(shared_end, alone_end if lone else 0.0)


def memory_units(entry: dict, s: Any) -> int:
    """The `MEMORY_UNIT_MB` units of a desk worker's memory the step holds there, as its entrypoint holds them
    (fsla_devtools.agent.server.hold): its need, rounded up, else its slot's share of the worker's part; 0 on an
    executor whose memory is not counted."""
    caps = entry["capacities"]
    if not caps.get("memory"):
        return 0
    if s.memory_mb:
        return -(-s.memory_mb // MEMORY_UNIT_MB)
    return max(1, caps["memory"] // max(1, entry.get("inflight") or caps["cpu"]))


def wait(entry: dict, s: Any, ready: float, held: Held, card: dict | None = None) -> float:
    """THE QUEUE's wait after `ready`: until the slots the step asks of each kind -- every one, a quiet step --
    are free, and on a desk worker the memory it needs of the worker's part (`memory_units`), the steps placed on
    the executor freeing theirs at their expected ends, one past its end queued again for its run
    (`overdue_ends`). On the desk's one worker a GPU step asks the slots of its `card` (every one where it asks the
    card to itself), and a quiet step every slot of every kind, CPU and each card's: the quiet lock is the
    machine's, so it waits for the desk's every step (its drain) and holds the desk whole while it runs."""
    caps = entry["capacities"]
    scheduler = entry["scheduler"]
    key = card_key(card) if card is not None else "gpu"
    if s.quiet:
        needs = {k: caps[k] for k in caps if k != "memory"}
    elif s.cpu:
        needs = {"cpu": 1}
    elif card is not None and s.exclusive:
        needs = {key: caps[key]}
    else:
        needs = {key: s.need}
    #: THE WORKER'S MEMORY, counted like its slots (the steps on this worker alone: each worker's part is its own)
    needs["memory"] = memory_units(entry, s)

    def holds(k: str) -> Callable[[Reserved], int]:
        if k == "cpu":
            return lambda r: caps["cpu"] if r.quiet and entry["kind"] == DESK_KIND else r.cpu
        if k == "memory":
            return lambda r: r.memory
        if k == "gpu":
            return lambda r: r.slots
        #: a desk card's slots: the steps it holds, and a quiet step holds every card whole
        return lambda r: caps[k] if r.quiet else (r.slots if card_key_of(r.card) == k else 0)

    #: only the kinds the step asks of (T342), from the holders' standing order (`Held.ends`, `queue_wait_held`); a
    #: quiet step's drain looks at every kind, the whole pass (`overdue_ends`)
    waits = []
    slow = []
    for k in caps:
        if not (s.quiet or (needs.get(k) and caps[k])):
            continue
        if s.quiet:
            slow.append(k)
            continue
        ends = held.ends(scheduler, k, holds(k))
        waits.append(queue_wait_held(caps[k], needs[k], ends, lambda op: held[op].begin, ready)
                     if ends else 0.0)
    held = list(held.by_scheduler.get(scheduler, {}).values()) if slow else []
    ends = {k: overdue_ends(caps[k], [(r.begin, r.end, holds(k)(r)) for r in held], ready) for k in slow}
    waits += [queue_wait(caps[k], needs[k], ends[k], ready) for k in ends if needs.get(k) and caps[k]]
    #: a quiet step waits for every step on it whatever their kinds (its drain)
    if s.quiet:
        waits.append(max([0.0, *(end - ready for k in ends for end, _ in ends[k])]))
    return max(waits, default=0.0)


#: the desk's executor kind (`providers.DESK`): its CPU slots are held whole by a quiet step
DESK_KIND = "desk"

__all__ = ["DESK_KIND", "Held", "MEMORY_UNIT_MB", "card_key", "card_key_of", "kind_span", "memory_units", "overdue_ends",
           "queue_wait", "queue_wait_held", "queue_wait_sorted", "shape_of", "wait", "worst_span"]
