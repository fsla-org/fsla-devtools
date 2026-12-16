"""THE PLACEMENT: which executor runs a step, CPU or GPU, decided by the router at dispatch (Blake, 2026-11-29: placement
lives in the router, not Bazel; every executor is a provider offering the platforms it runs, and the router places every
step, CPU and GPU, by the same total cost). Bazel sees one execution platform per need set and never a provider
(fsla_devtools.graph.platforms), so a result is one cache entry whichever executor ran it; the router's platform router
sends each action of a placed route to the scheduler its placer chooses (our NativeLink fork's placed routes, `place`),
and the placer is this module, served by the router's supervisor on a Unix socket (`serve`, `SOCKET`).

THE EXECUTORS (`router.placed`): the desk, where it runs steps (`router.desk_runs`), ITS ONE WORKER (Blake, 2026-12-02:
all its cores, one memory part, every card offered; GPU actions serialize per card by the GPU lock and CPU actions
share by the per-action memory accounting) -- CPU work at 0 in its slots, and GPU work a card of it serves
(`router.desk_gpus`; 2026-11-29: under the router the desk is one more provider) at 0, always warm, each card's queue
its own steps under the host agent's GPU lock of that card: the lock's shared holders, every one asked by a step whose
platform grants `gpu_exclusive`, the step queued on the serving card that frees first (the worker's entrypoint takes
the first whose lock grants it); BuildBuddy (CPU at its plan's price, `router.PLAN`: 0
by default, under its transfer cap); each provider's box (its GPU platforms, and CPU work where its entry serves Bazel's
host platform, only on a box already up). Bazel's host platform's actions are THE CPU ROUTE's, placed among every
executor running them; a GPU platform's among the desk (refused where no card of it serves a need, naming why:
`router.card_serves`; a test's XML spawn, `boxes.XML_PROGRAM`, needs no GPU and is CPU work there) and the providers
serving it.

THE RULE, for each step the router asks about (`Placer.place`):
1. THE FILTER: an executor runs the step's kind of work (CPU work, or its GPU needs: its route lists it) and the step's
   needs, each a lock its machine's host agent offers (Blake, 2026-11-29: locks are per machine, offered per provider
   through its platforms -- a quiet host, `QUIET`, on the desk and a box, never BuildBuddy's shared hosts; a
   clock lock where the machine's agent offers one); a desk worker HAS ROOM FOR ITS MEMORY (Blake, 2026-12-02: actions
   declare a memory need the router places on and the worker enforces): the step's `EstimatedMemory`
   (fsla_devtools.needs.MEMORY; a test's XML spawn, and a step stating none, the worker's slot's share) at most the
   worker's whole part of the machine's memory budget (`memory_mb`, fsla_devtools.graph.build_limit.split) -- the
   worker's entrypoint refuses one larger, and holds the rest against that part, so one that does not fit beside the
   others waits; a box FITS THE STEP'S
   EXPECTED RUN (below; T140) -- the step, after its start and its queue, ends before the box's end less
   `boxes.END_MARGIN_SECS`: a warm box's absolute end (its start plus its `minutes`, the watchdog's cap: the idle hold
   is the lease, the cap the absolute maximum), a fresh one's `minutes` -- and a warm box ending too soon is replaced by
   a fresh one only while no step runs on it (destroyed first: a stopped box resumes with its own end). ITS TIMEOUT
   IS THE KILL BOUND: a step whose timeout runs past the box's end (`Option.cut_at`) is placed there all the same and
   killed at that end like any step past its deadline (the box's
   entrypoint, `boxes.DEADLINE`: a timeout, its result, never placed again), and the placer records that it was (`done`:
   `cut_at_box_end` in its log, the run kept as a bound, never a sample: `History.expected`). The box HAS BUDGET -- the
   step's worst case, the increase it makes to its box's RESERVATION (every step on the box run to its full timeout,
   the latest end of every order its slots may run them in, at the provider's price, plus a start where none is warm:
   `boxpool.BoxPool.reservation`), within what is left under the provider's spend cap less every box's reservation of
   its account (fsla_devtools.graph.spend: its spend ever, its own report and the router's session log); a command's
   plan is checked whole before a box starts (`Placer._admit_plan`); it is
   HEALTHY -- its key file present, no start of it failed in the last `FAULT_SECS` unless its box is warm since (a later
   start brought its worker up: a start that stopped at an unprepared image, then `bazel --gpu prepare` and a start by
   hand), and a tier it reads up (the fork's survey: a provider whose executors or tiers are down is absent from
   placement).
2. THE COST of each left (Blake, 2026-11-29: "we are always billing for my time rate, and then sometimes billing the
   providers rate, and just pick the smallest"): the time value (`router.gpu_time_value_dph`, dollars an hour of waiting,
   a placeholder the developer sets; one command's by `--gpu_urgency_dph`, `TIME_VALUE_HEADER`) times the expected time to
   the result -- the queue's wait (until the slots the step asks free on that executor, and on a desk worker its memory
   too -- counted like slots, in `MEMORY_UNIT_MB` units of the worker's part -- by the expected ends of the
   steps placed on it: 0 where they are free; a step placed and not ended past its expected end still holds its slots,
   queued again behind the others for its expected run (`overdue_ends`); a quiet step asks all of them, so its wait is
   the executor's drain, and it holds the executor full while it runs), the start's wait (0 on a warm worker, else
   the start its provider would make, its entry's configured seconds of that kind: `boxes.start_secs`, a resume, a
   create, a rebuild of the image), THE DATA MOVEMENT (the inputs none of the executor's reads
   holds, which the presence rule copies before the step goes there: their bytes at `cache_reach.copy_rate`) and the
   expected run (`History.expected_all`: per executor the median of the first level with enough recent runs there --
   the command's digest, the target and its mnemonic, the mnemonic, the program -- the executors of one comparison on
   one level, else its timeout) -- plus THE MONEY, MARGINAL: the desk 0; BuildBuddy its
   plan's price of the run and of the copy's transfer; a warm box only the time the step extends its life -- its idle
   end after the step (the step's expected end plus its idle hold) less its idle end before it (its steps' expected
   ends, or its last activity, plus its idle hold, never before now), each within its cap -- at its price, a cold one
   its start (its configured seconds) and the run (`price`, the provider's source of truth, cached a day, at the
   provider's own price). The smallest wins; ties go to the
   routes' order (the desk, BuildBuddy, then the machine config's). A provider that must start is started
   on demand (`bazel --gpu start`, detached), for a GPU step alone: CPU work goes to a box already up.
3. NOTHING LEFT: the router refuses the step at dispatch, naming each executor's reason.

THE RUNAWAY GUARDS (Blake asked how spend is bounded): the budget filter above; at most `MAX_RETRIES` retries of one
step across executors (each in the place log, its `attempt`), and only for an attempt that ended without a
result (a lost worker, a box that never came: the fork's placed routes) -- a non-zero exit is a result, never retried;
a retry prefers an executor not yet tried only where the tried one is gone or faulted, else the cheapest --
and a step whose last `MAX_RETRIES` + 1 attempts, over every operation Bazel sent of it, ended without a result is
refused for `STEP_FAULT_SECS` (`_faulting`), so Bazel's own resubmissions multiply nothing;
every start's own guards (fsla_devtools.graph.gpu: the spend cap's refusal, the watchdog, the box's own idle guard and
`shutdown -h` at its cap, its lifetime the bound of one run); and a test's XML spawn, with no timeout of its own, run
under `boxes.XML_SECS` by an executor's entrypoint.

FAST ENOUGH FOR EVERY ACTION (the budget, workflows/c7074ef4/placement-all-progress.md): the placer reads no file on
the dispatch path (`_Cached`: the key files' rows for `KEY_SECS`; the boxes and the spend are the router's memory) and
keeps the steps' estimates in memory (`History`: the router's database's `steps` written and its `estimates` rebuilt and
loaded every `HISTORY_WRITE_SECS`, fsla_devtools.graph.routerdb).
"""
from __future__ import annotations

import contextlib
import json
import os
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fsla_devtools import config
from fsla_devtools.agent import server as _server
from fsla_devtools.graph import providers, queue, routerdb
from fsla_devtools.graph.providers import (
    BUILDBUDDY,
    DESK,
    HERE,
    Ask,
    CommandEnded,
    CommandPlanned,
    Option,
    PlanProgress,
    Reserved,
    Step,
    StepEnded,
    StepPlaced,
)
from fsla_devtools.graph.queue import (
    MEMORY_UNIT_MB,
    Held,
    card_key,
    card_key_of,
    overdue_ends,
    queue_wait,
)

#: a step's timeout where the router gives none: a test's is REAPI's Action.timeout; a device action's its exec property
#: `action_timeout_s` (fsla_devtools.graph.router.TIMEOUT: Bazel 9.3.1 drops a build action's timeout requirement)
DEFAULT_STEP_SECS = 3600
#: a timeout past this many seconds (thirty days) is no timeout at all
MAX_GIVEN_SECS = 30 * 86400
#: the router's retries of one step across providers (the fork's `placer.max_retries`)
MAX_RETRIES = 2
#: the client header that sets one command's time value (the front door's `--gpu_urgency_dph`), dollars an hour
TIME_VALUE_HEADER = "x-fsla-time-value"
#: the client header naming the command itself (an id the front door makes): the start a step makes on demand is logged
#: with it (`Placer.place`'s "start"), and the front door prints it on the command's own output (`Announcer`)
COMMAND_HEADER = "x-fsla-command"
#: the client header naming the command's front door process (its pid), for the router's log of the actions it places
PID_HEADER = "x-fsla-pid"
#: the client header carrying the command's own idle hold, seconds (`--gpu_idle_hold_min=<minutes>`; 0: end its box as soon
#: as its steps finish): how long a box its steps ran on stays after its last step. The router holds a box for the
#: longest any recent command asked (`boxlog.asked_hold`), else the default (`boxes.hold`)
IDLE_HOLD_HEADER = "x-fsla-idle-hold"
#: the client header naming the command's workspace (its module's name): the target level of the steps' history is keyed by
#: it, since a label (`//:checks.ruff`) is every repository's
WORKSPACE_HEADER = "x-fsla-workspace"
#: the headers the router hands the placer (the fork's `placer.headers`, which forwards the list the router's config names)
HEADERS = (TIME_VALUE_HEADER, COMMAND_HEADER, PID_HEADER, IDLE_HOLD_HEADER, WORKSPACE_HEADER)
#: `--gpu_urgency_dph`'s words: `batch`, the cheapest money alone
URGENCIES = {"batch": 0.0}
#: A RUN KILLED AT ITS BOX'S END (T140) bounds the step's run from below: its expected run is at least this many times
#: the longest such run kept (never past its timeout), so the next placement asks a box of more life than it had
CUT_GROWTH = 2.0
#: A STEP THAT KEEPS FAULTING IS REFUSED (GPU session 4: each faulted action placed ~18 times in ~10 s -- the fork's
#: MAX_RETRIES held for each operation, and Bazel sent the action again as a new operation, six times): a step whose
#: last `MAX_RETRIES` + 1 attempts, across every operation of it, ended without a result within `STEP_FAULT_SECS` is
#: refused at placement, naming the last fault, until that window passes since its last fault
STEP_FAULT_SECS = 600
#: THE PRESENCE RULE'S REFUSAL IS NO FAULT (the BuildBuddy blip, 2026-11-29): the router refusing a step whose inputs
#: are in no store that is up (the fork's platform_router_reach) says where the inputs are, not that the step or its
#: executor faults; the client is told FAILED_PRECONDITION naming each missing input, uploads them again and retries
#: (Bazel's own retrier, with its backoff), so the refusal never counts toward `STEP_FAULT_SECS`'s cap
NO_STORE_UP = "are in no store that is up"
#: a placement the router never reported the end of is let go this long after its worst case would have ended
RESERVE_GRACE_SECS = 600
#: T320: a hold whose Bazel client (the front door's process, `PID_HEADER`) is gone is let go -- the fork's report of a
#: cancelled step can be lost (its connection to the placer refused, EAGAIN, when a burst filled the socket's backlog:
#: 482 reports lost on 2026-12-02, 28 holds never ended) -- the processes looked at again at most this often, seconds
CLIENT_LOOK_SECS = 5.0
#: A COMMAND'S PLAN whose front door never let it go nor exited (`Placer.schedule`) goes after this many seconds: a day,
#: longer than any box lives (its `minutes`' cap)
PLAN_MAX_SECS = 86400
#: A TEST'S RUN (Bazel's test-setup.sh, the program of every test action): a GPU step whose program is no test's is a
#: DEVICE ACTION, one action of one target, which a plan settles by the router's own end of it (`Plan.ran`); a test's
#: runs and shards are many actions of one target, which Bazel's report of the test settles
TEST_PROGRAM = "tools/test/test-setup.sh"
#: THE BATCH (the machine scheduler, Blake, 2026-12-09: "we hold gpu work until all possible cpu work is done, bsically
#: batching as much gpu work as possible"): a planned command's GPU step that would start a box is held before the
#: placer's lock until the command's CPU work is done -- none of its CPU steps placed and not ended, and none placed or
#: ended for `CPU_SETTLE_SECS` -- or all its GPU steps still to come are held, or it holds `jobs // 2` (`batch_bound`:
#: a held step takes one of Bazel's job slots, so the command's CPU work keeps the other half), or `HOLD_MAX_SECS` pass
CPU_SETTLE_SECS = 10.0
HOLD_MAX_SECS = 1800
#: the bound of a command whose front door named no `--jobs` (Bazel's default under the router, `router.remote_jobs`)
BATCH_JOBS = 80
#: how often a held step looks at its batch
HOLD_LOOK_SECS = 0.5
#: the placer's socket accepts this many waiting connections (the stream server's own is 5, which a burst of placements
#: overflows: the fork's connect then fails at once and its `done` is lost)
BACKLOG = 1024
#: the placer's socket in the router's state directory (fsla_devtools.graph.router.state_dir)
SOCKET = "placer.sock"
#: THE DRAIN (T315): the most a needed router restart waits for the steps placed and not ended to end, seconds; and the
#: slack past it after which a placer left draining admits again by itself (a restart that never came)
DRAIN_SECS = 600
DRAIN_SLACK_SECS = 60
#: THE ROUTER'S DEADLINE FOR THE PLACER'S ANSWER (the fork's `placer.timeout_s`, default 10 s): a new step's `place` is HELD
#: while the router drains (`Placer._admit`, up to the drain's bound and slack), so the deadline outlasts the hold, else
#: every step arriving in a drain failed "placer did not answer within 10 s" (T371: the gate flakes of 2026-12-02, each
#: inside a drain of drain.log: 13:07, 13:19, 13:57, 14:10), and while a command's GPU steps wait in its batch (`_batch`, up
#: to `HOLD_MAX_SECS`); an answer is otherwise from memory in well under a ms
PLACE_ANSWER_SECS = max(DRAIN_SECS + DRAIN_SLACK_SECS, HOLD_MAX_SECS) + 30
#: THE SPEED OF THE DISPATCH PATH: the steps' history is written and its estimates rebuilt and loaded this often
#: (`History.flush`, the upkeep thread's; a key file's row is read again after `providers.KEY_SECS`)
HISTORY_WRITE_SECS = 5
#: how often the upkeep prunes the journal past its retention (`routerdb.prune`)
PRUNE_SECS = 3600
#: THE EXIT OF A STEP ITS WORKER REFUSED BEFORE IT RAN (fsla_devtools.agent.server.REFUSED, every action's entrypoint): a
#: need its machine can never grant, a routing bug (`Placer.done`)
REFUSED_EXIT = _server.REFUSED
#: a quiet host's property (fsla_devtools.graph.platforms.QUIET): the step asks every slot of its executor
QUIET = "host_quiet"
#: a Unix socket's path is at most this long
SOCKET_MAX = 107


@dataclass
class Plan:
    """ONE COMMAND'S PLAN (`Placer.schedule`): its front door's process, when it was recorded, and its GPU steps by need
    set -- each set's planned count, how many Bazel has reported done (`settle`), and the executors that serve it.
    `actions` is how many of each set's steps are DEVICE ACTIONS (one action a target; the front door's count, none from
    a front door that predates it), `settled_actions` how many of those Bazel reported, and `ran` the device actions of
    the set the router saw end (`Placer.done`, by their step's digest): a device action that is no requested target
    reports no completion of its own, so the router's end is what settles it."""

    command: str
    pid: int
    at: float
    steps: dict = field(default_factory=dict)
    settled: dict = field(default_factory=dict)
    served: dict = field(default_factory=dict)
    actions: dict = field(default_factory=dict)
    settled_actions: dict = field(default_factory=dict)
    ran: dict = field(default_factory=dict)
    #: THE BATCH: Bazel's job slots of the command (`--jobs`), its GPU steps held now (operations), when its CPU work was
    #: last seen placed or ended, and whether its batch was released (then nothing more of it is held) and why
    jobs: int = BATCH_JOBS
    held: set = field(default_factory=set)
    cpu_ops: set = field(default_factory=set)
    cpu_at: float = 0.0
    released: str = ""

    def batch_bound(self) -> int:
        """The most GPU steps of the command held at once: half its job slots, so its CPU work keeps the other half."""
        return max(1, self.jobs // 2)

    def done(self, need_set: str) -> int:
        """A need set's steps done: what Bazel reported, and the device actions the router saw end beyond the ones Bazel
        reported. The two counts of device actions overlap (a requested device action that ran is reported by both), so
        the larger stands for both: never more than were done, so a step still to run is never counted done."""
        bazel = self.settled_actions.get(need_set, 0)
        router = min(len(self.ran.get(need_set, ())), self.actions.get(need_set, 0))
        return min(self.steps.get(need_set, 0), self.settled.get(need_set, 0) + max(0, router - bazel))

    def remaining(self) -> dict[str, int]:
        """Each need set's steps not yet done, the sets with none left omitted."""
        left = {s: n - self.done(s) for s, n in self.steps.items()}
        return {s: n for s, n in left.items() if n > 0}


@dataclass
class Group:
    """THE ACTIONS THAT DECLARED ONE AFFINITY KEY (`Placer.groups`): they run on one box. `scheduler` is the executor the
    first of them was placed on and `box` that executor's box once its state names one (a provider's box id: a resumed
    box keeps it, a replaced one has another; the desk is one box and holds none), `epoch` how many boxes the group has
    lost, `placed` the operations placed and not ended, and `finished` the operations that ended with a result on this
    box (what a lost box discards)."""

    key: str
    scheduler: str = ""
    box: str | None = None
    epoch: int = 0
    placed: set = field(default_factory=set)
    finished: dict = field(default_factory=dict)


def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _pid(text: object) -> int:
    """A client's process id from its header, 0 where it names none."""
    try:
        return max(0, int(str(text)))
    except ValueError:
        return 0


def _jobs(value: object) -> int:
    """A command's job slots from its plan (`--jobs`), else `BATCH_JOBS`."""
    try:
        return max(1, int(str(value)))
    except ValueError:
        return BATCH_JOBS


def pid_alive(pid: int) -> bool:
    """Whether a process exists (a process of another user too)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def step_timeout(request: dict) -> float:
    """A step's timeout, seconds: REAPI's (a test's), else its `action_timeout_s` exec property (a device action's),
    else `DEFAULT_STEP_SECS`."""
    from fsla_devtools.graph import router

    given = float(request.get("timeout_s") or 0)
    #: an action with no timeout of its own may come as the largest duration (2**64 s, seen 2026-11-29): none
    if 0 < given <= MAX_GIVEN_SECS:
        return given
    stated = (request.get("properties") or {}).get(router.TIMEOUT)
    with contextlib.suppress(TypeError, ValueError):
        if stated and float(stated) > 0:
            return float(stated)
    return float(DEFAULT_STEP_SECS)


def time_value(request: dict) -> float:
    """The time value of the step's command, dollars an hour: its header's (`--gpu_urgency_dph`), else the machine's."""
    given = (request.get("headers") or {}).get(TIME_VALUE_HEADER)
    with contextlib.suppress(TypeError, ValueError):
        if given is not None and float(given) >= 0:
            return float(given)
    return float(config.machine("router.gpu_time_value_dph"))


#: the front door's own flags, each naming its unit; the spellings without the unit are refused by name
URGENCY_FLAG = "--gpu_urgency_dph"
IDLE_HOLD_FLAG = "--gpu_idle_hold_min"
REFUSED_FLAGS = {"--gpu_urgency": URGENCY_FLAG, "--gpu_idle_hold": IDLE_HOLD_FLAG}
UNITS = {URGENCY_FLAG: "dollars an hour, or `batch`", IDLE_HOLD_FLAG: "minutes"}


def _flag_value(word: str, flag: str) -> str | None:
    """`word`'s value where it is `flag=VALUE`; None where it is another word. A flag of the front door's with no
    value, or the spelling of one without its unit, is refused, naming the spelling to type."""
    name, _, value = word.partition("=")
    if name in REFUSED_FLAGS and REFUSED_FLAGS[name] == flag:
        raise SystemExit(f"front door: {name} is spelled {flag}=<{UNITS[flag]}>: the flag names its unit, "
                         f"and the old spelling is not accepted")
    if name != flag:
        return None
    if "=" not in word:
        raise SystemExit(f"front door: {flag} takes a value in {UNITS[flag]}: {flag}=<{UNITS[flag]}>")
    return value


def urgency_flags(rest: list[str]) -> tuple[list[str], list[str]]:
    """The front door's `--gpu_urgency_dph=batch|<dollars an hour>` taken out of a command's arguments, and the Bazel
    flag that carries it to the router (`--remote_exec_header`: no part of any action's key)."""
    kept, flags, patterns = [], [], False
    for word in rest:
        value = None if patterns else _flag_value(word, URGENCY_FLAG)
        if value is None:
            kept.append(word)
            patterns = patterns or word == "--"
            continue
        dph = URGENCIES.get(value)
        if dph is None:
            try:
                dph = float(value)
            except ValueError:
                raise SystemExit(f"front door: {URGENCY_FLAG} is dollars an hour (a number) or one of "
                                 f"{sorted(URGENCIES)}, got {value!r}") from None
        if not 0 <= dph < float("inf"):
            raise SystemExit(f"front door: {URGENCY_FLAG} is dollars an hour, at least 0, got {value!r}")
        flags = [f"--remote_exec_header={TIME_VALUE_HEADER}={dph:g}"]
    return kept, flags


def idle_hold_flags(rest: list[str]) -> tuple[list[str], list[str]]:
    """The front door's `--gpu_idle_hold_min=<minutes>` (0: none) taken out of a command's arguments, and the Bazel
    flag that carries it to the router (a header, like `urgency_flags`'s)."""
    kept, flags, patterns = [], [], False
    for word in rest:
        value = None if patterns else _flag_value(word, IDLE_HOLD_FLAG)
        if value is None:
            kept.append(word)
            patterns = patterns or word == "--"
            continue
        try:
            minutes = float(value)
        except ValueError:
            raise SystemExit(f"front door: {IDLE_HOLD_FLAG} is the minutes a box stays after this command's last "
                             f"step (0: none), a number, got {value!r}") from None
        if not 0 <= minutes <= 24 * 60:
            raise SystemExit(f"front door: {IDLE_HOLD_FLAG} is 0 to 1440 minutes, got {minutes:g}")
        flags = [f"--remote_exec_header={IDLE_HOLD_HEADER}={round(minutes * 60)}"]
    return kept, flags


def span(secs: float) -> str:
    """A time in both its units, `5 min (300 s)`."""
    return f"{secs / 60:g} min ({secs:g} s)"


def _header_of(flags: list[str], header: str) -> float | None:
    for flag in flags:
        value = flag.removeprefix("--remote_exec_header=")
        if value.startswith(f"{header}="):
            return float(value.split("=", 1)[1])
    return None


def understood(urgency: list[str], hold: list[str]) -> list[str]:
    """The lines the front door prints for the flags it took (`urgency_flags`' and `idle_hold_flags`' results): what
    each was understood as, in words and in both units."""
    from fsla_devtools.graph import boxlog

    lines = []
    dph = _header_of(urgency, TIME_VALUE_HEADER)
    if dph is not None:
        lines.append("gpu: batch -- the cheapest money alone" if dph == 0
                     else f"gpu: this command's time is valued at ${dph:.2f} an hour")
    secs = _header_of(hold, IDLE_HOLD_HEADER)
    if secs is not None:
        lines.append(f"gpu: a box this command's steps run on is held {span(secs)} after its last step"
                     + (f" (none asked: the router still settles {boxlog.ZERO_HOLD_SECS} s between a command's steps)"
                        if secs == 0 else ""))
    return lines


def hold_in_force(asked: int, event: dict) -> str:
    """The line for a box's hold the minder logged (`hold` event: `hold` in force, `asked`: the longest any command
    asked within the hour) where this command asked `asked` seconds: the hold in force, and why it differs from the ask."""
    from fsla_devtools.graph import boxlog

    hold, longest = int(event["hold"]), event.get("asked")
    want = max(asked, boxlog.ZERO_HOLD_SECS) if asked == 0 else asked
    why = ""
    if longest is not None and hold < max(want, int(longest)):
        why = (f", cut from the asked {span(max(want, int(longest)))} by the box's lifetime or the money left")
    elif longest is not None and int(longest) > asked:
        why = f", the longer hold another command asked within the last hour (this command's: {span(asked)})"
    elif asked == 0:
        why = ", the router's settle between a command's steps (this command asked 0)"
    return f"gpu: the {event.get('provider')} box this command's steps run on is held {span(hold)} after its last step{why}\n"


class History:
    """THE STEPS' HISTORY AND THEIR ESTIMATES (fsla_devtools.graph.routerdb): each finished attempt a row of the router's
    database's `steps`, queued in memory by `record` and written with the estimates' rebuild by `flush` -- the upkeep
    thread's, every `HISTORY_WRITE_SECS`, never a request's -- after which the estimates (`routerdb.load`) are this
    object's memory, all a placement reads (`expected`, `expected_all`)."""

    def __init__(self, folder: Path, now: Callable[[], float] = time.time):
        from fsla_devtools.graph import routerdb

        self.folder = folder
        self.now = now
        self.db = routerdb.connect(folder)
        #: the JSON history of before the database, read once into its rows and left beside it
        routerdb.writer(folder).run(lambda db: routerdb.import_history(db, folder / "steps.json"))
        self.pending: list[dict] = []
        self.queued = threading.Lock()
        self.flushing = threading.Lock()
        self.estimates: dict[tuple[str, str], dict[str, tuple[float, int]]] = {}
        self.written = 0.0
        self.flush()

    def record(self, row: dict) -> None:
        """A finished attempt's row (`routerdb.STEP_COLUMNS`), written at the next `flush`."""
        if not row.get("command_digest"):
            return
        with self.queued:
            self.pending.append({"at": self.now(), **row})

    def flush(self) -> None:
        """The rows recorded since written, the estimates rebuilt from the window and loaded: off the dispatch path."""
        from fsla_devtools.graph import routerdb

        with self.flushing:
            with self.queued:
                rows, self.pending = self.pending, []

            def write(db: sqlite3.Connection) -> None:
                routerdb.insert_steps(db, rows)
                routerdb.rebuild(db, self.now())

            try:
                routerdb.writer(self.folder).run(write)
            except Exception:
                with self.queued:
                    self.pending[:0] = rows
                raise
            self.estimates = routerdb.load(self.db)
            self.written = self.now()

    @staticmethod
    def keys(s: Step) -> list[tuple[str, str]]:
        """A step's keys, most specific first (`routerdb.LEVELS`): its command's digest, its target and mnemonic, its
        mnemonic, its program's name -- a level the step does not name (an older fork's place request carries no
        mnemonic or target) left out."""
        from fsla_devtools.graph import routerdb

        program = os.path.basename(s.program or "")
        return [(level, key) for level, key in (
            (routerdb.DIGEST, s.digest),
            (routerdb.TARGET, routerdb.target_key(s.workspace, s.target, s.mnemonic)),
            (routerdb.MNEMONIC, s.mnemonic),
            (routerdb.PROGRAM, program)) if key]

    def _at(self, estimates: dict, key: tuple[str, str], executor: str) -> float | None:
        from fsla_devtools.graph import routerdb

        found = estimates.get(key, {}).get(executor)
        return found[0] if found and found[1] >= routerdb.MIN_SAMPLES else None

    def expected_all(self, s: Step, executors: list[str]) -> dict[str, tuple[float | None, str]]:
        """THE LOOKUP over a comparison's executors: each one's expected run and where it came from. Per executor the
        first level with `routerdb.MIN_SAMPLES` recent runs there; and A COMPARISON NEVER SETS A FINE KEY AGAINST A
        COARSE ONE: the executors use the most specific level they all have, else the most specific level any has --
        an executor without it takes another's, scaled by the two executors' ratio at the mnemonic level where both
        have it (unscaled where they do not). None: no level known anywhere (the caller takes its timeout). A level
        other than the step's own digest is never past its timeout; a run its box's end cut is a bound from below
        (`CUT_GROWTH` its longest such run, never past its timeout)."""
        from fsla_devtools.graph import routerdb

        estimates = self.estimates
        keys = self.keys(s)
        have = {e: [i for i, key in enumerate(keys) if self._at(estimates, key, e) is not None] for e in executors}
        out: dict[str, tuple[float | None, str]] = {}
        common = next((i for i in range(len(keys)) if executors and all(i in have[e] for e in executors)), None)
        if common is not None:
            level = keys[common][0]
            for e in executors:
                out[e] = (self._at(estimates, keys[common], e), level)
        else:
            finest = min((i for e in executors for i in have[e]), default=None)
            if finest is None:
                return {e: self._bounded(None, "", s, estimates) for e in executors}
            key = keys[finest]
            holders = [e for e in executors if finest in have[e]]
            mnemonic = (routerdb.MNEMONIC, s.mnemonic) if s.mnemonic else None
            for e in executors:
                if e in holders:
                    out[e] = (self._at(estimates, key, e), key[0])
                    continue
                own = self._at(estimates, mnemonic, e) if mnemonic else None
                ref = next((r for r in holders if own and self._at(estimates, mnemonic, r)), None)
                if ref is not None:
                    ratio = own / self._at(estimates, mnemonic, ref)
                    out[e] = (self._at(estimates, key, ref) * ratio, f"{key[0]} of {ref}, scaled by the mnemonic's ratio")
                else:
                    out[e] = (self._at(estimates, key, holders[0]), f"{key[0]} of {holders[0]}")
        return {e: self._bounded(secs, why, s, estimates) for e, (secs, why) in out.items()}

    def _bounded(self, secs: float | None, why: str, s: Step, estimates: dict) -> tuple[float | None, str]:
        from fsla_devtools.graph import routerdb

        if secs is not None and not why.startswith(routerdb.DIGEST) and s.timeout:
            secs = min(secs, s.timeout)
        cut = estimates.get((routerdb.CUT, s.digest), {}).get(routerdb.ANY) if s.digest else None
        if not cut:
            return secs, why
        bound = CUT_GROWTH * cut[0]
        bound = min(bound, s.timeout) if s.timeout else bound
        return max(secs or 0.0, bound), (why + ", " if why else "") + "a cut run's bound"

    def expected(self, s: Step, scheduler: str) -> float | None:
        """One executor's expected run of the step (`expected_all` over it alone)."""
        return self.expected_all(s, [scheduler])[scheduler][0]


class _Cached:
    """A JSON file read again only once its mtime or size changed, and looked at at most every `LOOK_SECS`: the
    dispatch path reads none that did not."""

    #: how stale a file's reading may be
    LOOK_SECS = 0.5

    def __init__(self) -> None:
        self.seen: dict[str, tuple[tuple[int, int], Any, float]] = {}

    def read(self, path: Path, read: Callable[[], Any]) -> Any:
        key = str(path)
        held = self.seen.get(key)
        now = time.monotonic()
        if held and now - held[2] < self.LOOK_SECS:
            return held[1]
        try:
            st = os.stat(key)
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = (0, -1)
        if held and held[0] == stamp:
            self.seen[key] = (stamp, held[1], now)
            return held[1]
        value = read()
        self.seen[key] = (stamp, value, now)
        return value


def command_flags(command: str, pid: int | None = None, workspace: str = "") -> list[str]:
    """The front door's Bazel flags naming the command (its id, its process and its workspace's module) to the router: the
    start it announces, the router's log of the actions placed for it, and its steps' history's target level."""
    return [f"--remote_exec_header={COMMAND_HEADER}={command}",
            *([f"--remote_exec_header={PID_HEADER}={pid}"] if pid else []),
            *([f"--remote_exec_header={WORKSPACE_HEADER}={workspace}"] if workspace else [])]


def needs_of(properties: dict, cpu: bool = False) -> list[str]:
    """What sent a step where it went: each capability its platform asks (`platforms.GRANTS`), else a GPU -- and none
    for CPU work (Bazel's host platform's actions and a test's XML spawn need no device: T258, the log's `["gpu"]` on
    every CPU step read as a device need)."""
    from fsla_devtools.graph import platforms, router

    if cpu:
        return []
    asked = [g for g in platforms.GRANTS if properties.get(g) == router.GRANTED]
    return asked or ["gpu"]


def offers_of(properties: dict) -> list[str]:
    """What a platform offers, from its routing properties: its architecture, its card model where it names one of the
    vocabulary (`card_<model>`) and each grant it declares (the one capability match's offers,
    `fsla_devtools.needs.unmet`)."""
    from fsla_devtools.graph import platforms, router

    card = properties.get(router.CARD_PROPERTY)
    return ([properties.get(router.ARCH_PROPERTY)] + ([platforms.card_need(card)] if card in platforms.CARDS else [])
            + [g for g in platforms.GRANTS if properties.get(g) == router.GRANTED])


def _secs(value: Any) -> int | None:
    """A header's whole seconds, or None where it is absent or no number."""
    try:
        return max(0, int(str(value))) if value not in (None, "") else None
    except ValueError:
        return None


class Placer:
    """The router's placer over its executors (`router.placed`), keeping the steps placed and not ended (`reserved`),
    the starts it made, the faults it saw and each executor's last step's end."""

    def __init__(self, routing: dict, folder: Path, now: Callable[[], float] = time.time,
                 starter: Callable[[str, list[str], Path], Any] | None = None, watch: Path | None = None,
                 alive: Callable[[int], bool] = pid_alive):
        self.folder = folder
        self.alive = alive
        #: the wait between a held step's looks at its batch (a test's own clock moves instead)
        self.sleep = time.sleep
        self.client_looked = 0.0
        self.now = now
        #: a box's start on demand (its pool's; a test's fake)
        self.starter = starter
        self.routing = routing
        self.entries = self._entries(routing)
        #: THE SETTINGS FOLLOW THE MACHINE CONFIG (T118's finding: they reached the placer only on a router restart): the
        #: file `watch` (the served placer's router file) looked at at most every `_Cached.LOOK_SECS` and, changed, read
        #: again (`reload`)
        self.watch = watch
        self.watched = (time.monotonic(), self._stamp())
        self._derived(routing)
        self.history = History(folder, now)
        self.reserved = Held()
        #: THE AFFINITY GROUPS, by key (`Group`): where each key's actions are placed
        self.groups: dict[str, Group] = {}
        #: THE ROUTER'S VIEW OF EACH UNIT, from its provider's `UnitEvent`s alone (`unit_event`, `view`)
        self.units: dict[str, providers.UnitView] = {}
        self.units_lock = threading.Lock()
        #: when each group was first placed (a start that failed since is its box never come)
        self.group_at: dict[str, float] = {}
        #: THE PLANS of the commands that scheduled their GPU steps, by command id (`schedule`)
        self.plans: dict[str, Plan] = {}
        #: each step's attempts that ended without a result, by its command's digest: (when, the fault), the latest
        #: `MAX_RETRIES` + 1 kept, cleared by a result
        self.step_faults: dict[str, list[tuple[float, str]]] = {}
        self.cache = _Cached()
        #: THE JOURNAL (fsla_devtools.graph.routerdb: `placements`, `plans`, `groups`, `box_events`), written by its own
        #: thread once served (`serve`), never on a request
        self.journal = routerdb.Journal(folder, now)
        self.left = 0
        self.lock = threading.RLock()
        #: set while the router admits new steps; cleared by a drain (`drain`), when `place` holds a first attempt
        self.admitting = threading.Event()
        self.admitting.set()
        self.drain_until = 0.0

    @staticmethod
    def _entries(routing: dict) -> dict[str, dict]:
        """Every executor the router places on (`router.placed`), by its scheduler, with its capacities (`gpu` slots,
        `cpu` slots) and, a provider's, its filled settings and its provider."""
        from fsla_devtools.graph import boxes, router

        entries: dict[str, dict] = {}
        for entry in router.placed(routing):
            kind = entry["kind"]
            if kind == DESK:
                #: THE DESK'S ONE WORKER: its CPU slots, each card's GPU slots (`gpu<index>`) and, its actions at once,
                #: what a slot's share of its memory divides by (the entrypoint's FSLA_SLOTS)
                cards = entry.get("cards") or []
                capacity = {"gpu": 0, "cpu": int(entry["settings"].get("slots", router.DESK_SLOTS)),
                            **{card_key(c): int(c["slots"]) for c in cards}}
                entries[entry["scheduler"]] = {**entry, "capacity": capacity,
                                               "inflight": capacity["cpu"] + sum(int(c["slots"]) for c in cards)}
                continue
            if kind == BUILDBUDDY:
                capacity = {"gpu": 0, "cpu": int(config.machine("router.remote_jobs") or 80)}
                entries[entry["scheduler"]] = {**entry, "capacity": capacity}
                continue
            settings = boxes.filled(boxes.schema(kind, entry["settings"]), entry["settings"])
            slots = [int(v) for p in entry["platforms"] for k, v in p["properties"].items() if k in router.CONSUMABLE]
            capacity = {"gpu": max(slots, default=1), "cpu": int(settings["cpu_slots"]) if entry.get("cpu") else 0}
            entries[entry["scheduler"]] = {**entry, "settings": settings, "capacity": capacity["gpu"],
                                           "capacities": capacity, "provider": boxes.provider(kind, entry["settings"])}
        for entry in entries.values():
            entry.setdefault("name", entry["kind"])
            entry.setdefault("capacities", entry.get("capacity"))
            #: a desk worker's memory, whole units of its part (none: not counted)
            entry["capacities"]["memory"] = int(entry.get("memory_mb") or 0) // MEMORY_UNIT_MB
        return entries

    def _derived(self, routing: dict) -> None:
        from fsla_devtools.graph import cache_reach

        self.order = list(self.entries)
        self.copy_rate = cache_reach.copy_rate(routing, cache_reach.DESK) if routing else cache_reach.COPY_MB_S["local"]
        #: THE PROVIDERS (fsla_devtools.graph.providers): the desk's and BuildBuddy's units, each its provider's, its
        #: entries the placer's own (reconfigured in place where the machine config changed, their steps kept)
        from fsla_devtools.graph import boxpool

        held = getattr(self, "providers", [])
        #: each provider account's money and prices, shared by its pools and kept across a reload
        self.accounts = getattr(self, "accounts", {})
        made = providers.build(list(self.entries.values()), self.copy_rate, self.now, accounts=self.accounts,
                               folder=self.folder, starter=self.starter, log=self._log)
        for provider in held:
            fresh = next((m for m in made if m.kind == provider.kind), None)
            if fresh is not None:
                provider.reconfigure(list(fresh.entries.values()), self.copy_rate)
        kept = {p.kind for p in held}
        for fresh in made:
            if fresh.kind in kept and isinstance(fresh, boxpool.BoxPool):
                #: a pool made only to read its entries draws on nothing
                fresh.account.pools.remove(fresh)
        self.providers = [*[p for p in held if any(m.kind == p.kind for m in made)],
                          *[m for m in made if m.kind not in kept]]
        self.provider_of = {unit: p for p in self.providers for unit in p.units}
        boxpool.POOLS.update({p.kind: p for p in self.providers if isinstance(p, boxpool.BoxPool)})
        for provider in self.providers:
            provider.tell = self.unit_event

    def _stamp(self) -> tuple[int, int] | None:
        if self.watch is None:
            return None
        try:
            st = os.stat(self.watch)
        except OSError:
            return (0, -1)
        return (st.st_mtime_ns, st.st_size)

    def reload(self) -> bool:
        """THE MACHINE CONFIG READ AGAIN where its file changed (`watch`): the executors' settings -- a provider's prices,
        spend cap, BuildBuddy's plan, the desk's slots, the copy rates, the time value -- replaced in place, the
        steps placed and the starts, faults and history kept; the cached prices of a provider read again. The executors
        themselves are the router's NativeLink's: a config that adds or drops one restarts the router (`router.ensure`),
        and an executor this NativeLink does not route to is never asked about. Whether it read the config again."""
        from fsla_devtools.graph import router

        held = self.watched
        if self.watch is None or time.monotonic() - held[0] < _Cached.LOOK_SECS:
            return False
        stamp = self._stamp()
        self.watched = (time.monotonic(), stamp)
        if stamp == held[1]:
            return False
        try:
            #: read whole first, so a config refused leaves the one in use: the files the router reads, and no other
            config.read({name: config.MACHINE[name] for name in config.ROUTER_FILES}, owns_directory=False)
            config.reload()
            routing = router.settings()
            entries = self._entries(routing) if routing else None
        except (SystemExit, OSError, ValueError, KeyError) as refused:
            print(f"placer: the machine config changed and is refused ({refused}); the settings stay as they were",
                  file=sys.stderr, flush=True)
            return False
        if entries is None:
            return False
        self.routing, self.entries = routing, entries
        self._derived(routing)
        self.reserved.indexes.clear()
        self._log("reload", {"config": str(self.watch), "executors": list(entries)})
        return True

    # -- what an executor is now -----------------------------------------------------------------------------------

    def assess(self, scheduler: str, timeout: float, step: str, value_dph: float, need: int = 1,
               clock: bool = False, cpu: bool = False, quiet: bool = False, absent: dict | None = None) -> Option:
        """One executor's answer to a step of `timeout` seconds (its command's digest `step`) asking `need` of a box's
        GPU slots (`gpu_slots`) -- or one CPU slot, CPU work (`cpu`); every slot, a quiet host (`quiet`) -- at
        `value_dph` dollars an hour of waiting, its reads lacking `absent` of its inputs (the fork's survey): the
        filter, then the cost."""
        return self._assess(scheduler, Step(timeout, step, value_dph, need, clock, cpu, quiet,
                                            {scheduler: absent} if absent else {}))

    def _assess(self, scheduler: str, s: Step) -> Option:
        """One executor's offer, its time value's term and its total: its provider's answer for the unit
        (`providers.Provider.assess`)."""
        provider = self.provider_of[scheduler]
        return self._total(provider.assess(scheduler, self._ask(s, (scheduler,))), s)

    def _expected(self, scheduler: str, s: Step) -> tuple[float, str]:
        """THE EXPECTED RUN of the step on an executor and where it came from: the lookup's (`History.expected_all`,
        once a place for its candidates), its timeout only where no level is known -- the router's, handed to every
        provider's quote."""
        secs, why = s.expected.get(scheduler) or self.history.expected_all(s, [scheduler])[scheduler]
        return (secs, why) if secs else (s.timeout, "its timeout")

    def _ask(self, s: Step, units: tuple[str, ...]) -> Ask:
        """The router's question about the step to one provider over its candidate units, with its expected runs."""
        expected = {u: self._expected(u, s) for u in units}
        return Ask(s, units, {u: e[0] for u, e in expected.items()}, {u: e[1] for u, e in expected.items()})

    @staticmethod
    def _total(out: Option, s: Step) -> Option:
        """The time value's term of an offer and its total: the time value times the time to the result -- the start's
        wait, the queue's, the data movement and the expected run -- plus the offer's money."""
        if out.ok:
            out.time_cost = s.value / 3600.0 * (out.start_wait + out.queue_wait + out.transfer + out.expected)
            out.total = out.time_cost + out.money
        return out

    # -- the protocol ----------------------------------------------------------------------------------------------

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        handler = {"place": self.place, "check": self.check, "done": self.done, "drain": self.drain,
                   "reap": self.reap, "schedule": self.schedule, "settle": self.settle,
                   "unschedule": self.unschedule, "box_run": self.box_run, "box_op": self.box_op,
                   "box_state": self.box_state}.get(op)
        if handler is None:
            return {"refused": f"the placer has no op {op!r}"}
        if op == "place" and not int(request.get("attempt") or 0):
            self._admit()
            self._batch(request)
        asked = time.perf_counter()
        with self.lock:
            self.waited_us = round((time.perf_counter() - asked) * 1e6)
            return handler(request)

    def box_run(self, request: dict) -> dict:
        """`{"op": "box_run", "argv"}`: an action of `bazel --gpu` (`gpu.ROUTED`) run in this process
        (`boxctl.run_op`), its output its instance's log (`box-<instance>.log`); answers at once with its id, the log
        and where the action's output starts in it (`bazel --gpu` follows it: `box_op`)."""
        from fsla_devtools.graph import boxctl, gpu

        argv = [str(w) for w in request.get("argv") or []]
        try:
            action = gpu._parser().parse_args(argv).action
            _, _, _, entry = gpu._served(argv[argv.index("--provider") + 1] if "--provider" in argv[:-1] else None)
        except (SystemExit, ValueError) as refused:
            return {"refused": f"bazel --gpu {' '.join(argv)}: {refused}"}
        if action not in gpu.ROUTED:
            return {"refused": f"bazel --gpu {action} is no action the router runs"}
        log = self.folder / f"box-{entry['name']}.log"
        offset = log.stat().st_size if log.exists() else 0
        op = boxctl.run_op(entry["name"], [argv], log)
        if action == "start":
            self.provider_of[entry["scheduler"]].starts[entry["name"]] = op
        return {"id": op.id, "log": str(log), "offset": offset}

    def box_op(self, request: dict) -> dict:
        """`{"op": "box_op", "id"}`: whether the action `id` (`box_run`) still runs, else its exit; `unknown` where this
        process ran none of that id (a router restarted since)."""
        from fsla_devtools.graph import boxctl

        op = boxctl.OPS.get(int(request.get("id") or 0))
        return {"unknown": True} if op is None else {"exit": op.poll()}

    def box_state(self, request: dict) -> dict:
        """`{"op": "box_state", "name"}`: instance `name`'s box as the router's memory holds it (`boxctl.MEMORY`)."""
        from fsla_devtools.graph import gpu

        return {"state": gpu.read_state(str(request.get("name") or ""))}

    def _admit(self) -> None:
        """A new step's `place` held while the router drains for a restart (`drain`): its stream stays open, so Bazel
        sees a slow start and no failure; released when the drain is cancelled or past its bound (a restart that never
        came). A step's later attempt is never held -- it belongs to work in flight, which the drain waits on."""
        while not self.admitting.is_set():
            left = self.drain_until - time.time()
            if left <= 0:
                self.admitting.set()
                return
            self.admitting.wait(min(left, 5.0))

    def drain(self, request: dict) -> dict:
        """THE DRAIN (T315), `{"op": "drain", "on": true|false}`: on, no new step is admitted (`_admit`) and the answer
        counts the steps placed and not ended (`in_flight`) -- the router's restart waits for it to reach 0, bounded;
        off, admission resumes."""
        if request.get("on", True):
            if self.admitting.is_set():
                self.drain_until = time.time() + DRAIN_SECS + DRAIN_SLACK_SECS
            self.admitting.clear()
            self._expire(force=True)
            return {"in_flight": len(self.reserved), "operations": sorted(self.reserved)[:20]}
        self.admitting.set()
        return {"in_flight": len(self.reserved)}

    def _expire(self, force: bool = False) -> list[str]:
        """EVERY HOLD'S END THE PLACER ITSELF SEES (T320): a hold past its worst case's end (its timeout, or its box's end,
        and the grace), and a hold whose Bazel client process is gone (`CLIENT_LOOK_SECS`; `force`: now) -- the fork's
        report of a cancelled step can be lost, and a hold nothing ends keeps its worst case against its provider's spend
        cap. Each is logged as its `done` (`expired`, `client_gone`); the operations let go."""
        now = self.now()
        looked = force or now - self.client_looked >= CLIENT_LOOK_SECS or now < self.client_looked
        if looked:
            self.client_looked = now
        elif now <= self.reserved.next_until:
            return []
        gone: dict[int, bool] = {}
        let_go = []
        for operation, held in list(self.reserved.items()):
            why = None
            if now > held.until:
                why = "expired"
            elif looked and held.pid and gone.setdefault(held.pid, not self.alive(held.pid)):
                why = "client_gone"
            if why is None:
                continue
            del self.reserved[operation]
            self._tell(StepEnded(operation, held.scheduler, "released", why))
            if held.command in self.plans:
                self.plans[held.command].cpu_ops.discard(operation)
            let_go.append(operation)
            self._log("done", {"operation": operation, "scheduler": held.scheduler, "attempt": held.attempt,
                               "outcome": "released", "box": held.kind, "released": why,
                               "worst_usd": round(held.worst, 4), "pid": held.pid})
        self.reserved.next_until = min((r.until for r in self.reserved.values()), default=float("inf"))
        if looked:
            #: A PLAN GOES AS A HOLD GOES: its command's front door gone, or past `PLAN_MAX_SECS`
            for command, plan in list(self.plans.items()):
                if plan.pid and gone.setdefault(plan.pid, not self.alive(plan.pid)):
                    self._end_plan(command, "client_gone")
                elif now - plan.at > PLAN_MAX_SECS:
                    self._end_plan(command, "expired")
        return let_go

    def reap(self, request: dict) -> dict:
        """`{"op": "reap"}`, the one-shot reconcile of the holds: those past their end or whose client is gone let go now;
        the answer counts what is left and what each box holds of its provider's budget (its reservation,
        `boxpool.BoxPool.reservation`)."""
        from fsla_devtools.graph import boxpool

        let_go = self._expire(force=True)
        holding: dict[str, float] = {}
        for pool in self.providers:
            if isinstance(pool, boxpool.BoxPool):
                for unit, entry in pool.entries.items():
                    placed, laid = pool.account.shapes(pool, unit)
                    if placed or laid:
                        holding[unit] = round(pool.reservation(entry, placed, laid), 2)
        return {"released": len(let_go), "operations": let_go[:50], "in_flight": len(self.reserved), "holding": holding}

    # -- the machine scheduler: a command's plan ------------------------------------------------------------------

    def _would_start(self, request: dict, s: Step) -> bool:
        """Whether placing the GPU step now would start a box, by a DRY QUOTE of every provider owning a candidate (each
        quote released at once: it reserves nothing and starts nothing): no offer that takes the step is warm or a box
        already starting, and one that takes it would start a box. Where no offer takes it, it is not held: its place
        refuses it at once, naming each executor's reason."""
        quotes: dict[str, Any] = {}
        try:
            offers = self._offers([c for c in request.get("candidates") or [] if c in self.entries], s, quotes)
        finally:
            for provider in self.providers:
                if provider.kind in quotes:
                    provider.release(quotes[provider.kind].id)
        taken = [o for o in offers if o.ok]
        return bool(taken) and not any(o.warm or self._starting(o.scheduler) for o in taken)

    def unit_event(self, event: providers.UnitEvent) -> None:
        """A provider's word about one of its units (`providers.UnitEvent`), into the router's view of it. A box's own
        threads tell it, so it takes only the view's lock, never the placer's."""
        with self.units_lock:
            self.units[event.unit] = providers.view_after(self.units.get(event.unit, providers.UnitView()), event)

    def view(self, unit: str) -> providers.UnitView:
        """The router's view of `unit` (`providers.UnitView`): nothing heard yet, a view of no box."""
        return self.units.get(unit) or providers.UnitView()

    def _starting(self, unit: str) -> bool:
        """Whether `unit`'s box is starting (its provider's start under way), by the router's view of it."""
        return self.view(unit).state == "starting"

    def _release_due(self, plan: Plan) -> str:
        """Why the command's batch goes now, or "": every GPU step still to come is held (`all_held`); it holds its
        bound (`jobs`); its CPU work is done (`cpu_done`: none of its CPU steps placed and not ended, none placed or
        ended for `CPU_SETTLE_SECS` -- a step whose result a later CPU step needs is so released, the CPU work waiting
        on it having stopped); `HOLD_MAX_SECS` passed since the first was held (`hold_max`)."""
        if plan.held and len(plan.held) >= sum(plan.remaining().values()):
            return "all_held"
        if len(plan.held) >= plan.batch_bound():
            return "jobs"
        if not plan.cpu_ops and self.now() - plan.cpu_at >= CPU_SETTLE_SECS:
            return "cpu_done"
        return ""

    def _release(self, plan: Plan, why: str) -> None:
        plan.released = why
        self._log("release", {"command": plan.command, "why": why, "held": len(plan.held),
                              "remaining": plan.remaining()})

    def _batch(self, request: dict) -> None:
        """THE BATCH (`CPU_SETTLE_SECS`): a first attempt of a planned command's GPU step that would start a box waits
        here, before the placer's lock, until its batch is released; then it is placed as any step is. A step the
        command's batch was released before is never held, nor a CPU step, nor a step of a command with no plan."""
        s = self.step(request)
        if s.cpu or s.command not in self.plans:
            return
        operation = str(request.get("operation"))
        with self.lock:
            plan = self.plans.get(s.command)
            if s.cpu or plan is None or plan.released or not self._would_start(request, s):
                return
            plan.held.add(operation)
            began = self.now()
            if len(plan.held) == 1:
                self._log("hold", {"command": plan.command, "operation": operation, "bound": plan.batch_bound()})
        try:
            while True:
                with self.lock:
                    plan = self.plans.get(s.command)
                    if plan is None or plan.released:
                        return
                    why = self._release_due(plan) or ("hold_max" if self.now() - began >= HOLD_MAX_SECS else "")
                    if why:
                        self._release(plan, why)
                        return
                self.sleep(HOLD_LOOK_SECS)
        finally:
            with self.lock:
                if plan is not None:
                    plan.held.discard(operation)

    def boxes_serving(self, need_set: str) -> list[str]:
        """The boxes' executors (providers' schedulers) one of whose platforms offers every need of `need_set` (the
        front door's name of it: its needs joined by `+`), by the one capability match (`fsla_devtools.needs.unmet`)."""
        from fsla_devtools import needs

        asked = [n for n in need_set.split("+") if n]
        out = []
        for scheduler, entry in self.entries.items():
            if entry["kind"] in HERE:
                continue
            for p in entry.get("platforms") or []:
                if not needs.unmet(asked, [o for o in offers_of(p["properties"]) if o]):
                    out.append(scheduler)
                    break
        return out

    def schedule(self, request: dict) -> dict:
        """THE MACHINE SCHEDULER'S `schedule` (Blake, 2026-11-29): the front door's plan of one command, sent before it
        hands the command to Bazel. `{"probe": true}` answers whether any executor is a box (where none is, a plan
        changes nothing and the front door asks no query). A run's (`"destination": "terminal"`, its `steps` each a
        `label` and its `needs`) is validated alone: its program starts on the terminal, which offers no capability
        (`fsla_devtools.needs.TERMINAL`), so a need refuses it. A build's or test's (`steps`: each need set's count of
        GPU steps) is recorded, each set with the boxes that serve it, until the command lets it go (`unschedule`), its
        front door is gone or `PLAN_MAX_SECS` pass (`_expire`)."""
        from fsla_devtools import needs

        if request.get("probe"):
            return {"boxes": any(e["kind"] not in HERE for e in self.entries.values())}
        if request.get("destination") == "terminal":
            for step in request.get("steps") or []:
                lacking = needs.unmet(step.get("needs") or [], needs.TERMINAL)
                if lacking:
                    return {"refused": f"`bazel run` starts {step.get('label')} on the terminal, which offers no "
                                       f"capability, and it needs {', '.join(lacking)}: what needs a device is an "
                                       "action (a test, a device action), never a program `bazel run` starts"}
            return {"planned": 0}
        command = str(request.get("command") or "")
        if not command:
            return {"refused": "a plan names its command (the front door's id)"}
        steps = {str(s): int(n) for s, n in (request.get("steps") or {}).items() if int(n) > 0}
        #: how many of each set's steps are device actions (a front door that predates the count sends none: then only
        #: Bazel's reports settle the plan, as before)
        actions = {str(s): min(int(n), steps[str(s)]) for s, n in (request.get("actions") or {}).items()
                   if str(s) in steps and int(n) > 0}
        plan = Plan(command, _pid(request.get("pid")), self.now(), steps,
                    served={s: self.boxes_serving(s) for s in steps}, jobs=_jobs(request.get("jobs")),
                    cpu_at=self.now(), actions=actions)
        gpu = {s: {"count": n, "served_by": plan.served[s], **({"actions": actions[s]} if s in actions else {})}
               for s, n in steps.items()}
        self._end_plan(command, "replaced")
        refused, laid = self._admit_plan(plan, request.get("timeouts"))
        if refused:
            self._log("schedule", {"command": command, "pid": plan.pid, "gpu": gpu, "refused": refused})
            #: `whole`: the command itself is refused (its front door runs nothing), not its plan alone
            return {"refused": refused, "whole": True}
        self.plans[command] = plan
        self._tell(CommandPlanned(command, plan.pid, dict(steps), {s: list(plan.served[s]) for s in steps}))
        #: `admitted`: the plan was checked whole and fits; a front door runs its command on nothing less
        #: (`plan.begin`). A plan with no timeouts (a front door before them) is recorded unchecked, without it
        admitted = {"admitted": True} if isinstance(request.get("timeouts"), dict) else {}
        self._log("schedule", {"command": command, "pid": plan.pid, "jobs": plan.jobs, "batch_bound": plan.batch_bound(),
                               "gpu": gpu, **admitted, **({"laid": laid} if laid else {})})
        return {"planned": sum(steps.values()), "served": plan.served, **admitted}

    def _desk_serves(self, need_set: str) -> bool:
        """Whether a card of the desk serves the need set (`router.card_serves`): its steps may run there, at no money."""
        from fsla_devtools.graph import platforms, router

        asked = [n for n in need_set.split("+") if n]
        want = {"arch": next((n for n in asked if n in platforms.ARCHS.values()), None),
                "grants": [n for n in asked if n in platforms.GRANTS],
                "card": next((n[len(platforms.CARD_PREFIX):] for n in asked if n in platforms.CARD_NEEDS), None)}
        return any(router.card_serves(card, want) is None for entry in self.entries.values() if entry["kind"] == DESK
                   for card in entry.get("cards") or [])

    def _admit_plan(self, plan: Plan, timeouts: object) -> tuple[str, dict]:
        """A COMMAND'S PLAN CHECKED WHOLE (Blake, 2026-12-15: "Ok to check whole batch"; then "Ok"), before any box starts:
        each need set's steps (`timeouts`, the front door's: each planned step's timeout, seconds) that only boxes serve
        laid on the box the placer would use -- of the boxes serving it, the one whose reservation it raises least
        (`boxpool.Account.laid_increase`: their worst case laid out with the steps already on it) -- and held to its
        account's room, each set after the ones laid before it. Where a set fits no box, the command is refused, naming
        what the plan needs and what is left; else its steps are laid out (`boxpool.Account.lay`), held until each is
        placed (its hold then holds that money: a step of an admitted plan is never refused for money its own plan's
        steps hold), done or its plan gone. A plan with no timeouts (a front door before them) is checked step by step,
        as a command with no plan is. The refusal, or "", and what was laid, by need set."""
        from fsla_devtools.graph import boxpool

        if not isinstance(timeouts, dict):
            return "", {}
        accounts: list[boxpool.Account] = []
        laid: dict[str, dict] = {}
        now = self.now()
        for need_set, count in plan.steps.items():
            given = [step_timeout({"timeout_s": _float(t) or 0}) for t in (timeouts.get(need_set) or [])][:count]
            given += [float(DEFAULT_STEP_SECS)] * (count - len(given))
            units = [u for u in plan.served.get(need_set, []) if isinstance(self.provider_of.get(u), boxpool.BoxPool)]
            if not units or self._desk_serves(need_set):
                continue
            options = []
            for unit in units:
                pool = self.provider_of[unit]
                entry = pool.entries[unit]
                steps = pool.account.laid(entry, need_set, given)
                room, how = pool.account.room(entry["settings"], now)
                options.append((pool.account.laid_increase(pool, entry, steps), room, how, pool, entry, steps))
            fitting = [o for o in options if o[1] is not None and o[0] <= o[1]]
            if not fitting:
                for account in accounts:
                    account.drop(plan.command)
                needs, room, how, _, entry, _ = min(options, key=lambda o: (o[1] is None, o[0] - (o[1] or 0.0)))
                left = f"${room:.2f} left under its spend cap" if room is not None else "nothing it can spend"
                return (f"this command's plan of {count} GPU step(s) of {need_set} needs ${needs:.2f} of "
                        f"{entry['name']} (their worst case laid out on its box with the steps already there, each run "
                        f"to its timeout), and its provider has {left} ({how}); its entry's spend_cap_usd is raised "
                        "by hand to spend more"), {}
            needs, _, _, pool, entry, steps = min(fitting, key=lambda o: o[0])
            pool.account.lay(plan.command, steps)
            accounts.append(pool.account)
            laid[need_set] = {"unit": entry["scheduler"], "steps": len(steps), "usd": round(needs, 4)}
        return "", laid

    def settle(self, request: dict) -> dict:
        """`settle`: Bazel reported some of a command's planned steps done (the front door reads its Build Event
        Protocol: a test's summary, cached runs among them; a target's completion), counted by need set; `actions`,
        how many of those were device actions (`Plan.done`)."""
        plan = self.plans.get(str(request.get("command") or ""))
        if plan is None:
            return {}
        for s, n in (request.get("settled") or {}).items():
            if s in plan.steps:
                plan.settled[s] = min(plan.steps[s], plan.settled.get(s, 0) + int(n))
        for s, n in (request.get("actions") or {}).items():
            if s in plan.actions:
                plan.settled_actions[s] = min(plan.actions[s], plan.settled_actions.get(s, 0) + int(n))
        self._log("settle", {"command": plan.command, "settled": request.get("settled"), "remaining": plan.remaining()})
        self._tell(PlanProgress(plan.command, plan.remaining()))
        return {"remaining": plan.remaining()}

    def _ran(self, held: Reserved, request: dict) -> None:
        """A PLANNED DEVICE ACTION ENDED as the router sees it (`done`, whatever its outcome but an attempt placed again):
        it settles its command's plan now, a device action that is no requested target among them, which Bazel reports
        no completion of. Counted once a step (by its digest, so a retry or a rerun of it is the same step), in the one
        need set of the plan's device actions its platform serves -- where its platform serves several, Bazel's reports
        and the command's end settle it, as before."""
        from fsla_devtools import needs

        plan = self.plans.get(held.command)
        if plan is None or not plan.actions or not held.step or held.program.endswith(TEST_PROGRAM) \
                or request.get("retried"):
            return
        offers = [o for o in offers_of(held.properties) if o]
        sets = [s for s in plan.actions if not needs.unmet([n for n in s.split("+") if n], offers)]
        if len(sets) != 1 or held.step in plan.ran.get(sets[0], ()):
            return
        plan.ran.setdefault(sets[0], set()).add(held.step)
        self._log("settle", {"command": plan.command, "ran": {sets[0]: 1}, "operation": held.operation,
                             "remaining": plan.remaining()})
        self._tell(PlanProgress(plan.command, plan.remaining()))

    def unschedule(self, request: dict) -> dict:
        """`unschedule`: the command ended; its plan goes."""
        self._end_plan(str(request.get("command") or ""), "ended")
        return {}

    def _end_plan(self, command: str, why: str) -> None:
        plan = self.plans.pop(command, None)
        if plan is not None:
            self._log("plan_end", {"command": command, "pid": plan.pid, "released": why, "remaining": plan.remaining()})
            self._tell(CommandEnded(command, why))

    def step(self, request: dict) -> Step:
        """The step a place request asks about (`Step`): CPU work where it carries no GPU architecture or is a test's
        XML spawn (its program, `boxes.XML_PROGRAM`, whose timeout an executor's entrypoint holds it to)."""
        from fsla_devtools import needs as memory
        from fsla_devtools.graph import boxes, router

        props = request.get("properties") or {}
        xml = str(request.get("program") or "").endswith(boxes.XML_PROGRAM)
        cpu = xml or router.ARCH_PROPERTY not in props
        timeout = float(boxes.XML_SECS) if xml and not 0 < float(request.get("timeout_s") or 0) <= MAX_GIVEN_SECS \
            else step_timeout(request)
        return Step(timeout=timeout, digest=request.get("command_digest") or "", value=time_value(request),
                    operation=str(request.get("operation") or ""),
                    need=int(props.get(router.SLOTS) or 1),
                    command=(request.get("headers") or {}).get(COMMAND_HEADER) or "",
                    pid=(request.get("headers") or {}).get(PID_HEADER) or "",
                    workspace=str((request.get("headers") or {}).get(WORKSPACE_HEADER) or ""),
                    idle_hold=_secs((request.get("headers") or {}).get(IDLE_HOLD_HEADER)),
                    program=str(request.get("program") or ""),
                    clock=props.get("gpu_clock_lock") == router.GRANTED or bool(props.get(router.CLOCK_MHZ)), cpu=cpu,
                    quiet=props.get(QUIET) == router.GRANTED, absent=request.get("absent") or {},
                    properties=dict(props), exclusive=props.get("gpu_exclusive") == router.GRANTED,
                    memory_mb=None if xml else memory.memory_mb(props.get(memory.MEMORY)),
                    mnemonic=str(request.get("mnemonic") or ""), target=str(request.get("target") or ""),
                    configuration=str(request.get("configuration") or ""))

    # -- affinity ------------------------------------------------------------------------------------------------------

    def _lost(self, group: Group) -> str | None:
        """Why the group's box is lost, by the router's view of its unit (its provider's `UnitEvent`s), or None: its
        executor gone from the router, its box lost or replaced by another, or a start begun for it that failed while no
        box was bound. A box that is only stopped, or resumed with a new worker process, is the same box: its provider's
        id is the same. An unbound group takes its unit's box once one is known."""
        if not group.scheduler:
            return None
        entry = self.entries.get(group.scheduler)
        if entry is None:
            return f"its executor {group.scheduler} is gone from the router"
        if entry["kind"] in HERE:
            return None
        view = self.view(group.scheduler)
        if group.box is None:
            if view.box:
                group.box = view.box
                return None
            if view.fault_at and view.fault_at >= self.group_at.get(group.key, 0):
                return f"{entry['name']}'s start for it failed and no box came"
            return None
        if (view.box or "") != group.box:
            return f"its box {group.box} is gone ({'no box' if not view.box else 'replaced by ' + view.box})"
        return None

    def _invalidate(self, group: Group, why: str) -> None:
        """THE GROUP'S BOX IS LOST: the rounds it finished there are discarded (logged by operation: the record each
        carries names its box, and the assembly refuses a set from more than one), the group forgets its executor, and its
        next action -- an in-flight one placed again, a new one -- picks one box for the whole group again."""
        self._log("affinity_lost", {"key": group.key, "scheduler": group.scheduler, "box": group.box, "epoch": group.epoch,
                                    "why": why, "discarded": sorted(group.finished), "in_flight": sorted(group.placed)})
        group.finished.clear()
        group.scheduler, group.box = "", None
        group.epoch += 1

    def place(self, request: dict) -> dict:
        """THE RULE (the module docstring): the cheapest executor that takes the step, started where it must be, the step
        held (in its box's reservation); or the refusal naming each executor's reason. Every provider's quote that was
        not placed is released, however the place ends."""
        quotes: dict[str, Any] = {}
        try:
            return self._place(request, quotes)
        finally:
            for provider in self.providers:
                if provider.kind in quotes:
                    provider.release(quotes[provider.kind].id)

    def _tell(self, event: Any) -> None:
        """What the router learns, told to every provider (`providers.Provider.on`), each acting on what concerns it: a
        step placed or ended (or its hold let go), a command's plan, its progress and its end. Told under the placer's
        lock, before the request is answered, so a provider's memory is never behind the router's answer."""
        for provider in self.providers:
            provider.on(event)

    def _offers(self, candidates: list[str], s: Step, quotes: dict[str, Any]) -> list[Option]:
        """Each candidate's offer, in the candidates' order: a provider's units by its quote (`quotes`, by its kind:
        the quote of an earlier pass released), a box by the placer."""
        mine: dict[Any, list[str]] = {}
        for c in candidates:
            if c in self.provider_of:
                mine.setdefault(self.provider_of[c], []).append(c)
        offered = {}
        for provider, units in mine.items():
            if provider.kind in quotes:
                provider.release(quotes.pop(provider.kind).id)
            quote = provider.quote(self._ask(s, tuple(units)))
            quotes[provider.kind] = quote
            offered.update({o.scheduler: self._total(o, s) for o in quote.offers})
        return [offered[c] for c in candidates]

    def _place(self, request: dict, quotes: dict[str, Any]) -> dict:
        from fsla_devtools.graph import boxes, router

        self.reload()
        self._expire()
        s = self.step(request)
        storm = self._faulting(s.digest)
        if storm:
            self._log("refused", {"operation": str(request.get("operation")), "step": s.digest, "why": storm})
            return {"refused": storm}
        candidates = [c for c in request.get("candidates", []) if c in self.entries]
        unknown = [c for c in request.get("candidates", []) if c not in self.entries]
        tried = set(request.get("tried") or [])
        #: AFFINITY: every action of a key is placed on the executor (the box) the first was; where that box is lost the
        #: group is invalidated and the next picks one again
        key = str(s.properties.get(router.AFFINITY) or "")
        group = self.groups.setdefault(key, Group(key)) if key else None
        if group is not None:
            lost = self._lost(group)
            if lost:
                self._invalidate(group, lost)
            if group.scheduler:
                candidates = [c for c in candidates if c == group.scheduler]
                if not candidates:
                    return {"refused": f"this step's affinity group {key!r} runs on {group.scheduler}, which is not one of "
                                       f"its candidates"}
        #: a member joining a group already on its box (one placed or finished there) rides it: no money of its own
        s.joins = group is not None and bool(group.scheduler) and bool(group.placed or group.finished)
        s.expected = self.history.expected_all(s, list(candidates))
        options = self._offers(candidates, s, quotes)
        if group is not None and group.scheduler and not any(o.ok for o in options) \
                and self.entries[group.scheduler]["kind"] not in HERE:
            #: the group's box cannot take this step (its end comes first, its spend cap is reached): the box is lost to the
            #: group, which restarts together on one new box
            self._invalidate(group, f"its box cannot take this step: {options[0].why}")
            candidates = [c for c in request.get("candidates", []) if c in self.entries]
            options = self._offers(candidates, s, quotes)
        #: A RETRY LEAVES ONLY A LOST EXECUTOR (Blake, 2026-12-09): an attempt placed again prefers an executor it has not
        #: tried only where the one it tried is gone -- a box with no worker up and no start under way -- or faulted (its
        #: filter refuses it: unhealthy); otherwise the cheapest takes it, the tried one included (the measured device
        #: run: three steps faulted on a warm box costing $0.30 were placed on a cold start costing $1.76)
        gone = {o.scheduler for o in options if o.scheduler in tried and o.kind not in HERE and not o.warm
                and not self._starting(o.scheduler)}
        takers = [o for o in options if o.ok and o.scheduler not in gone] or [o for o in options if o.ok]
        if not takers:
            reasons = [f"{o.kind}: {o.why}" for o in options] + [f"{c}: not an executor of this router" for c in unknown]
            needs = ", ".join(f"{k}={v}" for k, v in sorted((request.get("properties") or {}).items()))
            return {"refused": f"no provider takes this step ({needs}; timeout {s.timeout:.0f} s): " + "; ".join(reasons)}
        #: the smallest total; ties to the routes' order (the candidates' order: the desk, BuildBuddy, the config's)
        chosen = min(takers, key=lambda o: (round(o.total, 9), candidates.index(o.scheduler)))
        kind = chosen.kind
        name = self.entries[chosen.scheduler]["name"]
        operation = str(request.get("operation"))
        if s.cpu and s.command in self.plans:
            self.plans[s.command].cpu_at = self.now()
            self.plans[s.command].cpu_ops.add(operation)
        if group is not None:
            if not group.scheduler:
                group.scheduler = chosen.scheduler
                #: a box about to be replaced is no box of the group's: it binds to the one that comes
                group.box = None if chosen.replace or kind in HERE else self.view(chosen.scheduler).box
                self.group_at[key] = self.now()
            group.placed.add(operation)
        begin = self.now() + chosen.start_wait + chosen.queue_wait + chosen.transfer
        caps = self.entries[chosen.scheduler]["capacities"]
        if chosen.card >= 0:
            #: a desk card's slots: every one, asked to itself or quiet; else its need
            whole = caps[card_key_of(chosen.card)]
            gpu_slots = whole if s.quiet or s.exclusive else s.need
        else:
            gpu_slots = caps["gpu"] if s.quiet else (0 if s.cpu else s.need)
        cpu_slots = caps["cpu"] if s.quiet else (1 if s.cpu else 0)
        #: let go once its worst case would have ended: its timeout, or its box's end where that kills it first
        last = min(begin + s.timeout, chosen.cut_at + boxes.END_MARGIN_SECS) if chosen.cut_at else begin + s.timeout
        self.reserved[operation] = Reserved(operation, chosen.scheduler, kind, chosen.worst,
                                            last + RESERVE_GRACE_SECS, int(request.get("attempt") or 0),
                                            slots=gpu_slots, begin=begin, end=begin + chosen.expected, cpu=cpu_slots,
                                            timeout=s.timeout, cut_at=chosen.cut_at, properties=s.properties,
                                            program=s.program, pid=_pid(s.pid), command=s.command,
                                            mnemonic=s.mnemonic, target=s.target, workspace=s.workspace,
                                            configuration=s.configuration, memory_mb=s.memory_mb,
                                            memory=queue.memory_units(self.entries[chosen.scheduler], s),
                                            card=chosen.card, quiet=s.quiet, affinity=key,
                                            epoch=group.epoch if group is not None else 0, step=s.digest)
        if chosen.scheduler in self.provider_of:
            provider = self.provider_of[chosen.scheduler]
            #: an operation placed again (the fork's next attempt) holds nothing of the unit its last attempt was on
            for other in self.providers:
                if other is not provider:
                    other.holds.pop(operation, None)
            provider.place(quotes[provider.kind].id, self.reserved[operation], chosen, s)
        self._tell(StepPlaced(operation, chosen.scheduler, name, s.command, s.cpu, s.idle_hold, round(self.now(), 1)))
        self._log("place", {"operation": operation, "step": s.digest, "timeout_s": s.timeout, "time_value_dph": s.value,
                            "waited_us": getattr(self, "waited_us", 0),
                            "cpu": s.cpu, "quiet": s.quiet, "program": request.get("program"), "memory_mb": s.memory_mb,
                            "mnemonic": s.mnemonic or None, "target": s.target or None,
                            "workspace": s.workspace or None,
                            "needs": needs_of(s.properties, s.cpu), "command": s.command, "pid": s.pid,
                            "idle_hold_s": s.idle_hold, "box": name, "chosen": chosen.scheduler,
                            **({"affinity": key, "affinity_epoch": group.epoch, "affinity_box": group.box}
                               if group is not None else {}),
                            "options": [dict(vars(o)) for o in options]})
        return {"scheduler": chosen.scheduler}

    def check(self, request: dict) -> dict:
        """A step waiting in its provider's queue, by the router's view of its unit: a fault where a start of its unit
        failed after it was placed, where its affinity group moved, or where its box is gone -- not up and no start under
        way (a lost box: its scheduler re-queued the step, which no worker will take). The desk and BuildBuddy are never
        faulted here."""
        entry = self.entries.get(request.get("scheduler"))
        if entry is None or entry["kind"] in HERE:
            return {}
        kind = entry["name"]
        view = self.view(entry["scheduler"])
        held = self.reserved.get(str(request.get("operation")))
        if view.fault_at and held and view.fault_at >= held.at:
            return {"fault": f"{kind}: {view.fault_why}"}
        group = self.groups.get(held.affinity) if held and held.affinity else None
        if group is not None and held.epoch < group.epoch:
            #: its group's box was lost after it was placed (the fork asks while it waits in the queue): the fork places
            #: it again, with the rest of the group, on the group's new box
            return {"fault": f"{kind}: its affinity group {held.affinity!r} moved to another box"}
        if view.state == "start_failed":
            return {"fault": f"{kind}: {view.fault_why}"}
        if view.state not in ("up", "starting"):
            return {"fault": f"{kind}: its box is gone (no worker is up and no start is under way)"}
        return {}

    def done(self, request: dict) -> dict:
        """An attempt's end: its worst case let go, its executor's last end noted, a result's duration recorded as its
        step's (and, CPU work, among the CPU steps'); a step killed at its box's end (`cut`) recorded as that, its run a
        bound and never a sample."""
        operation = str(request.get("operation"))
        held = self.reserved.get(operation)
        cpu = cut = False
        if held and held.scheduler == request.get("scheduler"):
            cpu = held.cpu > 0 and held.slots == 0
            if cpu and held.command in self.plans:
                self.plans[held.command].cpu_at = self.now()
                self.plans[held.command].cpu_ops.discard(operation)
            elif not cpu and held.command in self.plans:
                self._ran(held, request)
            cut = self._cut(held, request)
            del self.reserved[operation]
            group = self.groups.get(held.affinity)
            if group is not None:
                group.placed.discard(operation)
                if request.get("outcome") == "result" and group.scheduler == held.scheduler:
                    group.finished[operation] = group.epoch
        entry = self.entries.get(request.get("scheduler"))
        if entry is not None:
            #: its unit's provider lets its hold go and notes the unit's last step's end
            self._tell(StepEnded(operation, entry["scheduler"], str(request.get("outcome") or ""),
                                 worker_start_at=_float(request.get("worker_start_at"))))
        digest = request.get("command_digest") or ""
        if request.get("outcome") == "fault" and digest and NO_STORE_UP not in str(request.get("error") or ""):
            kept = self.step_faults.setdefault(digest, [])
            kept.append((self.now(), str(request.get("error") or "no result")[-300:]))
            del kept[:-(MAX_RETRIES + 1)]
        elif request.get("outcome") in ("result", "timeout", "cached"):
            self.step_faults.pop(digest, None)
        secs = float(request["duration_s"]) if request.get("outcome") in ("result", "timeout") \
            and request.get("duration_s") else None
        if secs is None and cut and held:
            #: no result came back (the box ended before it was told): the time it ran is the bound
            secs = max(0.0, self.now() - held.begin)
        if secs is not None:
            self.history.record({
                "command_digest": digest, "executor": str(request.get("scheduler")), "cpu": int(cpu), "secs": secs,
                "cut": int(cut), "outcome": str(request.get("outcome")),
                "command_s": request.get("run_s"), "staging_s": request.get("staging_s"),
                **({"mnemonic": held.mnemonic or None, "target": held.target or None,
                    "workspace": held.workspace or None,
                    "configuration": held.configuration or None, "memory_mb": held.memory_mb,
                    "program": os.path.basename(held.program or "")} if held else {"program": ""})})
        self._log("done", {**{k: request.get(k) for k in ("operation", "scheduler", "attempt", "outcome", "exit_code",
                                                            "duration_s", "retried", "error")},
                           "box": entry["name"] if entry is not None else None,
                           **({"cut_at_box_end": True, "cut_at": round(held.cut_at, 1), "timeout_s": held.timeout}
                              if cut else {})})
        if request.get("outcome") == "result" and request.get("exit_code") == REFUSED_EXIT:
            self._routing_bug(request, held, entry)
        return {}

    def _faulting(self, digest: str) -> str | None:
        """Why a step is refused for faulting (`STEP_FAULT_SECS`), or None: its last `MAX_RETRIES` + 1 attempts, over
        every operation of it, each ended without a result within the window."""
        kept = [f for f in self.step_faults.get(digest, []) if self.now() - f[0] < STEP_FAULT_SECS]
        self.step_faults[digest] = kept
        if not digest or len(kept) < MAX_RETRIES + 1:
            if not kept:
                self.step_faults.pop(digest, None)
            return None
        again = STEP_FAULT_SECS - (self.now() - kept[-1][0])
        return (f"this step's last {len(kept)} attempts ended without a result (the last: {kept[-1][1]}); it is placed "
                f"again in {again:.0f} s, or once its executors are fixed and the placer restarted")

    def _routing_bug(self, request: dict, held: Reserved | None, entry: dict | None) -> None:
        """A ROUTING BUG (Blake, 2026-11-29: the router is the first layer, the worker the second): the worker refused
        the step before it ran, since its machine can never grant one of its needs (the entrypoint's exit
        `REFUSED_EXIT`, its reason on the step's stderr) -- so this placer placed it where a need cannot be served.
        Logged with the action, the executor, its needs and the ones the executor's entry lacks, never retried (a
        non-zero exit is a result)."""
        from fsla_devtools.graph import platforms, router

        props = held.properties if held else {}
        needs = sorted(k for k, v in props.items() if k in platforms.GRANTS and v == router.GRANTED)
        if props.get(router.ARCH_PROPERTY):
            needs.insert(0, f"{router.ARCH_PROPERTY}={props[router.ARCH_PROPERTY]}")
        lacking: list[str] | str = "unknown (the step was not placed by this placer)"
        if entry is not None and held is not None:
            if entry["scheduler"] in self.provider_of:
                lacking = self.provider_of[entry["scheduler"]].lacks(entry, props)
            else:
                lacking = "none by its entry: its box's agent offers less than its platforms grant"
        record = {"operation": request.get("operation"), "scheduler": request.get("scheduler"),
                  "step": request.get("command_digest"), "needs": needs, "lacking": lacking,
                  "why": "the worker refused the step before it ran: its machine can never grant a need the step "
                         "declares, so the placer placed it where that need cannot be served"}
        self._log("routing_bug", record)
        print(f"placer: ROUTING BUG -- {json.dumps(record, sort_keys=True)}", file=sys.stderr, flush=True)

    def _cut(self, held: Reserved, request: dict) -> bool:
        """Whether an attempt placed where its box's end comes before its timeout (`Reserved.cut_at`) was killed at
        that end: a timeout before its own (the entrypoint's `boxes.DEADLINE`), or no result once the box's end came."""
        if not held.cut_at:
            return False
        if request.get("outcome") == "timeout":
            secs = request.get("duration_s")
            return secs is None or float(secs) < held.timeout
        return request.get("outcome") == "fault" and self.now() >= held.cut_at

    # -- the provider's own reads, off the dispatch path -----------------------------------------------------------

    def refresh(self) -> list[str]:
        """Each box pool's price read again where a day passed (`boxpool.BoxPool.refresh`); what was done, one line a
        provider."""
        return [line for provider in self.providers for line in getattr(provider, "refresh", list)()]

    @property
    def last_end(self) -> dict[str, float]:
        """Each box's instance's last step's end, as its pool noted it (the spare rule's last use,
        `boxctl.Controller.last_use`)."""
        return {name: at for provider in self.providers for name, at in getattr(provider, "last_end", {}).items()}

    def client_left(self) -> None:
        """A client gone before its answer (NativeLink's scheduler gave up on its deadline, or a probe closed): counted,
        and said once, never a traceback a request (T342: 2,190 in a day)."""
        self.left += 1
        if self.left == 1:
            print("placer: a client left before its answer (counted; not said again)", file=sys.stderr, flush=True)

    def _log(self, what: str, record: dict) -> None:
        """One record of the journal, queued for its thread (`routerdb.Journal`)."""
        self.journal.put(what, record)


# -- the server ------------------------------------------------------------------------------------------------------


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        try:
            line = self.rfile.readline()
        except OSError:
            return self.server.placer.client_left()
        if not line:
            return self.server.placer.client_left()
        try:
            answer = self.server.placer.handle(json.loads(line))
        except Exception as failed:  # noqa: BLE001 -- the router hears the placer's failure as a refusal, never a hang
            answer = {"refused": f"the placer failed: {type(failed).__name__}: {failed}"}
        try:
            self.wfile.write((json.dumps(answer) + "\n").encode())
            self.wfile.flush()
        except OSError:
            self.server.placer.client_left()

    def finish(self) -> None:
        #: the client's pipe closed under the final flush: `handle` already counted it
        with contextlib.suppress(OSError):
            super().finish()


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = BACKLOG


def socket_path(folder: Path) -> Path:
    path = folder / SOCKET
    if len(str(path)) > SOCKET_MAX:
        raise SystemExit(f"the placer's socket {path} is longer than a Unix socket's {SOCKET_MAX} bytes: a shorter "
                         "machine.build_cache")
    return path


def ask(folder: Path, request: dict, timeout: float = 10.0) -> dict:
    """One request to the placer served in `folder` (a line of JSON each way); its answer, or `{"refused": why}` where
    no placer answers or it does not know the op."""
    import socket

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(socket_path(folder)))
            sock.sendall((json.dumps(request) + "\n").encode())
            return json.loads(sock.makefile().readline())
    except (OSError, ValueError) as why:
        return {"refused": f"no placer answered: {why}"}


def spawn(folder: Path) -> subprocess.Popen:
    """THE PLACER'S PROCESS (`python -m fsla_devtools.graph.placement serve FOLDER`, the router's supervisor's child): its
    socket bound before this returns, its output in `FOLDER/placer.log`; it ends with its parent."""
    from fsla_devtools.graph import front_door, router

    path = socket_path(folder)
    path.unlink(missing_ok=True)
    env = router.service_env(front_door.CHECKOUT)
    with open(folder / "placer.log", "ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "fsla_devtools.graph.placement", "serve", str(folder)],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env, cwd=folder)
    deadline = time.time() + 30
    while not path.exists() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    return proc


def main(argv: list[str]) -> int:
    """`serve FOLDER`: the placer on its socket in FOLDER until its parent (the router's supervisor) is gone."""
    if argv[:1] != ["serve"] or len(argv) != 2:
        raise SystemExit("usage: python -m fsla_devtools.graph.placement serve FOLDER")
    from fsla_devtools.graph import router

    parent = os.getppid()
    serve(router.settings(), Path(argv[1]))
    while os.getppid() == parent:
        time.sleep(1)
    return 0


def serve(routing: dict, folder: Path, refresh_secs: float = 3600.0) -> _Server:
    """The placer on its socket in `folder`, served by threads of this process (the router's supervisor), and its
    providers' prices refreshed off the dispatch path (`Placer.refresh`, its first at once). The journal of before the
    database (`placements.jsonl`) is read into it first, once (`routerdb.import_journal`)."""
    imported = routerdb.import_journal(folder, time.time())
    if imported:
        print(f"placer: the journal's {imported} records of placements.jsonl read into the router's database (the files "
              "are left)", flush=True)
    placer = Placer(routing, folder, watch=config.file("router"))
    placer.journal.start()
    path = socket_path(folder)
    path.unlink(missing_ok=True)
    server = _Server(str(path), _Handler)
    server.placer = placer
    threading.Thread(target=server.serve_forever, daemon=True, name="placer").start()

    def refresh() -> None:
        while True:
            for line in placer.refresh():
                print(f"placer: {line}", flush=True)
            time.sleep(refresh_secs)

    threading.Thread(target=refresh, daemon=True, name="placer refresh").start()
    #: EACH BOX POOL'S CONTROLLER (fsla_devtools.graph.boxctl): its provider's listing in this process's memory, the spare
    #: rule over it, the poll that keeps it and the report of its spend, threads of their own
    from fsla_devtools.graph import boxctl, boxpool

    pools = [p for p in placer.providers if isinstance(p, boxpool.BoxPool)]
    if pools:
        boxctl.route_output()
    for pool in pools:
        pool.controller = boxctl.Controller(placer, kinds=[pool.kind])
        pool.controller.start()

    def upkeep() -> None:
        """What a request never waits on: the steps' history written and its estimates rebuilt, every
        `HISTORY_WRITE_SECS`."""
        pruned = 0.0
        while True:
            try:
                placer.history.flush()
            except (OSError, sqlite3.Error) as unwritten:
                print(f"placer: the steps' history unwritten ({unwritten})", file=sys.stderr, flush=True)
            if time.time() - pruned > PRUNE_SECS:
                #: THE JOURNAL'S RETENTION (`routerdb.JOURNAL_KEEP_SECS`)
                try:
                    routerdb.writer(folder).run(lambda db: routerdb.prune(db, time.time()))
                    pruned = time.time()
                except sqlite3.Error as unpruned:
                    print(f"placer: the journal unpruned ({unpruned})", file=sys.stderr, flush=True)
            time.sleep(HISTORY_WRITE_SECS)

    threading.Thread(target=upkeep, daemon=True, name="placer upkeep").start()
    return server


__all__ = ["BUILDBUDDY", "COMMAND_HEADER", "DEFAULT_STEP_SECS", "DESK", "HEADERS", "History",
           "IDLE_HOLD_HEADER", "MAX_RETRIES", "Option", "PID_HEADER", "PLAN_MAX_SECS", "Placer", "Plan", "QUIET",
           "SOCKET", "Step", "DRAIN_SECS", "PLACE_ANSWER_SECS", "ask",
           "TIME_VALUE_HEADER", "WORKSPACE_HEADER", "command_flags", "idle_hold_flags",
           "needs_of", "offers_of", "TEST_PROGRAM",
           "overdue_ends", "pid_alive", "queue_wait", "serve", "socket_path", "spawn",
           "step_timeout", "time_value", "urgency_flags"]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
