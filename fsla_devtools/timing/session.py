"""THE TIMING SESSION PROGRAM: one interleaved session over timing entries, measured as a DEVICE ACTION and stored by
its store step (`device_session`, bazel/private/build/session.bzl: no session runs by hand, Blake 2026-11-29).

    bazel build --gpu_work //measure:session_entmax  # measured on the platform its needs route it to, stored by the store step
    python -m fsla_devtools.timing.session --runfiles DIR --manifest PATH --action DIR   # what the action runs

`device_session` builds everything a session needs -- each entry's BUNDLE (its code, its library, its build's facts, its
stamped commit), each cell's description, and the session's manifest -- and its action starts this program on them.
Nothing outlives the run: the program starts `processes_per_bundle` entry workers per bundle
(`fsla_devtools.timing.entry_worker`, each a process of its own on the bundle's interpreter, with the bundle's runfiles as
its whole import path), and stops every worker before it writes.

IT TAKES NO LOCK (Blake, 2026-11-29: the worker enforces each action's declared needs, in one place): its worker's
entrypoint holds what the session's needs name for the whole action -- its card to itself (`gpu_exclusive`), the
machine quiet (`host_quiet`), the clock locked (`gpu_clock_lock`, at the card's default or its stated level) --
before the program starts. THE CLOCK IT RAN AT IS RECORDED: the level the worker locked (`fsla_devtools.locks.clock
.locked`), or none -- the card's own clocks (Blake, 2026-11-27: real-world performance is measured at the card's own
clocks, a locked clock kept for isolation work) -- and the clock reader's readings before and after. A locked session
names a clock reader, which proves the lock (`clock.within`); a session claiming `locked` runs only where its worker
locked the clock.

In order, it: reads the machine's devices; sets every entry up on every cell it takes, in each process of its bundle,
BEHIND A BARRIER, each worker reporting the digest of the code it draws cells with and the file each bound module was
loaded from -- an entry drawing with other code than its cell's description names, or loading a bound module from
outside its bundle, in any process, is that member's failure; refuses two stopwatches; FAILS when no member timed (a
member that set up and then failed a timed call timed nothing), naming the first refusal; reads the clock (and
proves it on the lock where one is held); warms each member in each
of its processes past `WARMUP_FLOOR` replays (its set-up has already called it eagerly that many times and captured it:
`stopwatch.Replay`); then times rounds x reps, each call ONE REPLAY of the member's captured call, its GPU time the
record's one time (`gpu_ms`), every rep in a fresh random order SEEDED FROM THE RUN'S
ID (the seed is stored), each call after its first preceded by the entry's untimed reset (`fsla_devtools.timing.Timed`);
reads the clock again. It writes `session.json` and its sample directory into DIR, the action's output
(`fsla_devtools.results.store_step`'s `sample.json`: the label, semantics, provenance and run, a timing); the target's
store step stores it, once. The semantics are what ran -- every entry's description, its bundle's content digest and
environment, the cells, rounds, reps, warm-up and processes per bundle, the clock it ran at, and the machine's devices
-- and the provenance is each bundle's stamped commit. A refusal, a clock off the lock, two stopwatches, a worker lost
or nothing set up exits non-zero and writes no sample.

THE PRIMITIVE IS ONE ACTION OF `rounds` x `reps` (Blake, 2026-12-03): one set of processes, set up and warmed once, times
every member `rounds` times. A SPLIT SESSION (`device_session(actions = k)`, bazel/private/build/session.bzl; `rounds.py`)
runs the program on k manifests of `rounds / k` rounds, each with a `first_round` (its first round's index in the session:
every sample's `round` counts from it, and the process shares too); the actions' directories are assembled into the
session's sample by `fsla_devtools.timing.rounds`. With k = 1 the action's record is the session's.

PROCESSES PER BUNDLE (`device_session(processes_per_bundle = N)`, default 1; Blake, 2026-11-30): a member's timed calls
are SPREAD over the N processes of its bundle -- round r's rep k goes to process (r x reps + k) mod N, so each process
takes its share of every member's calls -- and POOLED: each member's record holds `pooled`, its median over every timed
call (`gpu_ms`), each process's median (`processes`) and their SPREAD, the largest less the smallest (`spread_ms`; none at
N = 1). A difference between two bundles' entries smaller than that spread is a difference between processes, and the
verdict refuses it (`fsla_devtools.results.verdict`); each sample names its `process`.

THE TIME SPLIT: the record's `split` holds where the run's wall seconds went, on the host's monotonic clock -- `start`
(the workers' starts, each to its first answer, restarts too), `cell` (every member's set-up: its cell drawn and its entry
built), `warmup` (the warm-up calls, resets and checks out), `timed` (the timed calls, resets and checks out), `reset`
(every reset, warm-up and timed), `checks` (the checks of the members kept apart, below) and `other` (the devices, the
clock reads and the drops), summing to `wall`; each member's record holds its own `cell_s` and `reset_s`.

THE MEMBERS KEPT APART (Blake, 2026-12-15; `isolation.py`, docs/specs/measurement/timing.md#isolation): the members of a
bundle share its processes, so the session contains what one does to the others. FAULT CONTAINMENT: a member whose
set-up, reset or call leaves its process's device context unusable (a trivial device operation fails after its error) is
that member's failure, and the process is RESTARTED -- every other member it held set up and warmed again in a fresh one,
the session going on without the failed member, the rounds already timed kept; the record's `restarts` names each (when,
`at_s`; the member; the process, phase and round; the new generation), each sample its process's `generation`, and a
member's pooled record which rounds each generation timed. A fresh process that is unusable before any member is set up
in it, or a restart past `MAX_RESTARTS`, fails the session. A member FAILS whose call -- an eager warm-up call of its
set-up, or a replay -- changed a PROCESS-WIDE SETTING (named; the worker writes it back, and restarts the process where
it cannot), or whose calls left WORK RUNNING AFTER they returned (its eager calls' work on a stream of its own, outside
the capture, as its replays'); one whose ALLOCATOR FOOTPRINT grew steadily is flagged (`leak`) and fails past a bound
(each member's growth by round is its `footprint`); and one whose INPUTS changed by a round's end though neither its
reset nor its call writes them fails, naming the round. Every check runs outside the stopwatch's window.

THE MEMORY PASS (`device_session(memory = True)`, `mode` `memory`, stored at its own label) takes each entry on each cell
alone: the caching allocator's peak over its calls and what it holds outside it, `memory.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..locks import clock
from ..results.store import run_id
from . import interpreter, sm_clock, stopwatch
from .pool import EntryWorker, Pool
from .stopwatch import WARMUP_FLOOR, busy

#: THE STOPPING CRITERION, adapted from NVBench's `stdrel`. After the declared rounds, every live member needs
#: MIN_CALLS accepted calls and either MIN_TIME_S measured or CALLS_INSTEAD_OF_TIME accepted calls. Its relative
#: standard deviation must be at most MAX_NOISE or stable over STABLE_WINDOW rounds. The wall budget is TIMEOUT_S
#: times the number of live members. Split actions keep their fixed rounds.
STOPPING = ("stdrel", "fixed")
MAX_NOISE = 0.005
MIN_CALLS = 10
MIN_TIME_S = 0.5
CALLS_INSTEAD_OF_TIME = 1100
TIMEOUT_S = 15.0
STABLE_WINDOW = 8
STABLE_NOISE = 0.05
#: THE THROTTLE'S RECOVERY (NVBench's `--throttle-recovery-delay`): after a call discarded as throttled (its SM clock under
#: `sm_clock.THROTTLE` of the card's default) the session sleeps this long before the next; past two discards in a row the
#: sleep grows by half, up to `RECOVERY_MAX_S`
RECOVERY_S = 0.05
RECOVERY_MAX_S = 0.5
#: THE MEMBERS KEPT APART (docs/specs/measurement/timing.md#isolation; Blake, 2026-12-15): a session restarts a process a
#: member left unusable at most `MAX_RESTARTS` times; a member fails whose calls left the device running more than `LATE_S`
#: past their end on `LATE_CALLS` calls in a row, and one whose allocator footprint grew in each of its last `LEAK_ROUNDS`
#: rounds is flagged a leak, and fails past `LEAK_BOUND_BYTES` of growth
MAX_RESTARTS = 8
LATE_S = 0.0002
LATE_CALLS = 3
LEAK_ROUNDS = 3
LEAK_BOUND_BYTES = 1 << 30
#: the clock a session ran at where its worker locked none: the card's own
UNLOCKED = "unlocked"
#: the claim of a session that runs only on a locked clock (its needs name `gpu_clock_lock`)
LOCKED = "locked"


class Refused(RuntimeError):
    """A session that cannot be measured or stored: the run fails, and nothing is stored."""


@dataclass
class Member:
    """One entry on one cell in a session. `record` is what the session keeps of it (`id`, `owner`, `cell`, `executor`,
    then `status` and its `error`, `built`, `instrument`, `loaded`, `cell_s`, `reset_s` and, once timed, `pooled`);
    `setup` the workers' set-up request; `draw` the draw digest its cell's description states; `bundle`, when given, the
    directory every module the set-up names in `binds` must be loaded from; `workers` its bundle's processes, one a
    process, each holding the member set up as `ident:<process>`."""

    record: dict
    workers: list[EntryWorker]
    setup: dict
    draw: str
    bundle: str | None = None
    ident: str = ""

    def at(self, process: int) -> str:
        return f"{self.ident}:{process}"


#: THE TIME SPLIT'S SHARES (the module's docstring), each in seconds
SPLIT = ("start", "cell", "warmup", "timed", "reset", "checks", "other")


def interleave(members: list[Member], *, rounds: int, reps: int, warmup: int, seed: int, env: dict | None = None,
               trace: bool = False, portable: Callable[[str], str] = str, split: dict | None = None,
               first_round: int = 0, stopping: str = "fixed",
               sleep: Callable[[float], None] = time.sleep, pool: Pool | None = None,
               restarts: list[dict] | None = None, outcome: dict | None = None,
               protocol: dict | None = None) -> tuple[list[dict], list[str]]:
    """Set every member up in each of its processes behind the barrier, warm each process of it, and time `rounds` x
    `reps` (`stopping = "stdrel"`: at least that, then rounds until every member is settled, `settled`), a call whose SM
    clock ran throttled discarded and the session sleeping its recovery, each rep in a fresh order drawn from `seed`, a
    member's call in rep k of round r on its process
    (r x reps + k) mod N, r counting from `first_round` (an action of a split session: its first round's index, so the
    processes' shares balance across the session's rounds as they do in one action); returns the samples in the order
    taken and the stopwatches the live members time with, and adds the set-up's, warm-up's, timed calls', resets' and
    checks' seconds to `split`. A member that cannot set up in a process, fails a call or fails a check of the members
    kept apart (`MAX_RESTARTS` and below) is recorded and dropped; a member that leaves its process's device context
    unusable is dropped and that process RESTARTED (`pool`): the members it held set up and warmed again, each restart
    appended to `restarts`. `outcome`, where given, is filled with how the timed rounds ended: `exit` (`fixed`: the
    declared rounds; `settled`: every live member met the criterion; `timeout`: a member's wall time ran out first; None
    where no member stayed live) and, for each live member at the end, `accepted_gpu_ms` (the sum of its timed `gpu_ms`),
    its `calls` and whether it met the criterion (`settled`: `settled` of its times and noise history). `trace`: each
    timed call is followed by the breakdown's replay, outside its window. Two stopwatches, a worker that dies,
    a restarted process that is unusable before any member is set up in it, or a restart past `MAX_RESTARTS`, raise.
    `protocol` (default: this process's stopwatch's) is the timing protocol every worker's set-up reply, after a restart too,
    must name as its own, else the session is refused. A member with no accepted sample at the end of its timed rounds (every
    call discarded as throttled) fails; `outcome["rounds"]` counts the rounds executed, whatever they sampled."""
    env = env if env is not None else {}
    split = split if split is not None else {}
    restarts = restarts if restarts is not None else []
    protocol = protocol if protocol is not None else stopwatch.protocol()
    for share in ("cell", "warmup", "timed", "reset", "checks"):
        split.setdefault(share, 0.0)
    set_up: list[tuple[Member, int]] = []
    live: list[Member] = []
    #: where the session is, which a restart records: the set-up, the warm-up or a timed round
    stage: dict = {"phase": "setup", "round": None}
    began_all = time.perf_counter()
    #: each member's calls in a row that left the device running past their end, and its footprint's growth this round
    late: dict[str, int] = {}
    grown: dict[str, list[int]] = {}

    def drop(member: Member, process: int) -> None:
        if member.workers[process].alive:
            try:
                member.workers[process].ask({"op": "drop", "id": member.at(process)}, "drop")
            except RuntimeError as e:
                #: a drop fails on a fault a call left behind (a device error is sticky): the members' own errors name it
                failed = [f"{m.record['id']} ({m.record.get('owner')}): {m.record.get('error')}"
                          for m in members if m.record.get("error")]
                raise RuntimeError(f"{e}\nthe members' errors before it:\n" + ("\n".join(failed) or "none")) from e

    def fail(member: Member, error: str, poisoned: int | None = None) -> None:
        member.record.update(status="failed", error=error)
        if member in live:
            live.remove(member)
        for m, process in list(set_up):
            if m is member:
                set_up.remove((m, process))
                if process != poisoned:
                    drop(m, process)

    def establish(member: Member, process: int) -> dict | None:
        """`member` set up in its `process`: the worker's ready reply, or None where it failed there (recorded)."""
        worker = member.workers[process]
        began = time.perf_counter()
        reply = worker.ask({"op": "setup", "id": member.at(process), "env": env, **member.setup}, member.record["id"])
        took = time.perf_counter() - began
        member.record["cell_s"] += took
        split["cell"] += took
        where = f"in process {process} of {len(member.workers)}: " if len(member.workers) > 1 else ""
        if worker.generation:
            where = f"in process {process} after its restart {worker.generation}: "
        if "failed" in reply:
            fail(member, where + portable(reply["failed"]), process if reply.get("poisoned") else None)
            if reply.get("poisoned"):
                restart(member, process, reply["poisoned"])
            return None
        set_up.append((member, process))
        ready = reply["ready"]
        if ready.get("protocol") != protocol:
            raise Refused(f"{member.record['id']} ({member.record.get('owner')}) {where}the entry's worker times under "
                          f"{ready.get('protocol')} where the session's protocol is {protocol}: one session, one timing "
                          "protocol, and the worker's own is the one that timed")
        runs = 0
        for after_s in (ready.get("warm") or {}).get("after_s", []):
            runs = runs + 1 if after_s > LATE_S else 0
            if runs >= LATE_CALLS:
                fail(member, where + f"work running after its call returned: the device ran {after_s * 1e3:.3f} ms past "
                                     f"the call's end (the bound {LATE_S * 1e3:g} ms) on {LATE_CALLS} of its set-up's eager "
                                     "calls in a row: work on a stream of its own, outside the call's capture")
                return None
        outside = {name: path for name, path in ready.get("loaded", {}).items()
                   if member.bundle is not None and not path.startswith(member.bundle.rstrip("/") + "/")}
        if ready["draw"] != member.draw:
            fail(member, where + "the entry's worker draws cells with other code than its cell's description names")
            return None
        if outside:
            fail(member, where + "loaded from outside the entry's bundle: " +
                 ", ".join(f"{name} from {portable(path)}" for name, path in sorted(outside.items())))
            return None
        return ready

    def restart(culprit: Member, process: int, why: str) -> None:
        """FAULT CONTAINMENT: `culprit` left `process`'s device context unusable (`why`): the process restarted, every
        other member it held set up again in the fresh one and, past the set-up, warmed again."""
        old = culprit.workers[process]
        who = f"{culprit.record['owner']} on {culprit.record['cell']}"
        if pool is None:
            raise RuntimeError(f"{who} left its process's device context unusable and the session has no pool to restart "
                               f"it from: {portable(why)}")
        if len(restarts) >= MAX_RESTARTS:
            raise Refused(f"{who} left its process's device context unusable past the session's {MAX_RESTARTS} "
                          f"restarts:\n{portable(why)}")
        held = list({id(m): m for m, q in set_up if q == process and m.workers[q] is old
                     and m is not culprit and m.record.get("status") != "failed"}.values())
        new = pool.restart(old)
        restarts.append({"at_s": time.perf_counter() - began_all, "member": culprit.record["id"],
                         "owner": culprit.record["owner"], "cell": culprit.record["cell"], "process": process,
                         "phase": stage["phase"], "round": stage["round"], "generation": new.generation,
                         "why": portable(why)})
        health = new.ask({"op": "health", "env": env}, "the restarted entry worker")
        if "unusable" in health:
            raise Refused(f"process {process}, restarted after {who} left its device context unusable, is unusable "
                          f"with no member set up in it:\n{portable(health['unusable'])}")
        for m in members:
            m.workers = [new if w is old else w for w in m.workers]
        set_up[:] = [(m, q) for m, q in set_up if m.workers[q] is not new]
        held = [m for m in held if establish(m, process) is not None]
        if stage["phase"] == "setup":
            return
        #: warmed on whichever process holds them now (a fault in this warm-up restarts the process again, and sets up and
        #: warms its members there itself)
        for m in held:
            for _ in range(warmup):
                if m not in live:
                    break
                call(m, process, "warmup", "warmup")

    def call(member: Member, process: int, what: str, share: str) -> tuple | None:
        """One call on one process, or None where the ENTRY failed it: that entry's domain failure, recorded and
        dropped from the session while the rest are timed (a worker that DIES is the session's; one whose context the
        call left unusable is restarted), where a check of the members kept apart failed it, or where a timed call
        ran THROTTLED: discarded, counted, and the session sleeping its recovery."""
        ident = member.record["id"]
        began = time.perf_counter()
        reply = member.workers[process].ask({"op": "call", "id": member.at(process), "env": env,
                                             "learn": share == "warmup", "trace": trace and share == "timed"}, what)
        took = time.perf_counter() - began
        checks_s = reply.get("checks_s", 0.0)
        split["checks"] += checks_s
        if "failed" in reply:
            split[share] += took
            fail(member, portable(reply["failed"]), process if reply.get("poisoned") else None)
            if reply.get("poisoned"):
                restart(member, process, reply["poisoned"])
            return None
        reset_s = reply.get("reset_s", 0.0)
        member.record["reset_s"] += reset_s
        split["reset"] += reset_s
        split[share] += took - reset_s - checks_s
        if reply.get("state"):
            fail(member, "its call changed process-wide state: " + "; ".join(
                f"{c['setting']} {c['before']} -> {c['after']}" for c in reply["state"]),
                 process if reply.get("unrestored") else None)
            if reply.get("unrestored"):
                restart(member, process, "settings its call changed could not be written back: " +
                        ", ".join(reply["unrestored"]))
            return None
        after_s = reply.get("after_s")
        if after_s is not None and after_s > LATE_S:
            late[ident] = late.get(ident, 0) + 1
            if late[ident] >= LATE_CALLS:
                fail(member, f"work running after its call returned: the device ran {after_s * 1e3:.3f} ms past the "
                             f"call's end (the bound {LATE_S * 1e3:g} ms) on {LATE_CALLS} calls in a row")
                return None
        else:
            late[ident] = 0
        if share == "timed" and reply.get("memory") is not None:
            growth = grown.setdefault(ident, [0, 0])
            growth[0] += reply["memory"][0]
            growth[1] += reply["memory"][1]
        ghz = reply.get("sm_ghz")
        if share == "timed":
            delay = recovery[ident]
            if sm_clock.throttled(ghz, reply.get("sm_default_ghz")):
                member.record["throttled"] = member.record.get("throttled", 0) + 1
                delay[1] += 1
                if delay[1] > 2:
                    delay[0] = min(delay[0] * 1.5, RECOVERY_MAX_S)
                sleep(delay[0])
                return None
            delay[1] = 0
        return reply["gpu_ms"], ghz, reply.get("traced_ms"), reply.get("kernels")

    def round_end(rnd: int) -> None:
        """INPUT CORRUPTION and MEMORY DRIFT, at a round's end: every live member's inputs digested in each of its
        processes, and its allocator footprint's growth over the round judged."""
        held: dict[int, tuple[EntryWorker, int, list[Member]]] = {}
        for m in live:
            for q, w in enumerate(m.workers):
                held.setdefault(id(w), (w, q, []))[2].append(m)
        for worker, q, ms in held.values():
            began = time.perf_counter()
            reply = worker.ask({"op": "inputs", "ids": [m.at(q) for m in ms], "env": env}, "the members' inputs")
            split["checks"] += time.perf_counter() - began
            for m in ms:
                moved = reply.get("changed", {}).get(m.at(q))
                if moved and m in live:
                    fail(m, f"its inputs changed in round {rnd} (process {q}) though neither its reset nor its call "
                            f"writes them, a sign another member wrote out of bounds: " + "; ".join(moved))
        for m in list(live):
            growth = grown.pop(m.record["id"], None)
            if growth is None and "footprint" not in m.record:
                continue
            fp = m.record.setdefault("footprint", {"allocated": [], "reserved": []})
            for key, delta in zip(("allocated", "reserved"), growth or (0, 0), strict=True):
                fp[key].append((fp[key][-1] if fp[key] else 0) + delta)
            totals = [0, *fp["allocated"]]
            steps = [b - a for a, b in zip(totals, totals[1:], strict=False)][-LEAK_ROUNDS:]
            if len(steps) == LEAK_ROUNDS and all(step > 0 for step in steps):
                per = (totals[-1] - totals[-1 - LEAK_ROUNDS]) / LEAK_ROUNDS
                m.record["leak"] = {"bytes_per_round": per, "bytes": totals[-1], "rounds": len(fp["allocated"])}
                if totals[-1] > LEAK_BOUND_BYTES:
                    fail(m, f"its allocator footprint grows {per:.0f} bytes a round: {totals[-1]} bytes over its "
                            f"{len(fp['allocated'])} rounds, past the bound of {LEAK_BOUND_BYTES} bytes")

    recovery: dict[str, list] = {}
    try:
        for member in members:
            member.record.update(cell_s=0.0, reset_s=0.0)
            first = None
            for process in range(len(member.workers)):
                ready = establish(member, process)
                if ready is None:
                    break
                first = first or ready
            else:
                #: set up in every process: the first process's build is the member's
                member.record.update(status="ok", built=first["built"], instrument=first["instrument"])
                if member.bundle is not None:
                    member.record["loaded"] = {name: os.path.relpath(path, member.bundle)
                                               for name, path in sorted(first.get("loaded", {}).items())}
        #: THE BARRIER: every entry has set up in every process before any timed call
        live[:] = [m for m in members if m.record.get("status") == "ok"]
        instruments = sorted({m.record["instrument"] for m in live})
        if len(instruments) > 1:
            raise Refused(f"one session, one stopwatch: its entries time with {instruments}")
        recovery.update({m.record["id"]: [RECOVERY_S, 0] for m in live})

        stage["phase"] = "warmup"
        for _ in range(warmup):
            for member in list(live):
                for process in range(len(member.workers)):
                    if member in live:
                        call(member, process, "warmup", "warmup")
        if stopping not in STOPPING:
            raise ValueError(f"a session stops by one of {STOPPING}, not {stopping!r}")
        stage["phase"] = "timed"
        rng, samples = random.Random(seed), []
        histories = {m.record["id"]: _History() for m in live}
        began, rnd = time.perf_counter(), first_round
        left = "fixed"
        executed = 0
        while live:
            stage["round"] = rnd
            accepted: dict[str, list[float]] = {}
            for rep in range(reps):
                for position, member in enumerate(rng.sample(live, len(live))):
                    if member not in live:
                        continue
                    process = (rnd * reps + rep) % len(member.workers)
                    took = call(member, process, member.record["id"], "timed")
                    if took is not None:
                        sample = {"member": member.record["id"], "round": rnd, "rep": rep, "position": position,
                                  "process": process, "generation": member.workers[process].generation,
                                  "gpu_ms": took[0], "sm_ghz": took[1]}
                        if took[3] is not None:
                            sample.update(traced_ms=took[2], kernels=took[3])
                        samples.append(sample)
                        accepted.setdefault(sample["member"], []).append(sample["gpu_ms"])
            round_end(rnd)
            for ident, times in accepted.items():
                histories[ident].add_round(times)
            rnd += 1
            executed = rnd - first_round
            if rnd - first_round < rounds:
                continue
            if stopping == "fixed":
                break
            if all(histories[m.record["id"]].settled() for m in live):
                left = "settled"
                break
            if time.perf_counter() - began >= TIMEOUT_S * len(live):
                left = "timeout"
                break
        for m in list(live):
            if not histories[m.record["id"]].times:
                fail(m, f"no accepted sample: every one of its {executed} rounds' calls was discarded"
                        f" (throttled {m.record.get('throttled', 0)} times)")
        if outcome is not None:
            outcome["exit"] = left if live else None
            outcome["rounds"] = executed
            outcome["members"] = {}
            for m in live:
                history = histories[m.record["id"]]
                outcome["members"][m.record["id"]] = {
                    "accepted_gpu_ms": sum(history.times), "calls": len(history.times),
                    "settled": history.settled()}
    finally:
        for member, process in set_up:
            drop(member, process)
    for member in members:
        if member.record.get("status") == "ok":
            member.record["pooled"] = pooled([s for s in samples if s["member"] == member.record["id"]],
                                             len(member.workers))
    return samples, instruments


def _noise(times: list[float]) -> float:
    """The relative standard deviation of `times` (Bessel-corrected, NVBench's noise); infinite under five."""
    if len(times) < 5 or not statistics.mean(times):
        return float("inf")
    return statistics.stdev(times) / statistics.mean(times)


class _History:
    """One cumulative noise estimate per round with accepted calls, from the first such round."""

    def __init__(self):
        self.times: list[float] = []
        self.noise: list[float] = []

    def add_round(self, times: list[float]) -> None:
        if times:
            self.times.extend(times)
            self.noise.append(_noise(self.times))

    def settled(self) -> bool:
        return settled(self.times, self.noise)


def noise_history(samples: list[dict]) -> list[float]:
    """Rebuild the same history as a live session from a member's accepted samples."""
    by_round: dict[int, list[float]] = {}
    for s in samples:
        by_round.setdefault(s["round"], []).append(s["gpu_ms"])
    history = _History()
    for rnd in sorted(by_round):
        history.add_round(by_round[rnd])
    return history.noise


def settled(times: list[float], history: list[float], *, calls_instead_of_time: int | None = CALLS_INSTEAD_OF_TIME) -> bool:
    """Only accepted calls count. Older split actions require the full GPU time (no alternative call count).
    Both paths require low noise or a stable noise estimate."""
    enough_calls = calls_instead_of_time is not None and len(times) >= calls_instead_of_time
    if len(times) < MIN_CALLS or (not enough_calls and sum(times) / 1000.0 < MIN_TIME_S):
        return False
    if _noise(times) <= MAX_NOISE:
        return True
    last = [n for n in history[-STABLE_WINDOW:] if n != float("inf")]
    return (len(last) == STABLE_WINDOW and statistics.mean(last) > 0
            and statistics.pstdev(last) < STABLE_NOISE * statistics.mean(last))


def _spread(values: list[float]) -> dict:
    """The mean, the noise and the interquartile range of `values` beside the median."""
    if not values:
        return {"mean": None, "noise": None, "iqr": None}
    q = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    n = _noise(values)
    return {"mean": statistics.mean(values), "noise": None if n == float("inf") else n, "iqr": q[2] - q[0]}


def pooled(samples: list[dict], processes: int) -> dict:
    """A MEMBER'S POOLED TIME: the median over its timed calls in every process of its GPU time (`gpu_ms`, a replay's
    span: the record's one time), each process's median (`processes`, in process order) and their spread, the largest
    less the smallest (`spread_ms`), None where fewer than two processes timed it; beside the median its mean, noise and
    interquartile range (`gpu_mean_ms`, `gpu_noise`, `gpu_iqr_ms`) and its median SM clock (`sm_ghz`); where the session
    traced, the breakdown (`breakdown`, None where it did not); and which of its rounds each process's generation timed
    (`generations`: process, generation, rounds -- a generation counts the restarts of its process)."""
    by = [[s["gpu_ms"] for s in samples if s["process"] == process] for process in range(processes)]
    medians = [statistics.median(ms) for ms in by if ms]
    gpu = [s["gpu_ms"] for s in samples]
    device = _spread(gpu)
    clocks = [s["sm_ghz"] for s in samples if s.get("sm_ghz") is not None]
    #: beside the median (the headline, Blake 2026-12-06): the mean, the noise and the IQR, and the SM clock
    return {"gpu_ms": statistics.median(gpu) if gpu else None, "processes": medians, "calls": [len(ms) for ms in by],
            "spread_ms": max(medians) - min(medians) if len(medians) > 1 else None,
            "gpu_mean_ms": device["mean"], "gpu_noise": device["noise"], "gpu_iqr_ms": device["iqr"],
            "sm_ghz": statistics.median(clocks) if clocks else None, "breakdown": breakdown(samples),
            "generations": generations(samples)}


def generations(samples: list[dict]) -> list[dict]:
    """Which rounds each process's generation timed: (process, generation, its rounds), in process and generation order."""
    rounds: dict[tuple[int, int], set] = {}
    for s in samples:
        rounds.setdefault((s["process"], s.get("generation", 0)), set()).add(s.get("round"))
    return [{"process": process, "generation": generation, "rounds": sorted(r for r in done if r is not None)}
            for (process, generation), done in sorted(rounds.items())]


def breakdown(samples: list[dict]) -> dict | None:
    """A MEMBER'S BREAKDOWN, from its traced replays (each timed call's own, run after it and outside its window), the
    median one: its span [0, `span_us`] and each kernel's window in it (`kernels`: name, `start_us`, `end_us`, each the
    median over the replays, the kernels in the order they start), over the replays that ran the most common number of
    kernels (`calls`; a replay that ran another number is `others`); where the windows overlap (`overlap_us`, the time two
    or more ran at once) and where none ran (`idle_us`: the replay's start and the gaps between its kernels). None where
    the session traced nothing."""
    if not samples or not all(s.get("kernels") for s in samples):
        return None
    counts = statistics.multimode(len(s["kernels"]) for s in samples)
    n = max(counts)
    kept = [s for s in samples if len(s["kernels"]) == n]
    kernels = [{"name": kept[0]["kernels"][i][0],
                "start_us": statistics.median(s["kernels"][i][1] for s in kept),
                "end_us": statistics.median(s["kernels"][i][2] for s in kept)} for i in range(n)]
    span_us = statistics.median(s["traced_ms"] for s in kept) * 1000.0
    spans = sorted((k["start_us"], k["end_us"]) for k in kernels)
    union = busy(spans)
    return {"span_us": span_us, "kernels": kernels, "calls": len(kept), "others": len(samples) - len(kept),
            "overlap_us": sum(e - s for s, e in spans) - union, "idle_us": max(span_us - union, 0.0)}


def check_shape(rounds: int, reps: int, warmup: int, what: str, processes: int = 1) -> None:
    if warmup < WARMUP_FLOOR or reps % 2 == 0 or rounds < 1 or processes < 1:
        raise ValueError(f"{what}: warmup at least {WARMUP_FLOOR}, odd reps, a round and a process a bundle, got "
                         f"{warmup}, {reps}, {rounds}, {processes}")


def seed_of(run: str) -> int:
    """The order's seed, from the run's identity: two runs never walk the same order, and a run's is reproducible."""
    return int(hashlib.sha256(run.encode()).hexdigest()[:16], 16)


def devices() -> list[dict]:
    """The machine's devices as `nvidia-smi` names them; none where it is absent, and none to an action told it sees no
    card (`CUDA_VISIBLE_DEVICES` empty, a CPU action on the desk's one worker: its sandbox mounts no device, so the tool
    exits 255 there, T270)."""
    smi = shutil.which("nvidia-smi")
    if smi is None or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return []
    done = subprocess.run([smi, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=120)
    if done.returncode:
        raise Refused(f"nvidia-smi could not name the machine's devices (exit {done.returncode}): {done.stderr.strip()}")
    return [dict(zip(("name", "driver", "compute_cap"), (f.strip() for f in line.split(",")), strict=True))
            for line in done.stdout.splitlines() if line.strip()]


def box_identity() -> str | None:
    """THE BOX THE ACTION RAN ON, as its machine names it: the uuids of every card its `nvidia-smi` lists, sorted and
    joined by `+` -- the machine's cards, never only the one its action holds (the desk's one worker lists them all), so
    two actions of one machine agree; a resumed box keeps its cards and a replaced one has others. None where no card is
    named (the tool absent, or an action told it sees no card). A record names its box by it, and the assembly of a
    session's rounds (`fsla_devtools.timing.rounds`) refuses rounds of more than one."""
    smi = shutil.which("nvidia-smi")
    if smi is None or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return None
    done = subprocess.run([smi, "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=120)
    if done.returncode:
        raise Refused(f"nvidia-smi could not name the machine's cards (exit {done.returncode}): {done.stderr.strip()}")
    uuids = sorted(line.strip() for line in done.stdout.splitlines() if line.strip())
    return "+".join(uuids) or None


def _read(runfiles: Path, path: str) -> dict:
    return json.loads((runfiles / path).read_text())


def _worker(pool: Pool, runfiles: Path, entry: dict, process: int = 0) -> EntryWorker:
    root = str(runfiles / entry["bundle"]["root"])
    return pool.worker({"python": interpreter(runfiles, entry["bundle"]["venv"]), "cwd": root, "pythonpath": root,
                        "instance": process})


def _portable(runfiles: Path) -> Callable[[str], str]:
    """A message with the runfiles' and the home's paths taken out: a record names no machine path."""
    home = str(Path.home())
    roots = sorted({str(runfiles) + "/", os.path.realpath(runfiles) + "/"}, key=len, reverse=True)

    def portable(text: str) -> str:
        for root in roots:
            text = text.replace(root, "")
        return text.replace(home + "/", "~/")

    return portable


def _members(entries: list[dict], runfiles: Path, pool: Pool, run: str, cells: dict, processes: int) -> list[Member]:
    """One member an entry and a cell, set up in each of its bundle's `processes` workers."""
    members = []
    for entry in entries:
        workers = [_worker(pool, runfiles, entry, process) for process in range(processes)]
        for cell_path in entry["cells"]:
            cell = cells.setdefault(cell_path, _read(runfiles, cell_path))
            i = len(members)
            members.append(Member(
                record={"id": f"m{i}", "owner": entry["owner"], "cell": cell["name"], "executor": entry["executor"]},
                workers=workers, draw=cell["draw"], bundle=os.path.realpath(runfiles / entry["bundle"]["root"]),
                ident=f"{run}:{i}",
                setup={"executor": entry["executor"], "cell": {k: cell[k] for k in ("name", "data", "params")},
                       "params": entry["params"], "binds": entry["binds"]}))
    return members


def _described(entry: dict, bundles: dict, cells: dict) -> dict:
    bundle = bundles[entry["owner"]]
    return {"owner": entry["owner"], "kind": entry["kind"], "executor": entry["executor"], "params": entry["params"],
            "binds": entry["binds"], "cells": [cells[c] for c in entry["cells"]],
            "bundle": {"digest": bundle["digest"], "environment": bundle["environment"]}}


def _nothing_set_up(name: str, records: list[dict]) -> Refused:
    first = next((r for r in records if r.get("error")), None)
    return Refused(f"no member of {name} timed, so nothing was measured; the first refusal, "
                   f"{first['owner']} on {first['cell']}:\n{first['error']}" if first else
                   f"{name} has no member: its entries take no cell")


def measure(manifest: dict, runfiles: Path, *, run: str, scratch: Path, read_devices=devices,
            read_box=box_identity) -> tuple[dict, dict, dict]:
    """What the manifest declares, measured: `(output, semantics, provenance)`, the output written into `scratch`
    (`session.json`; a memory pass's `memory.json`). A session, each member's calls spread over the
    `processes_per_bundle` processes of its bundle and pooled; or a memory pass (`memory`). Raises `Refused` for what
    fails the run. It takes no lock: the clock it runs at is the one its worker locked (`clock.locked`), or the card's
    own."""
    p = manifest
    if p.get("mode") == "memory":
        return memory(p, runfiles, run=run, scratch=scratch, read_devices=read_devices)
    first_round = p.get("first_round", 0)
    processes = p.get("processes_per_bundle", 1)
    check_shape(p["rounds"], p["reps"], p["warmup"], p["session"], processes)
    trace = list(p.get("trace", []))
    if trace not in ([], list(stopwatch.TRACES)):
        raise Refused(f"{p['session']} traces {trace}: a session traces nothing (`[]`) or its kernels (`[\"cuda\"]`)")
    entries = [_read(runfiles, path) for path in p["entries"]]
    reader = _read(runfiles, p["clock"]) if p.get("clock") else None
    bundles = {e["owner"]: _read(runfiles, e["bundle"]["manifest"]) for e in [*entries, *([reader] if reader else [])]}
    portable = _portable(runfiles)

    cfg = clock.locked()
    if cfg is None and p["claim"] == LOCKED:
        raise Refused(f"{p['session']} claims a locked clock and its worker locked none: its needs name "
                      "`gpu_clock_lock`, which its worker's entrypoint takes")
    if cfg is not None and reader is None:
        raise Refused(f"the clock is locked at {cfg['mhz']} MHz and {p['session']} names no clock reader to prove it")
    seed, pool, split, restarts, outcome = seed_of(run), Pool(), {}, [], {}
    began = time.perf_counter()
    try:
        facts = {"devices": read_devices()}
        box = read_box()

        def read_clock() -> float | None:
            if reader is None:
                return None
            return _worker(pool, runfiles, reader).ask({"op": "clock", "executor": reader["executor"]},
                                                       "the clock reader")["ghz"]

        cells: dict = {}
        members = _members(entries, runfiles, pool, run, cells, processes)
        before = read_clock()
        if not clock.within(before, cfg):
            raise Refused(f"CLOCK: the device reads {before} GHz before the session, off the lock at {cfg['ghz']} GHz")
        samples, instruments = interleave(members, rounds=p["rounds"], reps=p["reps"], warmup=p["warmup"], seed=seed,
                                          portable=portable, split=split, first_round=first_round,
                                          trace=bool(trace), stopping=p.get("stopping", "fixed"),
                                          pool=pool, restarts=restarts, outcome=outcome, protocol=stopwatch.protocol())
        after = read_clock()
    finally:
        split["start"] = pool.start_s()
        pool.close()
    split["wall"] = time.perf_counter() - began
    split["other"] = split["wall"] - sum(split.get(share, 0.0) for share in SPLIT if share != "other")
    records = [m.record for m in members]
    for m in records:
        m.update(outcome.get("members", {}).get(m["id"], {}))
    #: the rounds the session ran: its declared ones, or more where it stopped adaptively
    ran = outcome.get("rounds") or p["rounds"]
    sampling = {"min_calls": MIN_CALLS, "min_gpu_ms": MIN_TIME_S * 1000, "calls_instead_of_time": CALLS_INSTEAD_OF_TIME}
    session = {"session": p["session"], "run": run, "claim": p["claim"], "instrument": instruments[0] if instruments else None,
               "sampling": sampling,
               "rounds": ran, "reps": p["reps"], "stopping": p.get("stopping", "fixed"), "warmup": p["warmup"],
               "processes_per_bundle": processes,
               "first_round": first_round, "trace": trace, "exit": outcome.get("exit"),
               "seed": seed, "clock": {"declared": cfg["ghz"] if cfg else None, "locked": cfg is not None,
                                       "mhz": cfg["mhz"] if cfg else None, "before": before, "after": after},
               "split": {f"{share}_s": split.get(share, 0.0) for share in (*SPLIT, "wall")},
               "machine": facts, "box": box, "bundles": bundles, "members": records, "samples": samples,
               "restarts": restarts}
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "session.json").write_text(json.dumps(session, sort_keys=True))
    if not any(r.get("status") == "ok" for r in records):
        raise _nothing_set_up(p["session"], records)
    if not clock.within(after, cfg):
        raise Refused(f"CLOCK: the device reads {after} GHz after the session, off the lock at {cfg['ghz']} GHz")
    semantics = {"session": p["session"], "claim": p["claim"], "timer": stopwatch.protocol(), "rounds": p["rounds"],
                 "reps": p["reps"], "stopping": p.get("stopping", "fixed"), "sampling": sampling,
                 "warmup": p["warmup"], "processes_per_bundle": processes, "trace": trace,
                 "clock": LOCKED if cfg is not None else UNLOCKED, "clock_mhz": cfg["mhz"] if cfg else None,
                 "machine": facts, "entries": [_described(e, bundles, cells) for e in entries],
                 "clock_reader": _described(reader, bundles, cells) if reader else None}
    provenance = {"run": run, "box": box,
                  "checkouts": {owner: bundle["stamp"] for owner, bundle in sorted(bundles.items())}}
    return session, semantics, provenance


def memory(manifest: dict, runfiles: Path, *, run: str, scratch: Path, read_devices=devices) -> tuple[dict, dict, dict]:
    """Run each member and cell in a fresh worker, including after failed setup or capture."""
    from .memory import PROTOCOL

    p = manifest
    entries = [_read(runfiles, path) for path in p["entries"]]
    bundles = {e["owner"]: _read(runfiles, e["bundle"]["manifest"]) for e in entries}
    portable, cells, rows = _portable(runfiles), {}, []
    facts = {"devices": read_devices()}
    for entry in entries:
        for cell_path in entry["cells"]:
            cell = cells.setdefault(cell_path, _read(runfiles, cell_path))
            pool = Pool()
            try:
                worker = _worker(pool, runfiles, entry)
                reply = worker.ask({"op": "memory", "executor": entry["executor"], "params": entry["params"],
                                    "cell": {k: cell[k] for k in ("name", "data", "params")}, "calls": p["calls"]},
                                   f"{entry['owner']} on {cell['name']}")
            finally:
                pool.close()
            row = reply["memory"]
            if row.get("protocol") != PROTOCOL:
                raise Refused(f"{entry['owner']} does not implement {PROTOCOL}")
            for field in ("error", "graph_error", "teardown_error"):
                if field in row:
                    row[field] = portable(row[field])
            rows.append(dict(row, owner=entry["owner"], cell=cell["name"], executor=entry["executor"]))
    out = {"session": p["session"], "run": run, "protocol": PROTOCOL, "calls": p["calls"], "machine": facts,
           "bundles": bundles, "rows": rows}
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "memory.json").write_text(json.dumps(out, sort_keys=True))
    if not any(r["status"] == "ok" for r in rows):
        raise _nothing_set_up(p["session"], rows)
    semantics = {"session": p["session"], "mode": "memory", "protocol": PROTOCOL, "calls": p["calls"], "machine": facts,
                 "entries": [_described(e, bundles, cells) for e in entries]}
    provenance = {"run": run, "checkouts": {owner: bundle["stamp"] for owner, bundle in sorted(bundles.items())}}
    return out, semantics, provenance


def jit_environment(cc: str | None, python_include: str | None) -> None:
    """The graph's compiler (`CC`), the interpreter's headers (`CPATH`) and a JIT cache of its own (`TRITON_CACHE_DIR`) in
    the process's environment, which the entries' workers inherit: paths made absolute, as a worker runs in its bundle's
    directory."""
    if not (cc and python_include):
        raise Refused("a session that JITs is handed both the compiler (`--cc`) and the headers (`--python-include`)")
    os.environ.update(CC=str(Path(cc).absolute()), CPATH=str(Path(python_include).absolute()),
                      TRITON_CACHE_DIR=tempfile.mkdtemp(prefix="triton-cache-"))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_devtools.timing.session")
    ap.add_argument("--runfiles", required=True, help="the session program's runfiles directory")
    ap.add_argument("--manifest", required=True, help="the session's manifest, by its path in the runfiles")
    ap.add_argument("--action", metavar="DIR", required=True, help="the device action's output: the output and its "
                    "sample directory are written into DIR, which the target's store step stores")
    ap.add_argument("--cc", help="the compiler the entries' JIT is handed (`CC`)")
    ap.add_argument("--python-include", help="the directory of the interpreter's headers the JIT compiles against (`CPATH`)")
    a = ap.parse_args(argv)
    if a.cc or a.python_include:
        jit_environment(a.cc, a.python_include)
    runfiles = Path(a.runfiles).absolute()
    manifest = _read(runfiles, a.manifest)
    run = run_id()
    name = "memory.json" if manifest.get("mode") == "memory" else "session.json"
    scratch = Path(a.action)
    try:
        out, semantics, provenance = measure(manifest, runfiles, run=run, scratch=scratch)
    except RuntimeError as ex:  #: a refusal, or a worker lost (`pool.EntryWorker.ask`)
        kept = scratch / name
        print(f"SESSION FAILED: {ex}" + (f"\nits samples are kept in {kept} and stored by nothing" if kept.exists() else ""),
              file=sys.stderr)
        return 1
    if "rows" in out:
        keys = ("owner", "cell", "status", "error", "graph_status", "graph_error")
        statuses = [{k: r.get(k) for k in keys} for r in out["rows"]]
        for r in out["rows"]:
            print(f"{r['owner']} on {r['cell']}: " + (f"peak {r['peak_allocated_bytes']} bytes" if r["status"] == "ok"
                                                      else f"failed -- {r['error'].splitlines()[-1]}"))
        summary = {"rows": statuses}
    else:
        statuses = [{k: m.get(k) for k in ("id", "owner", "cell", "status", "error")} for m in out["members"]]
        for m in statuses:
            print(f"{m['id']} {m['owner']} on {m['cell']}: {m['status']}" + (f" -- {m['error'].splitlines()[-1]}"
                                                                             if m.get("error") else ""))
        for r in out.get("restarts", []):
            print(f"process {r['process']} restarted (generation {r['generation']}) after {r['owner']} on {r['cell']} left it "
                  f"unusable, in its {r['phase']}" + (f" in round {r['round']}" if r["round"] is not None else ""))
        for m in out["members"]:
            if m.get("leak"):
                print(f"{m['id']} leaks: its allocator footprint grew {m['leak']['bytes_per_round']:.0f} bytes a round")
            if m.get("pooled", {}).get("spread_ms") is not None:
                print(f"{m['id']} pooled {m['pooled']['gpu_ms']:.6g} ms over {out['processes_per_bundle']} processes, "
                      f"spread {m['pooled']['spread_ms']:.6g} ms")
        mhz = out["clock"]["mhz"]
        ran_at = f"locked at {mhz} MHz" if mhz else "the card's own"
        print(f"{len(out['samples'])} samples, seed {out['seed']}, clock {ran_at}"
              f" ({out['clock']['before']} -> {out['clock']['after']} GHz)")
        print("split: " + ", ".join(f"{share} {seconds:.1f} s" for share, seconds in out["split"].items()))
        summary = {"members": statuses, "samples": len(out["samples"]), "split": out["split"]}
    from fsla_devtools.results.store_step import write_sample

    #: the host it ran on is the platform's, never the machine that stores it
    write_sample(scratch, label=manifest["label"], semantics=semantics, output=name, run=run, timing=True,
                 provenance={"host": platform.node(), **provenance}, extra={"summary": summary})
    print(f"measured on the platform: {manifest['label']} run {run}; its sample is stored only by a store target")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


__all__ = ["LOCKED", "SPLIT", "UNLOCKED", "WARMUP_FLOOR", "Member", "Refused", "check_shape", "devices", "interleave",
           "measure", "memory", "pooled", "run_id", "seed_of"]
