"""Independent GPU replay timing and memory passes.

A timing action walks a seeded order of configurations and reverses it on alternate passes.
Each (entry, cell, pass) owns a fresh worker, warmup, adaptive budget and sample history.
Its process exits before any other configuration starts. Preserve the worker measurements
and summarize each complete member by the median of its worker medians.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from pathlib import Path

from ..locks import clock
from ..results.store import run_id
from . import interpreter, sm_clock, stopwatch
from .pool import EntryWorker
from .stopwatch import WARMUP_FLOOR, busy

#: THE STOPPING CRITERION, adapted from NVBench's `stdrel`. After the declared rounds, every live member needs
#: MIN_CALLS accepted calls and either MIN_TIME_S measured or CALLS_INSTEAD_OF_TIME accepted calls. Its relative
#: standard deviation must be at most MAX_NOISE or stable over STABLE_WINDOW rounds. The wall budget is TIMEOUT_S
#: per worker. Split actions keep their fixed rounds.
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


INDEPENDENT = "independent/v1"
SPLIT = ("start", "cell", "warmup", "timed", "reset", "checks", "other")


def schedule(ids: list[str], processes: int, seed: int) -> list[tuple[str, int]]:
    """Shuffle a pass once, then reverse the order on the next pass to balance drift."""
    order = random.Random(seed).sample(ids, len(ids))
    return [(ident, process) for process in range(processes) for ident in order[::1 if process % 2 == 0 else -1]]


class _Failure(Exception):
    """An entry failure. Retain its diagnostics and continue with the next fresh process."""


def _check_growth(record: dict, growth: list[int]) -> None:
    fp = record.setdefault("footprint", {"allocated": [], "reserved": []})
    for key, delta in zip(("allocated", "reserved"), growth, strict=True):
        fp[key].append((fp[key][-1] if fp[key] else 0) + delta)
    totals = [0, *fp["allocated"]]
    steps = [b - a for a, b in zip(totals, totals[1:], strict=False)][-LEAK_ROUNDS:]
    if len(steps) == LEAK_ROUNDS and all(step > 0 for step in steps):
        per = (totals[-1] - totals[-1 - LEAK_ROUNDS]) / LEAK_ROUNDS
        record["leak"] = {"bytes_per_round": per, "bytes": totals[-1], "rounds": len(fp["allocated"])}
        if totals[-1] > LEAK_BOUND_BYTES:
            raise _Failure(f"its allocator footprint grows {per:.0f} bytes a round: {totals[-1]} bytes over its "
                           f"{len(fp['allocated'])} rounds, past the bound of {LEAK_BOUND_BYTES} bytes")


def _time_one(worker: EntryWorker, manifest: dict, entry: dict, cell: dict, root: str, run: str, member: dict,
              record: dict, samples: list[dict], split: dict, portable: Callable[[str], str]) -> None:
    """One configuration, from setup through its final accepted round, in its own process."""
    ident, process = member["id"], record["process"]
    handle = f"{run}:{ident}:{process}"
    first = manifest.get("first_round", 0)
    stopping = manifest.get("stopping", "fixed")
    trace = bool(manifest.get("trace"))
    late, consecutive, recovery = 0, 0, RECOVERY_S
    history = _History()

    def ask(op: str, phase: str, **kwargs) -> dict:
        began = time.perf_counter()
        answer = worker.ask({"op": op, "id": handle, "env": {}, **kwargs}, phase)
        elapsed = time.perf_counter() - began
        reset, checks = answer.get("reset_s", 0.0), answer.get("checks_s", 0.0)
        split["reset"] += reset
        split["checks"] += checks
        split[phase] += elapsed - reset - checks
        if "failed" in answer:
            worker.poisoned = bool(answer.get("poisoned"))
            raise _Failure(portable(answer["failed"]))
        if answer.get("state"):
            worker.poisoned = bool(answer.get("unrestored"))
            changes = "; ".join(f"{c['setting']} {c['before']} -> {c['after']}" for c in answer["state"])
            raise _Failure(f"its call changed process-wide state: {changes}")
        return answer

    def check_stream(seconds: float | None) -> None:
        nonlocal late
        late = late + 1 if seconds is not None and seconds > LATE_S else 0
        if late >= LATE_CALLS:
            raise _Failure(f"work running after its call returned: the device ran {seconds * 1e3:.3f} ms past the call's end "
                           f"on {late} calls in a row, outside the call's capture")

    ready = ask("setup", "cell", executor=entry["executor"], params=entry["params"], binds=entry["binds"],
                cell={k: cell[k] for k in ("name", "data", "params")})["ready"]
    if ready.get("protocol") != stopwatch.protocol():
        raise Refused(f"{ident} worker times under {ready.get('protocol')}, expected {stopwatch.protocol()}: "
                      "one session, one timing protocol")
    record.update(built=ready["built"], instrument=ready["instrument"], warm=ready.get("warm", {}))
    if ready["draw"] != cell["draw"]:
        raise _Failure("the entry's worker draws cells with other code than its cell's description names")
    loaded = ready.get("loaded", {})
    outside = [f"{k} from {portable(v)}" for k, v in loaded.items() if not v.startswith(root.rstrip("/") + "/")]
    if outside:
        raise _Failure("loaded from outside the entry's bundle: " + ", ".join(outside))
    if loaded:
        record["loaded"] = {k: os.path.relpath(v, root) for k, v in loaded.items()}
    for seconds in (ready.get("warm") or {}).get("after_s", []):
        check_stream(seconds)
    late = 0
    for _ in range(manifest["warmup"]):
        check_stream(ask("call", "warmup", learn=True, trace=False).get("after_s"))

    began = time.perf_counter()
    rnd = first
    while True:
        accepted, growth = [], [0, 0]
        for rep in range(manifest["reps"]):
            reply = ask("call", "timed", learn=False, trace=trace)
            check_stream(reply.get("after_s"))
            if reply.get("memory") is not None:
                growth[0] += reply["memory"][0]
                growth[1] += reply["memory"][1]
            ghz = reply.get("sm_ghz")
            if sm_clock.throttled(ghz, reply.get("sm_default_ghz")):
                record["throttled"] += 1
                consecutive += 1
                if consecutive > 2:
                    recovery = min(recovery * 1.5, RECOVERY_MAX_S)
                time.sleep(recovery)
                continue
            consecutive = 0
            sample = {"member": ident, "round": rnd, "rep": rep, "process": process,
                      "gpu_ms": reply["gpu_ms"], "sm_ghz": ghz}
            if trace:
                sample.update(traced_ms=reply["traced_ms"], kernels=reply["kernels"])
            samples.append(sample)
            accepted.append(sample["gpu_ms"])
        moved = ask("inputs", "checks", ids=[handle]).get("changed", {}).get(handle)
        if moved:
            raise _Failure(f"its inputs changed in round {rnd}: " + "; ".join(moved))
        _check_growth(record, growth)
        history.add_round(accepted)
        rnd += 1
        if rnd - first < manifest["rounds"]:
            continue
        elapsed = time.perf_counter() - began
        converged = history.settled()
        if stopping == "fixed" or converged or elapsed >= TIMEOUT_S:
            break
    record.update(rounds=rnd - first, calls=len(history.times), accepted_gpu_ms=sum(history.times), settled=converged,
                  elapsed_s=elapsed, exit="fixed" if stopping == "fixed" else "settled" if converged else "timeout")
    if not history.times:
        raise _Failure(f"no accepted sample: every call was discarded (throttled {record['throttled']} times)")
    record.update(status="ok", gpu_ms=statistics.median(history.times), **_spread(history.times))


def _same_number(actual, expected) -> bool:
    if expected is None:
        return actual is None
    return type(actual) in (int, float) and math.isfinite(actual) and abs(actual - expected) <= 4 * math.ulp(expected)


def check_independent(member: dict, output: dict) -> dict:
    """Reconstruct each adaptive worker before aggregating. Never infer one process's coverage from its peer."""
    if output["protocol"] != INDEPENDENT:
        raise ValueError("invalid timing protocol")
    count = output["processes_per_member"]
    workers = member.get("workers")
    if not isinstance(workers, list) or len(workers) != count:
        raise ValueError("missing process evidence")
    samples = [s for s in output["samples"] if s["member"] == member["id"]]
    attempts, minimum, total = output["reps"], True, 0
    summaries = []
    for process, w in enumerate(workers):
        if w.get("status") != "ok" or w.get("process") != process or w.get("built") != member["built"]:
            raise ValueError("worker plan mismatch")
        if w.get("instrument") != output["instrument"] or member.get("instrument") != output["instrument"]:
            raise ValueError("wrong instrument")
        rounds, rejected = w.get("rounds"), w.get("throttled")
        if (type(rounds) is not int or rounds < 1 or type(rejected) is not int or rejected < 0
                or type(w.get("elapsed_s")) not in (float, int) or not math.isfinite(w["elapsed_s"]) or w["elapsed_s"] < 0):
            raise ValueError("invalid worker budget")
        mine = [s for s in samples if s["process"] == process]
        previous = (-1, -1)
        for s in mine:
            r, j = s["round"], s["rep"]
            if (type(s["process"]) is not int or type(r) is not int or type(j) is not int
                    or not 0 <= r < rounds or not 0 <= j < attempts or (r, j) <= previous
                    or any(type(s.get(k)) not in (int, float) or not 0 < s[k] < math.inf for k in ("gpu_ms", "sm_ghz"))):
                raise ValueError("invalid samples")
            previous = (r, j)
        if not mine or w.get("calls") != len(mine) or len(mine) + rejected != rounds * attempts:
            raise ValueError("incomplete samples")
        times = [s["gpu_ms"] for s in mine]
        history = noise_history(mine)
        stats = _spread(times)
        if (not _same_number(w.get("accepted_gpu_ms"), sum(times)) or w.get("gpu_ms") != statistics.median(times)
                or any(not _same_number(w.get(k), value) for k, value in stats.items())):
            raise ValueError("inconsistent samples")
        converged = settled(times, history)
        if (w.get("settled") is not converged or w.get("exit") != ("settled" if converged else "timeout")
                or (not converged and w["elapsed_s"] < TIMEOUT_S)):
            raise ValueError("inconsistent stopping outcome")
        total += len(mine)
        minimum &= enough(times)
        summaries.append({k: v for k, v in w.items() if k not in ("built", "loaded", "footprint")})
    if (total != len(samples) or member.get("calls") != total
            or member.get("throttled") != sum(w["throttled"] for w in workers)
            or member.get("settled") is not all(w["settled"] for w in workers)
            or not _same_number(member.get("accepted_gpu_ms"), sum(w["accepted_gpu_ms"] for w in workers))):
        raise ValueError("inconsistent worker totals")
    actual = independent_stats(samples, count)
    recorded = member["pooled"]
    for k, v in actual.items():
        equal = _same_number(recorded.get(k), v) if isinstance(v, float) else recorded.get(k) == v
        if not equal:
            raise ValueError("inconsistent process summary")
    return {"workers": summaries, "minimum": minimum, "pooled": recorded}


def _finish(member: dict, samples: list[dict]) -> None:
    workers = member["workers"]
    member.update(cell_s=sum(w["split"]["cell_s"] for w in workers),
                  reset_s=sum(w["split"]["reset_s"] for w in workers),
                  throttled=sum(w["throttled"] for w in workers))
    for w in workers:
        if "leak" in w:
            member["leak"] = w["leak"]
        if w["status"] != "ok":
            member.update(status="failed", error=f"in process {w['process']} of {len(workers)}: {w['error']}")
            return
    base = workers[0]
    if any(w["built"] != base["built"] or w["instrument"] != base["instrument"] for w in workers[1:]):
        member.update(status="failed", error="workers realized different builds")
        return
    if "loaded" in base:
        member["loaded"] = base["loaded"]
    member.update(status="ok", built=base["built"], instrument=base["instrument"],
                  pooled=independent_stats(samples, len(workers)), settled=all(w["settled"] for w in workers),
                  accepted_gpu_ms=sum(w["accepted_gpu_ms"] for w in workers), calls=len(samples))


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


def enough(times: list[float]) -> bool:
    return len(times) >= MIN_CALLS and (sum(times) >= MIN_TIME_S * 1000 or len(times) >= CALLS_INSTEAD_OF_TIME)


def settled(times: list[float], history: list[float]) -> bool:
    """Only accepted calls count. Require low noise or a stable noise estimate."""
    if not enough(times):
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


def independent_stats(samples: list[dict], processes: int) -> dict:
    """Weight worker medians equally. Report dispersion and clock over individual accepted calls."""
    by = [[s["gpu_ms"] for s in samples if s["process"] == process] for process in range(processes)]
    medians = [statistics.median(ms) for ms in by if ms]
    gpu = [s["gpu_ms"] for s in samples]
    if not processes or len(medians) != processes or sum(map(len, by)) != len(samples):
        raise ValueError("missing process evidence")
    device = _spread(gpu)
    clocks = [s["sm_ghz"] for s in samples if s.get("sm_ghz") is not None]
    #: beside the median (the headline, Blake 2026-12-06): the mean, the noise and the IQR, and the SM clock
    return {"gpu_ms": statistics.median(medians), "processes": medians, "calls": [len(ms) for ms in by],
            "spread_ms": max(medians) - min(medians) if len(medians) > 1 else None,
            "gpu_mean_ms": device["mean"], "gpu_noise": device["noise"], "gpu_iqr_ms": device["iqr"],
            "sm_ghz": statistics.median(clocks) if clocks else None, "breakdown": breakdown(samples)}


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
    if warmup < WARMUP_FLOOR or reps < 1 or reps % 2 == 0 or rounds < 1 or processes < 1:
        raise ValueError(f"{what}: warmup at least {WARMUP_FLOOR}, odd reps, a round and a process per member, got "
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


def _worker(runfiles: Path, entry: dict) -> EntryWorker:
    root = str(runfiles / entry["bundle"]["root"])
    return EntryWorker({"python": interpreter(runfiles, entry["bundle"]["venv"]), "cwd": root, "pythonpath": root})


def _portable(runfiles: Path) -> Callable[[str], str]:
    """A message with the runfiles' and the home's paths taken out: a record names no machine path."""
    home = str(Path.home())
    roots = sorted({str(runfiles) + "/", os.path.realpath(runfiles) + "/"}, key=len, reverse=True)

    def portable(text: str) -> str:
        for root in roots:
            text = text.replace(root, "")
        return text.replace(home + "/", "~/")

    return portable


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
    (`session.json`; a memory pass's `memory.json`). Each worker owns its configuration until exit. Raises `Refused` for what
    fails the run. It takes no lock: the clock it runs at is the one its worker locked (`clock.locked`), or the card's
    own."""
    p = manifest
    if p.get("mode") == "memory":
        return memory(p, runfiles, run=run, scratch=scratch, read_devices=read_devices)
    first_round = p.get("first_round", 0)
    processes = p["processes_per_member"]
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
    seed = seed_of(run)
    began = time.perf_counter()
    facts, box = {"devices": read_devices()}, read_box()
    split = dict.fromkeys(SPLIT, 0.0)

    def read_clock() -> float | None:
        if reader is None:
            return None
        with _worker(runfiles, reader) as worker:
            return worker.ask({"op": "clock", "executor": reader["executor"]}, "the clock reader")["ghz"]

    before = read_clock()
    if not clock.within(before, cfg):
        raise Refused(f"CLOCK: the device reads {before} GHz before the session, off the lock at {cfg['ghz']} GHz")
    if p.get("stopping", "fixed") not in STOPPING:
        raise Refused(f"unknown stopping rule: {p['stopping']}")
    cells, jobs, records, samples = {}, {}, [], []
    for entry in entries:
        for path in entry["cells"]:
            cell = cells.setdefault(path, _read(runfiles, path))
            ident = f"m{len(records)}"
            member = {"id": ident, "owner": entry["owner"], "cell": cell["name"], "executor": entry["executor"],
                      "workers": []}
            records.append(member)
            jobs[ident] = member, entry, cell
    order = schedule(list(jobs), processes, seed)
    for index, (ident, process) in enumerate(order):
        member, entry, cell = jobs[ident]
        record = {"process": process, "index": index, "throttled": 0}
        member["workers"].append(record)
        shares = dict.fromkeys(SPLIT, 0.0)
        start = time.perf_counter()
        root = os.path.realpath(runfiles / entry["bundle"]["root"])
        with _worker(runfiles, entry) as worker:
            shares["start"] = worker.start_s
            try:
                _time_one(worker, p, entry, cell, root, run, member, record, samples, shares, portable)
            except _Failure as failure:
                record.update(status="failed", error=str(failure))
        wall = time.perf_counter() - start
        shares["other"] = wall - sum(shares.values())
        record["split"] = {f"{k}_s": v for k, v in shares.items()} | {"wall_s": wall}
        for k in shares:
            split[k] += shares[k]
    for member in records:
        _finish(member, [s for s in samples if s["member"] == member["id"]])
    after = read_clock()
    split["wall"] = time.perf_counter() - began
    split["other"] += split["wall"] - sum(split[k] for k in SPLIT)
    workers = [w for m in records for w in m["workers"]]
    ran = max((w.get("rounds", 0) for w in workers), default=0)
    exits = {w.get("exit") for w in workers if w["status"] == "ok"}
    outcome = "timeout" if "timeout" in exits else next(iter(exits), None)
    sampling = {"min_calls": MIN_CALLS, "min_gpu_ms": MIN_TIME_S * 1000, "calls_instead_of_time": CALLS_INSTEAD_OF_TIME}
    session = {"session": p["session"], "run": run, "claim": p["claim"], "instrument": stopwatch.protocol()["instrument"],
               "sampling": sampling,
               "rounds": ran, "reps": p["reps"], "stopping": p.get("stopping", "fixed"), "warmup": p["warmup"],
               "processes_per_member": processes,
               "first_round": first_round, "trace": trace, "exit": outcome,
               "seed": seed, "clock": {"declared": cfg["ghz"] if cfg else None, "locked": cfg is not None,
                                       "mhz": cfg["mhz"] if cfg else None, "before": before, "after": after},
               "split": {f"{share}_s": split.get(share, 0.0) for share in (*SPLIT, "wall")},
               "machine": facts, "box": box, "bundles": bundles, "members": records, "samples": samples,
               "protocol": INDEPENDENT}
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "session.json").write_text(json.dumps(session, sort_keys=True))
    if not any(r.get("status") == "ok" for r in records):
        raise _nothing_set_up(p["session"], records)
    if not clock.within(after, cfg):
        raise Refused(f"CLOCK: the device reads {after} GHz after the session, off the lock at {cfg['ghz']} GHz")
    semantics = {"session": p["session"], "claim": p["claim"], "protocol": INDEPENDENT,
                 "timer": stopwatch.protocol(), "rounds": p["rounds"],
                 "reps": p["reps"], "stopping": p.get("stopping", "fixed"), "sampling": sampling,
                 "warmup": p["warmup"], "processes_per_member": processes, "trace": trace,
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
            with _worker(runfiles, entry) as worker:
                reply = worker.ask({"op": "memory", "executor": entry["executor"], "params": entry["params"],
                                    "cell": {k: cell[k] for k in ("name", "data", "params")}, "calls": p["calls"]},
                                   f"{entry['owner']} on {cell['name']}")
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
        for m in out["members"]:
            if m.get("leak"):
                print(f"{m['id']} leaks: its allocator footprint grew {m['leak']['bytes_per_round']:.0f} bytes a round")
            if m.get("pooled", {}).get("spread_ms") is not None:
                print(f"{m['id']} pooled {m['pooled']['gpu_ms']:.6g} ms over {out['processes_per_member']} processes, "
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


__all__ = ["LOCKED", "SPLIT", "UNLOCKED", "WARMUP_FLOOR", "INDEPENDENT", "Refused", "check_shape", "devices",
           "check_independent", "independent_stats", "measure", "memory", "run_id", "seed_of"]
