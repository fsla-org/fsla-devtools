"""THE ENTRY WORKER: an entry's timed callables, set up, called and reset for one configuration
(`fsla_devtools.timing.session`), and each alone for its memory pass.

    python -m fsla_devtools.timing.entry_worker

The protocol is JSON lines on the process's original stdout; what an executor prints goes to stderr.

    {"op": "ping"}                                        ->  {"pong": true}
    {"op": "setup", "id", "executor", "cell", "params", "binds"}
                                     ->  {"ready": {"built", "instrument", "protocol", "draw", "loaded", "warm"}}
                                         | {"failed": WHY[, "poisoned": WHY]}
    {"op": "call", "id", "learn", "trace"}
                                     ->  {"gpu_ms", "reset_s", "sm_ghz", "sm_default_ghz", "after_s", "state", "unrestored",
                                          "memory", "checks_s"[, "traced_ms", "kernels"]} | {"failed": WHY[, "poisoned": WHY]}
    {"op": "inputs", "ids"}                               ->  {"changed": {ID: [TENSOR, ...]}}
    {"op": "memory", "executor", "cell", "params", "calls"} ->  {"memory": {...}} | {"failed": WHY}
    {"op": "clock", "executor"}                           ->  {"ghz": GHZ | null}
    {"op": "reps", "executor", "cell", "params", "binds", "reps", "warmup", "flush", "probe_launch", "out"}
                                     ->  {"conditions": {...}} | {"failed": WHY}  (fsla_devtools.timing.reps)
    {"op": "exit"}

A request's `env` holds variables set for that request alone (the lock-held markers). `ping` answers once the worker
is up (the session's `start` share). A `setup` builds the entry's timed call by the stopwatch (`stopwatch.Replay`: its
eager warm-up calls, then its capture into a CUDA graph; a call that cannot be captured fails the set-up, named) and
replies what the eager calls did to the process (`warm`, below) and the timing protocol this worker times under
(`protocol`: its stopwatch's version and cache policy, and the instrument its set-up timed with), which the session checks
against its own. `call` runs the entry's reset, untimed, only where a call
of it has run since its set-up -- a reset restores what a call changed, and the first call sees the set-up itself -- then
one timed replay, and replies the reset's seconds beside the replay's GPU milliseconds; asked to `trace` (a traced
session's timed call), it then resets again and replays once more under activity tracing, outside the timed window
(`traced_ms`, that replay's span, and `kernels`, its kernels' windows in it), its reset's seconds in `reset_s`. `draw`
is the digest of the cell code this worker draws with (`fsla_devtools.cells.draw_digest`); `loaded` is the file each
module of `binds` was imported from, after the set-up, for the session to check it is the entry's bundle's. A setup
that raises is the entry's failure; any other exception replies {"error": ...}.

THE MEMBERS KEPT APART (`isolation.py`; docs/specs/measurement/timing.md#isolation), every check outside the stopwatch's
window, its seconds the reply's `checks_s`: a set-up, reset or call that raises is followed by the device check
(`isolation.unusable`), and a context it left unusable is named (`poisoned`) so the session can terminate that worker.
Around each call: the allocator's footprint before its reset and
after it (`memory`, the two deltas, allocated and reserved), and the process-wide settings just before it and just after
(`state`, each one the call moved), each moved one written back at once (`unrestored`, those that could not be); `after_s` is
the stopwatch's drain. Only an eager warm-up launch may grow the CUDA stack. The ready reply's `warm` records each
increase and the frozen limit alongside the per-call drains. Resets, capture and replays must preserve that limit.
A set-up digests the member's inputs (`isolation.Inputs`); a call asked to
`learn` (a warm-up call) digests them around its reset and its call, and what those wrote is left out of the check;
`inputs` names, for each member asked, the inputs that moved since its set-up.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
import traceback
from contextlib import ExitStack
from dataclasses import dataclass

from ..cells import draw_digest
from . import isolation, stopwatch


def load(ref: str):
    """An executor by its `module:function`."""
    module, _, name = ref.partition(":")
    if not module or not name:
        raise ValueError(f"expected module:function, got {ref!r}")
    return getattr(importlib.import_module(module), name)


def _loaded(binds) -> dict[str, str]:
    """Where each bound module was loaded from, as this process imported it: its directory resolved, the file itself
    not (a bundle's runfiles are real directories of links into the trees that made them, and the check is that the
    import went through the bundle)."""
    out = {}
    for name in binds:
        path = importlib.import_module(name).__file__
        out[name] = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
    return out


def _cell(record):
    from ..cells import build

    return build(record)


def _release() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _timer(timed, around, before_capture):
    """The timed call and its instrument's name, from the entry's launch and reset by the stopwatch (`around` each of its
    eager warm-up calls): the one way an entry is timed."""
    from . import stopwatch

    return stopwatch.stopwatch(timed.launch, timed.reset, around, before_capture=before_capture)


class Moved(Exception):
    """A worker changed a guarded setting outside its allowed initialization phase."""

    def __init__(self, state: list[dict], unrestored: list[str]):
        super().__init__("its call changed process-wide state: " + "; ".join(
            f"{c['setting']} {c['before']} -> {c['after']}" for c in state))
        self.unrestored = unrestored


_STACK = "cuda limit stack_size"


def _stable(baseline, snapshot=None):
    """Check at the boundary, never inside a capture or its timed interval."""
    current = isolation.snapshot() if snapshot is None else snapshot
    state = isolation.changed(baseline, current)
    if _STACK in baseline and _STACK not in current:
        raise RuntimeError("CUDA stack limit became unreadable")
    if state:
        raise Moved(state, isolation.restore(baseline, [s["setting"] for s in state]))
    return current


def _warm_reads():
    """Only eager launches may grow the per-thread CUDA stack. Resets must preserve the preceding limit."""
    baseline = isolation.snapshot()
    warm = {"after_s": [], "stack_growth": [], "stack_bytes": baseline.get(_STACK)}
    calls = 0

    def around(launch) -> None:
        nonlocal calls
        calls += 1
        before = _stable(baseline)
        launch()
        after = isolation.snapshot()
        if _STACK in before and _STACK in after and after[_STACK] > before[_STACK]:
            warm["stack_growth"].append({"call": calls, "before": before[_STACK], "after": after[_STACK]})
            warm["stack_bytes"] = baseline[_STACK] = after[_STACK]
            before[_STACK] = after[_STACK]
        _stable(before, after)
        after_s = isolation.late()
        if after_s is not None:
            warm["after_s"].append(after_s)

    return warm, around, baseline


def _failed() -> dict:
    """A member's failure, with the device check after it: `poisoned` names why the context is unusable, where it is."""
    reply = {"failed": traceback.format_exc()[-3000:]}
    why = isolation.unusable()
    if why:
        reply["poisoned"] = why
    return reply


@dataclass
class _Member:
    """The resources registered and removed together in one worker."""

    timed: object
    call: object
    inputs: isolation.Inputs
    baseline: dict
    called: bool = False


def _call(member: _Member, learn: bool, trace: bool = False) -> dict:
    """One call of a member, its reset before it where a call has run since its set-up, and the checks around both; where
    asked to `trace`, the breakdown's replay after them (its own reset before it)."""
    timed, call, inputs = member.timed, member.call, member.inputs
    checks = 0.0
    began = time.perf_counter()
    before = isolation.footprint()
    digested = inputs.digests() if learn and inputs.storages else None
    checks += time.perf_counter() - began
    reset_s = 0.0
    if timed.reset and member.called:
        began = time.perf_counter()
        timed.reset()
        reset_s = time.perf_counter() - began
    member.called = True
    began = time.perf_counter()
    if digested is not None:
        reset_digests = inputs.digests()
        inputs.written |= inputs.moved(digested, reset_digests)
    settings = _stable(member.baseline)
    checks += time.perf_counter() - began
    took = call()
    began = time.perf_counter()
    _stable(settings)
    if digested is not None:
        inputs.written |= inputs.moved(reset_digests, inputs.digests())
    after = isolation.footprint()
    memory = None if before is None or after is None else [after[0] - before[0], after[1] - before[1]]
    checks += time.perf_counter() - began
    #: the SM clock the call ran at (the stopwatch's stamps), and the card's default it is judged against
    ghz, default_ghz = took[1] if len(took) > 1 else (None, None)
    reply = {"gpu_ms": float(took[0]), "reset_s": reset_s, "sm_ghz": ghz, "sm_default_ghz": default_ghz,
             "after_s": took[2] if len(took) > 2 else None, "state": [], "unrestored": [], "memory": memory,
             "checks_s": checks}
    if trace:
        if timed.reset:
            began = time.perf_counter()
            timed.reset()
            reply["reset_s"] += time.perf_counter() - began
        _stable(member.baseline)
        traced_ms, ran = call.traced()
        _stable(member.baseline)
        reply.update(traced_ms=float(traced_ms), kernels=[list(k) for k in ran])
    return reply


def _setup(request, resources: ExitStack) -> tuple[_Member, dict]:
    """Publish a member only after capture and input checks have succeeded."""
    executor = load(request["executor"])
    # The one live configuration spans setup, calls, trace and input checks across requests.
    resources.enter_context(stopwatch.configuration_stream())
    timed = executor(_cell(request["cell"]), request["params"])
    warm, around, baseline = _warm_reads()
    call, instrument = _timer(timed, around, lambda: _stable(baseline))
    _stable(baseline)
    #: return the build's temporary blocks to the device before digesting the live inputs
    _release()
    tracked = isolation.Inputs(timed)
    ready = {"built": timed.built, "instrument": instrument,
             "protocol": {**stopwatch.protocol(), "instrument": instrument},
             "draw": draw_digest(), "loaded": _loaded(request.get("binds", ())), "warm": warm}
    return _Member(timed, call, tracked, baseline), {"ready": ready}


def serve() -> None:
    replies = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    with ExitStack() as resources:
        _serve(replies, resources)


def _serve(replies, resources: ExitStack) -> None:
    live = None
    for line in sys.stdin:
        request = json.loads(line)
        op = request["op"]
        if op == "exit":
            return
        saved = {name: os.environ.get(name) for name in request.get("env", {})}
        os.environ.update(request.get("env", {}))
        try:
            if op == "ping":
                reply = {"pong": True}
            elif op == "setup":
                if live is not None:
                    raise RuntimeError("a timing worker can own only one configuration")
                try:
                    live, reply = _setup(request, resources)
                except Moved as moved:
                    reply = {"failed": str(moved)}
                    if moved.unrestored:
                        reply["poisoned"] = ("settings its call changed could not be written back: " +
                                             ", ".join(moved.unrestored))
                except Exception:  # noqa: BLE001 -- the entry's domain failure
                    reply = _failed()
                if "failed" in reply:
                    if "poisoned" not in reply:
                        # The traceback and any failed fixture have left scope.
                        _release()
                    resources.close()
            elif op == "call":
                try:
                    reply = _call(live, request.get("learn", False), request.get("trace", False))
                except Moved as moved:
                    reply = {"failed": str(moved), "poisoned": bool(moved.unrestored)}
                except Exception:  # noqa: BLE001 -- the entry's domain failure: this entry stops, the session goes on
                    reply = _failed()
            elif op == "inputs":
                began = time.perf_counter()
                changed = {request["id"]: live.inputs.changed()}
                reply = {"changed": {ident: names for ident, names in changed.items() if names},
                         "checks_s": time.perf_counter() - began}
            elif op == "memory":
                from .memory import measure

                def build(data=request):
                    return load(data["executor"])(_cell(data["cell"]), data["params"])

                reply = {"memory": measure(build, request["calls"])}
            elif op == "reps":
                from .reps import run_reps

                try:
                    timed = load(request["executor"])(_cell(request["cell"]), request["params"])
                    _release()
                    reply = {"conditions": run_reps(timed, request["reps"], request["warmup"], request["flush"],
                                                    request["out"], request.get("probe_launch", False))}
                except Exception:  # noqa: BLE001 -- the entry's domain failure
                    reply = {"failed": traceback.format_exc()[-3000:]}
                finally:
                    timed = None
                    _release()
            elif op == "clock":
                reply = {"ghz": load(request["executor"])()}
            else:
                raise ValueError(f"unknown op {op!r}")
        except Exception:  # noqa: BLE001 -- the timing system names the entry and fails the session
            reply = {"error": traceback.format_exc()[-3000:]}
        finally:
            for name, value in saved.items():
                os.environ.pop(name, None) if value is None else os.environ.__setitem__(name, value)
        replies.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    serve()
