"""A COMPARISON'S BATCH AND ITS ARMS' VERDICTS: a group of a pair's arms run in one action, one result file an arm, and
each arm's test judging its own.

    python -m fsla_devtools.compare.batch run --files LIST --manifest FILE [--device] [--cc CC] [--python-include DIR]
    python -m fsla_devtools.compare.batch verdict --runfiles DIR --spec FILE

`bazel/private/build/comparison.bzl`'s batch runs `run`: the arms' files laid out as a device test's runfiles hold them
(the main repository's copied into the tree the arms run in, another repository's linked beside it), the environment a
device test of the same attributes sees (tier.bzl), then ONE PROCESS (`arms`) that imports the pair -- the environment and
the subject's library, loaded once -- and runs each arm in a CHILD FORKED from it, its own process group, under the arm's
own timeout, its output its log. The parent never touches the device, so every child makes a context of its own: an arm
that faults the device or hangs is that arm's outcome alone, and no arm's result depends on another's or on their order.
Each arm's result (`<name>.<arm>.result.json`) holds its RAW OUTCOME (`fsla_devtools.compare.pair.run`: each slot's
comparison under its rule, or what was raised where), its wall time and timeout, or how its process ended (`process`: past
its timeout, or dead) -- never a verdict, which is the arm's test's (`verdict`: `fsla_devtools.compare.pair.judge`, standard
library only, on a CPU). AN INFRASTRUCTURE FAILURE FAILS THE ACTION, so it is never cached: the pair does not import, the
device is missing or fails a trivial operation before an arm, the parent touched the device, or the batch's own process is
killed; an arm that times out or dies is an outcome, recorded and cached.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

#: the version of a result file's form
FORMAT = 1
#: the lines of an arm's log its failing test prints
LOG_TAIL = 200


def lay_out(files: list[tuple[str, str]], root: Path) -> Path:
    """Each `(runfiles path, source)` under `root` as a device test's runfiles hold it: the main repository's files
    (`_main/...`) COPIED into the tree the arms run in, links followed, as the test copies its own (tier.bzl's `cp -rL`);
    another repository's LINKED at its path. Returns the tree."""
    tree = root / "_main"
    tree.mkdir(parents=True, exist_ok=True)
    for path, source in files:
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.startswith("_main/"):
            shutil.copyfile(source, dest)
            shutil.copymode(source, dest)
        elif not dest.exists():
            dest.symlink_to(Path(source).absolute())
    return tree


def _absolute(path: str | None) -> str | None:
    return str(Path(path).absolute()) if path else None


def arms_env(manifest: dict, root: Path, scratch: Path, *, device: bool, cc: str | None,
             python_include: str | None) -> dict:
    """The environment the arms run in, a device test's (tier.bzl's script): the tree and `pythonpath` on the import path,
    `repos` exported, the toolkit's home (`FSLA_CUDA_HOME`), a device JIT's compiler and headers (`CC`, `CPATH`) and its
    own cache, the runfiles a test reads (`TEST_SRCDIR`, `TEST_TMPDIR`); a device batch's dev config and the backend's
    environment are the action's, made absolute; a batch on no device sees none."""
    env = dict(os.environ) if device else {"HOME": str(scratch / "home"), "CUDA_VISIBLE_DEVICES": ""}
    tree = root / "_main"
    env.update(PYTHONPATH=os.pathsep.join([str(tree)] + [str(root / p) for p in manifest["pythonpath"]]),
               PYTHONDONTWRITEBYTECODE="1", PATH=os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
               TRITON_CACHE_DIR=str(scratch / "triton-cache"), TEST_SRCDIR=str(root), TEST_TMPDIR=str(scratch / "tmp"))
    if env.get("FSLA_DEV_CONFIG"):
        env["FSLA_DEV_CONFIG"] = _absolute(env["FSLA_DEV_CONFIG"])
    for name, repo in manifest["repos"].items():
        env[name] = str(root / repo)
    if manifest.get("nvcc"):
        env["FSLA_CUDA_HOME"] = str(Path(os.path.realpath(root / manifest["nvcc"])).parent.parent)
    if cc:
        env["CC"] = _absolute(cc)
    if python_include:
        env["CPATH"] = _absolute(python_include)
    (scratch / "tmp").mkdir(parents=True, exist_ok=True)
    return env


def run_batch(files: list[tuple[str, str]], manifest: dict, *, device: bool, cc: str | None = None,
              python_include: str | None = None) -> int:
    """THE ACTION: the tree laid out, the environment made, and the arms run in one process (`arms`) in the tree; every
    arm's result and log written, or the action fails (an infrastructure failure: nothing is cached)."""
    arms = [one | {"result": _absolute(one["result"]), "log": _absolute(one["log"])} for one in manifest["arms"]]
    for one in arms:
        Path(one["result"]).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="comparison-batch-") as scratch:
        scratch = Path(scratch)
        root = scratch / "runfiles"
        tree = lay_out(files, root)
        env = arms_env(manifest, root, scratch, device=device, cc=cc, python_include=python_include)
        inner = scratch / "manifest.json"
        inner.write_text(json.dumps(manifest | {"arms": arms}))
        done = subprocess.run([sys.executable, "-m", "fsla_devtools.compare.batch", "arms", "--manifest", str(inner)]
                              + (["--device"] if device else []), cwd=tree, env=env, check=False)
    if done.returncode:
        raise SystemExit(f"comparison batch: its process ended with {_ended(done.returncode)}, an infrastructure "
                         "failure: no arm's result is kept")
    missing = [one["result"] for one in arms if not Path(one["result"]).is_file()]
    if missing:
        raise SystemExit(f"comparison batch: no result for {missing}")
    return 0


def _ended(code: int) -> str:
    """A process's end, as `subprocess` reports it: an exit code, or a signal (negative)."""
    if code < 0:
        return f"signal {-code} ({signal.Signals(-code).name})"
    return f"exit code {code}"


def _device_ready() -> str | None:
    """None where the device takes a trivial operation; else why not -- an infrastructure failure, before the arm runs."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "no CUDA device is visible"
        one = torch.ones(1, device="cuda")
        torch.cuda.synchronize()
        if float(one.sum()) != 1.0:
            return "the device summed a one to something else"
    except Exception as ex:  # noqa: BLE001 -- whatever the device raised is the infrastructure's failure, named
        return f"the device failed a trivial operation: {type(ex).__name__}: {ex}"
    return None


def _synchronized(outcome: dict) -> dict:
    """The outcome, with a device fault that surfaces only at the arm's end recorded as its error (`at: device`)."""
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception as ex:  # noqa: BLE001 -- a fault the arm's kernels left is the arm's outcome
        from .pair import _error

        if not outcome.get("error"):
            outcome["error"] = _error("device", ex)
    return outcome


def _kill_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def _wait(pid: int, timeout_s: float) -> dict | None:
    """The child's end: None where it exited 0, `{"timeout_s": T}` where it ran past its timeout (its group killed), or
    `{"died": how}`. Whatever it left in its group is killed either way, so no stray process holds the device."""
    fd = os.pidfd_open(pid)
    try:
        ready, _, _ = select.select([fd], [], [], timeout_s)
    finally:
        os.close(fd)
    if not ready:
        _kill_group(pid)
        os.waitpid(pid, 0)
        return {"timeout_s": timeout_s}
    _, status = os.waitpid(pid, 0)
    _kill_group(pid)
    code = os.waitstatus_to_exitcode(status)
    return None if code == 0 else {"died": _ended(code)}


def run_arm(pair, spec: dict, scratch: Path, *, device: bool) -> dict:
    """ONE ARM in a child forked from this process -- its own process group, its output its log (`spec["log"]`), its raw
    outcome back through a file -- under its timeout. The result file's content; an infrastructure failure raises."""
    from .pair import Arm, run

    arm = Arm.from_json(json.dumps(spec["arm"]))
    part = scratch / f"{len(list(scratch.iterdir()))}.json"
    sys.stdout.flush()
    sys.stderr.flush()
    with open(spec["log"], "wb") as log:
        started = time.monotonic()
        pid = os.fork()
        if pid == 0:  # the arm's process
            code = 0
            try:
                os.setpgid(0, 0)
                os.dup2(log.fileno(), 1)
                os.dup2(log.fileno(), 2)
                broken = _device_ready() if device else None
                if broken:
                    part.write_text(json.dumps({"infrastructure": broken}))
                else:
                    outcome = run(pair, arm)
                    part.write_text(json.dumps({"outcome": _synchronized(outcome) if device else outcome}, allow_nan=False))
            except BaseException:  # noqa: BLE001 -- the child reports nothing else: its parent records its end
                traceback.print_exc()
                code = 1
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(code)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.setpgid(pid, pid)
        process = _wait(pid, spec["timeout_s"])
        wall = time.monotonic() - started
    reported = json.loads(part.read_text()) if part.is_file() else {}
    if "infrastructure" in reported:
        raise SystemExit(f"comparison batch: before the arm {spec['key']}: {reported['infrastructure']}")
    if process is None and "outcome" not in reported:
        process = {"died": "exited without recording an outcome"}
    return {"format": FORMAT, "key": spec["key"], "arm": spec["arm"], "timeout_s": spec["timeout_s"],
            "wall_s": round(wall, 3), "outcome": None if process else reported["outcome"], "process": process}


def _preload(arm: dict) -> None:
    """The modules a paths arm runs, imported once in the batch's process, as the pair's are: its paths, its `prepare`,
    its cell source and each relation's rules."""
    from .pair import load

    refs = [*(arm.get("paths") or {}).values(), arm.get("prepare"), arm.get("cell_source"),
            *(r.get("rules") for r in arm.get("relations") or ())]
    for ref in refs:
        if ref:
            load(ref)


def run_arms(manifest: dict, *, device: bool) -> int:
    """THE BATCH'S ONE PROCESS: the pair imported once (the environment, the subject's library), then each arm in a
    child of its own (`run_arm`), its result written. The device is never touched here, so every child makes its own
    context."""
    from .pair import load

    pair = load(manifest["pair"]) if manifest.get("pair") else None
    for spec in manifest["arms"]:
        _preload(spec["arm"])
    if device:
        import torch

        if torch.cuda.is_initialized():
            raise SystemExit(f"comparison batch: importing {manifest['pair'] or 'the paths'} initialized the device, so "
                             "its arms cannot each have a context of their own: the pair touches the device only when it runs")
    with tempfile.TemporaryDirectory(prefix="arms-") as scratch:
        for spec in manifest["arms"]:
            result = run_arm(pair, spec, Path(scratch), device=device)
            Path(spec["result"]).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
            ended = result["process"] or "an outcome"
            print(f"comparison batch: {spec['key']}: {ended} in {result['wall_s']} s", flush=True)
    return 0


def verdict(runfiles: Path, spec: dict) -> int:
    """AN ARM'S TEST: its batch's result for it judged by its expectation (`fsla_devtools.compare.pair.judge`), on a CPU,
    in the standard library: 0 where it passed (an owed arm failing as stated is an expected failure, said so), else 1,
    the failure, its tracebacks and its log's tail printed."""
    from .pair import RUNS, Arm, judge

    arm = Arm.from_json(json.dumps(spec["arm"]))
    result = json.loads((runfiles / spec["result"]).read_text())
    ran = {k: v for k, v in spec["arm"].items() if k in RUNS}
    if result.get("format") != FORMAT or result.get("arm") != ran:
        print(f"FAILED {spec['key']}: the result is not this arm's ({result.get('arm')}, format {result.get('format')})")
        return 1
    judged = judge(arm, result["outcome"], result["process"])
    head = f"{spec['key']} ({result['wall_s']} s of its {result['timeout_s']} s)"
    if judged.passed:
        if judged.missing:
            print(f"MISSING COVERAGE {head}: {judged.text}")
        else:
            print(f"XFAIL {head}: {judged.text}" if judged.owed else f"PASSED {head}")
        return 0
    print(f"FAILED {head}: {judged.text}")
    if judged.detail:
        print(judged.detail)
    lines = (runfiles / spec["log"]).read_text(errors="replace").splitlines()
    if lines:
        print(f"--- the arm's log, its last {min(len(lines), LOG_TAIL)} of {len(lines)} lines ---")
        print("\n".join(lines[-LOG_TAIL:]))
    return 1


def read_files(listing: Path) -> list[tuple[str, str]]:
    """A file list: alternate lines, a runfiles path and its source."""
    lines = listing.read_text().splitlines()
    return list(zip(lines[0::2], lines[1::2], strict=True))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_devtools.compare.batch")
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="the batch's action: lay out the arms' tree and run them")
    one.add_argument("--files", type=Path, required=True, help="the file list: a runfiles path, then its source")
    one.add_argument("--manifest", type=Path, required=True)
    one.add_argument("--device", action="store_true", help="the arms see the machine's device")
    one.add_argument("--cc", help="the compiler a device arm's JIT is handed (`CC`)")
    one.add_argument("--python-include", help="the interpreter's headers' directory a device JIT compiles against")
    inner = sub.add_parser("arms", help="the batch's one process, in the arms' tree (run starts it)")
    inner.add_argument("--manifest", type=Path, required=True)
    inner.add_argument("--device", action="store_true")
    test = sub.add_parser("verdict", help="an arm's test: its result judged")
    test.add_argument("--runfiles", type=Path, required=True)
    test.add_argument("--spec", required=True, help="the arm's spec, its runfiles path")
    a = ap.parse_args(argv)
    if a.command == "run":
        return run_batch(read_files(a.files), json.loads(a.manifest.read_text()), device=a.device, cc=a.cc,
                         python_include=a.python_include)
    if a.command == "arms":
        return run_arms(json.loads(a.manifest.read_text()), device=a.device)
    return verdict(a.runfiles, json.loads((a.runfiles / a.spec).read_text()))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


__all__ = ["FORMAT", "arms_env", "lay_out", "main", "read_files", "run_arm", "run_arms", "run_batch", "verdict"]
