# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE SANITIZER PRIMITIVE: compute-sanitizer over a kernel's own test, its whole report read, run by a `device_sanitize`
target (`bazel/private/build/tier.bzl`) a kernel's package declares beside its `:time`.

    python3 -m fsla_devtools.sanitize --sanitizer PATH --pin PIN.json --test NODE [--test NODE ...]
        [--tool memcheck|racecheck|synccheck|initcheck ...] [--timeout SECONDS] [--exceptions JSON] [--tool-options JSON]

Each (test, tool) pair runs `pytest NODE` under `compute-sanitizer --tool=TOOL --error-exitcode=1`, as its own process in its
own session, so a hang or an error in one pair blocks no other, and exits 0 iff every pair is CLEAN or DECLARED.
`--sanitizer` is the toolkit's own binary (an absolute path, never a name `PATH` resolves) and its whole `--version` text must
be the one the toolkit pin names (`version_texts["compute-sanitizer"]`, whitespace-normalized), so a library is read with the
release that built it.

THE WRAPPED TEST MUST PASS: a run that exits 0 without passing a test (a skip, an empty selection) is VACUOUS, never clean --
a tool that reports no hazards over no launch is the pass this module exists to refuse.

THE REPORT IS READ WHOLE (`judge`): one RECORD a finding. A record is an API-CALL error (a runtime or driver call returned an
error: named by its error and its call, touching no memory a kernel reads or writes) or a KERNEL error (an invalid or
misaligned access, a barrier misuse, an uninitialized read, a race). A kernel error is refused whatever else the report holds;
an API error passes only where the kernel declares it (`allowed_api`: its error, its call and the reason), else it is named
and refused; a report whose `ERROR SUMMARY` counts what the parse did not read is refused.

THE DECLARED EXCEPTIONS, each beside the kernel that declares them (`device_sanitize(exceptions = ...)`), are `allowed_api`
(above) and `asserted`: ONE IDIOM'S RACE REPORTS, pinned to the code that produces them. Not a skip and not a suppression: the
tool still runs, its whole report is still read, and the pair FAILS on anything the declaration does not name. The
declaration locates itself in the source -- `writes` and `reads` are the expressions whose lines racecheck may name, each found
exactly once in `source` at run time -- so an edit above the idiom changes nothing and an edit to it re-opens the proof.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
#: RACECHECK IS DEFERRED (Blake, 2026-10-01): out of the default run, runnable by an explicit `--tool racecheck`
DEFAULT_TOOLS = ("memcheck", "synccheck", "initcheck")

#: a record's header, an API-call error's forms, and the report's own framing lines (never findings)
_API_ERROR = re.compile(r'^Program hit (\S+) \(error (\d+)\) due to "(.*)" on CUDA (?:Driver )?API call to (\w+)\.?$')
_API_DIAGNOSTIC = re.compile(r"^CUDA API Error: (.*)$")
_RECORD_HEAD = re.compile(r"^=========\s(\S.*)$")
_FRAMING = re.compile(
    r"^(COMPUTE-SANITIZER|ERROR SUMMARY|RACECHECK SUMMARY|LEAK SUMMARY|Target application returned an error)")
_ERROR_SUMMARY = re.compile(r"ERROR SUMMARY: (\d+) errors?")


@dataclass(frozen=True)
class Record:
    """One finding of the report: its header line, its class (`api` or `kernel`), and an API error's error name and call."""

    header: str
    kind: str
    error: str = ""
    call: str = ""


def parse_report(out: str) -> list[Record]:
    """The report's records, in order: a header line (`========= <text>`, the text not indented), the framing apart."""
    records = []
    for line in out.splitlines():
        m = _RECORD_HEAD.match(line)
        if not m or _FRAMING.match(m.group(1)):
            continue
        text = m.group(1).rstrip()
        api = _API_ERROR.match(text)
        if api:
            records.append(Record(text, "api", error=api.group(1), call=api.group(4)))
        elif _API_DIAGNOSTIC.match(text):
            records.append(Record(text, "api", error="CUDA API Error", call=_API_DIAGNOSTIC.match(text).group(1)))
        else:
            records.append(Record(text, "kernel"))
    return records


def judge(out: str, allowed_api: dict[tuple[str, str], str] | None = None) -> tuple[bool, str]:
    """Pass or fail a wrapped run's report, and say why: the whole report on a failure. `allowed_api` maps (error, call) to
    the reason the kernel admits it."""
    allowed = allowed_api or {}
    records = parse_report(out)
    counted = _ERROR_SUMMARY.search(out)
    kernel = [r for r in records if r.kind == "kernel"]
    api = [r for r in records if r.kind == "api"]
    refused = [r for r in api if (r.error, r.call) not in allowed]
    lines = []
    if counted and int(counted.group(1)) != len(records):
        lines.append(f"UNPARSED: ERROR SUMMARY counts {counted.group(1)} errors, {len(records)} records read -- the "
                     "report has a form this module does not know")
    if kernel:
        lines.append(f"{len(kernel)} KERNEL error(s), refused:")
        lines += [f"  kernel: {r.header}" for r in kernel]
    if refused:
        lines.append(f"{len(refused)} API-call error(s) the kernel does not declare (`allowed_api`), refused:")
        lines += [f"  api: {r.error} on {r.call}: {r.header}" for r in refused]
    if lines:
        return False, "\n".join(lines) + "\n--- the whole report ---\n" + out
    if api:
        return True, "\n".join(f"  api allowed: {r.error} on {r.call} -- {allowed[(r.error, r.call)]}" for r in api)
    return True, ""


_RACE_WRITE = re.compile(r"Race reported between (\w+) access at (.+) in (\S+):(\d+)")
_RACE_OTHER = re.compile(r"and (\w+) access at (.+) in (\S+):(\d+)")
_HAZARD = re.compile(r"Potential (\w+) hazard")
_SUMMARY = re.compile(r"RACECHECK SUMMARY: (\d+) hazards displayed \((\d+) errors, (\d+) warnings\)")


@dataclass(frozen=True)
class AssertedRaces:
    """ONE IDIOM'S REPORTS, DECLARED AND PINNED TO THE CODE THAT PRODUCES THEM (the module docstring): the kernel's name as the
    report prints it, the source file, the expressions whose lines are the writes and the reads, the hazard types, the proof
    and the exit condition that ends the declaration."""

    kernel: str
    source: str
    writes: tuple[str, ...]
    reads: tuple[str, ...]
    hazard_types: frozenset[str]
    proof: str
    exit_condition: str

    def lines(self, exprs: tuple[str, ...], root: Path) -> set[int]:
        text = (root / self.source).read_text().splitlines()
        found: set[int] = set()
        for expr in exprs:
            hits = [i + 1 for i, line in enumerate(text) if expr in line]
            if len(hits) != 1:
                raise LookupError(f"{self.source}: the declared expression {expr!r} was found {len(hits)} times, expected "
                                  "exactly 1 -- the idiom moved, so its proof no longer describes this code. Re-derive it "
                                  "before re-declaring the exception.")
            found.add(hits[0])
        return found


def _conforms(m: re.Match, kind: str, want: set[int], decl: AssertedRaces) -> bool:
    """One access line IS the declared idiom -- direction, kernel, file and line."""
    return (m.group(1) == kind and decl.kernel in m.group(2) and Path(m.group(3)).name == Path(decl.source).name
            and int(m.group(4)) in want)


def adjudicate(decl: AssertedRaces, out: str, root: Path) -> tuple[bool, str]:
    """Read the WHOLE report and pass only if every record is the declared idiom."""
    m = _SUMMARY.search(out)
    if m and m.group(1) == "0":
        return True, f"DECLARED EXCEPTION IS NOW DEAD -- racecheck reported no hazards. Remove it. {decl.exit_condition}"
    want_w, want_r = decl.lines(decl.writes, root), decl.lines(decl.reads, root)
    types = set(_HAZARD.findall(out))
    if types - decl.hazard_types:
        return False, (f"hazard types {sorted(types - decl.hazard_types)} are not declared "
                       f"(declared: {sorted(decl.hazard_types)})")
    records, offenders, pending = 0, [], False
    for line in out.splitlines():
        mw = _RACE_WRITE.search(line)
        if mw:
            pending = True
            if not _conforms(mw, "Write", want_w, decl):
                offenders.append(line.strip())
            continue
        mo = _RACE_OTHER.search(line)
        if mo and pending:
            records += 1
            if not _conforms(mo, "Read", want_r, decl):
                offenders.append(line.strip())
    if offenders:
        head = "\n".join(f"    {o}" for o in offenders[:10])
        return False, (f"{len(offenders)} racecheck record(s) fall OUTSIDE the declared idiom -- "
                       f"NOT covered by any proof:\n{head}")
    if records == 0:
        return False, "racecheck failed but produced no parsable race records -- read the raw output"
    return True, (f"{records} race record(s), every one the DECLARED idiom (writes at {sorted(want_w)} -> reads at "
                  f"{sorted(want_r)} in {decl.source}, {sorted(decl.hazard_types)} only).")


@dataclass(frozen=True)
class Exceptions:
    """A lane's declared exceptions (`device_sanitize(exceptions = ...)`): `allowed_api` as `{(error, call): reason}`, and
    `asserted` as `{(test, tool): AssertedRaces}`."""

    allowed_api: dict
    asserted: dict


def exceptions_of(blob: dict) -> Exceptions:
    """The declaration as its BUILD file writes it: `allowed_api` a list of `{error, call, reason}`, `asserted` a list of
    `{test, tool, kernel, source, writes, reads, hazard_types, proof, exit_condition}`."""
    allowed = {(e["error"], e["call"]): e["reason"] for e in blob.get("allowed_api", [])}
    asserted = {(e["test"], e["tool"]): AssertedRaces(
        kernel=e["kernel"], source=e["source"], writes=tuple(e["writes"]), reads=tuple(e["reads"]),
        hazard_types=frozenset(e["hazard_types"]), proof=e["proof"], exit_condition=e["exit_condition"])
        for e in blob.get("asserted", [])}
    return Exceptions(allowed, asserted)


def tool_options_of(raw: object) -> dict[str, list[str]]:
    """The options a kernel declares for each tool (`device_sanitize(tool_options = ...)`): a tool name to its list of
    options, each passed to compute-sanitizer as given, never parsed. A tool this module does not run is refused."""
    if not isinstance(raw, dict):
        raise ValueError(f"tool options are a JSON object of tool to option list, not {raw!r}")
    for tool, options in raw.items():
        if tool not in TOOLS:
            raise ValueError(f"tool options name {tool!r}, which the lane does not run (one of {', '.join(TOOLS)})")
        if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
            raise ValueError(f"tool options for {tool} are a list of strings, not {options!r}")
    return raw


def tool_command(sanitizer: str, python: str, test: str, tool: str, options: dict[str, list[str]]) -> list[str]:
    """The command line of one pair: the tool's own options go on its line alone, before the wrapped program."""
    return [sanitizer, f"--tool={tool}", "--error-exitcode=1", *options.get(tool, []),
            python, "-m", "pytest", test, "-x", "-q"]


def run_one(sanitizer: str, python: str, test: str, tool: str, timeout: int, exceptions: Exceptions,
            root: Path, options: dict[str, list[str]] | None = None) -> tuple[bool, str]:
    """One pair: `pytest TEST` under `compute-sanitizer --tool=TOOL` and the tool's declared options, judged."""
    cmd = tool_command(sanitizer, python, test, tool, options or {})
    #: ITS OWN SESSION, killed whole on a timeout: compute-sanitizer runs the target under a subreaper, so killing the
    #: direct child left the target running on the GPU under the next pair
    proc = subprocess.Popen(cmd, cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return False, f"TIMEOUT after {timeout}s -- a hang under {tool}, not a correctness verdict"
    out = stdout + stderr
    ok = proc.returncode == 0
    if ok and not re.search(r"\b[1-9]\d* passed", out):
        return False, ("VACUOUS: the wrapped pytest exited 0 without passing a test (a skip or an empty selection). The "
                       "kernel never ran, so this pair measures nothing.\n" + "\n".join(out.splitlines()[-20:]))
    decl = exceptions.asserted.get((test, tool))
    if decl is not None:
        passed, note = adjudicate(decl, out, root)
        if passed:
            return True, f"DECLARED EXCEPTION -- {note}\n  proof: {decl.proof}\n  exit:  {decl.exit_condition}"
        return False, "DECLARED EXCEPTION DOES NOT COVER THIS RUN -- " + note
    #: THE WHOLE REPORT, read and classified (`judge`), never its tail: a failing wrapped test fails the pair first
    if re.search(r"\b[1-9]\d* (failed|error)", out) or not ok and not _ERROR_SUMMARY.search(out):
        first = [line for line in out.splitlines() if line.startswith("========= ") and "ERROR SUMMARY" not in line][:30]
        return False, ("the wrapped test did not pass:\n" + "\n".join(out.splitlines()[-40:])
                       + ("\nthe tool's first report:\n" + "\n".join(first) if first else ""))
    return judge(out, exceptions.allowed_api)


def normalize(version: str) -> str:
    return " ".join(version.split())


def check_sanitizer(sanitizer: Path, pin: Path) -> str | None:
    """Why `sanitizer` is not the toolkit pin's compute-sanitizer, or None: an absolute path to an executable whose whole
    `--version` text is the pin's."""
    if not (sanitizer.is_absolute() and sanitizer.is_file() and os.access(sanitizer, os.X_OK)):
        return f"--sanitizer {sanitizer}: an absolute path to an executable, never a name PATH resolves"
    want = normalize(json.loads(pin.read_text())["version_texts"]["compute-sanitizer"])
    here = normalize(subprocess.run([str(sanitizer), "--version"], capture_output=True, text=True, check=True).stdout)
    if here != want:
        return f"--sanitizer {sanitizer} is not the toolkit pin's compute-sanitizer:\n  pin : {want}\n  here: {here}"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="append", required=True, help="a pytest node id; one pair a tool")
    ap.add_argument("--tool", action="append", choices=TOOLS, default=None)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--sanitizer", required=True, help="the toolkit's compute-sanitizer: an absolute path")
    ap.add_argument("--pin", type=Path, required=True, help="the CUDA toolkit pin, whose version text the sanitizer must be")
    ap.add_argument("--exceptions", default="{}", help="the kernel's declared exceptions, JSON (`exceptions_of`)")
    ap.add_argument("--tool-options", default="{}", help="the options for each tool's own run, JSON (`tool_options_of`)")
    args = ap.parse_args(argv)
    try:
        options = tool_options_of(json.loads(args.tool_options))
    except ValueError as err:
        ap.error(str(err))
    refusal = check_sanitizer(Path(args.sanitizer), args.pin)
    if refusal:
        ap.error(refusal)
    exceptions = exceptions_of(json.loads(args.exceptions))
    root = Path.cwd()
    tools = args.tool or list(DEFAULT_TOOLS)
    failures = []
    for test in args.test:
        for tool in tools:
            print(f"RUN  {test}/{tool} ...", flush=True)
            ok, tail = run_one(args.sanitizer, args.python, test, tool, args.timeout, exceptions, root, options)
            print(f"{('DECLARED' if (test, tool) in exceptions.asserted else 'CLEAN') if ok else 'FAIL'} {test}/{tool}")
            if tail:
                print(tail)
            if not ok:
                failures.append((test, tool))
    if failures:
        print(f"\n{len(failures)} sanitizer failure(s): {failures}")
        return 1
    print(f"\n{len(args.test) * len(tools)} (test, tool) pair(s) CLEAN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
