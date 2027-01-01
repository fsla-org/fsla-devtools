"""THE COMMAND'S PLAN, the front door's half of the machine scheduler (docs/specs/router/scheduler.md; Blake,
2026-11-29: the front door sends the command's work to one machine scheduler beside the router before handing it to
Bazel). Before a build or a test, the front door asks Bazel's own query for the command's GPU steps -- every target in
the closure of its patterns that declares a need on a device exec group: a device test's `test` group, a device
action's `device` group (bazel/private/build/gpu.bzl's `needs_constraints`) -- and sends them to the router's placer by
need set with their count, and how many of them are device actions (`placement.Placer.schedule`). As Bazel reports
each planned target done in its Build Event Protocol (a test's `testSummary`, cached runs among them; a device action's
target's `targetCompleted`), the front door settles it with the placer (`Settler`); the placer settles a planned device
action itself when it sees it end, a device action that is no requested target among them, which Bazel reports no
completion of (`placement.Plan.done`); at the command's end the front door lets the plan go. The placer checks the plan
whole before Bazel runs it (`placement.Placer._admit_plan`): a command runs only where it answers that the plan fits
(`admitted`); refused whole, or not admitted -- a router whose code predates the check, or no placer answering -- the
command runs nothing, before any box starts (`Refused`). Before a `bazel run` it
sends the run target's own needs, which the terminal never meets (`fsla_devtools.needs.TERMINAL`): the placer refuses the
run. A command is planned only where it asks for GPU work (the front door's `--gpu_work`, or a command naming its
device work, `device_work`, whose rows the plan reuses): every other command serves no GPU platform, and runs no GPU
step.

The query is loading alone (no analysis), run in the command's own server with its startup options and rc files, so its
packages are the build's own (measured on fsla's //...: 0.24-0.58 s warm, 3-4 s cold, which the build's own loading
then skips); it is skipped where the router places on no box (`probe`), where the command names no target pattern this
reads, and past `PLAN_SECS` or on any failure the command runs with no plan, as before."""
from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from fsla_devtools import needs as capability

#: the most the plan's query may take, seconds: past it the command runs with no plan
PLAN_SECS = 60
#: the exec groups whose constraints are a step's needs: a device test's (its test action) and a device action's
TEST_GROUP, DEVICE_GROUP = "test", "device"
#: the query's flags: loading alone, the closure without implicit and tool dependencies (a toolchain is never a GPU step,
#: and without them a cold fsla //... reads 3.8 s, not 48 s), the rows' attributes and nothing else: the groups' needs,
#: the tags and size the filters read, and the timeouts the plan's check reads (a test's `timeout`, a device action's
#: stated one in its `exec_properties`)
QUERY_FLAGS = ("--keep_going", "--noimplicit_deps", "--notool_deps", "--output=streamed_jsonproto",
               "--proto:output_rule_attrs=exec_group_compatible_with,tags,size,timeout,exec_properties",
               "--noproto:rule_inputs_and_outputs", "--noproto:locations")
#: BAZEL'S TEST TIMEOUTS, seconds, by category (`--test_timeout` replaces them: one number for all, or four in this
#: order, -1 keeping one), and each test size's category where the test states no `timeout`
TEST_TIMEOUTS = {"short": 60, "moderate": 300, "long": 900, "eternal": 3600}
SIZE_TIMEOUTS = {"small": "short", "medium": "moderate", "large": "long", "enormous": "eternal"}
#: a device action's timeout where it states none (the router's, fsla_devtools.graph.placement.DEFAULT_STEP_SECS)
DEFAULT_SECS = 3600
#: a word of a command line that is a target pattern, not an option's value: a label or a pattern of labels
PATTERN = re.compile(r"^(@|//|:)|:|\.\.\.$|/")
BEP_FLAG = "--build_event_json_file"
#: how often the settler reads the Build Event Protocol's file
SETTLE_SECS = 0.5


@dataclass
class Step:
    """One target that declares a need on a device exec group: its label, the group, its needs, tags and size, a test's
    `timeout` and a device action's stated timeout, seconds (its group's `action_timeout_s`; None where none)."""

    label: str
    group: str
    needs: list[str]
    tags: list[str] = field(default_factory=list)
    size: str = ""
    timeout: str = ""
    stated: float | None = None


class Refused(Exception):
    """The router refused the command's plan (its check of the plan whole): the command runs nothing."""


def _value(rest: list[str], flag: str) -> str | None:
    """The last value a command line gives `flag` (`--flag=V` or `--flag V`), or None."""
    found = None
    for i, word in enumerate(rest):
        if word == "--":
            break
        if word.startswith(flag + "="):
            found = word[len(flag) + 1:]
        elif word == flag and i + 1 < len(rest):
            found = rest[i + 1]
    return found


def event_file(rest: list[str], workspace: Path) -> Path | None:
    """The JSON build event stream requested by the caller, if any."""
    given = _value(rest, BEP_FLAG)
    return workspace / given if given else None


def patterns(rest: list[str], workspace: Path | None = None) -> tuple[list[str], list[str]]:
    """The command's target patterns (its positive ones, its negative ones), read from its arguments: every word that is
    no option -- after `--` every word, a leading `-` a negative pattern -- and the lines of `--target_pattern_file`. A
    word after an option written without `=` is that option's value unless it reads as a pattern (`PATTERN`)."""
    positive, negative = [], []
    after_option = False
    words = iter(rest)
    for word in words:
        if word == "--":
            for later in words:
                (negative if later.startswith("-") else positive).append(later.lstrip("-") if later.startswith("-")
                                                                          else later)
            break
        if word.startswith("-"):
            after_option = "=" not in word and not word.startswith("--no")
            continue
        if after_option and not PATTERN.search(word):
            after_option = False
            continue
        after_option = False
        positive.append(word)
    listed = _value(rest, "--target_pattern_file")
    if listed:
        path = Path(listed) if Path(listed).is_absolute() or workspace is None else workspace / listed
        with contextlib.suppress(OSError):
            for line in path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    (negative if line.startswith("-") else positive).append(line.lstrip("-"))
    return positive, negative


def _wild(pattern: str) -> bool:
    return pattern.endswith("...") or pattern.endswith(":all") or pattern.endswith(":*") or pattern.endswith(":all-targets")


def device_work(head: list[str], command: str, rest: list[str], workspace: Path) -> list[Step]:
    """A COMMAND THAT NAMES ITS DEVICE WORK (Blake, 2026-12-10: GPU work is opt-in, asked by the front door's flag or by
    naming device targets directly): the targets declaring a need in the closure of the targets the command names, where
    EVERY positive pattern names a target -- no wildcard (`...`, `:all`, `:*`) -- read by the plan's own query; none where a
    pattern is a wildcard, where it names none, or where the query fails. A run's target is its first pattern (the words
    after its `--` are the program's)."""
    positive, negative = patterns(rest, workspace)
    if command == "run":
        positive, negative = positive[:1], []
    if not positive or any(_wild(p) or "..." in p for p in positive):
        return []
    return query(head, expression(positive, negative)) or []


def expression(positive: list[str], negative: list[str], closure: bool = True) -> str:
    """The query: the targets declaring a need (`exec_group_compatible_with` naming `//platforms`), in the closure of the
    patterns (`closure`) or among them alone; a `manual` target is dropped where a wildcard matched it (Bazel builds it
    only where it is named), never where it is named."""
    def quoted(p: str) -> str:
        return '"' + p.replace('"', "") + '"'

    wild = [quoted(p) for p in positive if _wild(p)]
    named = [quoted(p) for p in positive if not _wild(p)]
    parts = []
    if wild:
        union = " + ".join(wild)
        parts.append(f'(({union}) - attr(tags, "\\bmanual\\b", {union}))')
    parts += named
    base = " + ".join(parts)
    if negative:
        base = f"({base}) - ({' + '.join(quoted(p) for p in negative)})"
    if not closure:
        return f'attr(exec_group_compatible_with, "platforms:", {base})'
    # A hermeticity check visits its targets through an analysis aspect. It consumes
    # action metadata only. Drop those roots before walking executable dependencies,
    # so an independently requested target stays in the plan even if also inspected.
    return (f'let roots = {base} in attr(exec_group_compatible_with, "platforms:", '
            'deps($roots - kind("^_hermetic_test rule$", $roots)))')


def parse(text: str) -> list[Step]:
    """The query's rows (`streamed_jsonproto`): each rule's label and, for each device exec group it constrains, its
    needs (`fsla_devtools.needs.needs_of`)."""
    from fsla_devtools.graph import router

    out = []
    for line in text.splitlines():
        try:
            rule = json.loads(line).get("rule") or {}
        except ValueError:
            continue
        attrs = {a.get("name"): a for a in rule.get("attribute") or []}
        tags = list((attrs.get("tags") or {}).get("stringListValue") or [])
        size = str((attrs.get("size") or {}).get("stringValue") or "")
        timeout = str((attrs.get("timeout") or {}).get("stringValue") or "")
        properties = {str(e.get("key")): e.get("value") for e in
                      (attrs.get("exec_properties") or {}).get("stringDictValue") or []}
        for entry in (attrs.get("exec_group_compatible_with") or {}).get("stringListDictValue") or []:
            if entry.get("key") in (TEST_GROUP, DEVICE_GROUP):
                found = capability.needs_of(entry.get("value") or [])
                if found:
                    stated = None
                    with contextlib.suppress(TypeError, ValueError):
                        stated = float(properties.get(f"{entry['key']}.{router.TIMEOUT}"))
                    out.append(Step(str(rule.get("name")), entry["key"], found, tags, size, timeout, stated))
    return out


def query(head: list[str], expr: str) -> list[Step] | None:
    """The rows of one query in the command's own server (`head`: the client, its startup options and rc files), or
    None where it fails or passes `PLAN_SECS` (exit 3, a partial result under `--keep_going`, is a result)."""
    try:
        done = subprocess.run([*head, "query", *QUERY_FLAGS, expr], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, timeout=PLAN_SECS, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse(done.stdout) if done.returncode in (0, 3) else None


def _filters(rest: list[str], flag: str) -> tuple[set[str], set[str]]:
    words = [w for w in (_value(rest, flag) or "").split(",") if w]
    return {w for w in words if not w.startswith("-")}, {w[1:] for w in words if w.startswith("-")}


def select(steps: list[Step], command: str, rest: list[str]) -> list[Step]:
    """The rows the command runs as GPU steps: a test command's device tests its tag and size filters pass
    (`--test_tag_filters`, `--test_size_filters`) and, unless it builds tests alone (`--build_tests_only`), the device
    actions it builds; a build's device actions."""
    if command != "test":
        return [s for s in steps if s.group == DEVICE_GROUP]
    want, refuse = _filters(rest, "--test_tag_filters")
    sizes, no_sizes = _filters(rest, "--test_size_filters")
    tests_only = any(w in ("--build_tests_only", "--build_tests_only=true", "--build_tests_only=1") for w in rest)
    out = []
    for s in steps:
        if s.group == DEVICE_GROUP:
            if not tests_only:
                out.append(s)
            continue
        tags = set(s.tags)
        if (want and not tags & want) or tags & refuse or (sizes and s.size not in sizes) or s.size in no_sizes:
            continue
        out.append(s)
    return out


def jobs(rest: list[str]) -> int | None:
    """The command's job slots, which the router's batch holds half of at most: its `--jobs`, else the machine rc's
    (`router.remote_jobs`); None where neither is a number."""
    from fsla_devtools import config

    given = _value(rest, "--jobs") or _value(rest, "-j")
    for value in (given, None if given else config.machine("router.remote_jobs")):
        with contextlib.suppress(TypeError, ValueError):
            return max(1, int(str(value)))
    return None


def need_set(step: Step) -> str:
    from fsla_devtools.graph import platforms

    return platforms.need_set(step.needs)


def counts(steps: list[Step]) -> dict[str, int]:
    """The steps' count by need set."""
    out: dict[str, int] = {}
    for s in steps:
        out[need_set(s)] = out.get(need_set(s), 0) + 1
    return out


def step_secs(step: Step, rest: list[str]) -> float:
    """A planned step's timeout, seconds, as the router will read it: a device action's stated one (its group's
    `action_timeout_s`), else the router's default; a device test's Bazel gives it -- its `timeout`, else its size's,
    under the command's `--test_timeout`."""
    if step.group == DEVICE_GROUP:
        return step.stated if step.stated and step.stated > 0 else float(DEFAULT_SECS)
    category = step.timeout if step.timeout in TEST_TIMEOUTS else SIZE_TIMEOUTS.get(step.size or "medium", "moderate")
    secs = float(TEST_TIMEOUTS[category])
    given = [w for w in (_value(rest, "--test_timeout") or "").split(",") if w]
    with contextlib.suppress(ValueError):
        if len(given) == 1:
            secs = float(given[0]) if float(given[0]) > 0 else secs
        elif len(given) == len(TEST_TIMEOUTS):
            mine = float(given[list(TEST_TIMEOUTS).index(category)])
            secs = mine if mine > 0 else secs
    return secs


def timeouts(steps: list[Step], rest: list[str]) -> dict[str, list[float]]:
    """The steps' timeouts by need set (`step_secs`), each set's in the steps' order: what the router checks the plan
    whole by."""
    out: dict[str, list[float]] = {}
    for s in steps:
        out.setdefault(need_set(s), []).append(step_secs(s, rest))
    return out


def _ask(request: dict) -> dict:
    from fsla_devtools.graph import placement, router

    return placement.ask(router.state_dir(), request, timeout=5.0)


def check_run(head: list[str], rest: list[str], workspace: Path) -> str | None:
    """A `bazel run`'s refusal by the scheduler, or None: its target's own needs (the run target alone, no closure), which
    the terminal it starts on never meets."""
    positive, _ = patterns(rest, workspace)
    if not positive:
        return None
    rows = query(head, expression(positive[:1], [], closure=False))
    if not rows:
        return None
    answer = _ask({"op": "schedule", "destination": "terminal",
                   "steps": [{"label": s.label, "needs": s.needs} for s in rows]})
    refused = str(answer.get("refused") or "")
    #: a router whose placer predates the scheduler, or none that answers, refuses nothing
    return refused if refused and "no op" not in refused and "no placer answered" not in refused else None


class Settler(threading.Thread):
    """THE PLAN'S SETTLES: Bazel's Build Event Protocol file read as it grows, each planned target Bazel reports done
    -- a device test's `testSummary` (every run and shard of it, cached or not), a device action's target's
    `targetCompleted` -- sent to the placer by need set (`settle`), every `SETTLE_SECS`."""

    def __init__(self, command: str, steps: list[Step], bep: Path):
        super().__init__(daemon=True)
        self.command, self.bep, self.at = command, bep, 0
        #: the planned labels not yet settled, each its group and need set
        self.left: dict[tuple[str, str], str] = {(s.label, s.group): need_set(s) for s in steps}
        self.stop = threading.Event()

    def poll(self) -> None:
        try:
            with open(self.bep, "rb") as f:
                #: a command run again (the epochs' rerun, `front_door.building`) writes the file anew: read it from its start
                if os.fstat(f.fileno()).st_size < self.at:
                    self.at = 0
                f.seek(self.at)
                data = f.read()
        except OSError:
            return
        whole = data.rfind(b"\n") + 1
        self.at += whole
        settled: dict[str, int] = {}
        #: how many of them are device actions (the placer counts the device actions it saw end beside them: `Plan.done`)
        actions: dict[str, int] = {}
        for line in data[:whole].splitlines():
            if b'"testSummary"' not in line and b'"targetCompleted"' not in line:
                continue
            with contextlib.suppress(ValueError):
                ident = json.loads(line).get("id") or {}
                for key, group in (("testSummary", TEST_GROUP), ("targetCompleted", DEVICE_GROUP)):
                    label = (ident.get(key) or {}).get("label")
                    found = self.left.pop((label, group), None) if label else None
                    if found:
                        settled[found] = settled.get(found, 0) + 1
                        if group == DEVICE_GROUP:
                            actions[found] = actions.get(found, 0) + 1
        if settled:
            _ask({"op": "settle", "command": self.command, "settled": settled, **({"actions": actions} if actions else {})})

    def run(self) -> None:
        while not self.stop.wait(SETTLE_SECS):
            self.poll()

    def finish(self) -> None:
        self.stop.set()
        self.join(5)
        self.poll()


class Planned:
    """A build's or test's plan for the time Bazel runs it (`with`): its settles read and sent while it runs, the plan let
    go at its end, the protocol's file removed where the front door made it. `flags` are what the command adds."""

    def __init__(self, command: str, steps: list[Step], bep: Path, made: bool):
        self.command, self.bep, self.made = command, bep, made
        self.settler = Settler(command, steps, bep)
        self.flags = [f"{BEP_FLAG}={bep}"] if made else []

    def __enter__(self) -> Planned:
        self.settler.start()
        return self

    def __exit__(self, *exc) -> None:
        self.settler.finish()
        _ask({"op": "unschedule", "command": self.command})
        if self.made:
            with contextlib.suppress(OSError):
                self.bep.unlink()


def unadmitted(answer: dict) -> str:
    """Why a command whose plan the router did not admit runs nothing: the router's answer to its plan (`answer`) says
    neither that it checked it whole and it fits (`admitted`) nor that it does not fit (`whole`) -- the router's code
    predates the check and recorded the plan unchecked, or no placer answered -- naming the router's code (the machine
    config's `machine.devtools`) and what moves it."""
    from fsla_devtools import services

    owner = services.pinned()
    code = f"fsla-devtools {owner[:12]}, the machine config's `machine.devtools`" if owner else "the code that started it"
    got = (f"it recorded the plan unchecked: its code ({code}) predates the check" if "planned" in answer
           else f"it answered {answer.get('refused') or answer}")
    return (f"this command runs nothing, before any box starts: the router did not check its plan whole ({got}), and a "
            "box it started for one step could stay up for a later step it refuses for money; the command runs once "
            "the router checks a plan whole (`machine.devtools` naming a commit that does, which restarts it)")


def begin(head: list[str], command: str, rest: list[str], ident: str, pid: int, workspace: Path,
          rows: list[Step] | None = None) -> Planned | None:
    """THE PLAN of a build or test that asks for GPU work (the module's docstring), recorded with the router's placer, or
    None where there is none to make: no box among the router's executors, no pattern read, a query that failed, no GPU
    step. `rows`: the query's rows where the front door has read them already (`device_work`). A plan the router refuses
    whole, or does not admit (`unadmitted`), refuses the command (`Refused`)."""
    from fsla_devtools import config

    if not _ask({"op": "schedule", "probe": True}).get("boxes"):
        return None
    positive, negative = patterns(rest, workspace)
    if not positive:
        return None
    rows = rows or query(head, expression(positive, negative))
    if rows is None:
        return None
    steps = select(rows, command, rest)
    if not steps:
        return None
    answer = _ask({"op": "schedule", "command": ident, "pid": pid, "steps": counts(steps),
                   "actions": counts([s for s in steps if s.group == DEVICE_GROUP]), "jobs": jobs(rest),
                   "timeouts": timeouts(steps, rest)})
    if answer.get("whole"):
        #: THE PLAN CHECKED WHOLE (`placement.Placer._admit_plan`): the router refuses the command before any box starts
        raise Refused("the router refuses this command before any box starts: "
                      + str(answer.get("refused") or "the router refused the command's plan"))
    if not answer.get("admitted"):
        #: A COMMAND RUNS ONLY ON ITS PLAN'S ADMISSION: a router that did not check it whole would start a box for its
        #: first step and could refuse a later one for money, the box up for nothing
        raise Refused(unadmitted(answer))
    given = event_file(rest, workspace)
    if given:
        return Planned(ident, steps, given, False)
    scratch = Path(config.machine("machine.scratch")) / "plans"
    scratch.mkdir(parents=True, exist_ok=True)
    return Planned(ident, steps, scratch / f"bep-{ident}-{os.getpid()}.json", True)


__all__ = ["BEP_FLAG", "DEFAULT_SECS", "DEVICE_GROUP", "PLAN_SECS", "SIZE_TIMEOUTS", "TEST_GROUP", "TEST_TIMEOUTS", "Planned",
           "Refused", "Settler", "Step", "begin", "check_run", "counts", "device_work", "event_file", "expression", "parse",
           "patterns", "query", "select", "step_secs", "timeouts", "unadmitted"]
