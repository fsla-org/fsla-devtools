"""THE BOX PROVIDERS: one interface every rented GPU box is reached through (Blake, 2026-11-29: no repository names a GPU
provider; behind a platform, devtools holds box providers implementing one interface), so a repository sees only its
execution platforms and switching provider is a dev config change (docs/specs/router/gpu-boxes.md#gpu-boxes).

A provider is a kind of the router's executors (`router.router`'s `{"<kind>": {settings}, "platforms": [...]}`,
fsla_devtools.graph.router) with its settings; `provider(kind, settings)` makes one. Every implementation keeps the
safeguards of the sessions it replaces (the 2026-11-15 rules, after a VM ran 13 hours):
- every call to the provider is logged with its arguments, exit code and reply (`settings["log"]`);
- a start is refused when the spend book plus its worst case passes the book's ceiling (`Book.refuse`);
- a detached watchdog on this machine ends the box at its cap and is never disarmed (`arm_watchdog`);
- nothing is counted gone, or stopped, until two independent reads agree (its record by id, and a successful listing),
  the delete repeated until then.
Credentials stay in each provider's own config: a provider's program reads them, this module never does.

THE INTERFACE (`Provider`):
- `start(image, minutes, command, instance, taken, labels) -> Box`: a box booted from the image family, its watchdog
  armed at `minutes`, its name carrying its provider, start time and the starting command's id (`box_name`) where the
  provider names boxes, and its labels (`labels`, with its end, `END_LABEL`) on the provider;
- `listing() -> [{"id", "name", "state", "labels", "created"}]`: the boxes the provider lists, each with its labels and
  when it was made (epoch seconds, None where the provider says not), or None where it did not answer;
- `label(box, labels) -> bool`: labels added to the box on the provider (a Nebius VM's labels, a Modal sandbox's tags);
- `status(box) -> Status`: its state and address, `verified` when the two reads agree;
- `stop(box)` / `resume(box)`: a stopped box keeps its disk (and its warm cache) and is billed for its disk alone, where
  the provider says so (`Provider.stops`); `resume` boots it again;
- `destroy(box) -> bool`: the box and its disk gone, by the two reads;
- `save_image(box, family) -> str`: its boot disk as an image of the family (the box stopped first);
- `cost(running_minutes, minutes) -> dollars`, ACTUAL DOLLARS (Blake, 2026-12-02): at the provider's real price as
  `price` last read it, else at its cap prices; `capped(running_minutes, minutes)` the same minutes at the cap prices;
- `price() -> Price`: its list price of a running hour of its box as configured, from the provider's source of truth
  where it has one, else its own estimate (`Price.source` says which); the machine config's `price_dph` replaces it
  (`price`, cached a day: fsla_devtools.graph.placement);
- `billed() -> Billed | None`: its billed total for this provider's boxes as of a date, where its API gives one (the
  book's reconciliation, `Book.reconcile`), else None with why (`Billed.why`).

Which provider runs a step is the router's at dispatch (Blake, 2026-11-29: placement lives in the router, by lowest
expected cost: fsla_devtools.graph.placement); no provider is ranked over another.

What a provider may add (fsla_devtools.graph.gpu reads each where it is present):
- `limits() -> {"run", "month"}`: a start's own cap and the calendar month's, in dollars, besides the book's ceiling;
- `ends_at_cap`: the provider itself ends a box at its start's minutes (Modal's sandbox timeout), so its worst case is
  the cap and a minute, not the five a box's guest power-off and watchdog may take;
- `setup(root) -> script`: what goes into a fresh box over ssh before its worker starts (a box with no prepared image);
- `worker`: the commands that restart its worker, count its registrations, say whether it runs and end its session
  (`WORKER`, systemd's, by default);
- `volume`: a path on the box whose filesystem outlives the box, the worker's CAS tier between its disk and the router;
- `withholds`: the grants its boxes cannot offer (Modal's: `gpu_clock_lock`, `gpu_counters`), refused on a platform it serves;
- `sandbox_holds`: the sandbox features its actions can hold (every one by default; Modal's none), an entry naming
  another refused;
- `ends_idle`: the box ends itself after the idle hold (Modal's sandbox), else this machine's minder stops it
  (fsla_devtools.graph.gpu.mind).

A PROVIDER'S CONSTANTS ARE ITS CONFIGURATION (Blake, 2026-12-10: "any constants of the provider is part of its
configuration we need to tune properly"; "why measure things"): its idle hold (`idle_secs`) and the seconds each kind of
its starts takes (`start_secs`: a create, a resume of a stopped box, a start that rebuilds the image), each with the
provider's own default, tuned in its entry; nothing is sampled (`hold`, `start_secs`).

THE IDLE GUARD ON THE BOX (`IDLE_GUARD`): the box ends itself once no action is in flight and none began for its idle
hold (written on the box at its start and at each change, `HOLD_FILE`) plus `IDLE_MARGIN_SECS`, whatever becomes of
this machine (a desk asleep, rebooted or shut down stops the minder and the watchdog, never the box's own guard); its
absolute end is the box's own `shutdown -h` at its start's cap.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Box:
    """A box as its provider made it: `id` its provider's, `name` its own (its disk is named after it)."""

    kind: str
    id: str
    name: str
    address: str | None = None
    #: when it was asked for, and the seconds it has run (running intervals, the stopped ones excluded)
    created: float = 0.0
    running_since: float | None = None
    running_secs: float = 0.0
    phases: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> Box:
        """The box a record holds: its fields, any other key of the record left out."""
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


@dataclass(frozen=True)
class Price:
    """A provider's list price of a running hour of its box as configured, and where it came from: the provider's API,
    its own estimate (its settings' rates), or the machine config (`price_dph`)."""

    dph: float
    source: str
    at: float = 0.0


@dataclass(frozen=True)
class Billed:
    """A provider's billed total for its boxes as of a date (`as_of`, UTC, the book's date form), and its source; or
    none (`dollars` None) and why."""

    dollars: float | None
    as_of: str | None
    source: str
    why: str = ""
    #: the total's parts where the provider's report gives them, each {"start", "end" (ISO, UTC), "dollars"} and the
    #: resource it names, where it names one: attributed to the book's sessions (`attribute`)
    items: tuple = ()


@dataclass(frozen=True)
class Status:
    """A box's state as its provider answers (`RUNNING`, `STOPPED`, `GONE`, ...), its address, and whether two
    independent reads agree on it."""

    state: str
    address: str | None
    verified: bool


#: THE START'S EXIT WHEN A BOX WAS PREEMPTED (EX_TEMPFAIL) and the retries ran out: no fault (the placer holds no provider
#: unhealthy for it, `placement.Placer._start_failed`), the next step places a start again
PREEMPTED_EXIT = 75


class Preempted(SystemExit):
    """A spot box its provider reclaimed (stopped, its disk kept) under a start: no fault. `box` is the stopped box
    where it is known; `capacity` says the provider refused the box's resume for capacity (a new box is the way on)."""

    def __init__(self, message: str, box: Box | None = None, capacity: bool = False):
        super().__init__(message)
        self.box, self.capacity = box, capacity


class Provider(Protocol):
    kind: str
    #: whether a stopped box is billed for its disk alone (else it is destroyed, never stopped)
    stops: bool

    def start(self, image: str, minutes: int, command: str | None = None, instance: str | None = None,
              taken: Collection[str] = (), labels: dict[str, str] | None = None) -> Box: ...
    def status(self, box: Box) -> Status: ...
    def listing(self) -> list[dict] | None: ...
    def label(self, box: Box, labels: dict[str, str]) -> bool: ...
    #: optional: the provider's own provider-side resources kept to what it needs (Modal's apps), the names it removed;
    #: the router calls it each poll and names none of them (docs/specs/router/router.md#provider-resources)
    def reconcile(self) -> list[str]: ...
    def stop(self, box: Box) -> Status: ...
    def resume(self, box: Box) -> Box: ...
    def destroy(self, box: Box) -> bool: ...
    def save_image(self, box: Box, family: str, recipe: str | None = None) -> str: ...
    def cost(self, running_minutes: float, minutes: float) -> float: ...
    def price(self) -> Price: ...
    def billed(self, since: str | None) -> Billed: ...


# -- the settings ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Setting:
    #: str, path, int, float; `int?` an int that may be absent; `secs` an object of seconds by name, the default's names
    #: alone, each given one replacing the default's (`filled`)
    kind: str
    default: Any  #: None: required (an optional kind's: absent unless set)
    doc: str


#: THE KINDS OF A START (`start_secs`'s names): a new box (`create`), a stopped box resumed (`resume`: a provider that
#: stops its boxes), and either of them where the image is rebuilt first (`rebuild`: fsla_devtools.graph.gpu.rebuild_owed,
#: a provider that saves images)
START_KINDS = ("create", "resume", "rebuild")


def hold_settings(idle_secs: int, start_secs: dict[str, int]) -> dict[str, Setting]:
    """A PROVIDER'S CONSTANTS (Blake, 2026-12-10: "any constants of the provider is part of its configuration we need to
    tune properly"), with its own defaults: its idle hold and its starts' seconds by kind (`START_KINDS`)."""
    return {
        "idle_secs": Setting("int", idle_secs, "the idle hold: the seconds a box stays up with no action before it is "
                             "stopped or ends itself (the box's lifetime and the money left still bound it)"),
        "start_secs": Setting("secs", start_secs, "the seconds each kind of start takes, from the ask to its first step "
                              f"({', '.join(start_secs)}): the start's wait and its billed part in the placer's cost, "
                              "and a start's worst case"),
    }


#: THE LAST BOX'S KEEP (T415, Blake 2026-12-03): the router ends a provider's last box once it has been STOPPED longer than
#: this (a running box is never ended by it: it lives to its lifetime, `minutes`). A stopped Nebius VM bills its 100 GiB
#: disk, $0.02 an hour; a new VM in place of a resume costs about 3 minutes of a running hour ($2.50 at the cap) for its
#: create-to-worker time and its cold first action, about $0.12 and the wait: the disk costs that after 6 hours, so the
#: box is kept stopped 6 hours (an evening's gap between bursts) and ended after
STOPPED_SETTINGS = {
    "stopped_keep_secs": Setting("int", 21600, "the seconds a provider's last box stays stopped before the router ends it "
                                 "(6 hours: its disk's cost equals one create's extra minutes); a running box is never "
                                 "ended by it"),
}
#: THE BOOK'S SETTINGS, every provider's: its path (`book`, by default `books/<kind>.json` in the dev config's directory)
#: and the ceiling a book made on first use starts with (`ceiling`): a start without a ceiling is refused
BOOK_SETTINGS = {
    "ceiling": Setting("float?", None, "the dollars a book made on first use is capped at (an existing book keeps its "
                       "own)"),
}
#: THE PLACEMENT'S SETTINGS, every provider's (fsla_devtools.graph.placement): a price in place of the provider's own,
#: and the card model its boxes hold, which a platform naming a `card` needs
PLACEMENT_SETTINGS = {
    "price_dph": Setting("float?", None, "the list price of a running hour of its box, in place of the provider's own "
                         "(its API's, else its estimate)"),
    "card": Setting("str?", None, "the card model its boxes hold, as a router.gpu_platforms entry's `card` names it"),
    "max_boxes": Setting("int", 1, "the boxes the entry runs at once (T401: each its own VM, state, tunnels and worker; the "
                         "placer starts another where steps wait on a busy one longer than a box starts, under this "
                         "count; the book, its ceiling and the budget are the entry's, every box's minutes counted)"),
    "cpu_slots": Setting("int", 8, "the CPU actions its box runs at once where the entry serves Bazel's host platform "
                         "(its worker's in-flight bound with its GPU slots)"),
}


#: A BOX'S NAME (`box_name`): its provider, its start's time, the id of the command that started it and, past a
#: provider's first box, its instance (`nebius-2`'s `2`), so two boxes of one provider started by one command in one
#: second never share a name. No task or agent owns a box: the router's log (`fsla_devtools.graph.boxlog`) is its record
def box_name(kind: str, stamp: str, command: str | None = None, instance: str | None = None) -> str:
    """A box's name: `fsla-box-<provider>-<stamp>-<command id>[-<instance>]`, the command's id
    (`placement.COMMAND_HEADER`, or `hand` for a start by hand, `router` for the router's own on-demand start whose step
    carried no command id) lowercased with anything a provider's names refuse as `-`; `instance` the executor's name
    (`router.instance_name`), which adds its number to every box but its provider's first."""
    own = re.sub(r"[^a-z0-9-]", "-", (command or "hand").lower())[:24]
    more = f"-{instance[len(kind) + 1:]}" if instance and instance != kind and instance.startswith(kind + "-") else ""
    return f"fsla-box-{kind}-{stamp}-{own}{more}"


#: A BOX'S LABELS ON ITS PROVIDER (Blake, 2026-12-10: "anything that is related to life state is live queried"): what the
#: router reads of a box from its provider's own listing (`Provider.listing`), set at its create (`labels`) and added to
#: where it changes (`Provider.label`): the router whose box it is (`router.ident`), the executor's instance it is
#: (`router.instance_name`), the command that started it, its end (epoch seconds: its creation and its start's
#: `minutes`), the recipe that prepared it, and when it was last used (epoch seconds, written at each stop of ours;
#: Blake, 2026-12-10: "Ok")
ROUTER_LABEL = "fsla-router"
INSTANCE_LABEL = "fsla-instance"
COMMAND_LABEL = "fsla-command"
END_LABEL = "fsla-end"
RECIPE_LABEL = "fsla-recipe"
LAST_USED_LABEL = "fsla-last-used"


def label_value(text: str) -> str:
    """A label's value as every provider takes it: lower case letters, digits, `-` and `_`, at most 63."""
    return re.sub(r"[^a-z0-9_-]", "-", str(text).lower())[:63]


def labels(instance: str, command: str | None = None, *, end: float | None = None, recipe: str | None = None,
           last_used: float | None = None) -> dict[str, str]:
    """A box's labels (`ROUTER_LABEL` ...): this router's id, its instance, the command that started it (`hand` by
    hand), and, where they are known, its end, its recipe and its last use."""
    from fsla_devtools.graph import router

    out = {ROUTER_LABEL: router.ident(), INSTANCE_LABEL: label_value(instance),
           COMMAND_LABEL: label_value(command or "hand")}
    for key, value in ((END_LABEL, end), (LAST_USED_LABEL, last_used)):
        if value:
            out[key] = str(int(value))
    if recipe:
        out[RECIPE_LABEL] = label_value(recipe)
    return out


def invalid_settings(schema: dict[str, Setting], value: Any) -> str | None:
    """Why a provider's settings are refused, or None: an object holding every required key and no unknown one, each
    of its kind."""
    if not isinstance(value, dict):
        return f"an object of its settings, got {value!r}"
    missing = [k for k, s in schema.items() if s.default is None and not s.kind.endswith("?") and k not in value]
    unknown = sorted(set(value) - set(schema))
    if missing or unknown:
        return f"takes {sorted(schema)}: missing {missing}, unknown {unknown}"
    for k, v in value.items():
        kind = schema[k].kind.rstrip("?")
        if kind == "secs":
            names = sorted(schema[k].default)
            if not isinstance(v, dict) or set(v) - set(names) or not all(
                    isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0 for n in v.values()):
                return f"{k} is an object of positive seconds by {names}, got {v!r}"
            continue
        ok = (isinstance(v, str) and bool(v)) if kind in ("str", "path") else \
            (isinstance(v, int) and not isinstance(v, bool) and v > 0) if kind == "int" else \
            (isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0)
        if not ok:
            return f"{k} is a {'non-empty string' if kind in ('str', 'path') else 'positive ' + kind}, got {v!r}"
    return None


def filled(schema: dict[str, Setting], value: dict) -> dict:
    """The settings with their defaults, paths' `~` expanded; a `secs` setting is its default's names, each given one
    replacing the default's."""
    out = {k: s.default for k, s in schema.items() if s.default is not None} | value
    out |= {k: {**schema[k].default, **value[k]} for k in value if k in schema and schema[k].kind == "secs"}
    return {k: (str(Path(v).expanduser()) if schema[k].kind.rstrip("?") == "path" else v) for k, v in out.items()}


#: WHAT EVERY ACTION'S ENTRYPOINT MARKS on a box (bash; under /run, so a boot clears it): its last action's start
#: (`last-action`, the idle hold's clock: fsla_devtools.graph.gpu.mind and the box's own guard, `IDLE_GUARD`)
MARKS = "/run/fsla-box"
ACTION_MARKS = f"""(mkdir -p {MARKS}; touch {MARKS}/last-action) 2>/dev/null || true
"""

#: A STEP'S OWN TIMEOUT on a box (bash, the action's entrypoint): a test's is REAPI's Action.timeout, which the worker
#: enforces itself; a device action's is its exec property `action_timeout_s` (Bazel 9.3.1 drops a build action's
#: timeout requirement, fsla_devtools.graph.router.TIMEOUT), which the worker hands the entrypoint as
#: `FSLA_STEP_TIMEOUT_S` (`STEP_ENV`): the step runs under `timeout`, and one that ran past it is reported to the worker
#: as a timeout through its side channel (`FSLA_SIDE_CHANNEL`), so it is the step's result (DeadlineExceeded), never a
#: fault placed again. The worker's own most is the box's lifetime (fsla_devtools.graph.gpu.worker_config)
STEP_ENV = {"FSLA_STEP_TIMEOUT_S": {"property": "action_timeout_s"}, "FSLA_SIDE_CHANNEL": "side_channel_file"}
#: THE QUIET LOCK'S MODE (Blake, 2026-11-29: a quiet host is a declared need the host agent's quiet lock guarantees on
#: the machine, the quiet step exclusive and every other step shared): every action's entrypoint holds its machine's
#: quiet lock (fsla_devtools.graph.worker), exclusive where the action needs `host_quiet` (`FSLA_HOST_QUIET`,
#: fsla_devtools.graph.worker.NEEDS_ENV), shared else; bash
QUIET_HOLD = """quiet_mode=shared
if [ "${FSLA_HOST_QUIET:-}" = granted ]; then quiet_mode=exclusive; fi
"""

STEP_TIMEOUT = """step_timeout=()
if [ -z "${FSLA_STEP_TIMEOUT_S:-}" ] && [[ "${1:-}" == */@XML@ ]]; then FSLA_STEP_TIMEOUT_S=@XML_SECS@; fi
if [ -n "${FSLA_STEP_TIMEOUT_S:-}" ]; then step_timeout=(timeout --kill-after=30 "$FSLA_STEP_TIMEOUT_S"); fi
"""
#: A TEST'S XML SPAWN (Bazel's generate-xml.sh, run on the test's platform with no timeout of its own: T108's finding):
#: its program, and the timeout an entrypoint runs it under where the router placed it on an executor
XML_PROGRAM = "tools/test/generate-xml.sh"
XML_SECS = 300
STEP_TIMEOUT = STEP_TIMEOUT.replace("@XML@", XML_PROGRAM).replace("@XML_SECS@", str(XML_SECS))

#: THE BOX'S END (T140): the placer places a step on a box when its EXPECTED run fits the box's life
#: (fsla_devtools.graph.placement), so a step whose timeout runs past the box's end is killed there, like any step past
#: its deadline: as a timeout, its result, never a lost worker placed again. The box's end -- its start's cap, the
#: epoch second of its state's `created` plus its `minutes`, the end the placer fits within -- is written on the box at
#: each start (`END_FILE`, `end_line`: fsla_devtools.graph.gpu.start), and every action's entrypoint on a box runs its
#: step under `DEADLINE` (`box_end`): the sooner of its own timeout and the box's end less `END_MARGIN_SECS`, counted
#: when the step begins, after the locks it waited for; killed at the box's end, the step says so on its stderr. A box
#: whose start wrote no end runs every step under its own timeout alone.
END_FILE = "/etc/fsla-box/end"
#: how long before the box's end a step on it is killed: the kill's grace (`timeout --kill-after=30`) and its result's
#: upload, before the box powers off; the placer fits a step's expected run within the same
END_MARGIN_SECS = 90
#: the step's deadline on a box, installed beside the action's entrypoint
DEADLINE_BIN = "/usr/local/bin/fsla-box-deadline"
DEADLINE = """#!/bin/bash
# THE STEP'S DEADLINE ON A BOX (fsla_devtools.graph.boxes.DEADLINE): `fsla-box-deadline OWN CMD...` runs CMD under the
# sooner of its own timeout OWN (empty: none) and the box's end (@END@, less @MARGIN@ s), counted from now; killed at
# the box's end it says so on stderr; the exit code is CMD's, 124 a timeout -- also one that needed the kill after its
# grace, whose `timeout` the kill to its process group ends too (137, seen on the desk lab, T140)
own=$1; shift
end=$(cat @END@ 2>/dev/null || true)
case "$end" in
  ''|*[!0-9]*) if [ -z "$own" ]; then exec "$@"; fi; limit=$own; cut="" ;;
  *) left=$(( end - @MARGIN@ - $(date +%s) )); [ "$left" -ge 1 ] || left=1
     if [ -n "$own" ] && [ "${own%.*}" -le "$left" ] 2>/dev/null; then limit=$own; cut=""; else limit=$left; cut=1; fi ;;
esac
began=$(date +%s)
rc=0; timeout --kill-after=30 "$limit" "$@" || rc=$?
if [ "$rc" = 137 ] && [ $(( $(date +%s) - began )) -ge "${limit%.*}" ]; then rc=124; fi
if [ "$rc" = 124 ] && [ -n "$cut" ]; then
  at=$(date -u -d "@$end" +%FT%TZ)
  echo "fsla-box: the step was killed at the box's end, $limit s after it began (the box ends $at," \\
    "less @MARGIN@ s; its own timeout ${own:-none})" >&2
fi
exit "$rc"
"""


def deadline_script(end_file: str = END_FILE) -> str:
    """`DEADLINE` reading the box's end from `end_file`."""
    return DEADLINE.replace("@END@", end_file).replace("@MARGIN@", str(END_MARGIN_SECS))


def box_end(deadline: str = DEADLINE_BIN, end_file: str = END_FILE) -> str:
    """The entrypoint's lines after `STEP_TIMEOUT` on a box (bash): where the box's end is written, the step runs under
    its deadline (`DEADLINE`, at `deadline`), its own timeout handed to it."""
    return f'if [ -r {end_file} ]; then step_timeout=({deadline} "${{FSLA_STEP_TIMEOUT_S:-}}"); fi\n'


def end_line(end: float, end_file: str = END_FILE) -> str:
    """The shell line that writes the box's end, the epoch second `end`, on the box (`END_FILE`)."""
    return f"mkdir -p {Path(end_file).parent} && echo {int(end)} > {end_file}"


def step_run(command: str, lock: str = "", after: str = "") -> str:
    """The entrypoint's last lines: `command` under the step's own timeout (`STEP_TIMEOUT`) inside the locks it holds
    (`lock`, a command prefix: its wait is no part of the step's time), a timeout reported to the worker as one, then
    `after` (lines reading `$rc`), the command's exit code the action's."""
    return (f"rc=0\n{lock}\"${{step_timeout[@]}}\" {command} || rc=$?\n"
            "if [ \"$rc\" = 124 ] && [ ${#step_timeout[@]} -gt 0 ] && [ -n \"${FSLA_SIDE_CHANNEL:-}\" ]; then\n"
            f"  echo '{{\"failure\": \"timeout\"}}' > \"$FSLA_SIDE_CHANNEL\"\nfi\n{after}exit \"$rc\"\n")


#: THE WORKER'S COMMANDS on a box whose image runs it as a systemd unit (a provider's `worker` replaces them)
WORKER = {
    "restart": "systemctl restart fsla-box-relay.service fsla-box-worker.service",
    "registered": "journalctl -u fsla-box-worker.service --since '-10min' --no-pager -o cat | "
                  "grep -ciE 'connected to scheduler|worker registered|registered with' || true",
    "active": "systemctl is-active fsla-box-worker.service",
    "end": "",
}
#: THE BOX-SIDE IDLE GUARD (bash; `@HOLD@` the hold's file, `@MARKS@` the action marks, `@ROOT@` the box's root,
#: `@END@` how the box ends itself, `@POLL@` seconds between reads): the box ends itself once its work directory holds no
#: action and the last action began (or, before any, the guard was armed) more than the hold plus `IDLE_MARGIN_SECS` ago;
#: a hold that is absent or not a number ends nothing (the box's own `shutdown -h` at its cap is its absolute end).
#: `fsla-box-idle once` reads once and exits 0 where the box would end now (its tests)
HOLD_FILE = "/etc/fsla-box/idle-hold"
IDLE_MARGIN_SECS = 120
IDLE_GUARD = """#!/bin/bash
# THE BOX-SIDE IDLE GUARD (fsla_devtools.graph.boxes.IDLE_GUARD): no action in flight and none begun for the idle hold
# (@HOLD@, written at the box's start and at each change) plus @MARGIN@ s -> the box ends itself, whatever the desk does
set -u
marks=@MARKS@; work=@ROOT@/work; hold_file=@HOLD@; margin=@MARGIN@
mkdir -p "$marks"; [ -e "$marks/armed" ] || touch "$marks/armed"
idle_end() {
  hold=$(cat "$hold_file" 2>/dev/null) || { said "no idle hold at $hold_file"; return 1; }
  case "$hold" in ''|*[!0-9]*) said "the idle hold is not a number: $hold"; return 1 ;; esac
  last=$(stat -c %Y "$marks/last-action" 2>/dev/null || stat -c %Y "$marks/armed")
  age=$(( $(date +%s) - last ))
  [ "$age" -ge $(( hold + margin )) ] || return 1
  held=$(ls -A "$work" 2>/dev/null | head -5 | tr '\n' ' ')
  # what keeps a box past its hold, said once a change (GPU session 4: a sandbox lived to its cap, nothing said why)
  if [ -n "$held" ]; then said "past its hold ($age s), held up by $work: $held"; return 1; fi
}
said() {
  [ "$(cat "$marks/held-by" 2>/dev/null)" = "$1" ] && return 0
  printf '%s' "$1" > "$marks/held-by"
  echo "fsla-box-idle: $(date -u +%FT%TZ) $1"
}
if [ "${1:-}" = once ]; then idle_end; exit $?; fi
while sleep @POLL@; do
  if idle_end; then
    echo "fsla-box-idle: $(date -u +%FT%TZ) no action for its hold $(cat "$hold_file") s + @MARGIN@ s: the box ends"
    @END@
    exit 0
  fi
done
"""


def idle_guard(root: str, end: str, poll: int = 30, marks: str = MARKS, hold_file: str = HOLD_FILE) -> str:
    """The box-side idle guard's script (`IDLE_GUARD`) for a box whose root is `root` and which ends itself by `end`."""
    return (IDLE_GUARD.replace("@MARKS@", marks).replace("@ROOT@", root).replace("@HOLD@", hold_file)
            .replace("@MARGIN@", str(IDLE_MARGIN_SECS)).replace("@POLL@", str(poll)).replace("@END@", end))


def _modules() -> dict:
    from fsla_devtools.graph import box_modal, box_nebius

    return {"modal": (box_modal.SETTINGS, box_modal.Modal), "nebius": (box_nebius.SETTINGS, box_nebius.Nebius)}


def schemas() -> dict[str, dict[str, Setting]]:
    """Each provider kind's settings (its own, its constants among them: `hold_settings`), with every provider's."""
    return {kind: settings | STOPPED_SETTINGS | BOOK_SETTINGS | PLACEMENT_SETTINGS
            for kind, (settings, _) in _modules().items()}


def sandbox_holds(kind: str) -> tuple[str, ...]:
    """The sandbox features (fsla_devtools.graph.worker.SANDBOX) a provider kind's actions can hold (its `sandbox_holds`,
    every one by default): an entry naming another is refused, so a declared feature is a guarantee."""
    from fsla_devtools.graph import worker

    return tuple(getattr(_modules().get(kind, (None, None))[1], "sandbox_holds", worker.SANDBOX))


def withheld(kind: str) -> tuple[str, ...]:
    """The grants a provider kind's boxes cannot offer (its `withholds`): a platform it serves granting one is refused."""
    return tuple(getattr(_modules().get(kind, (None, None))[1], "withholds", ()))


def hold(settings: dict, bound: float | None = None) -> int:
    """THE IDLE HOLD in seconds: the provider's configured `idle_secs` (its settings filled), never past `bound` (the
    money left, the box's lifetime)."""
    secs = float(settings["idle_secs"])
    if bound is not None:
        secs = min(secs, bound)
    return max(0, int(round(secs)))


def start_secs(settings: dict, resume: bool = False, rebuild: bool = False) -> tuple[float, str]:
    """THE START a provider makes, its configured seconds and its kind (`START_KINDS`, as its settings filled name
    them): a rebuild of the image where one is owed and the provider names one, else a resume of a stopped box where it
    names one, else a create."""
    kinds = settings["start_secs"]
    kind = "rebuild" if rebuild and "rebuild" in kinds else "resume" if resume and "resume" in kinds else "create"
    return float(kinds[kind]), kind


def median(values: list[float]) -> float:
    recent = sorted(values)
    mid = len(recent) // 2
    return recent[mid] if len(recent) % 2 else (recent[mid - 1] + recent[mid]) / 2


def provider(kind: str, settings: dict) -> Provider:
    """The provider of `kind` on its (validated) settings."""
    makers = {kind: maker for kind, (_, maker) in _modules().items()}
    if kind not in makers:
        raise SystemExit(f"no box provider of kind {kind!r}; the kinds are {sorted(makers)}")
    return makers[kind](filled(schemas()[kind], settings))


# -- the spend book --------------------------------------------------------------------------------------------------


class Book:
    """THE SPEND BOOK, a provider's (`book`): `{"ceiling", "billed": {"dollars", "as_of", "by_month"}?, "sessions":
    [...]}`, COUNTING ACTUAL DOLLARS (Blake, 2026-12-02: the budget is actual dollars, never booked at cap prices). A
    session's `dollars` are its minutes at the provider's real price when it was booked (`priced`: "price", with
    `price_dph` and `price_source`) or, once a bill covers it, its billed dollars (`priced`: "billed"); `capped` is the
    figure at the cap prices it was once booked at, kept beside it, and a session with no `priced` is still at them.
    Spent is the provider's billed total as of its reconciliation plus every session since, or every session where
    none is reconciled; a start whose worst case, at the real price, passes the ceiling is refused before anything is
    rented."""

    def __init__(self, path: str | Path):
        #: absolute, so no later git call or write follows the process's directory (a relative `book` once committed
        #: into whichever worktree the command ran in)
        self.path = Path(path).expanduser().absolute()

    def read(self) -> dict:
        if not self.path.is_file():
            raise SystemExit(f"the spend book {self.path} is missing: a box is rented against a ceiling -- the provider "
                             "entry's `ceiling` makes the book on first use, or write it as {\"ceiling\": dollars, "
                             "\"sessions\": []}")
        return json.loads(self.path.read_text())

    def spent(self) -> float:
        book = self.read()
        billed = book.get("billed")
        if not billed:
            return round(sum(s["dollars"] for s in book["sessions"]), 4)
        return round(billed["dollars"] + sum(s["dollars"] for s in book["sessions"] if _after_bill(s, billed)), 4)

    def left(self) -> float:
        return round(self.read()["ceiling"] - self.spent(), 4)

    def booked(self) -> float:
        """Every session's dollars, actual where it is priced, reconciled or not."""
        return round(sum(s["dollars"] for s in self.read()["sessions"]), 4)

    def at_cap(self) -> list[dict]:
        """The sessions still counted at their cap prices (no `priced`) that spent counts: those since the bill's date,
        or every one where there is no bill."""
        book = self.read()
        since = (book.get("billed") or {}).get("as_of", "")
        return [s for s in book["sessions"] if s["date"] > since and not s.get("priced")]

    def summary(self) -> str:
        """The book as one line, each figure read from it, in ACTUAL DOLLARS: what its sessions add to, what is spent
        against the ceiling (the billed total as of its reconciliation plus the sessions since), and the ceiling; the
        sessions still at their cap prices (no real price yet) are said."""
        book, spent = self.read(), self.spent()
        billed = book.get("billed")
        how = (f"billed ${billed['dollars']:.2f} as of {billed['as_of']} + ${spent - billed['dollars']:.2f} of sessions since"
               if billed else "nothing billed yet: every session at its own price")
        capped = self.at_cap()
        left = f"; {len(capped)} sessions still at cap prices (${sum(s['dollars'] for s in capped):.2f})" if capped else ""
        return (f"the book {self.path.name}: ${self.booked():.2f} in its sessions; ${spent:.2f} spent of its "
                f"${book['ceiling']:.2f} ceiling ({how}{left}), all actual dollars")

    def month(self, now: dt.datetime | None = None) -> float:
        """The calendar month's (UTC, of `now`) spend in actual dollars: its sessions, or, where the book is reconciled
        within the month, the billed total of the month as of then (`by_month`, from the bill's parts; the whole billed
        total where it gives none, which only overstates the month) plus the month's sessions since."""
        stamp = (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m")
        book = self.read()
        sessions = [s for s in book["sessions"] if s["date"].startswith(stamp)]
        billed = book.get("billed")
        if billed and billed["as_of"].startswith(stamp):
            month = (billed.get("by_month") or {}).get(stamp, billed["dollars"])
            return round(month + sum(s["dollars"] for s in sessions if _after_bill(s, billed)), 4)
        return round(sum(s["dollars"] for s in sessions), 4)

    def refuse(self, worst: float, run: float | None = None, month: float | None = None) -> None:
        """Refuse a start whose worst case passes the ceiling, its own cap `run`, or with this month's sessions the
        month's cap `month` (a provider's `limits`)."""
        spent, ceiling = self.spent(), self.read()["ceiling"]
        if spent + worst > ceiling:
            raise SystemExit(f"refused, nothing rented: ${spent:.2f} spent, this box up to ${worst:.2f}, the ceiling "
                             f"${ceiling:.2f} ({self.path})")
        if run is not None and worst > run:
            raise SystemExit(f"refused, nothing rented: this start up to ${worst:.2f}, a start's cap ${run:.2f} (fewer "
                             "minutes, or the provider's run_usd)")
        this_month = self.month()
        if month is not None and this_month + worst > month:
            raise SystemExit(f"refused, nothing rented: ${this_month:.2f} booked this month, this start up to "
                             f"${worst:.2f}, the month's cap ${month:.2f} ({self.path})")

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """The book's own lock (`.<name>.lock` beside it), held around every read-modify-write: two worktrees booking
        at once lose no session."""
        fd = os.open(self.path.with_name(f".{self.path.name}.lock"), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def record(self, entry: dict) -> None:
        """A session booked, under the book's lock, its new text durable before it replaces the old (`_write`)."""
        with self._locked():
            book = self.read()
            book["sessions"].append({"date": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), **entry})
            self._write(book)

    def _write(self, book: dict) -> None:
        """The book's new text through a temporary file, synced, renamed over it and the directory synced: a crash leaves
        the old book or the new one, never a torn one."""
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            f.write(json.dumps(book, indent=1) + "\n")
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)
        fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def note(self, key: str, entry: dict) -> None:
        """An event booked under `key` (`retries`: a step placed again after an attempt without a result), under the
        book's lock: no dollars of its own -- the time it runs is its box session's."""
        with self._locked():
            book = self.read()
            book.setdefault(key, []).append({"date": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                                             **entry})
            self._write(book)

    def reconcile(self, billed: Billed) -> dict:
        """THE RECONCILIATION: the provider's billed total as of its date replaces the booked sessions up to then
        (`spent`, `month`), with what the book had counted to then beside it; each session the bill's parts name is
        repriced at its billed dollars (`reprice`); returns the record (`repriced`: how many)."""
        with self._locked():
            book = self.read()
            #: a session that began before the bill's date is in it (its part), though it ended, and was booked, after
            before = [s for s in book["sessions"] if s["date"] <= billed.as_of
                      or _when(s["date"]) - s.get("minutes", 0) * 60 < _when(billed.as_of)]
            booked = round(sum(s["dollars"] for s in before), 4)
            attributed = attribute(billed.items, before)
            record = {"dollars": round(float(billed.dollars), 4), "as_of": billed.as_of, "source": billed.source,
                      "booked_to_then": booked,
                      "checked": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), **attributed,
                      **({"by_month": by_month(billed.items)} if billed.items else {})}
            record["repriced"] = reprice(before, attributed.get("by_session", []))
            record["sessions_in_bill"] = len(before)
            book["billed"] = record
            self._write(book)
        return record

    def publish(self, message: str) -> str:
        """The book committed in the git checkout that holds it, found from the book's own path (never the process's
        directory or a GIT_* variable: a booking made by a command running in another repository's worktree commits
        nowhere else), that file alone, and pushed where that commit is the branch's only one ahead of its upstream.
        Refuses, committing nothing, where the book is in no checkout or is not inside the checkout git names for it;
        says what it did."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") or k in ("GIT_SSH", "GIT_SSH_COMMAND")}
        here = self.path.resolve().parent

        def git(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, timeout=300, env=env)

        try:
            top = git("rev-parse", "--show-toplevel")
            if top.returncode:
                return "not in a git checkout"
            root = Path(top.stdout.strip()).resolve()
            if not self.path.resolve().is_relative_to(root):
                return f"not committed: the book is not inside the checkout {root}"
            name = self.path.resolve().name
            git("add", "--", name)
            done = git("commit", "-q", "-m", message, "--", name)
            if done.returncode:
                return f"not committed: {(done.stderr or done.stdout).strip()[-300:]}"
            ahead = git("rev-list", "--count", "@{upstream}..HEAD")
            if ahead.returncode or ahead.stdout.strip() != "1":
                return "committed; not pushed (" + ("no upstream" if ahead.returncode else
                                                    f"{ahead.stdout.strip()} commits ahead, not this one alone") + ")"
            pushed = git("push", "-q")
            return "committed and pushed" if pushed.returncode == 0 else \
                f"committed; the push failed: {pushed.stderr.strip()[-300:]}"
        except (OSError, subprocess.TimeoutExpired) as late:
            return f"not published: {late}"


def _when(text: str) -> float:
    """An ISO time (the book's `...Z` form, or a report's), as an epoch; one without a zone is UTC."""
    at = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return (at if at.tzinfo else at.replace(tzinfo=dt.timezone.utc)).timestamp()


def attribute(items: tuple | list, sessions: list[dict]) -> dict:
    """THE BILLED TOTAL BY SESSION: each part of a provider's report given to the one session it names (its VM, by the
    part's resource) or, naming none, the one session its interval overlaps (a session spans its booking's `date` less
    its `minutes`); a part that overlaps several or none stays `unattributed`. Each session's booked dollars beside its
    billed ones, so a start's billing that begins earlier than its provider declares shows as a session billed above
    its booking. Nothing where the report gives no parts."""
    if not items:
        return {}
    spans = []
    for s in sessions:
        end = _when(s["date"]) + 60
        spans.append((s, end - (s.get("minutes", 0) + 1) * 60, end))
    billed: dict[int, float] = {}
    unattributed = 0.0
    for item in items:
        resource = item.get("resource") or ""
        #: a VM's part names its id; its boot disk's names the box (the disk is `<name>-boot`)
        named = [i for i, (s, _, _) in enumerate(spans) if resource and (
            (s.get("vm") and s["vm"] in resource) or (s.get("name") and s["name"] in resource))]
        start, end = _when(item["start"]), _when(item["end"])
        overlap = named or [i for i, (_, a, b) in enumerate(spans) if a < end and start < b]
        if len(overlap) == 1:
            billed[overlap[0]] = billed.get(overlap[0], 0.0) + float(item["dollars"])
        else:
            unattributed += float(item["dollars"])
    return {"by_session": [{"vm": s.get("vm"), "date": s["date"], "booked": s["dollars"],
                            "billed": round(billed.get(i, 0.0), 4)} for i, (s, _, _) in enumerate(spans)],
            "unattributed": round(unattributed, 4)}


def _after_bill(session: dict, billed: dict) -> bool:
    """Whether a session is counted on top of the bill: booked after its date, and not one the bill's parts priced."""
    return session["date"] > billed["as_of"] and session.get("priced") != "billed"


def by_month(items: tuple | list) -> dict[str, float]:
    """A bill's parts summed by the calendar month (UTC) each begins in."""
    months: dict[str, float] = {}
    for item in items:
        month = dt.datetime.fromtimestamp(_when(item["start"]), dt.timezone.utc).strftime("%Y-%m")
        months[month] = round(months.get(month, 0.0) + float(item["dollars"]), 4)
    return months


def reprice(sessions: list[dict], attributed: list[dict]) -> int:
    """Each session (in place) the bill's parts were attributed to, `attributed` its entry in `attribute`'s order, counts
    its billed dollars: `capped` keeps the figure it was booked at, `priced` is "billed". A session with no billed
    part (the bill not yet covering it, or a part shared by several) is left as it is. Returns how many."""
    done = 0
    for session, part in zip(sessions, attributed, strict=False):
        if part["billed"] > 0 and session["vm"] == part["vm"] and session["date"] == part["date"]:
            session.setdefault("capped", session["dollars"])
            session["dollars"], session["priced"] = part["billed"], "billed"
            done += 1
    return done


def book(kind: str, settings: dict) -> Book:
    """A provider entry's spend book: its `book` path, or `books/<kind>.json` in the dev config's directory, made on
    first use with the entry's `ceiling` (a missing book with no ceiling refuses a start, `Book.read`)."""
    from fsla_devtools import config

    path = Path(settings["book"]).expanduser() if settings.get("book") else config.directory() / "books" / f"{kind}.json"
    made = Book(path)
    if not path.is_file() and settings.get("ceiling") is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with made._locked():
            if not path.is_file():
                made._write({"ceiling": float(settings["ceiling"]), "sessions": []})
    return made


# -- the watchdog ----------------------------------------------------------------------------------------------------


def arm_watchdog(script: str, seconds: int, log: Path) -> int:
    """A detached process on this machine that runs `script` (the provider's delete of the box and its disk) after
    `seconds`, whatever becomes of the process that armed it; never disarmed. Returns its pid."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        proc = subprocess.Popen(["bash", "-c", f"sleep {int(seconds)}; echo \"watchdog: $(date -u +%FT%TZ) at the cap\"; "
                                 f"{script}"], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
    return proc.pid


__all__ = ["COMMAND_LABEL", "END_LABEL", "INSTANCE_LABEL", "LAST_USED_LABEL", "RECIPE_LABEL", "ROUTER_LABEL",
           "label_value", "labels",
           "BOOK_SETTINGS", "DEADLINE", "DEADLINE_BIN", "END_FILE", "END_MARGIN_SECS", "HOLD_FILE", "IDLE_GUARD",
           "IDLE_MARGIN_SECS", "PLACEMENT_SETTINGS", "START_KINDS", "STOPPED_SETTINGS", "STEP_ENV", "STEP_TIMEOUT",
           "WORKER", "Billed", "Book", "Box", "Price", "Provider",
           "Setting", "Status", "arm_watchdog", "attribute", "book", "box_end", "by_month", "deadline_script",
           "end_line", "filled", "hold", "hold_settings", "idle_guard", "invalid_settings", "median", "provider",
           "reprice", "schemas", "start_secs", "step_run", "withheld", "box_name"]
