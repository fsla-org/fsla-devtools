"""THE BOX PROVIDERS: one interface every rented GPU box is reached through (Blake, 2026-11-29: no repository names a GPU
provider; behind a platform, devtools holds box providers implementing one interface), so a repository sees only its
execution platforms and switching provider is a dev config change (docs/specs/router/gpu-boxes.md#gpu-boxes).

A provider is a kind of the router's executors (`router.router`'s `{"<kind>": {settings}, "platforms": [...]}`,
fsla_devtools.graph.router) with its settings; `provider(kind, settings)` makes one. Every implementation keeps the
safeguards of the sessions it replaces (the 2026-11-15 rules, after a VM ran 13 hours):
- every call to the provider is logged with its arguments, exit code and reply (`settings["log"]`);
- a start is refused where the provider's spend ever plus its worst case passes its cap (fsla_devtools.graph.spend);
- a detached watchdog on this machine ends the box at its cap and is never disarmed (`arm_watchdog`);
- nothing is counted gone, or stopped, until two independent reads agree (its record by id, and a successful listing),
  the delete repeated until then.
Credentials stay in each provider's own config: a provider's program reads them, this module never does.

THE INTERFACE (`BoxApi`, a vendor's box API; the router's providers are fsla_devtools.graph.providers'):
- `start(image, minutes, command, instance, taken, labels) -> Box`: a box booted from the image family, its watchdog
  armed at `minutes`, its name carrying its provider, start time and the starting command's id (`box_name`) where the
  provider names boxes, and its labels (`labels`, with its end, `END_LABEL`) on the provider;
- `listing() -> [{"id", "name", "state", "labels", "created"}]`: the boxes the provider lists, each with its labels and
  when it was made (epoch seconds, None where the provider says not), or None where it did not answer;
- `label(box, labels) -> bool`: labels added to the box on the provider (a Nebius VM's labels, a Modal sandbox's tags);
- `status(box) -> Status`: its state and address, `verified` when the two reads agree;
- `stop(box)` / `resume(box)`: a stopped box keeps its disk (and its warm cache) and is billed for its disk alone, where
  the provider says so (`BoxApi.stops`); `resume` boots it again;
- `destroy(box) -> bool`: the box and its disk gone, by the two reads;
- `save_image(box, family) -> str`: its boot disk as an image of the family (the box stopped first);
- `cost(running_minutes, minutes) -> dollars`, ACTUAL DOLLARS (Blake, 2026-12-02): at the provider's real price as
  `price` last read it, else at its cap prices; `capped(running_minutes, minutes)` the same minutes at the cap prices;
- `price() -> Price`: its list price of a running hour of its box as configured, from the provider's source of truth
  where it has one, else its own estimate (`Price.source` says which); the machine config's `price_dph` replaces it
  (`price`, cached a day: fsla_devtools.graph.placement);
- `reported() -> Reported`: ITS OWN REPORT OF ITS TOTAL SPEND EVER (Blake, 2026-12-10: "Total spend ever on that
  provider"), before tax and before credits, and the end of the time it holds; `dollars` None with why where it did not
  answer (fsla_devtools.graph.spend reads it in the background and holds every start to the entry's cap with it).

Which provider runs a step is the router's at dispatch (Blake, 2026-11-29: placement lives in the router, by lowest
expected cost: fsla_devtools.graph.placement); no provider is ranked over another.

What a provider may add (fsla_devtools.graph.gpu reads each where it is present):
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
provider's own default, tuned in its entry (`hold`, `start_secs`); a start's seconds are its pool's measured starts
once three of its kind are complete (`boxpool.BoxPool.start_estimate`, the router's database's `cold_starts`).

THE IDLE GUARD ON THE BOX (`IDLE_GUARD`): the box ends itself once no action is in flight and none began for its idle
hold (written on the box at its start and at each change, `HOLD_FILE`) plus `IDLE_MARGIN_SECS`, whatever becomes of
this machine (a desk asleep, rebooted or shut down stops the minder and the watchdog, never the box's own guard); its
absolute end is the box's own `shutdown -h` at its start's cap.
"""
from __future__ import annotations

import re
import subprocess
from collections.abc import Collection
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
class Reported:
    """A provider's own report of its total spend ever, before tax and credits (`dollars`), the end of the time it holds
    (`as_of`, epoch seconds), and its source; or none (`dollars` None) and why."""

    dollars: float | None
    as_of: float | None
    source: str
    why: str = ""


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


class BoxApi(Protocol):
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
    def reported(self) -> Reported: ...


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
#: THE SPEND'S CAP, every provider's (fsla_devtools.graph.spend; Blake, 2026-12-10: "Total spend ever on that provider,
#: and we need to keep raising it if we want to spend more"): an entry with none refuses every start
SPEND_SETTINGS = {
    "spend_cap_usd": Setting("float?", None, "the provider's total spend ever, before tax and credits, it may reach: a "
                             "start or a step whose worst case would pass it is refused; raised by hand to spend more"),
}


def report_settings(report_secs: int, report_lag_secs: int) -> dict[str, Setting]:
    """A PROVIDER'S REPORT'S CONSTANTS, with its own defaults: how often the router reads its report of its spend ever,
    and how far behind the report may be (the session log counts that span again: fsla_devtools.graph.spend)."""
    return {
        "report_secs": Setting("int", report_secs, "how often the router reads the provider's report of its spend ever"),
        "report_lag_secs": Setting("int", report_lag_secs, "how far behind its read the provider's report may be: the "
                                   "router's session log counts that span as well, the safe side"),
    }


#: THE PLACEMENT'S SETTINGS, every provider's (fsla_devtools.graph.placement): a price in place of the provider's own,
#: and the card model its boxes hold, which a platform naming a `card` needs
PLACEMENT_SETTINGS = {
    "price_dph": Setting("float?", None, "the list price of a running hour of its box, in place of the provider's own "
                         "(its API's, else its estimate)"),
    "card": Setting("str?", None, "the card model its boxes hold, as a router.gpu_platforms entry's `card` names it"),
    "provider": Setting("str?", None, "the provider the entry's boxes are rented from (`nebius`, `modal`), where its kind "
                        "names another pool of that provider (`nebius-b200`); none: its kind is the provider"),
    "account": Setting("str?", None, "the provider account the entry's pool draws on: pools naming one account share its "
                       "spend cap, its report of its spend and its prices (`boxpool.Account`); none: its kind"),
    "max_boxes": Setting("int", 1, "the boxes the entry runs at once (T401: each its own VM, state, tunnels and worker; the "
                         "placer starts another where steps wait on a busy one longer than a box starts, under this "
                         "count; the spend cap is the entry's, every box's spend counted)"),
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
#: router reads of a box from its provider's own listing (`BoxApi.listing`), set at its create (`labels`) and added to
#: where it changes (`BoxApi.label`): the router whose box it is (`router.ident`), the executor's instance it is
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


def vendor(kind: str, settings: dict) -> str:
    """The provider a pool's entry rents its boxes from: its `provider` setting, else its kind (`nebius-b200` of
    provider `nebius` is a second Nebius pool)."""
    return settings.get("provider") or kind


def account(kind: str, settings: dict) -> str:
    """The provider account a pool's entry draws on: its `account` setting, else its kind."""
    return settings.get("account") or kind


def schema(kind: str, settings: dict) -> dict[str, Setting]:
    """The settings of a pool's entry: its provider's (`vendor`)."""
    return schemas()[vendor(kind, settings)]


def schemas() -> dict[str, dict[str, Setting]]:
    """Each provider kind's settings (its own, its constants among them: `hold_settings`), with every provider's."""
    return {kind: settings | STOPPED_SETTINGS | SPEND_SETTINGS | PLACEMENT_SETTINGS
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


def provider(kind: str, settings: dict) -> BoxApi:
    """The provider of the pool `kind` (its `vendor`) on its (validated) settings."""
    makers = {name: maker for name, (_, maker) in _modules().items()}
    name = vendor(kind, settings)
    if name not in makers:
        raise SystemExit(f"no box provider {name!r}; the providers are {sorted(makers)}")
    return makers[name](filled(schemas()[name], settings))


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
           "SPEND_SETTINGS", "DEADLINE", "DEADLINE_BIN", "END_FILE", "END_MARGIN_SECS", "HOLD_FILE", "IDLE_GUARD",
           "IDLE_MARGIN_SECS", "PLACEMENT_SETTINGS", "START_KINDS", "STOPPED_SETTINGS", "STEP_ENV", "STEP_TIMEOUT",
           "WORKER", "Box", "BoxApi", "Price", "Reported",
           "Setting", "Status", "arm_watchdog", "box_end", "deadline_script",
           "end_line", "filled", "hold", "hold_settings", "idle_guard", "invalid_settings", "median", "provider",
           "report_settings", "schemas", "start_secs", "step_run", "withheld", "box_name"]
