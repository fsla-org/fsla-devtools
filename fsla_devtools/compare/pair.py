"""THE PAIR AND THE ONE TEST: a subject and its reference over a cell, compared slot by slot under each slot's rule, and
the one test body every arm of every pair runs.

A PAIR (`Pair`) is a workspace's declaration of two things compared under its tolerance rules: the cells it takes
(`cells`), how a cell becomes a call (`prepare(cell, params)`: the operands, drawn once), the subject (`subject(call)`:
``{slot: tensor}``), the reference (`reference(call)`: ``({slot: tensor}, {slot: Cell})``, each slot's output and the
cell its rule reads), each slot's rule (`slots`, ``{slot: Rule}``) and the contract (`serves(cell)`: None where the
subject serves the cell, else the text its refusal must match).

An ARM (`Arm`) is one test of a pair: the pair, the cell from the registry (or a derived set, `module:function`, one
test over each cell it returns), the arm's parameters (how the call runs: a storage order, a forced tile), and its
form: an ordinary arm compares every slot the reference produced; `refuses` passes only where the subject refuses the
call by that text; `owed` fails where the arm passes (the arm is owed no more) and is pytest's expected failure where it
fails. A workspace's Bazel declaration makes one test target an arm (`bazel/defs.bzl`'s `comparison`) and hands it the
arm as JSON in `FSLA_COMPARISON_ARM`; the test reads it (`Arm.from_env`) and runs `check`:

    from fsla_devtools.compare.pair import Arm, check

    def test_the_subject_is_the_reference():
        check(Arm.from_env())
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re
import traceback
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from . import Cell, Rule, slots_close, slots_measured
from .drawn import Drawn, Space

#: the environment variable a comparison's test target hands its arm in, as JSON
ARM_ENV = "FSLA_COMPARISON_ARM"
#: THE FIELDS OF AN ARM THAT SAY WHAT RUNS (`run`): the pair, the cell or the derived set, the call's parameters. A
#: comparison's batch is handed these alone (bazel/private/macro/comparison.bzl's `_RUNS`), so the rest -- what the arm
#: expects -- is its test's, and changing it runs nothing again
RUNS = ("pair", "cell", "cells", "params", "paths", "prepare", "relations", "cell_source")


@dataclass(frozen=True)
class Pair:
    """A subject and its reference over a cell, and each slot's rule (the module's docstring)."""

    name: str
    cells: Callable[[], Iterable[Any]]
    prepare: Callable[[Any, Mapping[str, Any]], Any]
    subject: Callable[[Any], Mapping[str, Any]]
    reference: Callable[[Any], tuple[Mapping[str, Any], Mapping[str, Cell]]]
    slots: Mapping[str, Rule]
    serves: Callable[[Any], str | None] = lambda cell: None
    #: the kernel's contract as a space of cells (`fsla_devtools.compare.drawn.Space`), which a drawn arm draws from
    space: Space | None = None


def relation_name(relation: Mapping[str, Any]) -> str:
    """A relation's name, ``"<x>-<y>"``: the reference path, then the subject."""
    return f"{relation['x']}-{relation['y']}"


def load(ref: str):
    """``module:attribute``, imported."""
    module, _, name = ref.partition(":")
    if not module or not name:
        raise ValueError(f"a reference is module:attribute, got {ref!r}")
    return getattr(importlib.import_module(module), name)


@dataclass(frozen=True)
class Arm:
    """One test of a pair: ``pair`` (``module:attribute``), its cell by name or a derived set (``cells``,
    ``module:function``) or cells DRAWN from the pair's space (``drawn``), its parameters, and its form (``refuses``,
    ``owed``)."""

    pair: str | None = None
    cell: str | None = None
    cells: str | None = None
    params: dict = field(default_factory=dict)
    refuses: str | dict | None = None
    owed: str | None = None
    #: an owed arm's expected failure: the slots whose comparison fails (``failing``), or the text of the failure
    #: ``"<ExceptionName>: <message>"`` must match (``raises``, a regular expression, searched)
    failing: tuple[str, ...] | None = None
    raises: str | None = None
    drawn: Drawn | None = None
    #: THE PATHS FORM (`run_paths`): in place of a ``pair``, named ``paths`` (``{name: "module:function"}``, each
    #: ``(call) -> ({slot: tensor}, {slot: Cell})``), the ``prepare`` that makes the call they share, the ``cell_source``
    #: (``module:function``) the cell is read from and the ``relations`` between them (``{"x", "y", "rules"}``, the rule
    #: ``module:attribute`` of ``{slot: Rule}`` or None). A relation's TEST names its ``relation`` (``"x-y"``) and whether it
    #: is ``measure``d; ``refuses`` is then ``{path: text}``, the refusal each named path must record
    paths: dict | None = None
    prepare: str | None = None
    relations: tuple | None = None
    cell_source: str | None = None
    relation: str | None = None
    measure: bool = False

    def __post_init__(self):
        if self.relations is not None:
            object.__setattr__(self, "relations", tuple(dict(r) for r in self.relations))
        if (self.pair is None) == (self.paths is None):
            raise ValueError(f"an arm names the pair or the paths it runs, exactly one; got {self}")
        if self.paths is not None:
            if not (self.prepare and self.cell_source and self.relations is not None and self.cell):
                raise ValueError(f"an arm of paths names one cell, its `prepare`, `cell_source` and relations; got {self}")
            if self.cells is not None or self.drawn is not None:
                raise ValueError(f"an arm of paths is one cell's, not a derived set or a drawn arm; got {self}")
            unknown = sorted({p for r in self.relations for p in (r["x"], r["y"])} - set(self.paths))
            if unknown or (self.relation is not None and self.relation not in {relation_name(r) for r in self.relations}):
                raise ValueError(f"a relation names its paths and an arm its relation; got {self}")
            if self.refuses is not None and (not isinstance(self.refuses, dict) or set(self.refuses) - set(self.paths)):
                raise ValueError(f"an arm of paths refuses by path, {{path: text}}; got {self}")
        elif self.relation is not None or self.measure or isinstance(self.refuses, dict):
            raise ValueError(f"`relation`, `measure` and a refusal by path are an arm of paths'; got {self}")
        if isinstance(self.drawn, dict):
            object.__setattr__(self, "drawn", Drawn(**self.drawn))
        if self.failing is not None:
            object.__setattr__(self, "failing", tuple(self.failing))
        if self.owed is not None and (self.failing is None) == (self.raises is None):
            raise ValueError(f"an owed arm states how it fails, `failing` slots or `raises` text, exactly one; got {self}")
        if self.owed is None and (self.failing is not None or self.raises is not None):
            raise ValueError(f"`failing` and `raises` say how an owed arm fails: the arm is not owed; got {self}")
        if self.failing is not None and not self.failing:
            raise ValueError(f"an arm that fails on its slots names at least one; got {self}")
        if sum(x is not None for x in (self.cell, self.cells, self.drawn)) != 1:
            raise ValueError(f"an arm names a cell, a derived set of cells or a drawn arm, exactly one; got {self}")
        if self.drawn is not None and (self.refuses is not None or self.owed is not None):
            raise ValueError(f"a drawn arm's cells take their expectation from the pair's space; got {self}")
        if self.refuses is not None and self.owed is not None:
            raise ValueError(f"a refusal arm compares nothing, so it is not owed; got {self}")
        if self.cells is not None and (self.refuses is not None or self.owed is not None):
            raise ValueError(f"a derived set's cells take their expectation from the pair's contract; got {self}")

    @classmethod
    def from_json(cls, text: str) -> Arm:
        fields = json.loads(text)
        unknown = sorted(set(fields) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"an arm states {unknown}, which no arm takes")
        return cls(**fields)

    @classmethod
    def from_env(cls) -> Arm:
        """The arm this test target was declared with (`ARM_ENV`)."""
        text = os.environ.get(ARM_ENV)
        if not text:
            raise RuntimeError(f"no arm: {ARM_ENV} is unset, so this test was not started by a comparison's target")
        return cls.from_json(text)


class ArmFailed(AssertionError):
    """An arm judged failed from its outcome (`judge`): the text names what failed, as the run raised it."""


def _error(at: str, ex: BaseException) -> dict:
    """An exception of the run, as its outcome records it: where it was raised, its type, its text and its traceback."""
    return {"at": at, "type": type(ex).__name__, "message": str(ex),
            "traceback": "".join(traceback.format_exception(type(ex), ex, ex.__traceback__))}


def _cell_outcome(pair: Pair, cell, params: Mapping[str, Any], contract: str | None) -> dict:
    """THE BODY of every arm, fixed or drawn, as its RAW OUTCOME: the call prepared once, the subject run once, and -- where
    the pair's ``contract`` serves the cell (None) -- the reference run once and every slot it produced compared under its
    rule (`fsla_devtools.compare.slots_close`: the numbers the rule judged). Where the contract refuses the cell,
    only the subject runs: its refusal is the outcome. Every exception is recorded where it was raised (``error``), never
    raised: what the arm expected is the judgment's (`judge`)."""
    out = {"cell": cell.name, "serves": contract, "error": None, "slots": None}
    at = "prepare"
    try:
        call = pair.prepare(cell, params)
        at = "subject"
        got = pair.subject(call)
        if contract is not None:
            return out
        at = "reference"
        want, rule_cells = pair.reference(call)
        at = "compare"
        if set(got) != set(want):
            raise AssertionError(f"{cell.name}: the subject produced {sorted(got)} and the reference {sorted(want)}")
        if not want:
            raise AssertionError(f"{cell.name}: the reference produced no slot, so nothing was compared")
        unruled = sorted(set(want) - set(pair.slots))
        if unruled:
            raise AssertionError(f"{cell.name}: the pair {pair.name} states no rule for {unruled}")
    except Exception as ex:  # noqa: BLE001 -- the outcome records it; the judgment says whether it was expected
        out["error"] = _error(at, ex)
        return out
    out["slots"] = []
    for slot in want:
        try:
            judged = slots_close(got[slot], want[slot], rule=pair.slots[slot], what=f"{cell.name} {slot}",
                                 cell=rule_cells.get(slot))
        except Exception as ex:  # noqa: BLE001 -- a slot the comparison refuses (two shapes) fails, named
            judged = {"slots": None, "failed": None, "worst": None, "message": f"{type(ex).__name__}: {ex}"}
        out["slots"].append({"slot": slot, **judged})
    return out


def _relation_slots(cell_name: str, relation: Mapping[str, Any], want, rule_cells, got) -> list:
    """One relation's slots compared: the reference path's ``want`` and the subject path's ``got`` slot by slot under the
    relation's rules where it states them (`slots_close`), else with the statistics alone (`slots_measured`). A relation that
    names its ``fields`` compares those slots and fails where either path lacks one; else the paths produce the same slots."""
    if not relation.get("fields") and set(got) != set(want):
        raise AssertionError(f"{cell_name}: the subject produced {sorted(got)} and the reference {sorted(want)}")
    if not want:
        raise AssertionError(f"{cell_name}: the reference produced no slot, so nothing was compared")
    fields = relation.get("fields")
    if fields:
        absent = {"subject": sorted(set(fields) - set(got)), "reference": sorted(set(fields) - set(want))}
        if absent["subject"] or absent["reference"]:
            raise AssertionError(f"{cell_name}: the relation {relation_name(relation)} requests {sorted(fields)}, "
                                 f"which a path lacks: the subject lacks {absent['subject']}, "
                                 f"the reference {absent['reference']}")
        want, got = {k: want[k] for k in fields}, {k: got[k] for k in fields}
    rules = None
    if relation.get("rules") is not None:
        if not relation["rules"]:
            raise AssertionError(f"{cell_name}: the relation {relation_name(relation)} names an empty rules reference")
        rules = load(relation["rules"])
        if not rules:
            raise AssertionError(f"{cell_name}: the relation {relation_name(relation)}'s rules reference "
                                 f"{relation['rules']!r} resolves to {rules!r}, not a mapping of rules")
    if rules is not None and set(want) - set(rules):
        raise AssertionError(f"{cell_name}: the relation {relation_name(relation)} states no rule for "
                             f"{sorted(set(want) - set(rules))}")
    slots = []
    for slot in want:
        what = f"{cell_name} {relation_name(relation)} {slot}"
        try:
            if rules is not None:
                judged = slots_close(got[slot], want[slot], rule=rules[slot], what=what, cell=rule_cells.get(slot))
            else:
                judged = slots_measured(got[slot], want[slot], what=what, cell=rule_cells.get(slot))
        except Exception as ex:  # noqa: BLE001 -- a slot the comparison refuses (two shapes) is named, not raised
            judged = {"slots": None, "failed": None, "worst": None, "message": f"{type(ex).__name__}: {ex}"}
        slots.append({"slot": slot, **judged})
    return slots


def run_paths(arm: Arm) -> dict:
    """THE PATHS ARM RUN, its RAW OUTCOME: the cell read from the arm's ``cell_source``, the call prepared once, EACH PATH RUN
    ONCE, and then every relation evaluated over their outputs (`_relation_slots`) -- a judged relation under its rules
    and every relation's statistics. A path that raises (a refusal included) is recorded by name with where and what it
    raised, and every relation that uses it records that it did not run; the other relations are still evaluated. What
    the arm expected is the judgment's (`judge`)."""
    out = {"cell": arm.cell, "error": None, "paths": {}, "relations": {}}
    at = "cell"
    try:
        taken = {c.name: c for c in load(arm.cell_source)()}
        if arm.cell not in taken:
            raise AssertionError(f"the cell source {arm.cell_source} takes no cell {arm.cell!r}")
        at = "prepare"
        call = load(arm.prepare)(taken[arm.cell], arm.params)
    except Exception as ex:  # noqa: BLE001 -- the outcome records it; the judgment says whether it was expected
        out["error"] = _error(at, ex)
        return out
    made = {}
    for name, ref in arm.paths.items():
        try:
            made[name] = load(ref)(call)
            out["paths"][name] = {"error": None, "slots": sorted(made[name][0])}
        except Exception as ex:  # noqa: BLE001 -- a path's refusal is its outcome, named
            out["paths"][name] = {"error": _error(f"path {name}", ex), "slots": None}
    for relation in arm.relations:
        record = {"x": relation["x"], "y": relation["y"], "rules": relation.get("rules"), "error": None, "slots": None}
        out["relations"][relation_name(relation)] = record
        if relation["x"] not in made or relation["y"] not in made:
            continue
        try:
            want, rule_cells = made[relation["x"]]
            record["slots"] = _relation_slots(arm.cell, relation, want, rule_cells, made[relation["y"]][0])
        except Exception as ex:  # noqa: BLE001
            record["error"] = _error(f"relation {relation_name(relation)}", ex)
    return out


@dataclass(frozen=True)
class Failure:
    """How an arm failed, from its outcome: the failure's type and text (`"<ExceptionName>: <message>"` is what an owed
    arm's `raises` matches), the slots whose comparison failed (its type `SlotsFailed`), and the run's tracebacks."""

    type: str
    message: str
    slots: tuple[str, ...] | None = None
    detail: str = ""

    @property
    def text(self) -> str:
        return f"{self.type}: {self.message}"


def _raised(error: dict) -> Failure:
    return Failure(error["type"], error["message"], detail=error.get("traceback", ""))


def _cell_failure(o: dict, refuses: str | None) -> Failure | None:
    """One cell's outcome against its form: held to its refusal (the arm's ``refuses``, else the pair's contract), or
    every slot passing. None where it holds."""
    error, cell = o["error"], o["cell"]
    contract = o["serves"]
    if refuses is not None and contract is None:
        return Failure("AssertionError", f"{cell}: the arm expects a refusal ({refuses!r}) and the pair's contract "
                                         "serves the cell")
    expected = refuses if refuses is not None else contract
    if expected is not None:
        if error is None:
            return Failure("AssertionError", f"{cell}: the subject served a call it must refuse ({expected!r})")
        if error["at"] != "subject":
            return _raised(error)
        if re.search(expected, error["message"]):
            return None
        return Failure("AssertionError", f"{cell}: refused, but not by {expected!r}: {error['type']}: "
                                         f"{error['message']}", detail=error.get("traceback", ""))
    if error is not None:
        return _raised(error)
    if not o["slots"]:
        return Failure("ComparisonError", f"{cell}: no slots compared")
    broken = [s for s in o["slots"] if s["failed"] is None]
    if broken:
        return Failure("ComparisonError", "\n".join(s["message"] or f"{s['slot']}: missing verdict" for s in broken))
    failed = [s for s in o["slots"] if s["message"]]
    if failed:
        return Failure("SlotsFailed", "\n".join(s["message"] for s in failed), slots=tuple(s["slot"] for s in failed))
    return None


@dataclass(frozen=True)
class Verdict:
    """An arm judged from its outcome: whether it ``passed``, whether it is an ``owed`` arm failing as stated (pytest's
    expected failure), and the ``text`` a test prints -- the failure, or the owed arm's reason -- with ``detail``, the
    run's tracebacks."""

    passed: bool
    text: str = ""
    owed: bool = False
    detail: str = ""
    #: the arm passed with nothing compared: a path refused the cell as the arm states. It is MISSING COVERAGE, reported
    #: as such and never as a pass of the comparison
    missing: bool = False


def _process_failure(process: dict) -> Verdict:
    """An arm whose process did not finish: past its timeout, or dead. It fails, owed or not, as a killed test does."""
    if "timeout_s" in process:
        return Verdict(False, f"TimeoutError: the arm ran past its timeout of {process['timeout_s']} s")
    return Verdict(False, f"ArmDied: the arm's process died ({process['died']}) before it recorded an outcome")


def _relation_outcome(arm: Arm, outcome: dict) -> tuple[Verdict | None, dict | None]:
    """A relation's test of a paths arm's outcome: ``(verdict, None)`` where the relation is decided here -- the cell or a
    path or the relation raised where nothing was expected to, a refusal held or missed, a measured relation passing
    (it fails only on a crash, a nonfinite output or a refusal not stated)
    -- else ``(None, outcome)``, the relation's slots as a
    plain cell's outcome, which a judged relation's form (owed) is applied to."""
    if arm.relation is None:
        raise ValueError(f"a paths arm's test names its relation; got {arm}")
    if outcome.get("error"):
        failure = _raised(outcome["error"])
        return Verdict(False, failure.text, detail=failure.detail), None
    relation = next(r for r in arm.relations if relation_name(r) == arm.relation)
    stated = arm.refuses or {}
    held = []
    for path in (relation["x"], relation["y"]):
        error = outcome["paths"][path]["error"]
        if path in stated:
            if error is None:
                text = f"AssertionError: {arm.cell}: the path {path} served a call it must refuse ({stated[path]!r})"
                return Verdict(False, text), None
            if not re.search(stated[path], error["message"]):
                return Verdict(False, f"AssertionError: {arm.cell}: the path {path} refused, but not by {stated[path]!r}: "
                                      f"{error['type']}: {error['message']}", detail=error.get("traceback", "")), None
            held.append(path)
        elif error is not None:
            failure = _raised(error)
            return Verdict(False, f"{failure.type}: {path}: {failure.message}", detail=failure.detail), None
    if held:
        text = f"the relation {arm.relation} compared nothing: {held} refused the cell as the arm states"
        return Verdict(True, text, missing=True), None
    record = outcome["relations"][arm.relation]
    if record["error"]:
        failure = _raised(record["error"])
        return Verdict(False, failure.text, detail=failure.detail), None
    if not record["slots"]:
        return Verdict(False, f"{arm.cell}: no slots compared"), None
    cell = {"cell": arm.cell, "serves": None, "error": None, "slots": record["slots"]}
    if not arm.measure:
        if not relation.get("rules"):
            return Verdict(False, f"AssertionError: {arm.cell}: the relation {arm.relation} is judged and "
                                  "states no rules"), None
        unjudged = [s["slot"] for s in record["slots"] if s["failed"] is None and not s["message"]]
        if unjudged:
            return Verdict(False, f"AssertionError: {arm.cell}: the judged relation {arm.relation} has no verdict "
                                  f"for {unjudged}"), None
        return None, cell
    #: a finite miss of a rule (`failed` counted) is reported; a comparison that did not run (no count) fails
    broken = [s for s in record["slots"] if s["message"] and s["failed"] is None]
    if broken:
        return Verdict(False, "\n".join(s["message"] for s in broken)), None
    bad = {s["slot"]: s["statistics"]["nonfinite"] for s in record["slots"] if sum(s["statistics"]["nonfinite"].values())}
    if bad:
        return Verdict(False, f"NonfiniteOutput: {arm.cell} {arm.relation}: nonfinite slots {bad}"), None
    summaries = []
    for absolute, unit in ((False, "relative"), (True, "absolute (zero reference)")):
        group = [(s["statistics"]["relative_l2"], s["slot"]) for s in record["slots"]
                 if s["statistics"]["relative_l2_is_absolute"] == absolute]
        if group:
            worst, slot = max(group)
            summaries.append(f"{unit} L2 {worst:.3g} (slot {slot})")
    return Verdict(True, f"measured: {arm.relation} " + ", ".join(summaries)), None


def judge(arm: Arm, outcome: dict | None, process: dict | None = None) -> Verdict:
    """THE ARM'S EXPECTATION, applied to its RAW OUTCOME (`run`), standard library alone: a plain arm passes where every
    slot passed; a refusal arm (``refuses``, or the pair's contract) where the subject refused by that text; a derived
    set where each of its cells held to the contract; an OWED arm is an expected failure while it fails for
    the stated reason (``failing``, those slots and no other, or ``raises``), a failure when it fails
    another way (naming both), and a failure once it passes (it is
    owed no more). An arm whose process timed out or died (``process``) fails, owed or not."""
    if process:
        return _process_failure(process)
    if outcome is None:
        raise ValueError(f"an arm's outcome or its process' failure is judged, and {arm} has neither")
    if arm.paths is not None:
        early, outcome = _relation_outcome(arm, outcome)
        if early is not None:
            return early
    if arm.cells is not None:
        if outcome.get("error"):
            failure = _raised(outcome["error"])
            return Verdict(False, failure.text, detail=failure.detail)
        if not outcome["cells"]:
            return Verdict(False, f"{arm.cells}: empty derived set")
        failures = [(c["cell"], f) for c in outcome["cells"] if (f := _cell_failure(c, None))]
        if failures:
            text = f"AssertionError: {len(failures)} cells of {arm.cells} failed:\n" + "\n".join(
                f"{cell}: {f.text}" for cell, f in failures)
            return Verdict(False, text, detail="".join(f.detail for _cell, f in failures))
        return Verdict(True)
    if arm.owed is None:
        failure = _cell_failure(outcome, None if arm.paths is not None else arm.refuses)
        return Verdict(True) if failure is None else Verdict(False, failure.text, detail=failure.detail)
    failure = _cell_failure(outcome, None)
    if failure is None:
        return Verdict(False, f"AssertionError: {arm.cell}: the arm is owed ({arm.owed}) and passes: it is owed no more")
    if arm.failing is not None:
        matched = failure.slots is not None and set(failure.slots) == set(arm.failing)
        stated = f"the comparison of slots {list(arm.failing)} fails"
    else:
        matched = re.search(arm.raises, failure.text) is not None
        stated = f"a failure matching {arm.raises!r}"
    if not matched:
        return Verdict(False, f"AssertionError: {arm.cell}: owed ({arm.owed}) for {stated}, and it fails another way: "
                              f"{failure.text}", detail=failure.detail)
    return Verdict(True, f"owed: {arm.owed} ({failure.text})", owed=True)


def _cell_of(pair: Pair, name: str):
    taken = {c.name: c for c in pair.cells()}
    if name not in taken:
        raise AssertionError(f"the pair {pair.name} takes no cell {name!r}")
    return taken[name]


def run(pair: Pair | None, arm: Arm) -> dict:
    """THE ARM RUN, its RAW OUTCOME: what runs is the arm's cell (or each cell of its derived set) and its parameters
    alone -- its expectation is the judgment's (`judge`), so changing it runs nothing again. A cell's outcome is
    `_cell_outcome`'s; a derived set's is ``{"cells": [...]}``, each of its cells' (or ``{"error": ...}`` where the set
    itself raised)."""
    if arm.drawn is not None:
        raise ValueError(f"a drawn arm runs as one test (`check`), not as an outcome; got {arm}")
    if arm.paths is not None:
        return run_paths(arm)
    if arm.cells is not None:
        try:
            cells = list(load(arm.cells)())
        except Exception as ex:  # noqa: BLE001 -- the set's own failure is its outcome
            return {"error": _error("cells", ex), "cells": []}
        return {"error": None, "cells": [_cell_outcome(pair, cell, arm.params, pair.serves(cell)) for cell in cells]}
    try:
        cell = _cell_of(pair, arm.cell)
        contract = pair.serves(cell)
    except Exception as ex:  # noqa: BLE001 -- a cell the pair does not take, or a contract that raises, is the outcome
        return {"cell": arm.cell, "serves": None, "error": _error("cell", ex), "slots": None}
    return _cell_outcome(pair, cell, arm.params, contract)


def check(arm: Arm) -> None:
    """THE ONE TEST BODY, for every arm of every pair, in one process: the arm run (`run`) and judged (`judge`) -- its
    owed failure pytest's expected failure (`xfail`, strict: an owed arm that passes fails). A DRAWN arm runs the same
    body over cells drawn from the pair's space (`fsla_devtools.compare.drawn`). A comparison's batch (`fsla_devtools.
    compare.batch`) runs the same two halves apart: the run on the device, the judgment in the arm's own test."""
    pair = load(arm.pair) if arm.pair else None
    if arm.drawn is not None:
        from .drawn import check as check_drawn

        check_drawn(pair, arm)
        return
    verdict = judge(arm, run(pair, arm))
    if verdict.owed:
        import pytest

        pytest.xfail(verdict.text)
    if not verdict.passed:
        raise ArmFailed(verdict.text + (f"\n{verdict.detail}" if verdict.detail else ""))


__all__ = ["ARM_ENV", "RUNS", "Arm", "ArmFailed", "Failure", "Pair", "Verdict", "check", "judge", "load", "relation_name",
           "run", "run_paths"]
