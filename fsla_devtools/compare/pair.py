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
fails; `teeth` also shows the first slot's rule fails planted errors on the subject's own output. A workspace's Bazel
declaration makes one test target an arm (`bazel/defs.bzl`'s `comparison`) and hands it the arm as JSON in
`FSLA_COMPARISON_ARM`; the test reads it (`Arm.from_env`) and runs `check`:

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

from . import Cell, Rule, assert_planted_errors_fail, slots_close
from .drawn import Drawn, Space

#: the environment variable a comparison's test target hands its arm in, as JSON
ARM_ENV = "FSLA_COMPARISON_ARM"
#: THE FIELDS OF AN ARM THAT SAY WHAT RUNS (`run`): the pair, the cell or the derived set, the call's parameters. A
#: comparison's batch is handed these alone (bazel/private/macro/comparison.bzl's `_RUNS`), so the rest -- what the arm
#: expects -- is its test's, and changing it runs nothing again
RUNS = ("pair", "cell", "cells", "params")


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
    ``owed``, ``teeth``)."""

    pair: str
    cell: str | None = None
    cells: str | None = None
    params: dict = field(default_factory=dict)
    refuses: str | None = None
    owed: str | None = None
    #: an owed arm's expected failure: the slots whose comparison fails (``failing``), or the text of the failure
    #: ``"<ExceptionName>: <message>"`` must match (``raises``, a regular expression, searched)
    failing: tuple[str, ...] | None = None
    raises: str | None = None
    teeth: bool = False
    drawn: Drawn | None = None

    def __post_init__(self):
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
        if self.drawn is not None and (self.refuses is not None or self.owed is not None or self.teeth):
            raise ValueError(f"a drawn arm's cells take their expectation from the pair's space; got {self}")
        if self.refuses is not None and (self.owed is not None or self.teeth):
            raise ValueError(f"a refusal arm compares nothing, so it is neither owed nor planted; got {self}")
        if self.cells is not None and (self.refuses is not None or self.owed is not None or self.teeth):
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
    rule (`fsla_devtools.compare.slots_close`: the numbers the rule judged), then the first ruled slot's rule shown planted
    errors where every slot passed (``teeth``, judged only for an arm that asks). Where the contract refuses the cell,
    only the subject runs: its refusal is the outcome. Every exception is recorded where it was raised (``error``), never
    raised: what the arm expected is the judgment's (`judge`)."""
    out = {"cell": cell.name, "serves": contract, "error": None, "slots": None, "teeth": None}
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
    if not any(s["message"] for s in out["slots"]):
        slot = next(s for s in pair.slots if s in want)
        try:
            assert_planted_errors_fail(got[slot], want[slot], rule=pair.slots[slot], what=f"{cell.name} {slot}",
                                       cell=rule_cells.get(slot))
            out["teeth"] = {"slot": slot, "message": None}
        except Exception as ex:  # noqa: BLE001 -- a rule without teeth is the teeth arm's failure, recorded
            out["teeth"] = {"slot": slot, "message": f"{ex}" if isinstance(ex, AssertionError) else
                            f"{type(ex).__name__}: {ex}"}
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


def _cell_failure(o: dict, refuses: str | None, teeth: bool) -> Failure | None:
    """One cell's outcome against its form: held to its refusal (the arm's ``refuses``, else the pair's contract), or
    every slot passing and, for ``teeth``, the planted errors failing. None where it holds."""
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
    failed = [s for s in o["slots"] if s["message"]]
    if failed:
        return Failure("SlotsFailed", "\n".join(s["message"] for s in failed), slots=tuple(s["slot"] for s in failed))
    if teeth and o["teeth"]["message"]:
        return Failure("AssertionError", o["teeth"]["message"])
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


def _process_failure(process: dict) -> Verdict:
    """An arm whose process did not finish: past its timeout, or dead. It fails, owed or not, as a killed test does."""
    if "timeout_s" in process:
        return Verdict(False, f"TimeoutError: the arm ran past its timeout of {process['timeout_s']} s")
    return Verdict(False, f"ArmDied: the arm's process died ({process['died']}) before it recorded an outcome")


def judge(arm: Arm, outcome: dict | None, process: dict | None = None) -> Verdict:
    """THE ARM'S EXPECTATION, applied to its RAW OUTCOME (`run`), standard library alone: a plain arm passes where every
    slot passed; a refusal arm (``refuses``, or the pair's contract) where the subject refused by that text; ``teeth``
    also where the planted errors failed; a derived set where each of its cells held to the contract; an OWED arm is an
    expected failure while it fails for the stated reason (``failing``, those slots and no other, or ``raises``), a
    failure when it fails another way (naming both), and a failure once it passes (it is owed no more). An arm whose
    process timed out or died (``process``) fails, owed or not."""
    if process:
        return _process_failure(process)
    if outcome is None:
        raise ValueError(f"an arm's outcome or its process' failure is judged, and {arm} has neither")
    if arm.cells is not None:
        if outcome.get("error"):
            failure = _raised(outcome["error"])
            return Verdict(False, failure.text, detail=failure.detail)
        failures = [(c["cell"], f) for c in outcome["cells"] if (f := _cell_failure(c, None, False))]
        if failures:
            text = f"AssertionError: {len(failures)} cells of {arm.cells} failed:\n" + "\n".join(
                f"{cell}: {f.text}" for cell, f in failures)
            return Verdict(False, text, detail="".join(f.detail for _cell, f in failures))
        return Verdict(True)
    if arm.owed is None:
        failure = _cell_failure(outcome, arm.refuses, arm.teeth)
        return Verdict(True) if failure is None else Verdict(False, failure.text, detail=failure.detail)
    failure = _cell_failure(outcome, None, arm.teeth)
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


def run(pair: Pair, arm: Arm) -> dict:
    """THE ARM RUN, its RAW OUTCOME: what runs is the arm's cell (or each cell of its derived set) and its parameters
    alone -- its expectation is the judgment's (`judge`), so changing it runs nothing again. A cell's outcome is
    `_cell_outcome`'s; a derived set's is ``{"cells": [...]}``, each of its cells' (or ``{"error": ...}`` where the set
    itself raised)."""
    if arm.drawn is not None:
        raise ValueError(f"a drawn arm runs as one test (`check`), not as an outcome; got {arm}")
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
        return {"cell": arm.cell, "serves": None, "error": _error("cell", ex), "slots": None, "teeth": None}
    return _cell_outcome(pair, cell, arm.params, contract)


def check(arm: Arm) -> None:
    """THE ONE TEST BODY, for every arm of every pair, in one process: the arm run (`run`) and judged (`judge`) -- its
    owed failure pytest's expected failure (`xfail`, strict: an owed arm that passes fails). A DRAWN arm runs the same
    body over cells drawn from the pair's space (`fsla_devtools.compare.drawn`). A comparison's batch (`fsla_devtools.
    compare.batch`) runs the same two halves apart: the run on the device, the judgment in the arm's own test."""
    pair = load(arm.pair)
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


__all__ = ["ARM_ENV", "RUNS", "Arm", "ArmFailed", "Failure", "Pair", "Verdict", "check", "judge", "load", "run"]
