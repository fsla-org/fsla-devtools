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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from . import Cell, Rule, assert_planted_errors_fail, assert_slots_close
from .drawn import Drawn, Space

#: the environment variable a comparison's test target hands its arm in, as JSON
ARM_ENV = "FSLA_COMPARISON_ARM"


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


class SlotsFailed(AssertionError):
    """An arm whose slots failed their comparison: ``slots`` names each, in the reference's order; the text is theirs."""

    def __init__(self, slots: list[str], text: str):
        super().__init__(text)
        self.slots = slots


def _run(pair: Pair, cell, params: Mapping[str, Any], refuses: str | None, teeth: bool) -> None:
    """One cell of an arm: the call refused by its expected text, or every slot of the reference compared."""
    contract = pair.serves(cell)
    if refuses is not None and contract is None:
        raise AssertionError(f"{cell.name}: the arm expects a refusal ({refuses!r}) and the pair's contract serves the cell")
    expected = refuses if refuses is not None else contract
    if expected is not None:
        call = pair.prepare(cell, params)
        try:
            pair.subject(call)
        except Exception as ex:  # noqa: BLE001 -- the refusal is the expected outcome, matched by its text
            if re.search(expected, str(ex)):
                return
            raise AssertionError(f"{cell.name}: refused, but not by {expected!r}: {type(ex).__name__}: {ex}") from ex
        raise AssertionError(f"{cell.name}: the subject served a call it must refuse ({expected!r})")
    _compare(pair, cell, params, teeth)


def _compare(pair: Pair, cell, params: Mapping[str, Any], teeth: bool, inside_space: bool = False) -> None:
    """THE BODY of every arm, fixed or drawn: the call prepared once, the subject and the reference run once each, and
    every slot the reference produced compared under its rule. A cell INSIDE THE SPACE of a drawn arm is one the subject
    must serve: its refusal is a failure."""
    call = pair.prepare(cell, params)
    try:
        got = pair.subject(call)
    except Exception as ex:
        if not inside_space:
            raise
        raise AssertionError(f"{cell.name}: the subject refused a cell inside the space the pair declares "
                             f"({type(ex).__name__}: {ex})") from ex
    want, rule_cells = pair.reference(call)
    if set(got) != set(want):
        raise AssertionError(f"{cell.name}: the subject produced {sorted(got)} and the reference {sorted(want)}")
    if not want:
        raise AssertionError(f"{cell.name}: the reference produced no slot, so nothing was compared")
    unruled = sorted(set(want) - set(pair.slots))
    if unruled:
        raise AssertionError(f"{cell.name}: the pair {pair.name} states no rule for {unruled}")
    failed: dict[str, AssertionError] = {}
    for slot in want:
        try:
            assert_slots_close(got[slot], want[slot], rule=pair.slots[slot], what=f"{cell.name} {slot}",
                               cell=rule_cells.get(slot))
        except AssertionError as ex:
            failed[slot] = ex
    if failed:
        raise SlotsFailed(list(failed), "\n".join(str(ex) for ex in failed.values()))
    if teeth:
        slot = next(s for s in pair.slots if s in want)
        assert_planted_errors_fail(got[slot], want[slot], rule=pair.slots[slot], what=f"{cell.name} {slot}",
                                   cell=rule_cells.get(slot))


def _cell_of(pair: Pair, name: str):
    taken = {c.name: c for c in pair.cells()}
    if name not in taken:
        raise AssertionError(f"the pair {pair.name} takes no cell {name!r}")
    return taken[name]


def check(arm: Arm) -> None:
    """THE ONE TEST BODY, for every arm of every pair: its cell's call prepared once, the subject and the reference run
    once each, and every slot compared under its rule -- or its refusal matched, its teeth shown, its owed failure
    expected (pytest's `xfail`, strict: an owed arm that passes fails). A derived set runs each of its cells so, and
    fails naming every cell that failed. A DRAWN arm runs the same body over cells drawn from the pair's space
    (`fsla_devtools.compare.drawn`)."""
    pair = load(arm.pair)
    if arm.drawn is not None:
        from .drawn import check as check_drawn

        check_drawn(pair, arm)
        return
    if arm.cells is not None:
        failures = []
        for cell in load(arm.cells)():
            try:
                _run(pair, cell, arm.params, None, False)
            except Exception as ex:  # noqa: BLE001 -- every cell of the set is run, and each failure named
                failures.append(f"{cell.name}: {type(ex).__name__}: {ex}")
        if failures:
            raise AssertionError(f"{len(failures)} cells of {arm.cells} failed:\n" + "\n".join(failures))
        return
    cell = _cell_of(pair, arm.cell)
    if arm.owed is None:
        _run(pair, cell, arm.params, arm.refuses, arm.teeth)
        return
    try:
        _run(pair, cell, arm.params, None, arm.teeth)
    except Exception as ex:  # noqa: BLE001 -- the owed failure is judged against how the arm says it fails
        if arm.failing is not None:
            matched = isinstance(ex, SlotsFailed) and set(ex.slots) == set(arm.failing)
            stated = f"the comparison of slots {list(arm.failing)} fails"
        else:
            matched = re.search(arm.raises, f"{type(ex).__name__}: {ex}") is not None
            stated = f"a failure matching {arm.raises!r}"
        if not matched:
            raise AssertionError(f"{arm.cell}: owed ({arm.owed}) for {stated}, and it fails another way: "
                                 f"{type(ex).__name__}: {ex}") from ex
        import pytest

        pytest.xfail(f"owed: {arm.owed} ({type(ex).__name__}: {ex})")
    raise AssertionError(f"{arm.cell}: the arm is owed ({arm.owed}) and passes: it is owed no more")


__all__ = ["ARM_ENV", "Arm", "Pair", "check", "load"]
