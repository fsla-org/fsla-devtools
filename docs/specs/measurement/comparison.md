---
id: measurement/comparison
spec: Two things are compared under a tolerance rule, slot by slot, by one primitive; a pair of a subject and its reference is declared once and its arms are Bazel targets, a target a cell, each running the one test.
applies-to:
  - "fsla_devtools/compare/**"
  - "bazel/private/build/comparison.bzl"
---
## What

### <a id="the-comparison"></a>The comparison

ANY TWO THINGS COMPARED UNDER THE TOLERANCE RULES -- a kernel against its fp64 oracle, a fused launch against its
composition, one commit's surface against another's -- are compared by ONE PRIMITIVE, `fsla_devtools.compare`. A RULE
(`fsla_devtools.compare.Rule`: a name, its clauses, an optional `derive`) is a function of the reference's output and
the CELL (`fsla_devtools.compare.Cell`: the facts the output does not carry, an operand magnitude and an upstream
seam's declared error, `upstream_atol`, added to every clause) that returns each slot's CLAUSES
(`fsla_devtools.compare.Clause`, an `(atol, rtol)` pair, either optional): a slot passes a clause when its absolute
error is at most `atol` OR its relative error at most `rtol`, and must pass every clause, so its allowance is the
smallest clause's (`fsla_devtools.compare.allowances`). A slot whose allowance is zero must be exact and a slot not
finite on either side fails. `fsla_devtools.compare.assert_slots_close` holds two outputs to a rule and names how many
slots failed, the worst one, its error against its allowance and the clause that set it;
`fsla_devtools.compare.assert_planted_errors_fail` shows a rule has teeth on an output that passes (the median slot
wiped, the sixteen smallest allowances exceeded by half, and each clause exceeded where it binds); where
`fsla_devtools.compare.MARGINS_FILE` is set, every comparison appends one JSON line: the worst passing error over its
allowance, the slots each clause bound and the frontier a rule's clauses are read off (`fsla_devtools.compare.frontier_rtols`).
A workspace's rules, their derivations and the cells that feed them are its own, beside its kernels; the form and the
comparison are this module's. The diff's `per-slot` strategy is the same primitive ([the diff](diff.md#the-diff)).

**A PAIR** (`fsla_devtools.compare.pair.Pair`) is a workspace's declaration of two things compared, written once,
beside its kernel's tests:

```python
carry = Pair(
    name="carry",
    cells=lambda: carry_cells(tier="oracle"),   # the cells it takes
    prepare=prepare,       # (cell, params) -> call: its operands, drawn once
    subject=subject,       # (call) -> {"num": T, "den": T, "state": T}
    reference=reference,   # (call) -> ({"num": T, ...}, {"num": Cell, ...}): each slot and the cell its rule reads
    slots={"num": CARRY_NUM, "den": CARRY_DEN, "state": CARRY_STATE},
    serves=serves,         # (cell) -> None, or the text the subject's refusal of the cell must match
)
```

**THE ONE TEST** (`fsla_devtools.compare.pair.check`) runs an ARM (`fsla_devtools.compare.pair.Arm`): the pair, one
registry cell (or a DERIVED SET, a `module:function` returning cells, one test over each), the call's parameters (how
it runs: a storage order, a forced tile; never an input, which is the cell's) and its form. The call is prepared once,
the subject and the reference run once each, and every slot the reference produced is compared under its rule, the
subject producing the same slots; a cell whose call the pair's contract (`serves`) refuses is held to that refusal
instead. Its forms: `refuses` passes only where the subject refuses the call by that text; `owed` is pytest's expected
failure while the arm fails, and a failure once it passes; `teeth` also plants errors on the first slot's output. The
test runs in one process under pytest, a workspace's test file of two lines:

```python
from fsla_devtools.compare.pair import Arm, check

def test_the_subject_is_the_reference():
    check(Arm.from_env())
```

**THE DECLARATION** (`comparison` and `arm`, `bazel/defs.bzl`): a pair's arms are declared in Bazel by cell, and each
arm is a test target of its own, `<name>.<cell>` (a derived set's `<name>.<set>`), a `pytest_tier` of the test file
handed its arm as JSON (`FSLA_COMPARISON_ARM`); an arm's cell not in the registry (`cells.bzl`'s `CELLS`, `registry`)
fails the declaration at load. A failure names its cell in its target, Bazel caches each arm on its own, and the arms
are the pair's coverage. No target groups them: a run selects them by their tags and their device by their `needs`.
The same macro declares two sides' comparison -- another commit's surface, the cross-commit diff -- as the diff's
verdict `<name>` and its gate `<name>_test`, with per-slot `rules`: a quantity's rule (`module:RULE` of the
reference's bundle), evaluated by the reference side on its own output.

```python
comparison(
    name = "oracle",
    pair = "tests.oracle.pairs.carry:carry",
    test = "tests/oracle/test_oracle_arm.py",
    registry = CELLS,
    arms = [
        arm("carry-alt-k4-256x256-T2048-dv32-carried"),
        arm("carry-dense-64x64-T2048-carried", params = {"fold_tile": "shared"}),
        arm("carry-dead-16x16-T16-carried", refuses = "whole 64-token tiles"),
        arm("carry-alt-k4-256x256-T1024", teeth = True),
    ],
    derived = {"corners": "tests.unit.prefill_corners:carry_corners"},
    needs = ["sm_90a"],
    tags = ["oracle"],
    data = [...],
    venv = VENV,
)
comparison(name = "diff_carry", left = "@candidate//:side_carry", right = "@baseline//:side_carry",
           strategy = "per-slot", rules = {"num": "tests.oracle.tolerances:CARRY_NUM"}, venv = VENV)
```

## Why

Blake: "its not jsut for carry oracle, its for all oracles. its a generic system for anything where there are two
things you want to compare with our tolerance rules".

Blake: "the oracle test for each kernel is just one test that takes in a cell, does the call to the provided kernel and
oracle, and then applies the comparison rules to their outputs slot by slot. its generic, and we just declare its arms in
bazel by cell".
