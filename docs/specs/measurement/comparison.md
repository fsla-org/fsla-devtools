---
id: measurement/comparison
spec: Two things are compared under a tolerance rule, slot by slot, by one primitive; a pair of a subject and its reference is declared once and its arms are Bazel targets, a target a cell, each judging the outcome its batch recorded.
applies-to:
  - "fsla_devtools/compare/**"
  - "bazel/private/macro/comparison.bzl"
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
finite on either side fails. `fsla_devtools.compare.slots_close` holds two outputs to a rule and returns what it judged --
how many slots failed, the worst one, its error against its allowance and the clause that set it, and the failure's text
(`assert_slots_close` is the same as an assertion). A comparison judges each slot against its rule and nothing else. Every comparison's
MARGINS -- the worst passing error over its allowance, the slots each clause bound and the frontier a rule's clauses are
read off (`fsla_devtools.compare.frontier_rtols`) -- are among the numbers `slots_close` returns (`margins`), so an arm's
batch result carries them, and where `fsla_devtools.compare.MARGINS_FILE` is set each is also appended as one JSON line.
A workspace's rules, their derivations and the cells that feed them are its own, beside its kernels; the form and the
comparison are this module's. The diff's `per-slot` strategy is the same primitive ([the diff](diff.md#the-diff)).

Compare the declared difference on a common draw. Each path owns any mutable state and returns
stable outputs. A path must preserve shared operands for the next path. Document which inputs vary
and which stay fixed. Match immutable inputs directly and copy only the state each path advances.

A comparison error cannot satisfy an expected numerical miss. An empty derived set fails. Measured
relations report absolute L2 separately for zero references. A diagnostic number outside the JSON
number range is null or a recorded comparison error. A device suite records every selected test and
the expected case identities. Completion requires every test to pass and every declared observation
to appear. A completed diagnostic can still report a numerical failure.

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

**THE ONE TEST** runs an ARM (`fsla_devtools.compare.pair.Arm`): the pair, one registry cell (or a DERIVED SET, a
`module:function` returning cells, one test over each), the call's parameters (how it runs: a storage order, a forced
tile; never an input, which is the cell's) and its form. It has two halves. THE RUN (`fsla_devtools.compare.pair.run`)
reads only what runs -- the pair, the cell or set and the parameters (`RUNS`) -- and returns the arm's RAW OUTCOME: the
call prepared once, the subject run once, and where the pair's contract (`serves`) serves the cell the reference run once,
every slot it produced compared under its rule (each slot's numbers from `slots_close`); where the contract refuses the cell, the subject alone; every exception recorded where it was raised
(the cell, the call's preparation, the subject, the reference, the comparison), never raised. THE JUDGMENT
(`fsla_devtools.compare.pair.judge`, standard library alone) applies the arm's form to that outcome: a plain arm passes
where every slot passed; `refuses` only where the subject refused the call by that text (a cell the contract refuses is
held to the contract's text without an arm saying so); `owed` is an expected failure while the arm fails FOR THE STATED
REASON -- `failing`, the slots whose comparison fails (all of them and no other), or `raises`, a regular expression the
failure's `"<ExceptionName>: <message>"` matches, exactly one beside the reason `owed` states in words -- a failure when
the arm fails any other way (the message names both) and a failure once it passes (an arm passes or fails whole: no slot
of an owed arm is held apart); a derived set where each of its cells held
to the contract. `fsla_devtools.compare.pair.check` is the two halves in one process, pytest's expected failure for an
owed arm, the form a drawn arm's test runs, a workspace's test file of two lines:

```python
from fsla_devtools.compare.pair import Arm, check

def test_the_subject_is_the_reference():
    check(Arm.from_env())
```

**THE DRAWN ARM** (`fsla_devtools.compare.drawn`) runs the same body over cells a strategy draws: the cell is drawn,
never the assertion. The pair declares its kernel's contract as a SPACE (`Pair.space`, `fsla_devtools.compare.drawn.Space`,
a frozen dataclass validated when made): the values each fact the kernel is told may take (depths, each level's aligned
width, the value width, tokens, whether the call is stateful, the write heads and the read heads a write head), the
properties of the draw it is never told (the seed, the live digits of a counted level, the cohort run, the draw kind, the
wiring) and the clamps (a most leaves and tokens, a token granule). `fsla_devtools.compare.drawn.cells(space)` is the
hypothesis strategy: every cell it draws is a valid central `Cell` inside the space with its computed name, each choice
drawn from its values simplest first, so a failure shrinks to the space's simplest failing cell (fewer tokens, a
shallower routing, narrower widths, a denser routing, the stateless call, seed 0) and prints the cell's name and its
record as JSON, ready for a registry file. A cell the subject refuses inside the space is a failure: the space is the
contract, and the pair's `serves` is not read. `Drawn(examples=N)` is DERANDOMIZED (the same N cells every run, no
example database, no deadline); `Drawn(examples=N, search=True)` draws fresh ones.

**THE DECLARATION** (`comparison`, `arm` and `drawn`, `bazel/defs.bzl`): a pair's arms are declared in Bazel by cell,
and each arm is a test target of its own, `<name>.<cell>` (a derived set's `<name>.<set>`), which JUDGES ON A CPU THE
OUTCOME ITS BATCH RECORDED ([the batches](#batches)); an arm's cell not in the registry (`cells.bzl`'s `CELLS`,
`registry`) fails the declaration at load. The drawn arm is a pytest tier of its own, `<name>.drawn`, over the
workspace's test file (`test`) handed its arm as JSON (`FSLA_COMPARISON_ARM`), and its search form `<name>.drawn_search`,
tagged `manual` and `external` so it runs every time it is named (the workspace's hermetic allowlist names it in `opt_outs`
by its label). A failure names its cell in its target, and the arms are the pair's coverage. No target groups them: a run
selects them by their tags and their device by their `needs`, an arm whose batch runs on the device carrying `gpu`. The
same macro declares two sides' comparison -- another commit's surface, the cross-commit diff -- as the diff's verdict
`<name>` and its gate `<name>_test`, with per-slot `rules`: a quantity's rule (`module:RULE` of the reference's bundle),
evaluated by the reference side on its own output.

<a id="statistics"></a>**THE STATISTICS** (fsla_devtools/compare/statistics.py). Every comparison of every arm, judged or measured, carries
`statistics` beside its per-slot numbers, and where an output has none they are the whole tensor's: `relative_l2` (the norm of the
difference over the reference's norm, the absolute norm and `relative_l2_is_absolute` where the reference's norm is zero),
`absolute_l2` and `reference_l2`, `nonfinite` (`subject`, `reference`: a slot not finite on either side is counted and left out
of the norms). The cell a slot's reference states may carry a `Layout` (fsla_devtools/compare/statistics.py: the token axis, the head
axis, the tokens a window holds, whether the slot is a total score), and then the statistics add `token_head_l2` (the L2 error of
each token and head over every other axis: `median`, `p99` by nearest rank, `max`, `count`), `worst_positions` (the largest, with
their token and head), `windows` (each window's `relative_l2`, `token_head_l2` and `nonfinite`, the last possibly short) and, for
a total score, `positive_support` (per head the queries, each token of each batch counted on its own, positive in the reference, those with a zero score in the subject, and
the fraction, each also per window). A state is compared slot by slot in the logical order the reference states it, each of its tensors (the value channels,
the normalizer) a slot of its own.

<a id="paths"></a>**A COMPARISON OF PATHS** is the form of several things computed from one input and compared in pairs, in place of
`pair`: `paths` (`{name: "module:function"}`, each `(call) -> ({slot: tensor}, {slot: Cell})`), the `prepare` that makes the call
every path takes once a cell (`(cell, params) -> call`), the `cell_source` (`module:function`) its arms' cells are read from, and
`relations`, each `relation(x, y, rules = ..., measure = ...)`: the path `y` compared with the path `x` as the reference, JUDGED
under `rules` (`module:attribute`, `{slot: Rule}`) or MEASURED (`measure = True`: it reports its statistics and fails only on a
crash, a shape mismatch, a nonfinite output or a refusal the arm does not state; a finite miss is reported, not failed). A relation names
its `fields`, the slots it compares: a field either path lacks fails the relation, judged or measured (none named: every slot
the two paths produce, which must be the same). A judged relation's `rules` is a non-empty `module:attribute` that resolves to a mapping of rules, and every slot it
compares gets a verdict; a relation with no rules is measured, never judged. A pair is the case of two paths and one judged relation. The
comparison's batches ([the batches](#batches)) run each path ONCE an arm and evaluate every relation while the outputs are in
memory, writing one result file a cell: per path its slots or the error it raised, per relation each slot's comparison (under
the rules where it has them) with its statistics -- never the outputs. Each relation of each arm is a test target,
`<name>.<x>-<y>.<cell>`, judging that file on a CPU: a judged relation as an arm is judged (`owed` applies to it), a measured one as
above. A path that raises records where and what, by its name, and the relations that use it record that they did not run; the
others are still evaluated. An arm states `refuses` by path (`{path: text}`): the relations of that path pass only where it
refused by that text, and report MISSING COVERAGE, never a comparison that passed, and `paths`, the paths that take its cell (a relation of a path left out is absent from the arm). What runs
-- the paths, the `prepare`, the cell source, the cell, the parameters and each relation's `rules` -- keys the batch; whether a
relation is measured is its test's alone. A comparison of paths has no derived sets and no drawn arms.

<a id="batches"></a>**THE BATCHES** (`bazel/private/build/comparison.bzl`, `fsla_devtools.compare.batch`). A comparison's
fixed arms and derived sets, in declared order (the cells', then the sets' by name), are grouped `batch` to a batch (16
unless the comparison states it), `<name>.batch<i>`: ONE ACTION -- on the device a [device
action](../router/gpu-routing.md#device-actions) routed by the comparison's `needs` -- that DECLARES ONE RESULT FILE AN ARM,
`<name>.<arm>.result.json`, and the arm's log beside it, `<name>.<arm>.log`. It is handed what runs of each arm alone
(`RUNS`) and its timeout, so CHANGING AN ARM'S EXPECTATION RERUNS NO BATCH: only that arm's test runs again, reading the
same file. The action lays the arms' files out as a device test's runfiles hold them (the main repository's copied into a
tree, another repository's linked beside it), gives them the environment a device test of the same attributes sees
(`data`, `repos`, `pythonpath`, `toolkit` and `nvcc`, `python_headers`; tier.bzl), and starts ONE PROCESS that imports
the pair -- the environment and the subject's library, once -- and runs each arm in a CHILD FORKED FROM IT, a process
group of its own, its output the arm's log, under THE ARM'S OWN TIMEOUT, seconds (`arm(..., timeout_s = N)`, else the
comparison's `arm_timeout_s`, 30 by default: about three times the slowest arm measured, 5 s on an H100 in 2026-12), past
which its group is killed and the timeout is its outcome; the comparison's Bazel `timeout` and `size` are its arms' tests'
alone. The parent never touches the device (a pair whose import does is refused), so EVERY ARM
MAKES A CONTEXT OF ITS OWN: an arm that faults the device or hangs is that arm's outcome alone, and no arm's result depends
on another's or on their order. The choice was measured (2026-12-09, this desk's RTX 3080 Ti, plain torch on this
repository's graph environment, Python 3.11): importing torch takes 2.5 s (2.1-4.5 s, median of 5), paid once a batch either way; a CUDA context's
creation and first operation 0.18 s in a forked child (0.15-0.29 s, of 16) and a first matrix product 0.07 s more, a child
from its fork to its exit 0.31 s -- against 0.2 ms an arm for a context shared by every arm. A shared context saves about
0.3 s an arm and loses isolation: an illegal address poisons the context for every later arm, memory an arm corrupts
without one is read by the next, and a hang needs a new process anyway. The batch states its timeout to the router as
`BATCH_SETUP_S` (300 s: a just-resumed box's cold disk made its first process's start 82 to 90 s) and its arms'
timeouts summed -- 780 s for 16 arms at 30 s -- which the router holds against its provider's spend cap as the step's worst case. A batch is `manual` -- a wildcard build never runs device work -- and
an arm's test builds it.

**`<name>.results`** is one target for all of a comparison's batches (a filegroup of their output group `results`, `manual` as the batches are, taking the comparison's `visibility`): every arm's result file, `<name>.<arm>.result.json`, however many batches the arms make, so a reader of the whole comparison (a margins report) names this target and not each `<name>.batch<i>`, and a batch a new arm adds is in it. No arm is named `results`.

A RESULT holds the arm's RAW OUTCOME (each slot's comparison under its rule with the numbers the rule judged and its statistics, or the
exception's type, text and traceback and where it was raised; the cell's name and the contract's text for it), its wall
time and timeout, or how its process ended (`process`: `timeout_s`, or `died` with its signal or exit code) -- never a
verdict. The arm's test (`python -m fsla_devtools.compare.batch verdict`, on the graph environment's interpreter, in
milliseconds) refuses a result that is not its arm's, judges it (`judge`; an arm that timed out or died fails, owed or not,
as a killed test does), prints `PASSED`, `XFAIL` with the owed arm's reason, or `FAILED` with the failure, the run's
tracebacks and the last 200 lines of the arm's log, and exits 0 or 1.

WHAT IS CACHED: a batch whose arms all produced an outcome -- an arm past its timeout or dead included -- is a successful
action, and its result files are build outputs keyed on its inputs (what runs of each arm, their timeouts, the tree, the
environment, the platform its needs resolved), so a failing arm stays failing, its test's verdict a cached test result,
until one of those inputs changes, as any build output does. AN INFRASTRUCTURE FAILURE fails the action and is never
cached: the pair does not import (the library does not load), the device is missing or fails a trivial operation before
an arm runs, the parent touched the device, or the batch's own process is killed from outside (a box lost, a worker's
timeout); no result of that batch is kept, and the next build runs it again. A RERUN ON PURPOSE is the typed build setting
`--@fsla_devtools//fsla_devtools/compare:rerun=<word>` (in this repository `--//fsla_devtools/compare:rerun=<word>`): the word
is in every batch's manifest, so each batch the command reaches runs again once, and its results are cached under that word
like any output; the default, empty, runs each batch once for its inputs.

A DRAWN ARM IS NOT BATCHED: its search form must never be cached and a batch is a cached build output, and the
derandomized form already carries its examples' cells in one process, so batching it would save one start a pair while
splitting one arm kind over two forms. Each stays the pytest tier of its own above.

```python
comparison(
    name = "oracle",
    pair = "tests.oracle.pairs.carry:carry",
    test = "tests/oracle/test_oracle_arm.py",  # the drawn arms' test file
    registry = CELLS.keys(),
    arms = [
        arm("carry-alt-k4-256x256-T2048-dv32-carried-s42424"),
        arm("carry-dense-64x64-T2048-carried-s10952", params = {"fold_tile": "shared"}, timeout_s = 120),
        arm("carry-dead-16x16-T16-carried-s12256", refuses = "whole 64-token tiles"),
        arm("carry-dense-64x64-T2048", owed = "the readout is a stub", failing = ["num", "den"]),
        drawn(examples = 24),                  # cells drawn from the pair's space, the same 24 every run
        drawn(examples = 24, search = True),   # fresh cells each run: manual, never cached
    ],
    derived = {"corners": "tests.unit.prefill_corners:carry_corners"},
    needs = ["sm_90a"],
    batch = 16,                                # the default: 16 arms a device action
    arm_timeout_s = 30,                        # the default: an arm's timeout in its batch where the arm states none
    tags = ["oracle"],
    data = [...],
    venv = VENV,
)
comparison(name = "diff_carry", left = "@candidate//:side_carry", right = "@baseline//:side_carry",
           strategy = "per-slot", rules = {"num": "tests.oracle.tolerances:CARRY_NUM"}, venv = VENV)
```

## Why

Blake: "i think hypothesis has value, we need to rework it to ensure we get it right".

Blake: "the arm sweep thing isnt needed at first, we can keep our targets bounded in like the tens".

Blake (2026-12-09), on a device pass of 274 arms that took about 38 s of box time an arm where the test inside reported
about 5 s: "why are we not able to ahve the macro batch them all into big steps that gets multiplexed out into individual
aciton results osmehow?"; told that one GPU action can run a batch of a kernel's arms in one process and declare one result
file an arm, each arm staying its own test target that only reads its file, in batches of about 16: "yeah this sounds
good"; then, the start-up measured: "Batching" ok, a failing arm's verdict cached until an input changes or the rerun
flag, an arm that times out or crashes its own recorded result, and an arm's timeout a per-arm seconds value, about three
times the slowest measured arm (30 s), the batch keeping its own allowance for a cold box.

Blake: "its not jsut for carry oracle, its for all oracles. its a generic system for anything where there are two
things you want to compare with our tolerance rules".

Blake: "the oracle test for each kernel is just one test that takes in a cell, does the call to the provided kernel and
oracle, and then applies the comparison rules to their outputs slot by slot. its generic, and we just declare its arms in
bazel by cell".
