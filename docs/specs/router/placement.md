---
id: router/placement
spec: Placement lives in the router, not Bazel: every executor is a provider offering the platforms it runs, and a result is one cache entry whichever executor ran it.
applies-to:
  - "fsla_devtools/graph/placement.py"
  - "fsla_devtools/graph/platforms.py"
---
## What

### <a id="placement"></a>Placement: which executor runs a step

Placement lives in the router, not Bazel (Blake, 2026-11-29), and every executor is a provider offering the platforms
it runs (Blake, 2026-11-29: "why are providers only a gpu thing"): Bazel sees one execution platform per need set and
never a provider ([GPU routing](gpu-routing.md#gpu-routing)), so a result is one cache entry whichever executor ran it, and the router
places each step, CPU and GPU, at dispatch by lowest expected cost (`fsla_devtools.graph.placement`, the placer the
router's supervisor serves on a Unix socket, `router/placer.sock`, which our NativeLink fork's placed routes ask: [the
router](router.md#the-router)). The executors (`router.placed`): **the desk** where it runs steps, its one worker (CPU
at 0, and GPU work a card of it serves at 0: [the desk's worker](router.md#the-desk-worker)), **BuildBuddy** (CPU at its plan's price, 0 by default; <a id="buildbuddy-transfer"></a>its monthly transfer cap is a soft
limit, never a hard stop: past it a gigabyte of the cache's transfer is priced at the plan's price and the step still runs), **each provider's box** (its GPU
platforms, and CPU work where its entry serves `"host"`, only on a box already up). For each step the fork first
**surveys** every candidate's reach (one walk of the step's inputs, each store asked once, nearest first: per
candidate the blobs and bytes its reads lack, `absent` in the place request, and the program the step runs) and names
what the step is, as Bazel's `RequestMetadata` on its Execute says (`mnemonic`, `target` and `configuration` in the place
request: the action's mnemonic, its target's label, its configuration's id; null where the client sent none), then:

1. **the filter**: the executors that run its kind of work (CPU work: Bazel's host platform's actions and a test's XML
   spawn; a GPU step its needs: every entry listing its platform) and its needs (a quiet host, `host_quiet`, only a
   box's and the desk's); the desk a card serving it (its architecture, its grants, the card it names: one that no
   card serves is refused there, naming each card's reason); the desk's worker **has room for its memory** (Blake, 2026-12-02: actions declare a memory need that the router
   places on and the worker enforces): the step's `EstimatedMemory` -- a test's XML spawn, and a step stating none,
   the worker's slot's share -- at most the worker's whole part of the machine's memory budget ([the build's
   limit](../../guides/build-limit.md#the-builds-limit)), which its entrypoint would refuse; a box **fits its expected run** (below) -- the step, after its start and its queue, ends 90 s
   (`boxes.END_MARGIN_SECS`) before the box's end: a warm box's absolute end (its start plus its `minutes`, the
   watchdog's cap; the idle hold is the lease, the cap the absolute maximum), a fresh one's `minutes`; a warm box ending
   too soon is replaced by a fresh one while no step is placed on it (destroyed first: a stopped box resumes with its
   own creation and `minutes`, the same end). **Its timeout is the kill bound**, not what it
   reserves: a step whose timeout runs past the box's end is placed there all the same, and killed at that end like any
   step past its deadline -- the box's entrypoint runs every step under the sooner of its own timeout and the box's end
   less the margin (`boxes.DEADLINE`, counted once its locks are held; the end each start writes on the box,
   `boxes.END_FILE`), so it ends as a timeout, its result, never a lost worker placed again, and says so on its stderr
   -- and the placer records that it was (`cut_at_box_end` in the journal's `placements` table of `router/router.db`; its run kept in the step's
   history as a bound, never a sample: its expected run at least twice that run, at most its timeout). The box **has
   budget** (the step's worst case, the increase it makes to its box's reservation -- [a box's
   reservation](#reservation) -- within what is left under the provider's spend cap less every box's reservation of
   its account: [the spend](gpu-boxes.md#budget); a command's plan is checked whole before a box starts: [the
   machine scheduler](scheduler.md#the-whole-plan)) and every executor is
   **healthy** (the key file present, no failed start in the last 10 minutes unless its box is warm since -- a start
   that stopped at an unprepared image, then `bazel --gpu prepare` and a start by hand -- a tier it reads up);
2. **the cost** of each (Blake: "we are always billing for my time rate, and then sometimes billing the providers rate,
   and just pick the smallest"): the time value (`router.gpu_time_value_dph`, dollars an hour of waiting, default 30 --
   a placeholder: set what your time is worth) times the expected time to the result -- the queue's wait on that
   executor (until the slots the step asks free, its GPU slots or a CPU slot -- on the desk's worker a CPU slot, or the
   GPU slots of the serving card that frees first, each card's its own, the GPU lock's shared holders, all of them for
   a step asking the card to itself -- and on the desk's worker its memory, CPU and GPU steps alike, counted like slots
   in 256 MiB units of its one part, by the expected ends of the steps placed
   there; 0 where they are free; a step placed and not ended past its expected end still holds its slots, queued
   again for its run behind the others), the start's wait (0 on a warm worker, else the start it would make -- a Nebius resume, a create, one that rebuilds the image, a Modal sandbox's create -- at the median of the pool's last five complete starts of that kind under the present release (the pinned NativeLink and its image's recipe digest), its entry's configured `start_secs` under three: [gpu-boxes](gpu-boxes.md#a-commands-idle-hold)),
   **the data movement** (the bytes its reads lack, which the presence rule copies first, at `cache_reach.copy_rate`)
   and **the expected run** ([the steps' history](#the-steps-history): per executor, the median of the first level
   with enough recent runs there -- the exact command's digest, the target under its workspace and its mnemonic, the mnemonic, the program
   -- a comparison's executors on one level, else its timeout) -- plus **the money, marginal**: the desk 0; BuildBuddy its plan's price of
   the run and of the copy's transfer; a box already up only the time the step extends its life -- its
   idle end after the step (the step's expected end plus its idle hold) less its idle end before it (its steps' expected
   ends, else its last step's end, plus its idle hold, never before now), each within its cap: a step inside the idle
   window still moves the end, since the minder restarts the hold after it -- at its price; a cold
   one its start (as above) and the run, at its price
   (`price()`, each provider's own, Modal's included: its monthly credits are spend like any other); the smallest wins,
   ties to the routes' order (the desk, BuildBuddy, then the machine config's). A provider that must start is started
   on demand for a GPU step (`bazel --gpu --provider KIND start --for-secs <timeout>`, in the router's process; its log
   `router/box-<kind>.log`), never for CPU work;
3. **nothing left**: the router refuses the step at dispatch, naming each executor's reason, and Bazel reports it.

**A quiet host** (Blake, 2026-11-29: a declared need, result-changing, in the cache key): `host_quiet` is a need and a
platform's grant ([GPU routing](gpu-routing.md#gpu-routing): its exec property `host_quiet=granted`, so its pass's key), granted by
the platforms of every machine whose host agent offers its quiet lock -- a rented box's, the desk's cards' -- and never
BuildBuddy's. The router models it: a quiet step asks every slot of its executor -- on the desk, its one worker's CPU
slots and every card's -- so its wait is the machine's drain, and while it runs the executor counts
as full and other steps go elsewhere; the host agent's quiet lock is the machine's own guarantee: each action's
entrypoint holds the quiet lock (`fsla-host-agent hold`, `boxes.QUIET_HOLD`), exclusive for a step that needs
`host_quiet` (`FSLA_HOST_QUIET`, the worker's environment from the property) and shared for every other.

**The settings follow the machine config**: the placer looks at the router's file (`readers/router.json`) at most every half second and, where it
changed, reads it again (`Placer.reload`: whole first, a config it refuses leaving the one in use) -- a provider's
prices and spend cap, BuildBuddy's plan, the desk's slots, the time value -- with no restart of the router; an
executor added or dropped is NativeLink's config, which restarts the router. The socket's ops are `place`, `check`, `done`, `drain` and `reap` (`{"op": "drain", "on": true|false}`: the restart's drain, [the restart](router.md#the-restart), holds new steps and counts `reserved`), and `schedule`, `settle` and `unschedule`, a command's plan of its GPU steps ([the machine scheduler](scheduler.md#the-machine-scheduler)), and `box_run`, `box_op` and `box_state`, an action on a box run in the router's process, its end, and a box as the router's memory holds it ([the router's memory](gpu-boxes.md#the-routers-memory)).

**A test's XML spawn** (Bazel's `generate-xml.sh`, run on the test's own platform with no timeout) is CPU
work: its program, which the fork names in the place request, places it on the desk's worker as CPU work (every GPU
route's first candidate), else on a box already up, never starting one; an executor's entrypoint runs it under
`boxes.XML_SECS` (300 s) where it has no timeout of its own, so it never holds a box without one.

**Fast enough for every action** (the budget, before the code: the placer's answer at most 2 ms at the median and 10 ms
at the 99th percentile, the survey beyond the presence check at most 5 ms and 50 ms): the placer reads no file on
the dispatch path (the boxes and the spend are the router's memory, a key file's row read every 10 s) and queries no
database: the steps' estimates are its memory, loaded after each rebuild ([the steps' history](#the-steps-history)); the
fork logs each placement's `survey_us` and `placer_us`.

<a id="the-steps-history"></a>**The steps' history** (Blake, 2026-12-13: "I prefer a real database, sqlite seems fine";
on taking, per executor, the most specific key with enough samples: "This sounds good"). It is the `steps` table of the
router's database (`fsla_devtools.graph.routerdb`, `router/router.db` in the router's state directory, WAL mode),
append-only, a row a finished attempt the placer heard end with a result, a timeout or its box's end (`Placer.done`):
its mnemonic, target and configuration (from the place request), its workspace (the module's name the front door sends with each command, `x-fsla-workspace`), its command's digest, its program's name, its
executor, its seconds on its worker (the fork's `duration_s`, the sample), its command's own and its staging's seconds
(`run_s`, `staging_s` of the fork's `done`), its memory need, its outcome, whether its box's end cut it and when. The
placer's process is its one writer: a `done` queues the row in memory and the upkeep thread writes the rows and REBUILDS
THE ESTIMATES every `HISTORY_WRITE_SECS` (5 s; `History.flush`) -- the `estimates` table, SQLite having no
materialized view: one row a (level, key, executor) with its median (window functions: the middle row of each group)
and its count over the recent window (`routerdb.WINDOW_SECS`, three days), and a `cut` row a step with its longest run
its box's end killed -- then loads it into the placer's memory. THE LOOKUP (`History.expected_all`), per executor: the
first level with `routerdb.MIN_SAMPLES` (three) recent runs there -- the exact command's digest; the target under its workspace and
its mnemonic (`@<workspace>//<label> <mnemonic>`: a label such as `//:checks.ruff` is every repository's, so two
workspaces' runs of it are never one key; a row with no workspace, from before it was recorded or from a front door that
sent none, keys no target); the mnemonic (workspace-free: a compile is a compile); the program's name (`test-setup.sh`, `python3`, `gcc`) -- else the step's timeout. A
comparison never sets a fine key against a coarse one: its executors use the most specific level all of them have,
else the most specific level any has, an executor without it taking another's estimate scaled by the two executors'
ratio at the mnemonic level where both have it (unscaled where they do not). An estimate of a level other than the
step's own digest is never past its timeout; a run its box's end cut is a bound from below, never a sample (its
expected run at least `CUT_GROWTH` times that run, at most its timeout). A place request with no mnemonic or target (a
fork before 1.9.0-fsla.12) is looked up by its digest and its program. Every queue the placer models -- the desk's
slots and memory, each card's, a box's -- is the expected runs of the steps placed on it, so ten queued compiles count as
their median minutes, not a program's seconds. Each place line logs each option's `expected` and `expected_from`
(the level, another executor's scaled, or its timeout), and the step's `mnemonic`, `target` and `workspace`. The JSON history of
before (`router/steps.json`) is read once into rows (by digest alone) where the table is empty, and renamed `steps.json.imported`.

One command's time value is the front door's `--gpu_urgency_dph=batch` (0: the cheapest money alone) or
`--gpu_urgency_dph=<dollars an hour>`, carried as a request header (`--remote_exec_header=x-fsla-time-value=...`, dollars an hour), never an
action's key nor a target's tag. The old spelling `--gpu_urgency` is refused, naming the new one, and the front door prints what it understood (`placement.understood`). A step's timeout is REAPI's Action timeout for a test, else its `action_timeout_s`
exec property (a device action's: Bazel 9.3.1 drops a build action's timeout requirement), else an hour; the worker
enforces the same (a device action's by its entrypoint, its end past it the worker's timeout, never a fault), within
the box's lifetime and, on a box, never past the box's end (above).

**Prices are the providers' own** (`price()`, read again a day apart and kept in the placer's memory; the entry's `price_dph` replaces
it): Modal's from its rates (`Workspace.billing.rates()`: a sandbox's GPU-hour `gpu_hour_cost_<gpu>`, core-hour
`cpu_hour_cost_sandbox` and GiB-hour `mem_gib_hour_cost_sandbox`, the keys its live replies carry; a key absent the
settings' rate), a
Nebius box's from its spot price (`billing v1alpha1 spot-price list`) under its policy's cap, plus the disk; else each
provider's estimate, its settings' rates.

**<a id="reservation"></a>A box's reservation** (Blake, 2026-12-15: "Per box reservation is fine ... how does it account
for like locks"; then "Ok" to the design: 2026-12-15, a command's 21 oracle batches, 330 to 780 s each, were placed
one by one on a B200 box of four slots and each held its whole timeout, about $13 against $9.78 of room, though four
run side by side). What a provider's spend cap holds for one of its boxes is THE BOX'S RESERVATION
(`boxpool.BoxPool.reservation`): every step placed on it, each assumed to run to its full timeout, laid out as the box's
queue runs them (`queue.worst_span`, the queue model's own, by the steps' shapes the indexes keep, `queue.Held`) --
each kind of slot its own queue; a step asking every slot of a kind (a `gpu_exclusive` step asks all the GPU slots,
the host agent's lock exclusive) runs alone there and the others wait; a quiet step asks every slot of every kind;
the rest side by side up to the slots -- and its latest end, over EVERY ORDER the box may run them in, a step that fits
passing one that waits or queued behind it: a box's worker keeps no order of placement, so the bound is the order-free
one (per kind, the alone steps' timeouts summed, each with a drain of the longest shared timeout before it, and the
shared steps' slot-seconds over the slots that must be busy while one waits, plus a timeout; tested against every
order of random sets), never below the true worst case, so the spend cap can never be passed. The reservation is
that end less now at the box's price (`cost`), plus a start where none is warm (its billed part); the steps placed
are billed no further than the box's end (a warm box's, else a fresh one's life), where its watchdog ends it and kills
them, and an admitted plan's steps laid after them run on, a start more for each life they fill. A provider's held
money is the sum over its account's boxes of their reservations, and every live quote, priced the same way; A STEP'S
WORST CASE IS THE INCREASE IT MAKES TO ITS BOX'S RESERVATION (`boxpool.Account.increase`; its offer's `worst`), less
where it takes an admitted plan's step laid out for it, so four shared steps on four slots hold one timeout's money and
the second to fourth add none, and the 21 batches, laid out (4,147.5 s on the four slots, 75 s of start billed, at
$3.281 an hour), hold $3.85, not the $13.06 of their timeouts summed.

**<a id="holds"></a>The money's holds** (2026-12-02: session 6 was refused on every GPU step -- its provider had $0.35
left of its $113.30 (placed steps held $35.47) -- with ~$1.40 spent: 34 placed steps whose end was never heard held
their worst cases, their Bazel clients long gone): a placed step is held in its box's reservation against its
provider's spend cap until **it ends**, and every way it can end releases the hold: the fork's `done` (a
result, a timeout, a fault, `cancelled`: Bazel closed the Execute stream or the operation's last watcher went); **its
client gone** -- the front door's process the step names (`x-fsla-pid`) no longer exists, looked at every
`CLIENT_LOOK_SECS` (5 s) and at a drain, because the fork's report can be lost (its connection to the placer refused when
a burst of placements filled the socket's backlog: 482 reports lost in a day; the backlog is now `BACKLOG`, 1024); **its
time past** -- the step's timeout (its box's end where that kills it first) and `RESERVE_GRACE_SECS`; and **a restart**:
holds live only in the placer's memory, so a restarted router's placer holds exactly the steps placed since, never the
old one's. Each release the placer itself makes is logged as a `done` with `outcome: released` and `released:
client_gone|expired` in the journal's `placements` table, so a `place` without a `done` there is a step still in flight. The
placer's `reap` op lets go what is stale now and says each box's reservation of the steps still in flight; the drain
counts only steps whose client lives. **A step is never held to money its own placement holds**: its earlier attempt's
hold (its next attempt replaces it) and its quote at another pool of its account (it is placed on one pool alone) are
left out of what is held against it (`boxpool.Account.held`), and a step refused for money names what of the held
dollars its own command's other steps hold (2026-12-15: a command's 17th B200 step was refused with $0.20 left, the
$9.58 held being its own 16 siblings' placed 0.2 s before, read as stale holds).

**<a id="deadline"></a>The place path answers from memory, in milliseconds** (2026-12-02: "router placer did not answer
within 10 s" rejected four gates and 2,190 `BrokenPipeError` tracebacks filled `placer.log`: the fork's scheduler gave up
on a place, and the placer wrote its answer to a closed pipe). Measured in the placer's own log (`waited_us`, the time a
place waited for the placer's lock): 2,920 places arrived in about two seconds, each one's work was a pass over every
step already placed -- 0.6 ms with 500 in flight, 2.5 ms with 3,000 -- and they queued on the one lock, the last waiting
7.6 s. The same burst replayed against the code before (2,900 places, 32 clients over the socket): 12.1 s, 4.2 ms a place
serialized. Now: **a place reads indexes kept as steps come and go** (`queue.Held`: the steps by executor and by
box kind, the earliest hold end, and each executor's holders of each kind of slot sorted by expected end, so the queue
is one search in a running sum, `queue_wait_held`, equal to `queue_wait` of `overdue_ends` over every step -- tested
against it), only the kinds of slot the step asks of are looked at, `_expire` scans only when a hold can have ended or
the clients are due a look (`CLIENT_LOOK_SECS`), and a place record lists the last `QUEUED_LOGGED` operations queued
ahead and their count, not every one: a place costs 0.2 ms at 100 steps in flight and at 3,000, and the 2,900-place burst
answers in 3.3 s, the slowest place 92 ms. **Nothing slow runs under the lock or on a request**: the providers' prices
are the refresh thread's (`Placer.refresh`) and their reports of their spend the box controller's ([the spend](gpu-boxes.md#budget)), the steps'
history is written and its estimates rebuilt by the upkeep thread every `HISTORY_WRITE_SECS` (`History.flush`, under no
lock a place takes). A client gone before its answer (`BrokenPipeError`, a closed socket) is counted and said once
(`Placer.client_left`), never a traceback a request. Tests (`tests/test_placement.py`, `Burst`): a burst answers every
place inside the client's 10 s; a price read and a history write that hang delay no place.

**The runaway guards** (Blake asked how spend is bounded): the budget filter above; at most two retries of one step
across providers (`placement.MAX_RETRIES`), only for an attempt that ended without a result -- a lost worker, no
worker for 30 minutes, a store fault, a box whose start failed while the step waited -- each a `place` of its
`attempt` in the place log; a retry prefers an executor it has not tried only where the one it tried is gone (a box with no worker
up and no start under way) or faulted (its filter refuses it), and otherwise takes the cheapest by the cost above, the
tried one included (Blake, 2026-12-09, after three steps that faulted on a warm box costing $0.30 a step were placed on a
cold start costing $1.76); a non-zero exit is a result and a command's timeout is the step's own, never retried; every start's
own guards ([GPU boxes](gpu-boxes.md#gpu-boxes): the spend cap's refusal, the watchdog, the box's own idle guard and its
`shutdown -h` at its cap, its lifetime the bound of one run); and each provider's spend is its own report of its total
ever, read in the background, and the router's session log beside it ([the spend](gpu-boxes.md#budget)).

## Why

Blake (2026-12-10): "any constants of the provider is part of its configuration we need to tune properly"; "why
measure things"; then (2026-12-13): "With proper state management I'm ok to bring back tracking cold start times as long
as it's done reliably and correctly". A start is priced at its pool's measured starts of its kind, its entry's
configured seconds until three are complete.

Blake (2026-12-10), on the fixes to the router's box names, each provider's start priced from its own kind and no second box for a short queue behind a starting box: "Your your fixes seem fine".

Blake (2026-12-15), on what a box holds of its provider's spend cap, each step having held its whole timeout: "Per box
reservation is fine ... how does it account for like locks"; then "Ok" to a box's reservation as the worst case of its
schedule, the steps asking every slot run alone.

Blake (2026-12-01): "the bb is not a hard stop".

Blake (2026-12-10): "Remove the thing that counts modal as free, just count it's credits like any spend".

Blake (2026-12-10), on the spend a step is held to: "Total spend ever on that provider, and we need to keep raising it if
we want to spend more".
