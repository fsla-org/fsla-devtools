---
id: measurement/timing
spec: A timing session interleaves the entries of one or several commits' bundles in one run, spreads each entry's calls over processes of its bundle and pools them, and runs at the card's own clocks.
applies-to:
  - "fsla_devtools/timing/**"
  - "bazel/private/build/timing.bzl"
  - "bazel/private/build/session.bzl"
---
## What

### <a id="timing"></a>The timing system

**A SESSION IS A BAZEL RUN TARGET** (`bazel/defs.bzl`'s measurement rules). A `timing_bundle` is the code a tree's entries run in: its
runfiles (the code they import, what that code reads, files `layout` puts where the code reads them), the modules a
worker must load from inside it (`binds`), and `<name>.bundle.json`, digested once for every entry over it: the
workspace's stamp (the commit, branch, checkout name and uncommitted diff digest its `--workspace_status_command` writes
as `STABLE_GIT_COMMIT`, `STABLE_GIT_BRANCH`, `STABLE_GIT_DIFF_SHA256`, `STABLE_CHECKOUT`; a workspace that stamps none is
refused), the digest of every file the bundle holds, and its environment. A `timing_entry` is one executor
(`module:function`, called with a cell's data and the entry's `params`, returning a `fsla_devtools.timing.Timed`: set
up, launch, reset, one stopwatch) in a bundle, on cells named as targets (`cell`, which the environment extension's
`cells` tag declares one of for every central cell: its description, never its tensors; the same tag writes
`cells.bzl`, every cell's fields, so a macro selects cells by their facts). `kind = "clock"` is the in-kernel clock read
that proves a session's lock. A SESSION is always a [device action](../router/gpu-routing.md#device-actions) (Blake, 2026-11-29: no session runs
by hand): `device_session(name, entries, needs, venv)` names entries, a clock reader (`clock`), `rounds`, `reps`,
`warmup`, `processes_per_bundle`, `actions` and a `claim`, its `needs` (the measurements' rule: a timing session and a memory pass
`[arch, "gpu_exclusive"]`, an ncu count `gpu_counters` beside them, a clock-locked session `gpu_clock_lock`, at the
card's default level or the one `clock_mhz` states), a session whose entries JIT (Triton) names the interpreter's headers (`python_headers`) and is handed the graph's compiler (`CC`), their directory (`CPATH`) and a JIT cache of its own, as a device test is (`device.bzl`'s `device_jit`), and is stored at its own label (`@<workspace>//<package>:<name>`)
by the [store step](instruments.md#the-store-step):

```bash
bazel build --gpu_work //measure:session_entmax    # measure on the platform the needs route it to (cached for its inputs), then
                                        # store its sample at @fsla//measure:session_entmax, once
```

Its action runs the SESSION PROGRAM (`python -m fsla_devtools.timing.session --action DIR`, on the environment,
`venv`) on its manifest. THE PROGRAM IS THE TARGET CONFIGURATION'S (Blake, 2026-12-10, below): the program and its
runfiles -- each entry's bundle and the library it loads -- are built in the configuration a device test and a comparison
batch build the same library in, never in the device platform's execution configuration, so one build of the library
serves the tests, the batches, the instruments and the sessions; the action still runs on the platform its needs resolve,
the program its executable (`tests/rules/program_config.bzl` holds it on an analysis of the action). THE PROGRAM TAKES
NO LOCK: its worker's entrypoint holds what the session's needs name for the
whole action ([the one worker](../router/worker.md#the-one-worker)) -- the card to itself under `gpu_exclusive`, the machine quiet under
`host_quiet`, the clock locked under `gpu_clock_lock` -- and the program RECORDS THE CLOCK IT RAN AT: the level its
worker locked (`fsla_devtools.locks.clock.locked`), or none, the card's own clocks (Blake, 2026-11-27: real-world
performance is measured at the card's own clocks, a locked clock kept for isolation work), with its clock reader's
readings before and after; a locked session names a clock reader, which proves the lock, and a session claiming
`locked` is refused where its worker locked none. It starts `processes_per_bundle` entry workers per bundle (below),
each a process on the bundle's interpreter with the bundle's runfiles as its whole import path; sets every entry up on
each of its cells in each of them behind a barrier, each worker reporting the digest of the code it draws cells with
and the file each module the entry `binds` was loaded from -- a foreign draw or a module loaded from outside the
bundle, in any of its processes, is that member's failure; refuses two stopwatches; proves the clock where it is
locked; warms each member in each process past `WARMUP_FLOOR` replays (its set-up called it eagerly as many times and
captured it: [the stopwatch](#the-stopwatch)) and times rounds x reps in a fresh order each rep,
seeded from the run's identity (the seed is stored); reads the clock again. <a id="nvbench"></a>ITS METHODOLOGY IS
NVBENCH'S (Blake, 2026-12-06): each call against a flushed L2, its GPU time the device's own (the span of the two stamps in a replay: [the
stopwatch](#the-stopwatch)); each call's SM CLOCK measured
as NVBench measures a trial's (`fsla_devtools/timing/sm_clock.py`: a kernel of one block an SM before and after the call,
captured in its graph, whose SM 0 block reads the device's nanosecond timer and its cycle counter), and a call whose clock
fell under three quarters of the card's default discarded as THROTTLED, counted on its member (`throttled`), the session
sleeping NVBench's recovery (0.05 s, half again past two discards in a row, at most 0.5 s); and the session STOPS
ADAPTIVELY (`stopping = "stdrel"`, the rule's default): past its declared rounds it runs rounds until every member is
settled. Each member needs at least 10 accepted calls and either 500 ms of accepted GPU time or 1,100 accepted calls.
In both cases its noise (the relative standard deviation, Bessel-corrected) must be at most 0.5% or its noise estimate
must be stable over its last 8 rounds with accepted calls. Fixed and adaptive sessions and split assembly all
record cumulative noise from the first round with accepted calls, skipping rounds with none. Calls count across the member's processes. Warmups and discarded calls do not
count. The session also stops when the wall time since the timed rounds began reaches 15 s
times the members still live (checked after the minimum rounds, so one member alone has 15 s and each live member adds 15 s); a split
session's actions keep their fixed rounds (`stopping = "fixed"`). The record holds the rounds it ran and HOW THE TIMED
ROUNDS ENDED: `exit` is `fixed` (the declared rounds), `settled` (every live member met the criterion) or `timeout` (the
session's wall budget, 15 s times its live members, passed first; its samples are kept, and a close comparison from a timed-out session is read
with that), null where no member stayed live; each live member's record holds `accepted_gpu_ms` (the sum of its timed
`gpu_ms`), `calls` and `settled` (whether it met the criterion at the end). `stopping` names the policy, never the
outcome. The output and stored semantics record the minimums in `sampling` (`min_calls`, `min_gpu_ms` and
`calls_instead_of_time`), separate from the stopwatch version. This distinguishes the stored keys and verdict
histories. A split session still runs its declared rounds and reports convergence over the combined samples.
Actions with different sampling policies cannot be assembled together. Older actions without `sampling` require
the full time minimum. The headline stays
the MEDIAN (Blake, 2026-12-06), the mean, the noise and the IQR of the GPU time and the median SM clock beside it in each
member's pooled record. A member with no accepted sample (every call discarded as throttled) fails, and a session in which no member timed (every member failed, at set up or in a timed call)
fails, naming the first refusal: its sample is a failure with that refusal as its error. A session in which some members failed stores ok, each failed member with its failure. It writes its output and its SAMPLE DIRECTORY's `sample.json` into DIR, the action's
output: the semantics are what ran (each entry's executor, parameters, cells, bundle digest and environment, the timing
parameters, the clock it ran at, the machine's devices), the provenance each bundle's stamp and the host it ran on; the
target's store step stores that sample, and a second build stores nothing (the store holds its run). The target is
`manual` and is compatible only where the machine serves its needs and mounts a store. 

THE PRIMITIVE IS ONE ACTION OF `rounds` x `reps` (Blake, 2026-12-03: the number of setups is not tied to the statistics; a round's setup is 45-65 s for about 11 s of measuring): the session program starts its processes, sets up and warms each member once, then times `rounds` rounds of `reps` reps, every rep in a fresh seeded order, a ratio per round, on one box. `device_session(rounds, reps, actions = k)` states the form: `actions = k` (default 1) SPLITS THE ROUNDS OVER k INDEPENDENT ACTIONS (Blake, 2026-12-02: a spot box lost under one long action loses all of it), `<name>.action<i>`, each the primitive on `rounds / k` rounds from its `first_round` (`k` divides `rounds`; all the same `reps`), cached on its own, so an unchanged action is never rerun for another's sake (a box lost restarts the session together, below). A SESSION PAYS k SETUPS, whatever `rounds` is: k = 1, one (8 rounds in one action); k = 2, two (4 rounds an action). k = 1 is the one action itself: its record is the primitive's, with no assembly. At k above one the session's target assembles the actions' sample directories (`fsla_devtools/timing/rounds.py`) and stores the result once. An action times every entry in each of its rounds, interleaved in one set of processes on one box, so a round's ratio between two members is a same-box ratio. THE ACTIONS RUN ON ONE BOX (Blake, 2026-12-03: each action declares the session's label as its
[affinity key](../router/router.md#affinity), so the router places them all on one box and, a box lost, restarts the session together on one new box): each action's record names its `box` (the machine's cards) and the assembly REFUSES actions from more than one box, or one that names none, naming each action's box -- nothing is stored, so the actions a lost box finished can never be mixed with its replacement's. A refusal of mixed boxes names the session, and the front door runs the build again with the session's actions keyed anew (an epoch in their action keys: [the rerun](../router/router.md#affinity)), so no hand rerun is needed. The assembled record keeps what the verdict reads (`rounds`, each sample's `round`,
each member's `pooled`) and says what changed: every sample's `round` is its index in the session; `per_action` names each
action's first round, rounds, run, host, box, devices, seed, clock and split (the record has no one `seed`; its `clock` runs from the first
action's reading before to the last action's after); a member's `pooled` is over every round's calls and
serves the spread across processes, and the member's `by_round` holds each round's own pooled time (the pooled rounds' ratios are the verdict's median and spread); the sample's provenance names `box` (the one box) and `hosts`, each action's host. Actions that disagree on what ran (the label, the
semantics, the checkouts, the members, the card's model, the box) are refused and nothing is stored. A memory pass is one action.

PROCESSES PER BUNDLE (Blake, 2026-11-30): a process of a bundle can run its entries slower or faster than another
process of the same bundle (where its allocations landed, its context's state), and a comparison of two bundles reads
that as a difference between their codes. `device_session(processes_per_bundle = N)`, default 1, spreads each entry's
calls over N processes of its bundle and pools them, so the record holds each member's pooled time and its spread across
the processes (`fsla_devtools.timing.session` states the form), and the verdict refuses a difference between two
bundles' members no larger than that spread ([the verdict](../results/store.md#the-results-store)). The spread is measured in the very
session it guards. The bench compares at 2 and more; a session whose rows are one bundle's (a lab experiment's) at the
default 1. The record also splits its own wall time (`split`: the workers' starts, the set-ups, the warm-up, the timed
calls, the resets, the [checks of the members kept apart](#isolation)), so a session's cost is read from the record, and a reset restores only what a call changed
(`fsla_devtools.timing.Timed`). The separate memory pass uses
`device_session(memory = True, calls = N)` and stores one versioned row per member and cell at its own label.

### Memory protocol

`cuda_allocator_v2` starts a fresh worker for every member and cell. The entry uses the same executor,
parameters, bundle and launch as timing. Its optional `built.inventory` contains byte counts only. Group
tensor views by device and backing storage. Charge the whole storage to its first declared category,
list aliases and record the logical bytes of the views separately. Unreported categories remain unknown.

The worker records CUDA allocator setup peaks from a clean baseline. After eager warmup, each sample restores
entry state, synchronizes, releases unused cache and resets peak counters. Record allocated and reserved
bytes before launch, at peak, with the return value live and after dropping it. Incremental peak is the
largest per-call difference between allocated peak and that call's baseline. Drift compares the last release
with the first baseline. A returned view can share an input, so never deduct its size from the peak.

Graph capture uses the stopwatch's warmup, reset, stamps and instantiation. The prepared baseline is after
stamp initialization. Record capture high water, post-capture allocated and reserved deltas, replay-only
samples and storage after graph release. The reservation delta includes graph-pool blocks even when live
allocated bytes fall back to baseline. Replay omits timing reads, cache flushing and the blocking kernel.
A capture or replay failure has its own status and phase, leaving valid eager measurements intact.
The teardown residual includes any process caches and instrumentation still live before the worker exits.

The counters measure PyTorch allocator activity. Record the backend, torch and CUDA versions, device and
any externally reported storage. Allocator peaks include live fixtures. They cannot establish total device
usage or an exact temporary-only peak. Read the raw samples beside the declared inventory and the model.

<a id="the-stopwatch"></a><a id="stopwatches"></a>THE STOPWATCH (`fsla_devtools/timing/stopwatch.py`; Blake, 2026-12-15:
"We should be using gpu time obviously, graph capture is the standard"): every entry, kernel or op, is timed one way, with
no parameter, named `cuda_graph_stamps+l2_flush+blocking` in the session's record (`instrument`), timer version 3: EVERY TIMED CALL IS ONE REPLAY OF
THE ENTRY'S CALL CAPTURED INTO A CUDA GRAPH BETWEEN TWO TIMESTAMP KERNELS CAPTURED IN THE SAME GRAPH. AN ENTRY'S `Timed` takes the entry's `launch` (required: the call itself,
untimed), its `built`, `reset`, `outside_allocator` and the reps' hooks, and never a `call` or an `instrument`: the
session program's worker builds the timed call from `stopwatch(launch, reset)` for every entry, so no entry can time
itself another way, and a `Timed` handed a `call` or an `instrument` is refused by its constructor.

- SET-UP, untimed, in each process: the entry's `Timed` builds its inputs and outputs once; its launch is called eagerly
  `WARMUP_FLOOR` (10) times on the current stream, each after its reset where a call ran before it, so a JIT, an autotune
  and every library's first-call work are done outside the graph; the reset puts the set-up back; and the launch is
  CAPTURED once into one `torch.cuda.CUDAGraph`, in its own memory pool, as `stamp(0)`, the launch, `stamp(1)`: the SM
  clock's stamps kernel (`sm_clock.py`) is initialized and its output allocated before the capture and kept at one
  address for the graph's lifetime. Its reset restores what a call changed, in place, between replays, as between calls.
  Programmatic dependent launch edges of the call are kept by the capture (CUDA 12.3 and later).
  During setup the worker instantiates the graph, uploads the executable to the replay stream with
  `cuGraphUpload` and waits for completion. This prepares large graphs without executing the call or
  modifying its state. Deferring the upload until the first blocked launch can make host submission
  wait for work queued behind the blocker. Upload failure rejects setup.
- THE STAMPS ARE NORMAL LAUNCHES, never programmatic dependents (`cuLaunchKernel`, no launch attribute, no
  `griddepcontrol` in the kernel): the end stamp starts only once the call's last kernel has finished whole, even where
  that kernel lets its dependents start early, and the start stamp finishes before the call's first kernel starts. A test
  holds the capture's order and the plain launch.
- A CALL THAT CANNOT BE CAPTURED FAILS ITS MEMBER at set-up, naming why -- a synchronize or a host read of device memory
  during the call, a copy from pageable host memory, a launch on the legacy default stream, work forked to another stream
  and never joined, an allocation the capture's pool cannot serve, any other capture error (`stopwatch.uncapturable`: the
  capture's first error, and where the call raised it) -- as does a capture that holds no work: the graph's nodes are
  counted through the driver, the two stamp nodes (`STAMP_NODES`) left out, so an empty call, whose graph holds the stamps
  alone, is refused as it was before the stamps. A copy or a fill is work. It is never timed another way.
- THE TIMED CALL, in this order: the worker restores the call's mutable inputs where it must; the stamps' two slots
  cleared; the card's L2 flushed (Blake, 2026-12-06: "shouldnt a real launch of the kernel be
  against a flushed l2": a buffer twice the card's L2 written, as standard benchmarking does; a warm L2 between kernels is
  the op's `:time` to show, never a kernel's); the call's stream BLOCKED (`fsla_devtools/timing/blocker.py`); ONE
  `graph.replay()`; the stream RELEASED; the device drained and timed; the block's timeout checked; the two stamps read
  once. A stamp that is missing (still cleared), stale or does not increase rejects the sample, and the same pair gives
  the time and the SM clock: `gpu_ms = (end_ns - start_ns) / 1,000,000` and `sm_ghz = (end_cycles - start_cycles) /
  (end_ns - start_ns)`. ITS GPU TIME IS THE STAMPS' SPAN (Blake, 2026-12-22, the stopwatch takes no CUDA event for
  its time, NVBench's own timer: on the B200 an event outside a graph reads only multiples of 2.048 us,
  the next work after a graph waiting for a tick, so a microsecond of added work vanished into a plateau, while stamps
  inside the graph tracked it to about 0.03 us): the device's time from the first stamp to the second, the gaps between the
  call's kernels included, and the host's issuing of the call's work none of it (done once, at capture). That is the
  record's ONE TIME: a sample's `gpu_ms`, and a member's `pooled` `gpu_ms` its median (no other time is recorded: no host
  time and no union of kernel spans). The drain is timed outside the replay: work the call left running elsewhere
  ([work after return](#isolation)). No estimated offset is ever subtracted.
- <a id="the-fixed-share"></a>THE FIXED SHARE. Every v3 time carries the interval's fixed share, which is part of the time and never
  subtracted: the two stamp kernels' own run and the graph's gaps between the first stamp, the call's first kernel, its last
  kernel and the second stamp. The B200 probe read it at about 1.5 us with nothing between the stamps (a call of an empty kernel: 1.41 us;
  two stamps with nothing between them: 0.93 us), so a time of a few microseconds is read with that share in it, and two
  v3 times are compared with each other, never with a time taken another way (other timer version, other instrument).
- THE BLOCKING KERNEL (NVBench's: [cold timer](https://github.com/NVIDIA/nvbench/blob/main/nvbench/detail/measure_cold_launch_timer_core.cuh),
  [stream blocker](https://github.com/NVIDIA/nvbench/blob/main/nvbench/blocking_kernel.cuh)) is a kernel of one thread,
  loaded as PTX through the driver, that spins on a flag in pinned host memory until the host sets it, so the device
  cannot reach the replay before the host has queued it: the host's submission time is never inside the interval. NO SYNCHRONIZING CALL RUNS WHILE THE STREAM IS BLOCKED (it would
  wait on a kernel only the host releases). The release is in a `finally`, so a call that raises releases the stream. The
  device bounds the spin by its own nanosecond timer (`blocker.TIMEOUT_S`, 5 s): a kernel that timed out releases the
  stream itself, marks the timeout, and the sample is rejected (the call raises, so nothing is stored from it).
- THE TIMING PROTOCOL IS IN THE STORED SEMANTICS: a session's semantics hold `timer` (`stopwatch.protocol()`: the timer's
  `version`, its `instrument` name and its `cache` policy, `flushed`), which `fsla_devtools.results.store.key` hashes, so
  a sample's key names its protocol; every entry worker also reports its own protocol in its set-up reply (after a restart
  too), the session refuses to run or store where one differs from `timer`, and the displayed `instrument` names it too. A record that holds no `timer`:
  `stopwatch.protocol_of(semantics, output)` reads the instrument its output records (its own `instrument`, else the one
  its members share) and leaves every
  field the output does not state (`version`, `cache`, an instrument it names none of) null, assuming none. Its stored key
  is unchanged.
  A split session's actions of mixed protocols are refused (`rounds.py`), nothing stored. A cache policy other than
  `flushed` and a primer would be named in `timer` the same way.
- TRACING IS OFF BY DEFAULT (`device_session(trace = [])`; Blake, 2026-12-15: the breakdown opt-in): `trace = ["cuda"]`
  adds each member's per-kernel BREAKDOWN from SEPARATELY TRACED REPLAYS -- after each timed call and outside its window,
  the member's reset, the L2 flushed and one more replay under CUDA activity tracing (torch's profiler,
  `ProfilerActivity.CUDA`: the device's own start and end of each kernel, its name with it) between two events of its own -- never
  the timed ones, so tracing adds nothing to the time. A traced sample holds that replay's span (`traced_ms`) and its
  kernels' windows placed in it, [0, span], the latest kernel end at the span's end; a member's `pooled` `breakdown` is
  the median traced replay (each kernel's median start and end, over the replays that ran the most common number of
  kernels; the time two or more ran at once, `overlap_us`; the time none ran, `idle_us`: the replay's start and the gaps
  between its kernels), `null` in an untraced session. The record's `trace` says which it is, and the stored semantics hold it (`trace`, normalized: `[]` or
  `["cuda"]`), so a traced and an untraced session are two keys; a record stored before that holds none and keeps its key.
  A split session's actions of different trace settings are refused (`rounds.py`: the output's `trace`, an older action's
  absence read as untraced), in either order.

<a id="nvbench-points"></a>NVBENCH'S COLD METHOD, POINT BY POINT (Blake, 2026-12-06: aligned with NVBench, checked point by point and the gaps closed):

| NVBench | This timer |
|---|---|
| each sample against a flushed L2 | the same: `flush_l2`, outside the window |
| a blocking kernel holds the stream until the sample's work is queued | the same: `blocker.py`, with a device timeout and a rejected sample |
| the sample's work and its two timestamps queued, then the stream released | the same: the replay (the stamps inside it) queued, then the release |
| GPU time from CUDA events around the launch | DEPARTS (Blake, 2026-12-22): the stamps kernels' timestamps inside the one graph replay, the span of the two ([the stopwatch](#the-stopwatch)) |
| the SM clock measured from a stamps kernel before and after the sample | the same kernel (`sm_clock.py`), inside the graph, its pair the one the time comes from |
| a sample under 75% of the card's default SM clock is thrown away | the same: counted as `throttled` |
| the recovery delay after a throttled sample | the same: 0.05 s, half again past two in a row, at most 0.5 s |
| stop on relative noise, with a minimum of samples and of time, and a maximum of time | Adapted `stdrel` permits 1,100 accepted calls in place of 0.5 s. The 10-call floor, noise test and wall budget still apply. |
| a timeout bounds the blocking kernel | the same, 5 s a sample |

Where this timer differs: a sample is one replay of a captured call, never a launch of one kernel, timed by two stamps inside
the graph, never by CUDA events around it; the headline is the
median of the samples; the host's time is recorded nowhere; the members of a session are interleaved in rounds.

A MEMBER'S POOLED RECORD holds, over its timed calls in every process: `gpu_ms` (the median), `processes` (each process's
median), `calls` (each process's count), `spread_ms` (the largest process median less the smallest, `null` at one
process), `gpu_mean_ms`, `gpu_noise` and `gpu_iqr_ms` beside the median, `sm_ghz` (the median SM clock), `breakdown` and
`generations` (below).

<a id="reps"></a>AN ENTRY'S REPS UNDER AN INSTRUMENT (`fsla_devtools/timing/reps.py`; Blake, 2026-12-06: warpline's sessions on devtools'
harness): `python -m fsla_devtools.timing.reps` runs a timing entry's call `reps` times by the harness's rules in the entry's
own worker -- set up as a session sets it up, warmed, its `ready(reps)` once (a stamped
build's rows allocated before any region), before each rep its reset, its `prepare(i)` and, where asked, the L2
flush (a profiler that flushes its own caches is asked for none), then THE CALL ALONE inside the profiler's region
(`cudaProfilerStart` / `Stop`, a range a rep: a reset's fills and a flush's kernel are no part of what an instrument
profiles, so a kernel's session profiles that kernel's launch and no other), then its
`collect(dir)` -- and prints the run's conditions. THE LAUNCH PROBE (`--probe-launch`, off by default: without it nothing is traced): the first warm-up call (one is traced even where none is asked for) runs under the stopwatch's own activity tracing (`stopwatch.launched_names`: the tracer, its warm launch and the filter of the breakdown's traced replay), outside the profiler's region and no rep, and the conditions report what it launched: `"kernels": [NAMES]`, every kernel in launch order, and `"kernel": NAME` where exactly one launched. A tracer that cannot start (any exception) never fails the run: no `kernels`, no `kernel`, and `"launch_probe": "failed: WHY"`; a failure of the entry's own call is the run's. The harness detects no profiler: whoever runs a stamped-only session passes the flag, and a profiled session (torch's tracing and a profiler both subscribe to CUPTI) does not. A name is torch's tracing's, the demangled form CUPTI gives (`void fsla::carry_plan::detail::carry_plan_kernel<fsla::arch::BuildTag<fsla::arch::Build{900}>, 2>(fsla::carry_plan::detail::Args, unsigned char const*, unsigned char*)`: a `void ` before a template's instance, `Build{900}` without a cast, `unsigned char const*`), which is warpline's `ncu.static_place` form already (`static_place` leaves that name as it is, and `same_kernel` takes it as given), so it is written as torch gives it. Where the environment's `WARPLINE_CONDITIONS` names a file, the conditions are also written to it as JSON (never a path not given), so warpline takes a stamped-only run's place from `kernel`. An entry run so exposes its call untimed (`Timed.launch`); a stamped
build's entry binds its rows in `prepare` and writes its records in `collect`. warpline's session runs it under its
instruments, so an inspected rep is a timed rep's.

THE ITERATIVE RUN AND ITS STORE (`device_session(split_store = True)`, a timing session of one action; Blake, 2026-12-05: "2
ok, and the gate runs on the store"): `bazel build --gpu_work :<name>` measures the session as a device action and the build PRINTS its
times (`fsla_devtools/timing/show.py`: each member's median over its calls, its rounds' spread, the clock and the box), kept as
`<name>.txt` and stored nowhere, so a tree with uncommitted changes is measured -- a kernel's loop of change and measure; `bazel
build --gpu_work :<name>.store` stores that same action's sample at the session's label through the store step, which refuses
uncommitted changes as every store does, and a project's gate reads the stored sample.

A MEMBER'S RECORD (`device_session(members = {"<key>": "<entry label>", ...})`, in place of `entries`; the keys unique, in the session's
order): the session stays ONE device action over those entries, and each key `K` gives a target `<name>.K` taking the macro's
`visibility`, THAT MEMBER'S RECORD of the one session -- a sample directory whose `session.json` carries the session's own fields (its
run, clock, box, rounds, reps, split) with `members` holding that member alone and `samples` only its calls, each member's `pooled`
and `by_round` as the session wrote them, printed as `<name>` prints the session. It is a CPU slice (`fsla_devtools/timing/member.py`)
of the session's measured sample (`<name>.measured` of a `split_store` session, else the session's own target), so the device
action's inputs, outputs and cache key do not move with the keys, and a reader of one member's time (a kernel's floor) reads it as
it reads a one-member session. Nothing is stored from it: the stored record is the session's.

<a id="device-sessions"></a>(The device session is the one form: the `bazel run` session forms are gone, and no
allowlist's `runs` names a session's program -- [bazel run](../graph/build-graph.md#bazel-run).)

### <a id="isolation"></a>The members kept apart

A benchmark member owns its resources from successful registration until removal. Failed construction must leave no
member-owned resources reachable from the worker. A rejected member is removed immediately from every healthy replica.
A process with an unusable context is restarted.

THE MEMBERS OF A BUNDLE SHARE ITS PROCESSES (Blake, 2026-12-15, below), so a session contains what one member does to the
others. Each entry worker reads what a member can do to its process (`fsla_devtools/timing/isolation.py`) and the session
program judges it (`fsla_devtools/timing/session.py`); EVERY CHECK RUNS OUTSIDE THE STOPWATCH'S INTERVAL, which its two
stamps bound.

- FAULT CONTAINMENT. A member whose set-up, reset or call raises and leaves its process's device context unusable is that
  member's failure, with its error. Unusable is decided by a trivial device operation (a one-element tensor written and
  read back) failing after the error, never by the error's message: an illegal address, a launch failure, an unspecified
  launch failure and an assert on the device alike. The process is then RESTARTED: stopped without being asked to exit, a
  fresh process and context started in its place (its `generation` one more), every other live member it held set up again
  and, past the set-up, warmed again, and the session goes on without the failed member; the rounds already timed are
  kept. The record's `restarts` names each restart (`at_s`, its seconds into the session; the member; the process; the
  phase and the round; the new generation; why), each sample its process's `generation`, and a member's `pooled` record
  which of its rounds each process's generation timed (`generations`). A fresh process that is unusable before any member
  is set up in it (no member to blame), or a restart past `MAX_RESTARTS` (8 a session), fails the session; a session in
  which no member timed fails as before, and a worker process that dies is the run's failure.
- PROCESS-WIDE STATE. Just before each call, after its reset, and just after it, the worker reads every process-wide
  setting a member can change: torch's backend flags (the scaled-dot-product kernels enabled; TF32, the float32 precision
  and the reduced-precision reductions of matmul and cuDNN; `cudnn.benchmark`, `deterministic` and `enabled`; the
  deterministic algorithms), its default dtype and its float32 matmul precision; and, where the process holds a device
  context, the current device and stream, the context's limits and cache preference, and the current stream's access
  policy window where the driver reads it back. A member whose call moves one fails, the setting named with both values,
  and the worker writes it back at once, so the others run on the process as it was; where it cannot, the process is
  restarted as above. A setting a member's reset moves is the member's own (FA's implementation switch is in its reset):
  the reads are around the call. Its set-up's eager warm-up calls are read the same way, each one's moved setting written
  back, and a member whose eager call moved one fails at set-up: a replay runs no host code, so the eager calls are where
  a member's code can move a setting.
- WORK AFTER RETURN. After the replay has run on the call's stream, a device
  synchronize is timed: the time work the call left on another stream ran past its end. A member whose calls ran the
  device more than `LATE_S` (0.2 ms) past their end on `LATE_CALLS` (3) calls in a row fails with "work running after its
  call returned" -- three in a row, so one call's host stall is no member's failure. Its set-up's eager warm-up calls are
  drained and timed the same way, and three in a row past the bound fail it at set-up: work issued to a stream of its own
  that the call never joins runs at capture, outside the graph, and would be missing from every replay.
- MEMORY DRIFT. The caching allocator's allocated and reserved bytes before each timed call's reset and after its call
  are that member's growth, and its record's `footprint` holds its growth by each round's end. A member whose allocated
  footprint grew in each of its last `LEAK_ROUNDS` (3) rounds is flagged (`leak`: its growth a round, its bytes, its
  rounds), and fails past `LEAK_BOUND_BYTES` (1 GiB) of growth.
- INPUT CORRUPTION. A member's inputs are the storages of every tensor reachable from its launch and its reset (their
  closures, bound objects, partials, containers and objects' attributes; never a module's globals), digested where they
  live at its set-up: each storage's 64-bit words summed weighed by their position, in chunks, on the device for a device
  tensor, two numbers a chunk reaching the host and no input copied. Each warm-up call digests them around the member's
  reset and its call, and what those wrote (its state, its outputs) is left out of the check. At each round's end every
  live member's inputs are digested in each of its processes; a member whose inputs moved fails, the round, the process
  and each tensor named -- a sign another member wrote out of bounds.

THE OVERHEAD, measured on the CPU-side stub entries (`tests/fake_entries.py`: three members, one holding three CPU
tensors, 20 rounds x 5 reps in one process): the checks add a median 22 us to a timed call and 32 us to a warm-up call,
whose digests learn what the member writes (a call's round trip is 105 us), and 0.19 ms to a round (the three members'
inputs checked). On the device the reads also take the context's settings from the driver and a round's digests read
each member's inputs once; every second of it is the record's `checks` share of `split`.

## Why

Blake (2026-11-27): "Ok, we can retain clock locking for targeting isolation or stuff like that I guess? Not to make claims about real world performance".

Blake (2026-11-30): "so its not really a null gate, its a count of processes per bundle we distribute and average over. isnt that a better way? and you can just configure num_process 2,3, etc, default 1".

Blake (2026-12-10), after a timing session compiled every arm of fsla's library a second time, "[for tool]" in the device
platform's execution configuration, for 13 minutes without reaching the GPU: "This an unacceptable devloop. We need to stop
until we know what the hell is going in"; then "Fix the compile slowness".

Blake (2026-12-15), on what a timed call is: "We should be using gpu time obviously, graph capture is the standard"; on
whether it would be a parameter, one timing path and none (Blake, 2026-12-05: "one time path"); on tracing, off by
default and the breakdown opt-in; then "Graph capture ok".

Blake (2026-12-15), after the bench's FLA session failed whole -- one member's "CUDA error: an illegal memory access"
left the processes every member shared unusable, so nothing was timed: "Ok", to containing a member's GPU fault by
restarting the poisoned worker, and to four detectors of a member that pollutes the process it shares without faulting.
