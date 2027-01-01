---
id: measurement/timing
spec: Each configuration runs in its own fresh process per pass. Independent workers stop separately and contribute equally to the reported median.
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
`warmup`, `processes_per_member`, `actions` and a `claim`, its `needs` (the measurements' rule: a timing session and a memory pass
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
`locked` is refused where its worker locked none. The clock readers exit before and after
the timing workers. The output and the stored semantics identify `independent/v1` separately
from the [stopwatch](#the-stopwatch) version and the sampling thresholds.

Each timing entry and cell form one configuration. A seeded permutation determines the order
of a pass. Each subsequent pass reverses the preceding order. `processes_per_member` defaults
to one for development. Two passes allow a comparison to observe process spread and balance
early and late starts. Each process loads one bundle and validates its bound modules, draw
digest and stopwatch. It captures and warms the workload, runs all its rounds and exits. A
different realized build on a later pass invalidates that configuration.

<a id="nvbench"></a>Each stamped replay runs after a cold L2 flush. Samples below three quarters
of the default SM clock are discarded and counted. Recovery starts at 50 ms and increases
by half after two consecutive discards, up to half a second. The standard adaptive policy
checks each worker after the declared minimum rounds. A worker needs at least ten accepted
calls and either 500 ms GPU time or 1,100 accepted calls. Its cumulative relative standard
deviation must be at most 0.5% or stable across the last eight sampled rounds. These are
different outcomes. A 15-second budget starts at the first timed round and is checked at
round boundaries after the minimum rounds. A slow minimum can itself exceed that budget.

`workers` gives each process's order index, round count, accepted GPU time, stopping
reason and elapsed budget. `rounds` on the session is the largest executed count. An
individual timeout leaves other workers' budgets intact. Samples carry process, member,
round and repetition indices. Report incomplete evidence without inferring extra calls
from other workers. The store keeps the original samples and code stamps. The
[store step](instruments.md#the-store-step) is independent of the timing calculation.

The default action contains the entire roster on one card. The separate optional fixed-round
form `device_session(actions = k)` divides the declared rounds evenly over k actions. Each
action creates fresh processes. The session's [affinity key](../router/router.md#affinity)
keeps these actions on one box. Assembly requires identical inputs, protocols and box identity,
renumbers the workers by action, and gives each its own vote. Fixed actions do not combine
partial sample counts to meet an adaptive target. The action list records host, seed, rounds,
clock and elapsed costs individually. Memory uses a separate one-action measurement.

Read [isolation checks](#isolation) alongside the split of startup, setup, warmup, timed calls,
reset, checks and overhead. The sum of these durations is the session wall time.

### CUDA stream ownership

Each timing or allocator worker creates one non-default CUDA stream for its configuration before
constructing the fixture. A retained forward builds its autograd graph on that stream. The same
stream stays current through eager warmup, reset, capture, graph upload, replay and checks.
Capture names it explicitly. Entries that fork work to auxiliary streams must rejoin before
returning. Only the launch lies between the graph stamps. Setup and reset remain untimed.

The timer records `stream=per_configuration`. The independent sampling policy is unchanged.
Report readers require a matching timer and allocator protocol when comparing runs.

### Memory protocol

`cuda_allocator_v3` starts a fresh worker for every member and cell. The entry uses the same executor,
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
no parameter, named `cuda_graph_stamps+l2_flush+blocking` in the session's record (`instrument`), timer version 4: EVERY TIMED CALL IS ONE REPLAY OF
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
- <a id="the-fixed-share"></a>THE FIXED SHARE. Every measured interval includes the cost of the two stamp kernels' own run and the graph's gaps between the first stamp, the call's first kernel, its last
  kernel and the second stamp. The B200 probe read it at about 1.5 us with nothing between the stamps (a call of an empty kernel: 1.41 us;
  two stamps with nothing between them: 0.93 us), so a time of a few microseconds is read with that share in it, and only times
  with the same timer version, instrument, cache and stream policy can be compared.
- THE BLOCKING KERNEL (NVBench's: [cold timer](https://github.com/NVIDIA/nvbench/blob/main/nvbench/detail/measure_cold_launch_timer_core.cuh),
  [stream blocker](https://github.com/NVIDIA/nvbench/blob/main/nvbench/blocking_kernel.cuh)) is a kernel of one thread,
  loaded as PTX through the driver, that spins on a flag in pinned host memory until the host sets it, so the device
  cannot reach the replay before the host has queued it: the host's submission time is never inside the interval. NO SYNCHRONIZING CALL RUNS WHILE THE STREAM IS BLOCKED (it would
  wait on a kernel only the host releases). The release is in a `finally`, so a call that raises releases the stream. The
  device bounds the spin by its own nanosecond timer (`blocker.TIMEOUT_S`, 5 s): a kernel that timed out releases the
  stream itself, marks the timeout, and the sample is rejected (the call raises, so nothing is stored from it).
- THE TIMING PROTOCOL IS IN THE STORED SEMANTICS: a session's semantics hold `timer` (`stopwatch.protocol()`: the timer's
  `version`, its `instrument` name and its `cache` policy, `flushed`), which `fsla_devtools.results.store.key` hashes, so
  a sample's key names its protocol; every entry worker also reports its own protocol in its set-up reply. The session and split assembler require the same protocol throughout.
- TRACING IS OFF BY DEFAULT (`device_session(trace = [])`; Blake, 2026-12-15: the breakdown opt-in): `trace = ["cuda"]`
  adds each member's per-kernel BREAKDOWN from SEPARATELY TRACED REPLAYS -- after each timed call and outside its window,
  the member's reset, the L2 flushed and one more replay under CUDA activity tracing (torch's profiler,
  `ProfilerActivity.CUDA`: the device's own start and end of each kernel, its name with it) between two events of its own -- never
  the timed ones, so tracing adds nothing to the time. A traced sample holds that replay's span (`traced_ms`) and its
  kernels' windows placed in it, [0, span], the latest kernel end at the span's end; a member's `pooled` `breakdown` is
  the median traced replay (each kernel's median start and end, over the replays that ran the most common number of
  kernels; the time two or more ran at once, `overlap_us`; the time none ran, `idle_us`: the replay's start and the gaps
  between its kernels), `null` in an untraced session. The record's `trace` says which it is, and the stored semantics hold it (`trace`, normalized: `[]` or
  `["cuda"]`), so a traced and an untraced session are two keys.
  Every action must use the same trace setting.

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

The stopwatch measures one graph replay between in-graph stamps. The time for a configuration
is the median of its worker medians. The `pooled` object holds this value as `gpu_ms`, each
worker median in `processes`, accepted counts in `calls` and the range in `spread_ms` (null
for one worker). The mean, relative standard deviation, IQR and SM clock summarize all accepted
calls. Use `workers` for individual distributions, noise histories reconstructed from the
samples, and the time each process took. Compare two configurations using their reported
medians. Independent observations have no paired round statistic.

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

A worker owns one configuration. No other configuration has a live context or allocation during
its measurements. The runner waits for worker exit before starting another worker, including when
a clock probe or setup fails. A poisoned context is terminated. An ordinary entry failure leaves
the failed worker's diagnostics available and prevents an aggregate time for that configuration.
Other configurations can finish. A broken worker connection or a stopwatch mismatch fails the action.

The checks run outside the stamped interval. Warmup identifies the inputs that reset and launch
intentionally modify. At round boundaries the worker checks the remaining input digests and
allocator growth. An unauthorized change to a process setting, persistent work outside the captured stream, or a
leak over the configured bound fails the entry. The record keeps per-worker allocation history,
setup and reset costs, clock observations, accepted samples, throttle counts and stopping outcomes.

During untimed eager warmup the CUDA driver can increase the per-thread stack limit on a
kernel launch. The worker keeps each increase and records the one-based launch number
and both byte counts in `warm.stack_growth`. The last limit is `warm.stack_bytes`. A lower
limit or a change to any other guarded setting fails the worker. Resets must preserve the
preceding limit. The worker checks the final baseline before capture, after graph setup
and around measured and traced replays. All checks run outside the stamps. Each fresh
worker establishes its own baseline. Warmup counts and sampling rules are unchanged.

## Why

Blake (2026-11-27): "Ok, we can retain clock locking for targeting isolation or stuff like that I guess? Not to make claims about real world performance".


Blake (2026-12-10), after a timing session compiled every arm of fsla's library a second time, "[for tool]" in the device
platform's execution configuration, for 13 minutes without reaching the GPU: "This an unacceptable devloop. We need to stop
until we know what the hell is going in"; then "Fix the compile slowness".

Blake (2026-12-15), on what a timed call is: "We should be using gpu time obviously, graph capture is the standard"; on
whether it would be a parameter, one timing path and none (Blake, 2026-12-05: "one time path"); on tracing, off by
default and the breakdown opt-in; then "Graph capture ok".
