---
id: router/scheduler
spec: One machine scheduler beside the router knows each command's GPU steps before they arrive: the front door sends the command's plan from Bazel's own query before Bazel runs it, and the router keeps a box a living command still needs.
applies-to:
  - "fsla_devtools/graph/plan.py"
---
## What

### <a id="the-machine-scheduler"></a>The machine scheduler

The router learns of a GPU step only when Bazel sends it, and Bazel sends a step only once its inputs are built, so a
command whose device tests wait on CPU work sends its GPU steps in bursts. The machine scheduler is the router's
knowledge of the steps still to come: `schedule`, the front door's plan of a command, recorded by the router's placer
(`fsla_devtools.graph.placement.Placer.schedule`), and the box's minder that reads it (`fsla_devtools.graph.gpu.mind`).
It is one per machine, the router's (its code is the router's owner's, like the placer's); the front door stays per
repository and thin.

**The plan** (`fsla_devtools.graph.plan.begin`). Before it hands a build or a test that asks for GPU work to Bazel
([GPU work is opt-in](gpu-routing.md#gpu-work-is-opt-in): a command that does not ask serves no GPU platform and runs no
GPU step, so it is not planned), the front door asks the placer whether any of its executors is a box (`{"op": "schedule", "probe": true}`; where none is, a plan changes nothing
and no query runs), then runs ONE query in the command's own server -- its startup options and rc files, so the
packages it loads are the build's own --

```
bazel query 'attr(exec_group_compatible_with, "platforms:", deps(P))' --keep_going --noimplicit_deps --notool_deps \
  --output=streamed_jsonproto --proto:output_rule_attrs=exec_group_compatible_with,tags,size,timeout,exec_properties \
  --noproto:rule_inputs_and_outputs --noproto:locations
```

where `P` is the command's target patterns (`plan.patterns`: the words that are no option nor an option's value, after
`--` every word, a leading `-` a negative pattern, and the lines of `--target_pattern_file`), a `manual` target dropped
where a wildcard matched it and kept where it is named, as Bazel builds it. Each row is a target that declares a need
on a device exec group: a device test's `test` group, a device action's `device` group ([GPU
routing](gpu-routing.md#gpu-routing)), its needs the constraints of `@fsla_devtools//platforms`. A test command's GPU
steps are its device tests its `--test_tag_filters` and `--test_size_filters` pass, and, unless `--build_tests_only`,
the device actions it builds; a build's are its device actions. The front door sends them by need set with their count,
how many of each set's are device actions and each step's timeout as the router will read it (`plan.step_secs`: a
device action's stated `action_timeout_s`, its `device` group's exec property, else the router's hour; a device test's
`timeout`, else its size's, under the command's `--test_timeout`) (`{"op": "schedule", "command", "pid", "steps":
{"sm_90a": 7}, "actions": {"sm_90a": 4}, "timeouts": {"sm_90a": [780, ...]}}`, the command's id and process as its steps
carry them);
the placer records the plan in its memory (`Placer.plans`), each need set with the boxes' executors that serve it (one
of their platforms offers every need, the one capability match, `fsla_devtools.needs.unmet`), and logs a `schedule`
row in the journal (the `plans` table of the router's database, `router/router.db`). The query is loading alone, no analysis: on fsla's `//...` (97 rows) it took 0.24 to
0.58 s with the server warm and 3 to 4 s cold, loading the build's own then skipped (a cold query then analysis 18.9 s,
analysis alone 23.7 s). A query past `plan.PLAN_SECS` (60 s), one that fails, or a command that names no pattern it
reads leaves the command with no plan, as before; a plan sent that the placer does not admit refuses the command
([the plan checked whole](#the-whole-plan)). A rc file's
test filters are not read, so they count more steps than run; where that is so, a box is kept to the command's end.
THE SAME QUERY TELLS A COMMAND THAT NAMES ITS DEVICE WORK (`plan.device_work`): before a build, test or run that does not
pass `--gpu_work`, where every positive pattern names a target (no wildcard; a run's target, its first), the front door
runs it, box or none, and where it finds a row the command asks for GPU work by naming it; its rows are then the plan's,
not queried again. A wildcard is never queried for it.

**Done as Bazel reports it, or as the router sees it end** (`plan.Settler`, `placement.Plan.done`). A planned step
that never reaches the router -- a cached test, one a filter dropped -- must not keep a box, so the front door reads Bazel's own Build Event Protocol as it is written
(`--build_event_json_file`, a file of the machine's scratch the front door adds, before the command's `--` where it has
one, and removes; where the command names its own it reads that one, and one an rc file names is replaced by the front
door's: a planned command's build-event file is the front door's, Blake 2026-12-09: "ok"): each planned device test's `testSummary` (its every run and shard, cached ones among them) and
each planned device action's target's `targetCompleted` settle it with the placer (`settle`, by need set, every 0.5 s,
saying how many were device actions; the placer logs what is left). A PLANNED DEVICE ACTION IS ALSO DONE WHEN THE ROUTER
SEES IT END: the placer's own `done` of a GPU step of the command, whatever its outcome but an attempt the fork places
again, whose program is no test's (`placement.TEST_PROGRAM`: a test's runs and shards are many steps of one target, which
Bazel's summary settles) settles it in the one need set of the plan's device actions its platform serves (where its
platform serves several, Bazel's reports and the command's end settle it), counted once a step by its digest, and logged
as a `settle` with `ran`. So a device action that is no requested target -- which reports no completion of its own --
settles when it has run, not at the command's end. Bazel's and the router's counts of the device actions overlap (a
requested one that ran is in both), so the larger of the two stands for both (`Plan.done`): a step still to run is never
counted done. A front door that sends no `actions` is settled by Bazel's reports alone, as before. At its end the front
door lets the plan go (`unschedule`); a plan whose front door is gone
goes at the placer's next look (`client_gone`, `CLIENT_LOOK_SECS`), as a placed step's hold does, and every plan after
`PLAN_MAX_SECS` (a day): each logged as `plan_end` with why.

**What the router does with it.** A box is kept past its idle hold only while a living command that has placed a GPU
step on it has planned steps STILL TO RUN -- not yet done, by Bazel's report or the router's own end -- that THIS BOX can
serve: a need set its provider entry's platforms serve (the plan's `served_by`) and whose grants its own host agent offers
(`boxlog.box_serves`: the clock lock where the box's start recorded `lock_clock`), the one capability match the placer
uses; never for a step only another provider or another box can serve (`boxlog.PlanBook.pending`, its box pool's memory of
the router's events, which its minder reads, the command's process looked at by the minder itself). The minder keeps it, logs `held` with the commands, and
keeps the box's own guard one hold ahead of its idle time -- writing the guard's hold as its idle time plus its hold
whenever less than half a hold is left -- so a desk gone stops the renewal and the box ends itself a hold after, as
before. It is bounded as every hold is: while what is left of the box's lifetime and money (`gpu.hold_bound`) covers one
more hold. THE KEEP NEVER STRETCHES THE BOX'S OWN HOLD otherwise: once the command's last planned step the box serves is
done, or the command ends (its `plan_end`, whatever why), the keep it caused ends at once -- the minder stops renewing the
guard, writes the box's own hold back to it and logs `held` with no command -- and the box ends by its ordinary idle
hold from its last step, as before. The front door prints, once a box, that the box stays up past its idle hold for the
command's GPU steps still to come (`front_door.held`); `bazel --gpu boxes` names the commands it is kept for, and never a
command whose plan has ended (`boxlog.current` reads the plans' ends beside the box events).

<a id="the-whole-plan"></a>**The plan checked whole** (`Placer._admit_plan`; Blake, 2026-12-15: "Ok to check whole batch";
then "Ok" to the design: 2026-12-15, a command's batch was placed step by step, its first step started a B200 box and
its 17th was refused for money, the build failing with the box up). When a plan arrives with its timeouts, each need
set that only boxes serve (a set a desk's card serves may run there at no money, and is not laid) is LAID on the box
the placer would use -- of the boxes serving it, the one whose reservation it raises least
(`boxpool.Account.laid_increase`: its steps laid out with the steps already on the box and the plans laid there before,
[a box's reservation](placement.md#reservation)) -- and checked against its account's room, each set after the sets
laid before it. Where a set fits no box, the placer refuses the plan with `whole` (logged as the `schedule` with its
`refused`), and the front door refuses the command before Bazel runs it, so before any box starts (`plan.Refused`,
exit 2), naming what the plan needs and what is left: "this command's plan of N GPU step(s) of <set> needs $X of <box>
(...), and its provider has $Y left under its spend cap (...)". Else the steps are laid out on the account
(`boxpool.Account.lay`, the `laid` of the `schedule` record) and held in their box's reservation until each is placed,
done or its plan gone: a placed step of the command takes the laid step of its need set and timeout
(`boxpool.Account.match`) -- its hold then holds that money, so A STEP OF AN ADMITTED PLAN IS NEVER REFUSED FOR MONEY ITS
OWN PLAN HOLDS -- each set's laid steps are kept to its steps not done as the plan settles (`Account.trim`), and all go
with its `plan_end`. Steps then place as they arrive, each priced by the increase it makes. A plan sent with no
timeouts (a front door before them), and a command with no plan, are checked step by step, as before; a test's shards
and reruns past its one planned step are steps beyond the plan, checked as they arrive.
A COMMAND RUNS ONLY ON ITS PLAN'S ADMISSION (2026-12-15: the router ran an older commit than the front door -- its
code is the machine config's `machine.devtools`, never the front door's -- recorded a command's plan of 21 oracle
batches unchecked, started a B200 box for the first and refused the 15th for money, the box up for nothing). A plan
checked whole that fits is answered, and logged in its `schedule` record, `admitted`; a plan recorded unchecked (sent
with no timeouts) is not. The front door runs the command only on `admitted`: an answer with neither it nor `whole`
-- a router whose code predates the check (it answers `planned` alone), a placer that does not know the op or does not
answer -- refuses the command before Bazel runs it (`plan.unadmitted`, `plan.Refused`, exit 2), naming the router's
code: "this command runs nothing, before any box starts: the router did not check its plan whole (it recorded the
plan unchecked: its code (fsla-devtools <commit>, the machine config's `machine.devtools`) predates the check) ...".

<a id="the-batch"></a>**The batch** (`Placer._batch`; Blake, 2026-12-09: "we hold gpu work until all possible cpu work is
done, bsically batching as much gpu work as possible"). A first attempt of a planned command's GPU step that would start
a box -- by a dry quote of every provider owning a candidate (`Placer._would_start`: each quote released at once, so it
holds no money and starts nothing), no offer that takes it is warm or a box starting, and one that takes it would start
a box -- is HELD: its `place`
waits before the placer's lock, so every other step is placed meanwhile, and Bazel waits on it (proved on a private
router: 900 s held, no timeout, no retry). The command's batch is RELEASED, every step of it then placed as any step is
and the box started on demand by the first, as before, at the first of:

- `cpu_done`: the command's CPU work is done as far as the router sees it -- none of its CPU steps placed and not ended,
  and none placed or ended for `CPU_SETTLE_SECS` (10 s). No estimate: Bazel sends a step only once its inputs are built,
  so a command whose CPU steps stopped coming has no CPU work it can do now. A GPU step whose result a later CPU step
  needs is released by this same rule: the CPU work waiting on it sends nothing, and the settle passes;
- `all_held`: every GPU step still to come (planned and not reported done) is held;
- `jobs`: it holds half the command's job slots (`Plan.batch_bound`, its `--jobs // 2`, sent with the plan; 80 where it
  names none). A held step takes one of Bazel's job slots (proved: 100 held at `--jobs=80` put exactly 80 in flight and
  starved 5 CPU steps until the release; 60 held starved none), so the batch never holds more than leaves the command's
  CPU work the other half; past it the batch goes, and every GPU step after it is placed at once, on the box the batch
  started: holding more would take the CPU work's slots, so half its slots is as much GPU work as can wait without
  slowing what it waits for;
- `hold_max`: `HOLD_MAX_SECS` (1,800 s) since the step was held;
- the plan goes (the command ended, its front door gone).

A step no provider takes is never held: its place refuses it at once, naming each executor's reason (Blake, 2026-12-13,
approving the design that refuses it: "approved"). A step of a command whose batch was released is never held, nor a retry, a CPU step or a step of a command with no plan.
Each hold and release is logged (`hold`, `release` with why and how many were held). The placer's answer to the router
(`PLACE_ANSWER_SECS`, the fork's `placer.timeout_s`, our own config) is the longest hold, `HOLD_MAX_SECS` or a drain's
bound, and 30 s. Each command's batch is its own: another command's GPU steps are placed by its own batch, on whatever
box is up.

**A second box** is started for a queued step by the placer's existing cost alone: only where the step's wait on the
busy box (its queue, by the expected runs of the steps placed there) passes a start's wait and money
([placement](placement.md#placement)); the plan adds no term to it. A command's steps still to come only make a box
already started more wanted, never less.

**A run** (`plan.check_run`). Before a `bazel run`, the front door queries the run target alone (no closure) and sends its
needs (`{"op": "schedule", "destination": "terminal"}`): its program starts on the terminal, which offers no capability
(`fsla_devtools.needs.TERMINAL`), so a run target that declares a need is refused before Bazel builds it, naming the
need. A need no executor serves is not refused at `schedule`: Bazel already skips such a test in a pattern and refuses
it by name ([GPU routing](gpu-routing.md#gpu-routing)).

## Why

Blake (2026-11-29): "schedule also doesnt necessarily need to start the gpu right there, it can live in route, since it
knows what depends on what, and is draining the queue".

Blake: "The router is supposed to be the central router of all actions. That's the whole point".

Blake, on distributing work over providers by cost and time: "i thought ... is a well solved problem espeically in
bazel, and if its not just say so. dont go try to invent some solution".

Blake (2026-12-09), shown a device run whose boxes were stopped and started again inside one command: "this is why we
had that task for the router to be aware of tasks befroe they come in remember".

Blake (2026-12-15), on a batch whose box started for its first step and whose later steps were refused for money: "Ok
to check whole batch"; then "Ok" to checking a command's plan whole against the room before any box starts.

Blake (2026-12-10), on a Modal sandbox kept idle past its hold for a command whose every GPU step had already run (its
comparison batches, device actions that are no requested target, counted done only at the command's end): "Why do we
hold the modal? The router expects to use it again? Isn't modal cheap to bring up and down"; then "We should obviously
only keep boxes that serve the actual steps".
