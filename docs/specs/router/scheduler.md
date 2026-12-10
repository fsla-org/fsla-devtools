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

**The plan** (`fsla_devtools.graph.plan.begin`). Before it hands a build or a test to Bazel, the front door asks the
placer whether any of its executors is a box (`{"op": "schedule", "probe": true}`; where none is, a plan changes nothing
and no query runs), then runs ONE query in the command's own server -- its startup options and rc files, so the
packages it loads are the build's own --

```
bazel query 'attr(exec_group_compatible_with, "platforms:", deps(P))' --keep_going --noimplicit_deps --notool_deps \
  --output=streamed_jsonproto --proto:output_rule_attrs=exec_group_compatible_with,tags,size \
  --noproto:rule_inputs_and_outputs --noproto:locations
```

where `P` is the command's target patterns (`plan.patterns`: the words that are no option nor an option's value, after
`--` every word, a leading `-` a negative pattern, and the lines of `--target_pattern_file`), a `manual` target dropped
where a wildcard matched it and kept where it is named, as Bazel builds it. Each row is a target that declares a need
on a device exec group: a device test's `test` group, a device action's `device` group ([GPU
routing](gpu-routing.md#gpu-routing)), its needs the constraints of `@fsla_devtools//platforms`. A test command's GPU
steps are its device tests its `--test_tag_filters` and `--test_size_filters` pass, and, unless `--build_tests_only`,
the device actions it builds; a build's are its device actions. The front door sends them by need set with their count
(`{"op": "schedule", "command", "pid", "steps": {"sm_90a": 274}}`, the command's id and process as its steps carry them);
the placer records the plan in its memory (`Placer.plans`), each need set with the boxes' executors that serve it (one
of their platforms offers every need, the one capability match, `fsla_devtools.needs.unmet`), and logs a `schedule`
line in `router/placements.jsonl`. The query is loading alone, no analysis: on fsla's `//...` (97 rows) it took 0.24 to
0.58 s with the server warm and 3 to 4 s cold, loading the build's own then skipped (a cold query then analysis 18.9 s,
analysis alone 23.7 s). A query past `plan.PLAN_SECS` (60 s), one that fails, a command that names no pattern it reads,
or a placer that predates the scheduler (it answers `no op`) leaves the command with no plan, as before. A rc file's
test filters are not read, so they count more steps than run; where that is so, a box is kept to the command's end.

**Done as Bazel reports it** (`plan.Settler`). A planned step that never reaches the router -- a cached test, one a
filter dropped -- must not keep a box, so the front door reads Bazel's own Build Event Protocol as it is written
(`--build_event_json_file`, a file of the machine's scratch the front door adds, before the command's `--` where it has
one, and removes; where the command names its own it reads that one, and one an rc file names is replaced by the front
door's: a planned command's build-event file is the front door's, Blake 2026-12-09: "ok"): each planned device test's `testSummary` (its every run and shard, cached ones among them) and
each planned device action's target's `targetCompleted` settle it with the placer (`settle`, by need set, every 0.5 s;
the placer logs what is left). A device action that is no requested target reports no completion of its own, and is
done at the command's end. At its end the front door lets the plan go (`unschedule`); a plan whose front door is gone
goes at the placer's next look (`client_gone`, `CLIENT_LOOK_SECS`), as a placed step's hold does, and every plan after
`PLAN_MAX_SECS` (a day): each logged as `plan_end` with why.

**What the router does with it.** A box is not ended by its idle hold while a living command that has placed a GPU step
on it has planned steps not yet done of a need set it serves (`boxlog.HoldWatch.pending`, read by its minder from the
log, the command's process looked at by the minder itself): the minder keeps it, logs `held` with the commands, and
keeps the box's own guard one hold ahead of its idle time -- writing the guard's hold as its idle time plus its hold
whenever less than half a hold is left -- so a desk gone stops the renewal and the box ends itself a hold after, as
before. It is bounded as every hold is: while what is left of the box's lifetime and money (`gpu.hold_bound`) covers one
more hold. Once the command's last planned step is done, or the command ends, the box's hold after its last step is
what the command asked (`--gpu_idle_hold_min`), as before. The front door prints, once a box, that the box stays up past
its idle hold for the command's GPU steps still to come (`front_door.held`); `bazel --gpu boxes` names the commands it
is kept for.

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
