---
id: router/providers
spec: The router knows only providers -- it asks each for a quote, places the step with the cheapest offer, and tells every provider what it learns -- and each provider owns its units, its queue model and its health.
applies-to:
  - "fsla_devtools/graph/providers.py"
  - "fsla_devtools/graph/queue.py"
  - "fsla_devtools/graph/desk.py"
  - "fsla_devtools/graph/buildbuddy.py"
  - "fsla_devtools/graph/boxpool.py"
---
## What

### <a id="providers"></a>The providers

The router's placer (`fsla_devtools.graph.placement`) places each step among PROVIDERS
(`fsla_devtools.graph.providers.Provider`). A provider owns one or more UNITS, each a NativeLink child scheduler it
runs steps on (`DESK`, `BUILDBUDDY`, a box instance's `<KIND>_<i>`), so the placer's answer to the fork is a unit and the fork forwards the step to
that scheduler; nothing of NativeLink or the fork names a provider.

For each step the placer asks every provider that owns a candidate unit for a QUOTE (`Provider.quote`, an `Ask`: the
step, the provider's candidate units, and the placer's expected run of the step on each unit, from the step history,
which stays the placer's). A quote is one OFFER a unit (`Option`): whether the unit takes the step and why not, and
its parts -- the start's wait, the queue's wait, the data movement, the money and the worst case it holds. The placer
adds the time value's term (`Placer._total`) and takes the smallest total of every offer of every provider
([placement](placement.md#placement)). It places the step with the chosen offer's provider (`Provider.place`: the
quote's reservation becomes the step's hold) and releases every other quote (`Provider.release`), however the place
ends. A quote's reservation not placed or released within `QUOTE_TTL_SECS` is let go by the provider's next quote.

The placer tells every provider what it learns (`Provider.on`, `Placer._tell`), and each acts on what concerns it: a
step placed (`StepPlaced`: its unit, the command that asked, the idle hold it asked) or ended (`StepEnded`: the fork's
`done`, or a hold the placer let go because its client is gone or its time passed), which lets the step's hold go from
its unit's queue; a command's plan of its GPU steps (`CommandPlanned`: its steps by need set and the units serving
each), its progress (`PlanProgress`: what is left after Bazel's report or the router's own end of a step) and its end
(`CommandEnded`). A box pool keeps what it is told in its memory (`boxlog.PlanBook`), which its boxes' minders read
(`boxpool.book_of`): the holds commands asked, the steps placed on a box and not begun there, and the commands still to
run steps a box serves ([the machine scheduler](scheduler.md#the-machine-scheduler)); and its account keeps an admitted
plan's steps laid on its boxes to those not yet done, and lets them go at the plan's end ([the plan checked
whole](scheduler.md#the-whole-plan)). An event is told synchronously,
under the placer's lock, before the request that caused it is answered, so a provider's memory and its queue model are
never behind the router's answer and a quote's queue wait is the same as when the router kept the queues itself. A
quote and an event are answered from memory: no file is read and no vendor is called.

Each provider keeps its own QUEUE MODEL (`fsla_devtools.graph.queue`: the steps placed on its units, `Held`, and the
wait until the slots a step asks are free, `wait`) and its own health:

| provider | its units | what it owns |
|---|---|---|
| the desk (`fsla_devtools.graph.desk.DeskProvider`) | `DESK`, the scheduler of its one worker | its worker's queue model: its CPU slots, each card's slots (a GPU step queued on the serving card that frees first), its part of the machine's memory; CPU work and a GPU step a card serves at 0 |
| BuildBuddy (`fsla_devtools.graph.buildbuddy.BuildBuddyProvider`) | `BUILDBUDDY`, the CPU route's grpc scheduler to BuildBuddy | its queue on `remote_jobs` slots, its plan's prices, its key file's health; CPU work alone, never a quiet step |
| a box pool (`fsla_devtools.graph.boxpool.BoxPool`), one a provider entry: Nebius, Modal | each instance's simple scheduler (`<KIND>_<i>`, up to `max_boxes`) | its boxes' queue model, its price (`Prices`), its health (its key file, its failed starts), its spend cap's room less each of its account's boxes' reservation (the worst case of the steps on it, [a box's reservation](placement.md#reservation)) and every live quote but the step's own, its starts on demand ([GPU boxes](gpu-boxes.md#gpu-boxes)) |

A box pool's quote is the rule of [placement](placement.md#placement) for a box (the life a step fits, no second box
for a short queue behind a starting one, the marginal money of a warm box); placed where its unit's box is neither up
nor starting, it starts the box on demand and logs the start for the step's command.

EACH PROVIDER TELLS THE ROUTER WHAT BECOMES OF ITS UNITS (`Provider.tell`, a `providers.UnitEvent`: `starting`, `up`
with its box, `stopped` with its box, `lost`, `start_failed` with why), and the router keeps its VIEW of each unit from
those alone (`placement.Placer.view`, `providers.UnitView`): its check of a queued step (a start that failed after the
step was placed, a box neither up nor starting), its retry's rule (a tried box that is gone) and the box affinity
([the router](router.md#affinity): a group binds to its unit's box once the view names one, and is lost when the view
names no box or another, or when a start failed while none was bound; a stopped box is the same box) read nothing else.
A box pool tells `starting` when it starts a box on demand, the start's end (`up`, or `start_failed`: a fault, or none
for a preemption past its retries, then the box it left), and every change of an instance's box in the router's memory
(`boxctl.Memory.put`, `boxpool.memory_changed`: `up` where it is running with its tunnel open, `stopped` where it is
not up, `lost` where none is left), held back while its own start runs, whose end says it; a minder that finds its
box's tunnel closed says so the same way. The box's own threads tell it, so the view takes a lock of its own, never the
placer's.

A box pool draws on its provider ACCOUNT (`boxpool.Account`, made once an account and shared by every pool of it): the
money -- what the provider reports of the account's spend, the session log's unreported dollars and the one spend cap,
against the steps placed on every pool of the account and every live quote of each -- and the price list. A pool keeps
what is its own: its boxes, their minders and its box controller (`boxctl.Controller`, one a pool: its listing, its poll
and its spend report). A pool's entry names its account (`account`, `boxes.account`; none: its kind), so two pools of one provider -- `nebius` and `nebius-b200`, the second naming `provider: nebius` -- draw on one account where they name the same.

## Why

Blake (2026-12-13): "it's not clear to me why we have these unique provide types, vs just one generic provider
interface, a provider being anything that can genericaly take router work, the router only knows about providers, and
providers know how to do the work, e.g. nebius scales up and down its boxes, bb just forwards, desk just forwards, etc.
and then the box logs belong to the providers"; "Can't the router just generically fan out its info to the providers to
act on"; and, the design shown, "approved".
