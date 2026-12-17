---
id: router/gpu-boxes
spec: A rented GPU box is reached through one interface: start, status, stop, resume and destroy, each verified by the provider's own listing.
applies-to:
  - "fsla_devtools/graph/boxes.py"
  - "fsla_devtools/graph/box_modal.py"
  - "fsla_devtools/graph/box_nebius.py"
  - "fsla_devtools/graph/box_sandbox.py"
  - "fsla_devtools/graph/gpu.py"
---
## What

### <a id="gpu-boxes"></a>GPU boxes

A rented GPU box is reached through one interface (`fsla_devtools.graph.boxes`, Blake, 2026-11-29): `start(image,
minutes)`, `status` (verified when the box's record by id and a successful listing agree), `stop` and `resume` (a
stopped box keeps its disk, where the provider bills it for its disk alone), `destroy` (gone by the same two reads, the
delete repeated until then), `save_image`, `cost` (actual dollars) and `reported` (the provider's own report of its spend ever), whose
cap refuses a start before anything is rented ([the spend](#budget)). Every implementation logs each call to its provider, arms a watchdog on this machine that
ends the box at its cap and is never disarmed, and reads no credential: the provider's own program does, from its own
config. Two implementations: Modal (`fsla_devtools.graph.box_modal`, below: a sandbox holding one GPU, billed by the
second) and Nebius (`fsla_devtools.graph.box_nebius`, from the rented-box sessions' tool: a preemptible H100 at the spot
price under a pricing policy's cap, stopped when preempted and never restarted after a guest power-off). A provider is
a router executor entry ([the router](router.md#the-router)), none ranked over another: which runs a step is the router's at
dispatch ([placement](placement.md#placement)), from each provider's `price()` (its source of truth where it has one) and what is left under its spend cap. A need set Modal cannot serve is the box's alone (`gpu_clock_lock`: Modal's GPUs lock no clock, and its
VM runtime takes no GPU; `gpu_counters`: its sandbox delivers no driver activity records). Every provider's entry may also name `price_dph` (its price in place of its own), `provider` and `account` (a second pool of a provider: its entry's kind its own, `nebius-b200`, its `provider` the provider it rents from, `nebius`, and its `account` the account it draws on, by default its kind; `boxes.vendor`, `boxes.account`) and `card`
(the card model its boxes hold). A Nebius entry's settings,
which the router holds to the provider's schema (`box_nebius.SETTINGS`; `samples/dev-config/box/readers/router.json`):

| setting | what it is |
|---|---|
| `key_file`, `profile` | the CLI profile's credentials file (checked by existence and mode, never read) and the profile the calls act as |
| `image`, `policy`, `project`, `subnet` | the image family the box boots from (the project's own: the prepared image), the spot pricing policy, where the box lives |
| `base_image` | the provider's public image family (`ubuntu24.04-cuda13.0` by default: its driver serves Hopper and Blackwell) a create boots from, with no family parent id, where the project lists no image of `image`; the start then prepares that box and saves it as the family's first image (`gpu.refreshed`), so a pool in a new project starts once from it |
| `spend_cap_usd`, `log` | the provider's spend ever, before tax, it may reach ([the spend](#budget): every provider's; none refuses every start) and the API log |
| `idle_secs`, `start_secs` | every provider's constants, tuned in its entry: the idle hold (a Nebius box's 122 s by default) and the seconds each kind of its start takes from the ask to its first step (`{"create": 133, "resume": 122, "rebuild": 374}` by default, a kind it names replacing the default's): the idle hold, below |
| `stopped_keep_secs` | every provider's: how long its last box stays stopped before the router ends it (21600 s): [the scaler's down](#stopped-lifetime) |
| `ssh_key` | the key root on the box takes (its `.pub` goes into cloud-init) |
| `platform`, `preset`, `disk_gib`, `max_dph`, `disk_dph`, `minutes`, `cli` | the box's shape (`gpu-h100-sxm`, `1gpu-16vcpu-200gb`, 100 GiB), its cap price ($2.50 a GPU-hour, the most a running hour is counted at; $0.02 the disk), a start's lifetime, its absolute end and the bound of one run (720 min, 12 hours: both idle guards proven on a real box, 2026-11-29 -- the minder stopping the idle box at its hold, and, the desk gone mid-session, the box powering itself off at its own; a start by hand counts its whole lifetime as its worst case, so a cap with less than $30 left names a shorter `minutes`), the CLI |
| `max_boxes` | the boxes the entry runs at once (1; Blake: "the same total time just on two boxes, that's fine"): the section below |
| `billing_contract` | the billing contract whose FOCUS export is the provider's report of its spend ever ([the spend](#budget)); none: nothing is reported, and every start is refused (Blake, 2026-12-10: "Ok") |
| `report_secs`, `report_lag_secs` | every provider's: how often the router reads its report (Nebius 3600 s) and how far behind its read the report may be (5400 s: an export lacked its last 40 to 60 minutes or more, 2026-12-10), [the spend](#budget) |

**More than one box of a provider** (`max_boxes`; Blake: GPU steps that queued for one box's card -- clock-locked timed runs
hold it whole -- may as well run on a second box, "the same total time, just on two boxes"). An entry naming `max_boxes: N` is N
executors of its kind to the router (`router.providers`): the first named by the kind (`nebius`), the others `<kind>-2`, ...
(`router.instance_name`), each its own VM, memory and logs, scheduler and worker API port (`NEBIUS_<n>`), `own_port`, tunnels
and minder, and its own platform registration and lock (`gpu._lock`), so a second box starts while the first does. They share the entry's settings and its spend cap: every box's sessions are counted in the one
spend, and every box's reservation holds the one cap: a box pool draws on its provider ACCOUNT (`boxpool.Account`, shared by every pool of that account: the spend cap, what the provider reports of the account's spend, the reservations of every pool's boxes and the live quotes on it, and the price list, read once), so two pools never hold the same dollars (`boxpool.BoxPool.price`); the pools naming one account in their entries (`account`) share it, each pool its own boxes, platforms and settings (the sample's `nebius` H100 pool and `nebius-b200` B200 pool, `samples/dev-config/box/readers/router.json`). Each platform's route is placed among all of them. No other rule is added: the placer's cost
of a cold box already weighs its start (its entry's `start_secs` of the start it would make: about 2 min resumed or created) against the queue a busy box
has (`boxpool.BoxPool.queue_wait`), so a GPU step whose wait for the busy box exceeds a box's start goes to a box that is not up and starts it
on demand (`bazel --gpu --provider <kind>-2 start`, in the router's process, for a GPU step alone), and a step whose wait is shorter queues; a
box already starting is waited for and never started again, and no more than `max_boxes` exist. A step whose only wait on a starting box is its queue behind the steps placed on that box starts no second box of its provider unless that queue is longer than a box's start (the start's own estimate): two cold boxes started together save no start (`boxpool.BoxPool.price`). Each box stops by the same idle
hold, its own minder's (`gpu.mind`: its entry's `idle_secs`, an idle box stopped, a box that ends itself seen ended and its session closed). THE BOX
AFFINITY binds a group to one executor and its box id: a group on the second box stays there, and is lost only with that
box. `bazel --gpu status` lists each box, `--provider <kind>-2` names one, `bazel --gpu boxes` and the box watch list every
box by its provider's id and name. Modal's entry takes the same key (each sandbox a box: a sandbox's start is the box's); the
count is a ceiling on boxes the router runs, never a target. A change of `max_boxes` adds or drops executors, so the router
restarts for it (a drained restart: [the router](router.md#the-router)).

**The box's worker** is [the one worker](worker.md#the-one-worker) (`gpu.worker_spec`: the container `fsla-worker` of the one
image, every GPU through CDI (`container.Spec.cdi`; A2, found on a box: a proc mount in a user namespace -- every
linux-sandbox's -- is refused while any mount covers part of the container's proc, and the toolkit's own spec, in
/var/run/cdi, carries the `disable-device-node-modification` hook, which bind-mounts a params file over
/proc/driver/nvidia/params: the spec is written there without that hook before each start of the worker; and the box's
AppArmor profile denies every write under /proc/sys but the one linux-sandbox's `-N` makes in its own network namespace,
`net/ipv4/ping_group_range` -- docker's own template rule, whose negated classes match "/", had denied it too; the
prepare runs linux-sandbox in the worker's own container shape, `gpu.SANDBOX_CHECK`, failing with the proc mounts on
stderr where it cannot), the box's root, marks and settings mounted, the box's security options; its relays to the tunnels,
`fsla-box-relay.service`, and the tunnels' ports on the box's loopback its only way out -- and, where its entry reads
BuildBuddy directly (the presence rule's last tier), its `remote` relay to `remote.buildbuddy.io:443` alone, the
container's own name for that host its loopback (`gpu.BUILDBUDDY_HOSTS`), TLS end to end; a Modal sandbox names
BuildBuddy at its addresses in its own hosts file, no resolver asked; its entrypoint's settings,
`gpu.worker_files`, written at each start: its provider's `sandbox`, every GPU, its slots). Its NativeLink config
(`gpu.worker_config`) is written from the router's contract (`router.providers`,
`router.worker_properties`: each platform's properties with the routing ones, a resource's capacity the most any of its
platforms asks, so a shared platform's `gpu_slots=1` runs four correctness actions at once and an exclusive one's
`=4` runs alone). It dials its provider's server on the router (`worker_port`) through the tunnels the front door
opens (`gpu.tunnel_argv`: ssh `-R <port>:127.0.0.1:<worker_port>`, so the box needs no port but ssh) for the worker API
and the tiers of this machine its entry reads as its CAS, the router's AC as its AC. The tunnels are `gpu.TUNNELS` ssh connections, each one TCP flow, the
worker's stores dialing all of them (`gpu.tunnel_ports`): one flow carried ~10 MB/s at Modal's 77 ms whatever the
cipher, sixteen ~18 MB/s, and the line ~50 MB/s to a near edge (2026-11-29). THEIR OPEN (`gpu.open_tunnel`) first ends every tunnel of ours still running to
the instance's worker port or its own port (`gpu.tunnels_to`: one a start that stopped short left holds the box's end of
its forward and this machine's), then starts them in waves of `gpu.TUNNEL_WAVE`, fewer than sshd's MaxStartups (it
drops connections past 10 unauthenticated ones at random), and reads why a tunnel that closes closed, by what its ssh
said (each line in the tunnels' log under its box port). One closed by sshd not answering its key exchange (a box still
booting, a MaxStartups drop), by this machine's port held or by the box's end of its forward held is opened again after a pause of
1 s doubling to 8 s (`gpu.TUNNEL_BACKOFF_SECS`) until the start's own budget is spent (its entry's `start_secs` of the
start it made), never failing the step at once; a close of any other cause is opened again `gpu.TUNNEL_TRIES` times in
all. THIS MACHINE'S PORT the first tunnel binds (`own_port`; the default router port's own ports, 50081 and up, lie in
the ephemeral range, which any connection may take as its own end) found held is looked up by its socket in any state
(`router.holder`): a tunnel's ssh of ours is ended, any other holder waited out and named where the budget ends first.
A tunnel alive `gpu.TUNNEL_SETTLE_SECS` after its start is open; a failed open closes the ones that opened. The CAS it executes from lives on the box -- a filesystem store over the tiers its entry
reads ([the reach table](router.md#the-reach-table)), seeded by the prepared image -- so a blob it already holds never crosses the
home link; what it lacks it reads from the tiers it reads, nearest first, and its outputs it writes to the tiers it
writes, its action results to the router. A step's longest run there is the box's lifetime (the
worker's `max_action_timeout_s`, its start's `minutes`), each step's own timeout enforced within it: a test's by the
worker, a device action's `action_timeout_s` by the entrypoint (`boxes.STEP_TIMEOUT`: the worker hands it the property
and its side channel, so a step past it ends as the worker's timeout), and every step's run ends before the box's end
(`boxes.DEADLINE`: the step's timeout or the box's end less 90 s, whichever comes first; [placement](placement.md#placement)). A box up (`gpu.up`: started by this machine and
its tunnel open) is a warm worker to the router's placement. Under a router of boxes alone (no BuildBuddy entry, so no default route) the workspace rc
keeps every action of Bazel's host platform here (`platforms.HOST_RESOLVED`'s
`--allowed_strategies_by_exec_platform=@@platforms//host:host=linux-sandbox,local`; Bazel's alias of the host platform
names no resolved platform, and Bazel 9.3.1 names the module's repository `platforms` in every workspace). This
machine's own platform's line is the local sandbox's (`linux-sandbox`, [above](gpu-routing.md#the-local-sandbox)), by the injected
repository's canonical name, and it binds only the tests routed to `local`: Bazel 9.3.1 filters a test's spawn by its
`test` exec group's platform -- a line for the host platform moved a local test's build actions and not its test, and one
for `local` left a test routed to a pool's platform where it was (2026-11-29). A line naming `@host_platforms//:local`,
an apparent name, matches no platform (Modal's trial of 2026-11-29 ran its remote tiers here beside one, for a cause
not yet placed).

**The prepared image** (`gpu.prepare_script`, `bazel --gpu prepare` on a running box, saved by `bazel --gpu image
FAMILY`): the provider's GPU image (its driver), the container runtime and its GPU support
(`container.Docker.install_shell`), the pinned devbox_base, THE WORKER IMAGE (the base and the worker layer, written
under `/var/lib/fsla-box-layer` -- its releases fetched on the box by their pins -- and built there, its tag in
`/etc/fsla-box/worker-image`: [the one worker](worker.md#the-one-worker)), the pinned NativeLink (installed by its release archive's digest,
`gpu.NATIVELINK_MARK`: every fork release prints the same `--version`), the worker's and its relays' units, the box's own idle guard
(`fsla-box-idle.service`, below), and what its platforms
grant: the driver's counters open to every user at boot (`gpu_counters`, `NVreg_RestrictProfilingToAdminUsers=0`) and
the clock lock (`gpu_clock_lock`) of the host agent, which runs on every box as a system service
(`/usr/local/sbin/fsla-host-agent`, `fsla-host-agent.service`, root: the quiet lock every action holds, and the clock lock
at the card's default level where its platforms grant `gpu_clock_lock`, its clock backend none else; [the host
agent](../machine/host-agent.md#the-host-agent); a Modal sandbox runs the agent's file from its setup, its clock backend none), whose offer the
box's start reads and records, so the router places a step that locks the clock there exactly when it offers it. Nothing locks the clock at
boot: a box an earlier recipe prepared has its boot guard (`fsla-box-clock.service`) and its sudoers rule for the clock
(`/etc/sudoers.d/fsla-box-clock`) removed and its clock reset. No action gets another
privilege: the worker's container holds no capability, and Bazel's linux-sandbox in it gets its user namespaces from two
profiles (`fsla_devtools.graph.box_sandbox`), never `seccomp=` or `apparmor=unconfined`: a seccomp
profile (`/etc/fsla-box/seccomp.json`: docker's default, moby/profiles `box_seccomp_default.json`, with exactly `clone`,
`mount`, `pivot_root`, `sethostname`, `setdomainname` and `umount2` allowed, each one linux-sandbox fails without) and, on a host with AppArmor, a profile `fsla-box-action` (docker's own with `userns,` and the mounts allowed)
that lifts `kernel.apparmor_restrict_unprivileged_userns` for that container alone, the host's sysctl left at 1. The
sandbox also mounts a fresh proc, which the kernel allows in a user namespace only while the container's proc is fully
visible, so docker's masks over /proc and /sys move into that profile: `systempaths=unconfined` drops the masking mounts
and `fsla-box-action` denies every masked path and every write under a read-only one (docker's own lists), in the
container and in each sandbox in it. The recipe writes the host's options (`/etc/fsla-box/security-opts`; a host
without AppArmor keeps docker's masks) and the worker container's run reads them.
`python -m fsla_devtools.graph.box_sandbox prove BAZEL` is the desk's proof under docker (needs no AppArmor, which
WSL lacks). A box holds the digest of the recipe that prepared it (`/etc/fsla-box/recipe`). THE BOX IMAGE IS A CACHED BUILD
OUTPUT (amendment 8): a start whose box booted from an image of another recipe prepares it itself (`gpu.refreshed`: the
recipe over ssh), saves its disk as the family's newest image, named by the recipe's digest
(`box_nebius.IMAGE_LABEL`), deletes the family's images but its last two (`box_nebius.prune_images`, `KEEP_IMAGES`) and
resumes the box from its own disk, prepared -- so the next start boots prepared; where the recipe fails there the start
stops before its worker, naming `bazel --gpu prepare`. An image saved after warm runs holds the box's CAS, so a box booted from it reads its environment from its
own disk.

<a id="the-warm-up"></a>**The warm-up** (`fsla_devtools.graph.warmup`, Blake, 2026-11-29: a provider warms its own cache at start). The
extracted packages a step reads -- the lock's wheels, the CUDA toolkit, the host toolchain -- are gigabytes the
provider can fetch from their origins itself, so they never cross the home link. The front door records each workspace's pinned archives (`warmup.record`, in `machine.build_cache`'s `warm/`, rewritten when
its locks change): the lock's wheels (each `pip.parse`'s requirements lock, its digests matched to URLs by the pip
facts in MODULE.bazel.lock, the most specific wheel for CPython at the parse's `python_version` on linux x86_64, as
rules_python selects it) and the archives of the fsla-devtools pins the MODULE.bazel names (the CUDA toolkit's
components by its redistributable manifest, the host toolchain's RPMs, a pinned release). A cold start (the provider
makes or resumes the box) warms the archives of every workspace recorded within `warmup.WARM_DAYS` before the worker
starts (`gpu.warm`; a start that stopped at an image this recipe has not prepared owes it to the start after
`bazel --gpu prepare`): `warm_store.py` (standard library only, `rpm_root.py` beside it) runs on the provider, fetches each
archive by its URLs, checks its digest, unpacks it and stores every file as a blob of the provider's own store that
outlives a box, at NativeLink's layout (`d2/<sha256>-<size>-0`, which the store loads at its start) -- a box's worker
CAS on its disk; Modal's Volume's CAS, from the GPU sandbox itself, whose network is open, over ssh before its worker
starts (no sandbox of its own: Blake 2026-12-03, "delete this overly complex cpu warmup"; a baked image saved
nothing measured). It is idempotent (an archive whose
marker is there and whose blobs the store holds is not fetched; a held blob is never written again), bounded (no
archive is fetched once the store holds its bound: the box's `gpu.BOX_CAS_GB`, the Volume's `cache_max_gb`, whose sweep
drops the marker of an archive it evicted a blob of) and never fails a start (a failed archive comes over the link as
before). What no lock names crosses the link as before: the workspace's own files and what it
builds, and rules_python's interpreter (its URL is in rules_python's source). Measured on the desk with a stand-in
box's worker (2026-11-29): a cold start of fsla's
sm_90a tiers read 6,563 MB from the router with an empty store and 115 MB after the warm-up (111 archives, 3,391 MB
from their origins, 6,685 MB stored): the interpreter ~83 MB, fsla's own files ~28 MB.

**No page-cache read**: the cold first action's staging is the box's disk, not its page
cache -- every input of a Bazel action is executable, so the worker links each to its blob's one executable copy
(`<cas>.exec/<digest>`, made once), one hard link a file and no directory cache ([the input
staging](worker.md#the-input-staging)), and those copies are kept across a worker's start where the blob is still in the
store at its size; where the store lacks the copies, on the 100 GiB network SSD (~60 MB/s read and write
combined, measured on a resume) the 5.7 GB environment's read and write are ~190 s, and a read of the whole CAS beside
it (16.7 GB) only shared that ceiling, for minutes after the resume.

**Modal** (`fsla_devtools.graph.box_modal`; `samples/dev-config/modal/readers/router.json`; measured 2026-11-29). Its calls go through Modal's own client, run by that
client's interpreter (`box_modal_sdk`), which reads its token from its own config. A box is a Modal Sandbox:
- **the thin image**: the pinned devbox_base by its digest, openssh-server added without upgrading any of its
  packages, the pinned NativeLink; it changes only with those pins. The action's entrypoint, the worker's launcher,
  the idle watcher and the session's end go in over ssh at start (`box_modal.setup_script`), never as an image layer.
  An action runs in the sandbox itself (the pinned devbox_base with the GPU), its network open: a feature a provider cannot give
  is declared absent, never emulated (Blake, 2026-12-03: "if we can't have a per-action sandbox, then there is no
  sandbox"), so Modal's actions hold no network namespace and the container is not cut off either; the worker reaches the router through the same tunnel, sshd on Modal's TCP tunnel;
- **the CAS the worker executes from**, its entry's reach: the sandbox's disk, its own tier `volume` (a filesystem
  store on a Modal Volume, v2: it outlives every sandbox, so a blob crosses the home link once), then the tiers of this
  machine and BuildBuddy it reads. Outputs go to the tiers it writes, results to the router. Two sandboxes may share the Volume: its names are digests, so its last-write-wins is
  harmless, and a sandbox sees only its mount's snapshot;
- **the Volume's bound** (`cache_max_gb`, 200; Modal bills a Volume above 1 TiB): at each session's end the sandbox
  stops its worker, records the last use of every Volume blob its disk holds (its mtime), evicts the least recently
  used until the Volume's CAS is under the cap, and syncs. No in-flight read loses a blob: the worker is stopped
  first, and another sandbox sees no delete until a reload, which Modal refuses while a file is open;
- **its end**: Modal ends it at the start's cap (`minutes`); it ends itself after the idle hold with no action
  (the idle hold, below: its entry's `idle_secs`, 130 s by default); it is never stopped (`bazel --gpu destroy` ends it); `gpu` `"none"` makes a sandbox of cores alone, which fills the Volume
  at a GPU's fraction of the price;
- **the money**: every running minute at Modal's own rates (`Workspace.billing.rates`; the settings' `gpu_dph`,
  `cpu_dph` a core, `mem_dph` a GiB where they do not answer), in actual dollars; its report of its spend ever is the
  workspace's cost report before its credits ([the spend](#budget)), and a start or a step past its entry's cap is refused.

| setting | what it is |
|---|---|
| `key_file` | Modal's token file (its client's config; checked by existence and mode, never read) |
| `spend_cap_usd`, `log`, `ssh_key` | the workspace's spend ever, before its credits, it may reach ([the spend](#budget)), the call log, the key root in the sandbox takes |
| `report_secs`, `report_lag_secs` | how often the router reads its report (900 s) and how far behind its read the report may be (900 s: its data lands within minutes of the hour it holds) |
| `idle_secs`, `start_secs` | its constants: the idle hold (130 s by default) and its one start's seconds, a create (`{"create": 130}`: a sandbox is never stopped, so never resumed, and saves no image) |
| `app`, `volume`, `cache_max_gb` | the Modal app the sandboxes belong to (`fsla-box`), the Volume (`fsla-box-cas`), its bound |
| `gpu`, `cpu`, `memory_gib` | the sandbox's shape (`H100!`, 4, 32) |
| `gpu_dph`, `cpu_dph`, `mem_dph` | the fallback rates ($3.95, $0.1419, $0.024 an hour), counted only where Modal's own rates do not answer |
| `minutes` | a start's lifetime, the bound of one run (15, the trial cap; Modal's sandbox maximum is 24 hours, `box_modal.MAX_MINUTES`, a longer cap refused) |
| `python` | the interpreter of Modal's own client |

<a id="budget"></a>**The spend** (`fsla_devtools.graph.spend`; Blake, 2026-12-10: "Total spend ever on that provider, and we
need to keep raising it if we want to spend more"). Each provider entry's `spend_cap_usd` is the provider's TOTAL SPEND
EVER it may reach, raised by hand to spend more; no dollar cap of a run or of a month exists (Blake, 2026-12-10: "Ok"):
a box's lifetime, `minutes` (its watchdog, its `shutdown -h`, Modal's timeout, the end every step on it is killed
before), bounds one run. A start (`spend.refuse`), and a step the placer would place on a box, is refused where
`reported + unreported + held + worst > cap`, all in dollars the provider actually charges (Blake, 2026-12-02: "The
budget should be actual dollars"):
- **reported** is the provider's own report of its spend ever (`reported`), read off the dispatch path every entry's
  `report_secs` by its box pool's controller (`boxctl.Controller.report`, a thread of its own; one controller a pool, `boxpool.BoxPool.controller`) and kept in the router's
  memory: Nebius's contract export (`billing v1alpha1 one-time-export`, FOCUS 1.2) from the contract's first month
  (`box_nebius.BILLING_FROM`) to this one, the project's rows BEFORE TAX -- the export is the account's, made and downloaded once for every pool of the contract (`box_nebius.EXPORT_SHARE_SECS`: a pool reading while one is made waits for it and sums its project's rows of the same file), a project it holds no row of has spent 0 where the export has rows, and an export of no rows, or one not made or not read, reads nothing -- and an account's spend each project its pools use counted once (`spend.spent`: each pool's report, by its `report_scope`, and every pool's sessions) (Blake, 2026-12-10: "Before tax"; the monthly
  tax is no row of the project), as of the latest end among them; Modal's cost report of the workspace
  (`Workspace.billing.report`, every object's rows) BEFORE ITS CREDITS (Blake, 2026-12-10: "Ok"), daily from a year back
  -- the farthest Modal reports -- to today, then hourly to the last whole hour. THE HISTORY BEFORE THE CURRENT MONTH IS
  READ ONCE AND KEPT (`box_modal.SpendBook`: its whole days' dollars through the first of this month, in the router's
  memory and in a file beside the provider's API log, so a restart of the router reads no year again; a day older than a
  year, which Modal stops reporting, stays counted, so the spend ever only grows), and each later read asks Modal for
  this month's days and today's hours alone: two calls, where a cold read is fourteen. Modal documents no limit on its
  billing report; a refusal by one (`ResourceExhaustedError`) was met on the thirteen unpaced calls of the first
  design's read. So each call is `box_modal.REPORT_PAUSE_SECS` (6 s) after the one before, and a refusal ends the read
  at that call: the windows read before it stay kept, the report counts as failed, and no call is made for
  `box_modal.BACKOFF_SECS` (30 minutes, doubled at each refusal in a row to 4 hours, kept in the same file so a restart
  does not ask sooner), the report's reason saying when the next read is. A report that fails after one that answered
  leaves the one that answered. Each read is a row of the database's `spend_reports` with when it was read, so the
  spend is counted with no router running: `bazel --gpu status`, where no router answers, prints each pool's from the
  last reads and the sessions (`gpu.spend_status`).
- **unreported** is what the router's SESSION LOG (the `sessions` table of the router's database, `router/router.db`,
  `spend.SessionLog`; Blake's amendment of 2026-12-10: a row a session, opened once and closed once, the poll's fixes
  rows of `session_fixes` with why) counts that the report may not hold yet: each session's dollars an hour over its overlap with the time
  since the report's read less the entry's `report_lag_secs` (or since the report's own end, where earlier). The overlap
  may count a span the report already holds, at most `report_lag_secs` at a box's rate (about $4 for a Nebius box):
  the safe side (Blake, 2026-12-10: "Ok").
- **held** is each of the account's boxes' RESERVATION (Blake, 2026-12-15: "Per box reservation is fine ... how does it
  account for like locks"; then "Ok"): the worst case of the steps placed on it and not ended ([the money's
  holds](placement.md#holds)) and of the admitted plans' steps laid on it ([the whole plan](scheduler.md#the-whole-plan)),
  each run to its full timeout and laid on its slots by its queue, the latest end of every order at its price, plus a
  start where none is warm ([a box's reservation](placement.md#reservation)) -- and every live quote, never the asking
  step's own, and
  **worst** this start's (a start by hand's: its whole lifetime at the price; a start on demand's: its start, the step
  and the idle hold after it, `gpu.worst_minutes`) or this step's: the increase it makes to its box's reservation.
What is left under the cap less what is held is ONE COMPUTATION (`spend.room`): the placer's refusal of a step and
`bazel --gpu status`, run in the router's process (`boxpool.summary`), name the same dollars in the same words -- "$X
left under its spend cap ($S spent of its $C cap, $H held by placed steps: ...)" (2026-12-15: status said $9.68 left
where the placer refused with $0.20 left, $9.58 held, which status did not count).
An entry with no cap, or whose report was never read or never answered -- a Nebius entry naming no `billing_contract`
among them (Blake, 2026-12-10: "Ok") -- refuses every start.

THE SESSION LOG is append-only and the router's process its one writer: an `open` line `{provider, instance, box, name,
kind, start, dph, dph_source}` when a box reads RUNNING, where its billing begins (`running`, at the provider's price
of a running hour as `price` last read it for the pool, whichever session or poll opens it (`spend.PRICES`, `spend.rates`), its cap prices only where none was ever read), or is stopped (`stopped`, at its disk's hour: a Nebius
box), and a `close` line `{box, end, why}` at our stop, our destroy and the box gone. At each poll the log is held to
the listing (`SessionLog.hold`): a session open for a box the listing lacks, which the provider's status read confirms
gone, is closed; one whose box lists in the other state is closed and the other opened; a box of this router the
listing has with no open session gets one opened now. Each fix is a line with `corrected` (why) and a line in the
router's log, and `bazel --gpu boxes` prints the day's: never silent, and wrong by one poll at most. Its one reader is
the unreported count; at the router's boot it is compacted to the sessions open or ended within a week
(`spend.KEEP_SECS`). `bazel --gpu status` says each provider's spend: its report and as of when, the sessions since,
its cap and what is left.

**The idle hold** and **a start's time** are the provider's CONSTANTS, part of its configuration (Blake, 2026-12-10:
"any constants of the provider is part of its configuration we need to tune properly"; "why measure things"): nothing
is sampled. The hold is the entry's `idle_secs` (`boxes.hold`), its provider's default where it names none -- the start
the hold avoids, as measured on 2026-12-10 under the worker of NativeLink's release 9baf1eaabe3e, each the median of the
last five of its kind (`box_nebius.IDLE_SECS`, a resume's 122 s, since an idle box is stopped; `box_modal.IDLE_SECS`, a
sandbox's on the warm Volume, 130 s) -- and no hold passes what is left of the box's lifetime (its start's `minutes`) or
of the money (what is left under the provider's spend cap, at its price of a running second: `gpu.hold_bound`). The minder stops a box that does not end itself -- its disk kept -- once no action is in
flight and none began for the hold (the last action's start, marked on the box under `/run/fsla-box`, `boxes.MARKS`) -- a
step the router placed on the box and that has not begun there yet (its inputs'
survey, its scheduler's queue) is in flight, for `boxlog.PLACED_SECS` after its place (a box stopped 25 s after a
step was placed on it sent the step to a second, new box and a cold staging); a Modal sandbox is given its hold at its
start and ends itself at it.
NO BOX IS ENDED BY ITS HOLD WHILE A LIVING COMMAND THAT USED IT HAS PLANNED GPU STEPS STILL TO RUN that this box can
serve ([the machine scheduler](scheduler.md#the-machine-scheduler), `boxlog.PlanBook.pending`): its minder keeps it while what is
left of its life and money covers one more hold, the box's own guard -- a sandbox's too -- a lease one hold past its
idle time, renewed by the minder; once none is left to run, or the command ends, the keep ends at once and the hold
after the box's last step is the one asked, as above.
**What the placer prices a start at** (Blake, 2026-12-13: "With proper state management I'm ok to bring back tracking
cold start times as long as it's done reliably and correctly"): the pool's own starts of the kind it would make, the
median of the last five complete rows of the router's database's `cold_starts` of that kind under the present worker
release (the NativeLink release pinned and the digest of the recipe that prepares the pool's box image, so a new recipe starts a new population: `boxpool.cold_release`; `boxpool.COLD_LAST`; the wait from the ask to the first step's own worker start, the billed part from the box
RUNNING to it; `boxpool.cold_load`, the refresh thread's, a placement reading memory), and under three such rows
(`boxpool.COLD_MIN`) its entry's `start_secs` of that kind (`boxes.start_secs`, `boxpool.BoxPool.start_estimate`). A
row is a start (`gpu.start`: its pool, instance, box, kind, the NativeLink release pinned, asked, billing began, worker
ready, outcome), its first step filled by the pool when a step of its unit ends with the fork's `worker_start_at`; a
start that failed, was preempted or whose box stopped or ended before a step keeps no first step and is never priced,
and the poll writes no row. The kinds of start -- a resume of a stopped box (`resume`), a create
(`create`), and a create or resume that REBUILDS the image first (`rebuild`: `gpu.refreshed` re-prepares and saves it),
each its provider's default where the entry names none (`box_nebius.START_SECS`: a create 133 s, a resume 122 s, a
rebuild 374 s; `box_modal.START_SECS`: a sandbox's create 130 s; measured on 2026-12-10 as the idle hold's defaults
were). The rebuild is priced where the placer's choice would trigger it (`gpu.rebuild_owed`): the recipe now
(`recipe_digest_of` the platforms' grants) is not the one recorded for what the start boots -- a stopped box's own
(its `fsla-recipe` label, in the router's memory where a start or `prepare` prepared it), else the newest saved image's
(`gpu.note_image`, kept in the router's memory where an image is saved: a router's boot knows none). Unknown is not priced.

<a id="a-commands-idle-hold"></a>A COMMAND MAY NAME ITS OWN HOLD: the front door's `--gpu_idle_hold_min=<minutes>` (0: none) reaches
the router as a header of each of the command's actions (`x-fsla-idle-hold`, in seconds), and a box those steps ran on is held that long after its last
one in place of the default, then ended by the router; no recipe starts or destroys a box by hand.

**The box's own idle guard** (`boxes.IDLE_GUARD`, `fsla-box-idle`: a unit of the prepared image from every boot, and
the sandbox's watcher): the minder and the watchdog run on this machine, and a desk asleep, rebooted or shut down runs
neither, so the box ends itself once no action is in flight and none began for its idle hold plus two minutes
(`boxes.IDLE_MARGIN_SECS`) -- a box powers itself off (stopped, its disk kept; the next start resumes it), a sandbox
ends its session and stops -- the hold written to the box at its start and at each change (`/etc/fsla-box/idle-hold`);
a hold absent or not a number ends nothing, and the box's own `shutdown -h` at its start's cap is its absolute end.
Proven on real boxes (2026-11-29): a Nebius H100 cut off from
the desk mid-session (its minder and tunnels killed) powered itself off at its hold of 320 s and the margin after its
last action, the guest's own power-off and the provider's STOPPING then 4 minutes more; a Modal sandbox ended itself
at its hold of 94 s and the margin. `bazel --gpu prepare` starts the guard on the box it prepares, not only from its
next boot. Modal offers
neither `gpu_clock_lock` nor `gpu_counters` (`withholds`: its gVisor sandbox delivers no driver activity records): a Modal entry
serving a platform that grants either is refused.

**The lifetime** (`fsla_devtools.graph.gpu`, one box a provider entry, the router's first unless `--provider KIND`
names one; the router's placement starts a box on demand, `start --for-secs`):

```bash
bazel --gpu [--provider KIND] start [--command ID] [--pid N] [--idle-hold S] [--minutes N] [--for-secs S]   # rent (or resume) the box, reach it, open the tunnel, start its worker
bazel --gpu boxes [--json]        # the boxes the router's log says are up, their state and idle time
bazel --gpu status                # the box by its provider's two reads, the tunnel, the worker, the spend
bazel --gpu prepare               # run the prepared image's recipe on the running box
bazel --gpu image FAMILY          # stop the box and save its disk as an image of FAMILY
bazel --gpu stop                  # close the tunnel, stop the box (its disk kept); `start` resumes it
bazel --gpu destroy               # end its session, close the tunnel, destroy the box and its disk
bazel --gpu ssh COMMAND           # a command on the box as root
bazel --gpu price                 # the provider's price: its source of truth's, else its estimate
```

A start is refused when its worst case passes what is left under its provider's spend cap ([the spend](#budget)): a
start by hand's is its whole lifetime at the price; a start on demand's (`--for-secs`, one step's timeout) its start (its
entry's `start_secs` of its kind), the step and the idle hold after it (`gpu.worst_minutes`), never past the cap. <a id="no-task-owns-a-box"></a>NO TASK OR AGENT OWNS A BOX (Blake,
2026-12-01: the router knows Bazel, not our tasks; boxes are the router's resource, shared as it decides): a box is named
for its provider, its start time, the id of the command that started it and, past its provider's first box, its instance's
number (`fsla-box-<provider>-<time>-<command>[-<n>]`, `boxes.box_name`: two boxes of one command started in one second
never share a name, a create adopts no VM it did not make, and a VM found by its name is taken only where no other state of
the router names it; `hand` for a start by hand, `--command ID --pid N` as the placer passes them; `router` where the step carried no
command id), and the router's log is its record. <a id="box-labels"></a>EACH BOX CARRIES ITS LABELS ON ITS PROVIDER (Blake,
2026-12-10: "anything that is related to life state is live queried"; `boxes.labels`: a Nebius VM's labels, a Modal
sandbox's tags), set at its create and added to where they change, so the provider's own listing (`listing`, which
returns them with the box's creation) says whose box it is: `fsla-router` (the router's id, a digest of its state
directory: `router.ident`), `fsla-instance` (the executor's instance, `nebius-2`), `fsla-command`, `fsla-end` (its end,
epoch seconds: its creation plus its start's `minutes`), `fsla-recipe` (the recipe that prepared it, written after a
`prepare`, an image saved from it or a start that rebuilt its image) and `fsla-last-used` (epoch seconds, written at
each stop of ours, `gpu.stop`; Blake, 2026-12-10: "Ok"). A label the provider refuses fails nothing and is said
(`gpu.label`). The
front door sends each build, test and run command's id, process and workspace to the router (`x-fsla-command`, `x-fsla-pid`,
`x-fsla-workspace` headers); it prints on the command's own output each box started on demand for its steps (provider, the step, what sent
it there: `gpu_counters`, `gpu_clock_lock`, ... else a GPU, and the box's name), reading the placer's `start` records by
the command's id. THE BOX LOG is the journal of the router's database (`router/router.db` in the router's state
directory, WAL mode; graph/boxlog.py, graph/routerdb.py; Blake, 2026-12-13: "Let's just move them all now"), a row a
record in its table -- `placements`, `plans`, `groups` the router's, `box_events` the box pools' -- each its time, its
kind, the columns its readers select by and the whole record: the placer's records written by its journal thread, never
on a request, and each process that rents a box (the start, its minder, a stop, the poll) writing a box event in one
statement under the database's short busy timeout; rows past 14 days (`routerdb.JOURNAL_KEEP_SECS`) are pruned, and the
`placements.jsonl` files of before are read in once and renamed `.imported`. It holds each action placed (`place`: step digest, `program` its mnemonic, `needs`, the `box` provider and `chosen` executor, the
`command` and `pid` that asked, the time, the idle hold it asked; `done` ends it) and each box's lifecycle (`box` lines:
`start`, `ready`, `idle` since and its hold, `busy`, `hold`, `held` with the commands its planned GPU steps keep it for
(none once the keep ends),
`stop`, `end` with the session's minutes and dollars: `box_events`), and each command's plan (`schedule`, `settle`, `plan_end`: [the
machine scheduler](scheduler.md#the-machine-scheduler)).
`bazel --gpu boxes [--json]` prints the boxes the log says are up now, each with its state (`starting`, `busy`, `idle`,
`stopped`), idle time and the commands it is kept for, and flags one idle past its hold (its minder gone: its hold, the guard's 120 s margin, the guard's
30 s poll and the minder's 15 s, `boxlog.SLACK_SECS`); the machine's box watch reads it.
<a id="the-router-polls"></a>THE ROUTER READS ITS BOXES LIVE FROM ITS PROVIDERS (Blake, 2026-12-01; 2026-12-10: "anything that is
related to life state is live queried, potentially with in memory cache"; `boxctl.Controller`, one a box pool, in the placer's process,
the router's long-lived one): each provider's listing is read every 60 s (`boxctl.POLL_SECS`: one API call, no money;
the minute a box can run unlogged is under the 195 s at which a box is called abandoned) and kept in memory, a listing
that did not answer kept as none, never read as empty. A box is THIS ROUTER'S where its provider lists it labelled with
the router's id, and the instance its `fsla-instance` label names: a box the provider does not list is no box, and a
listed box without the label is never touched, only flagged. Each read reconciles the log with the listing
(`boxctl.reconcile`): a box the log has up that the listing lacks and the provider's own status read confirms gone is
recorded `end` (`by` `poll`; where the router's memory names it, `gpu.settle_gone` closes its session, else its dollars
are the provider's rate over its minutes, `estimated`: the providers bill by the hour for the whole app or project, never
by the box); a box the provider lists that the log never knew, seen in two polls running, is recorded as a `start` with
`found` and flagged by `bazel --gpu boxes`; a box the log has up that the listing has STOPPED (its own guard powered it
off) is recorded `stop` (`by` `poll`), so it never shows idle past its hold. A START FINDS ITS BOX BY ITS LABELS (`gpu.listed_box`): a box the router's
memory names that its provider no longer lists, which the provider's status read confirms gone, has its session closed and is dropped, and
with none in memory the listed box of this router labelled with the instance is the one resumed or reached.
<a id="the-routers-memory"></a>THE ROUTER HOLDS ITS BOXES IN MEMORY, NEVER A FILE (Blake (2026-12-10): "anything that is related to life state is live queried, potentially with in memory cache"; "why do we even need to track and state locally".): the box controller
(`boxctl`, in the placer's process) holds each instance's box as its last action left it (`boxctl.MEMORY`: its id, its
address, its tunnels, what its host agent offers), and EVERY ACTION ON A BOX RUNS IN THAT PROCESS (`boxctl.run_op`), a
thread whose output is the instance's log (`router/box-<instance>.log`): a start on demand, and `bazel --gpu
start|status|stop|destroy|image|prepare` by hand, which asks the placer's socket (`box_run`) and prints that log until the
action ends (`box_op`, `gpu.ROUTED`), its exit the action's; `bazel --gpu ssh` asks the box's address (`box_state`). The
front door makes sure the router runs before any of them. Each running box's minder is a thread of the same process
(`boxctl.arm_minder`). One instance's actions hold its lock (`boxctl.Memory.lock`), so two never interleave. AT ITS BOOT
(`boxctl.Controller.boot`) the controller removes the box states an older router kept as files (`gpu/*.json` in its state
directory), saying each, takes every listed box of this router into memory, and ADOPTS a running one: the tunnels an
earlier process of this router left (`gpu.stray_tunnels`: the ssh tunnels to the instance's worker port or its own
port, which are this router's) are ended and a start reaches the box again -- its tunnels, its worker, its agent's offer and its minder.
A COMMAND'S OWN IDLE HOLD: `--gpu_idle_hold_min=<minutes>` on a build or test command (0: none) is how long a box its steps ran
on stays after its last step, carried as the `x-fsla-idle-hold` header, in seconds (no part of any action's key) and logged on the
`place` line. The box keeps the longest hold any command asked within the last hour (its box pool's memory, `boxlog.PlanBook`, told by the router's events), else the default
hold, never past the box's lifetime or the money left; a hold of 0 is 30 s (`ZERO_HOLD_SECS`: the settle between
a command's steps) and waits for an action that began after the ask. The minder (and a Modal sandbox, given its hold at
its start by `--idle-hold`, in seconds) ends the box itself, so no recipe starts or destroys one by hand.
The old spelling `--gpu_idle_hold` is refused, naming the new one. THE FRONT DOOR SAYS WHAT IT UNDERSTOOD on the command's stderr before
the build's output (`placement.understood`): the hold in minutes and seconds;
and, for a provider its steps were placed on, the hold the minder logs in force (`placement.hold_in_force`, the `Announcer`), with
why it differs from the ask: cut by the box's lifetime or the money left, or a longer hold another command asked within the hour.
The provider's watchdog deletes the box
at the cap, and the box holds its own `shutdown -h` at the same cap. The router's memory names each instance's box, so
a second start takes the same box, never a second one; a box its own guard stopped is resumed. A BOX IS ITS ROUTER'S:
the router's state directory is what makes a router one (its lock, its placer, its desk, and the id its boxes are
labelled with, `router.ident`), so a session's private router (a dev config and build cache of its own) and the
machine's never see each other's boxes, and neither refuses the other's starts.

### <a id="preemption"></a>Preemption

A SPOT PREEMPTION IS NORMAL, NOT A FAULT (Blake, 2026-12-02: "Spot boxes stay, made resumable"). A preemption is told from a
fault by the provider's own record: the box ran (STARTING or RUNNING read) and reads STOPPED by two reads with no stop of ours, or the
provider's CLI says it preempted the start (Nebius's `instance was preempted`, exit 62). Any other STOPPED, an ERROR, or a refusal that
is no capacity is a fault. A start that meets a preemption (`boxes.Preempted`) keeps the box's state `stopped` (its disk kept, no
destroy), holds no hold, and retries at once, up to `gpu.PREEMPT_RETRIES` times: it resumes the box, or, where the resume is refused for
capacity, starts a new box and ends the old one. A start still preempted past its retries exits `boxes.PREEMPTED_EXIT` (75), and the
placer records no fault for it (the provider stays healthy; the step's retry places a start again); the `FAULT_SECS` hold (600 s) stays
for real faults. No preemption rate is priced into the router's cost.

## Why

Blake (2026-12-10), after a box's state file outlived its box: "I feel like much cleaner is anything that is related to
life state is live queried, potentially with in memory cache, and any constants of the provider is part of its
configuration we need to tune properly"; and "why measure things"; asked whether a `fsla-last-used` label is written at
each of the router's stops: "Ok". The idle hold and a start's seconds are each provider's configured constants, and a
box's labels are its provider's record of whose box it is. Blake (2026-12-10): "How can spare rule only count existing
boxes, and why do we even need to track and state locally": the spare rule ranks the boxes the provider lists.

Blake (2026-12-10), on the money: the cap is "Total spend ever on that provider, and we need to keep raising it if we
want to spend more"; Nebius counted "Before tax"; Modal's report before its credits as its spend, "Ok"; no dollar cap of
a run or a month, a box's lifetime the bound of one run, "Ok"; a Nebius entry with no billing contract refuses starts,
"Ok"; the bounded overcount of the report's lag, "Ok". The spend is the provider's own report and the router's session
log, never a book of its own.

Blake (2026-12-10), on three fixes to the router after two boxes of one command shared a name and one VM, Modal's start was priced at its declared 94 s against 127 s measured, and a second box started to save 14.9 s of queue: "Your your fixes seem fine".

Blake (2026-12-01): "Why do we have to manually kill the box, why can't we like tell the router the box timeout or
something and override the default per command".

THE UPLOAD PATH (2026-12-02: outputs a GPU action uploaded failed, `KeepAliveTimedOut` in the worker's
`GrpcStore::write`, the router's bytestream write ending "broken pipe"): a worker's output crosses its relays and one ssh
tunnel's TCP flow into the router's worker-API server. A box run measured that flow at 0.30-0.36 MB/s at a 175 ms
round trip, the WAN flow's own limit (~60 KB in flight) whatever the HTTP/2 window; an 8 MiB stream and 32 MiB
connection windows only let the worker queue ~7 MB in the relays and ssh buffers ahead of its own ping, which then waited
~20 s, the worker's client timeout, and a healthy upload died while the router answered in under 0.25 s. So the server's
windows are 2 MiB a stream and 2 MiB a connection, the queue a ping waits behind (`router.ping_wait_secs`, 7 s at the
measured rate), with pings of 15 s and a 120 s timeout (`router.upload_listener`); the worker's own client pings every
30 s with a 60 s timeout on each endpoint (`gpu.WORKER_PING_SECS`, `gpu.WORKER_PING_TIMEOUT_SECS`); the tunnels' ssh has
a two-minute `ServerAlive` budget (`gpu.TUNNEL_OPTIONS`). A blob is one stream of one flow, counted at `router.UPLOAD_MB_S`
= 2.5 MB/s (0.3 MB/s under CUBIC; the box sends with BBR and fq, `gpu.net_step`): the largest output an action uploads in its time is `router.largest_upload_mb` (600 s, the worker's upload
limit: 1500 MB).

### <a id="stopped-lifetime"></a>The scaler's down

A box's lifetime is the router's alone (Blake, 2026-12-03). Scale-up is `max_boxes` (another box where steps
wait on a busy one longer than a box starts). Scale-down has no timer. THE SPARE RULE (`boxctl.Controller.ranked`, Blake
2026-12-10: "How can spare rule only count existing boxes"), for each provider: the boxes of this router its listing
names, ranked by their last use -- a box up is in use now; else the placer's memory of its instance's last step's end
or its `fsla-last-used` label (written at each of our stops), the later; a tie to the newer-created, so the box holding
the freshest copies of the staged inputs is the one kept (Blake, 2026-12-03). The first is KEPT; every other is EXTRA
(`boxctl.Controller.extra`, which the minder asks in its own process, `gpu.extra`): when a box's idle
hold ends (the minder's check) it is DESTROYED if it is extra and STOPPED if it is kept (a listing that names no box of this
router for it stops its box, the safe side). The provider's last box is therefore never destroyed for being idle: it stops (a
running box lives to its lifetime, `minutes`, 12 hours, and is retired as ever), and the next demand resumes it or creates
from the image. A box already stopped and extra (a spare left by a burst) is destroyed at the router's next read
(`boxctl.Controller.expired`, every 60 s). The kept box, once STOPPED longer than `stopped_keep_secs` (21600 s, 6
hours), is ended too, by the same destroy; a running box is never
ended by it and lives to its lifetime cap. A START NEVER RESUMES A STOPPED BOX WHOSE LIFETIME CANNOT HOLD IT (`gpu.spent`: what is
left of its making's `minutes` is less than the step the start is for and the end's margin -- a box left stopped past its end
while no router ran to end it): every step on it would be killed at its end, so the start makes a new box and ends the old one
once the new one runs, as it does a resume refused for capacity. A NEW VM THAT NEVER RUNS IS ENDED BY THE START THAT MADE IT
(`box_nebius.Nebius.start`): a create whose VM stays STOPPED or in error past its wait fails the start, and the router's memory names no
VM yet, so the start destroys it (its VM and boot disk) before it fails, and says so -- the poll ends no box it holds no
record of, so a VM left there would sit unowned (one did, 2026-12-04, for days). The number: a stopped Nebius VM bills its 100 GiB disk, $0.02 an hour; a new VM
in place of a resume costs about 3 minutes of a running hour ($2.50 at the cap) for its create-to-worker time and its cold
first action, about $0.12 and the wait, so the disk costs as much as one create's extra after 6 hours. Stopped since its
`stop` event in the box log, else (its guard powered it off; an image saved from it) since the controller first saw it so.
Its destroy is `gpu.destroy` with `expired` and the box as listed (`found`): under the box's lock, only while two reads of the provider still say STOPPED (a start that resumed it meanwhile
wins); it closes the session, writes the `end` (`destroyed_for`) (`by` `stopped_expiry`), and leaves the box's image, a
family's resource of its own, untouched; a box the router's memory does not name is destroyed by its listed
record, the memory left as it is. `bazel --gpu boxes` shows how long a
stopped box has been stopped.
