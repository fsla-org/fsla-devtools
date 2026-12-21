---
id: router/worker
spec: One image and one long-lived hardened container a worker run every action on every provider, each action holding the locks its declared needs name.
applies-to:
  - "fsla_devtools/graph/worker.py"
  - "fsla_devtools/graph/worker_program.py"
  - "fsla_devtools/graph/container.py"
---
## What

### <a id="the-one-worker"></a>The one worker

ONE SHAPE ON EVERY PROVIDER (Blake, 2026-11-29; `fsla_devtools.graph.worker`): ONE IMAGE -- the pinned action
environment (`pins/devbox_base_pin.json`, by its digest) and a thin layer in its own folder, `/opt/fsla-worker`: the
pinned NativeLink, the pinned Bazel's linux-sandbox (`pins/linux_sandbox_pin.json`, the release binary's own member by
its digest), the host agent's file, the worker's launcher (`fsla-worker`, `fsla_devtools.graph.worker_program`) and
every action's entrypoint (`fsla-action`, with `fsla-group` and `fsla-deadline`) -- and ONE LONG-LIVED CONTAINER A
WORKER: the desk's one worker, all its cores, one memory part and every card ([the desk's worker](router.md#the-desk-worker)), a box's
([GPU boxes](gpu-boxes.md#gpu-boxes): a systemd unit runs its container), Modal's sandbox (the sandbox is the container; the layer
written in at setup, its releases in the sandbox's image). An action's key names the action environment's digest alone
(its `container-image` property): the layer is the worker's, never the action's. The image is built where it is not
(`worker.ensure_image`, `fsla-worker:<the layer's digest>`, the digest the base's, the releases' pins' and the files'),
through THE CONTAINER RUNTIME (`fsla_devtools.graph.container`; `router.container_runtime`, `"docker"`, its one
implementation; nothing else names a runtime's commands).

THE CONTAINER IS ALWAYS HARDENED (amendment 2): its root filesystem read-only (a tmpfs at `/tmp` and `/run`), no
network but its loopback -- the router is its only way out, through RELAYS: a folder of unix sockets mounted from the
machine, one a port it dials (the router's worker API and CAS, a box's tunnels) or serves (its own disk, its health),
carried by `fsla-worker run` in the container and `fsla-worker host` beside it -- its own resource limit, the seccomp
profile that lets linux-sandbox make its namespaces (`fsla_devtools.graph.box_sandbox`, no capability added), and the
image's own user. EVERY ACTION (`worker.ACTION`) gets a fresh HOME and TMPDIR inside its own directory, runs in a process
group of its own, killed whole at its end, under its step's timeout and a box's end, holding EVERY LOCK ITS DECLARED
NEEDS NAME ([the machine's locks](../machine/config-and-locks.md#the-dev-config-and-the-machines-locks): the quiet lock, shared or under `host_quiet`
exclusive; on a GPU worker its card's GPU lock -- on the desk's worker, which holds every card, a GPU action's card
is one that serves its needs, the first whose lock grants it, and it runs pinned to that card while an action needing
no GPU holds and sees none; the clock lock under `gpu_clock_lock`; first of all, on a desk worker,
its memory need -- its `EstimatedMemory`, else its slot's share -- of the worker's one part of the machine's memory budget
(its container's limit, [the build's limit](../../guides/build-limit.md#the-builds-limit)), held from the host agent
(`memory_lock`) so a step that does not fit beside the others waits for them; a need it can never grant -- more memory
than the worker's whole part among them -- refused at once, a routing bug) -- on the desk, a box and Modal alike, the agent's directory mounted at its own path -- inside
linux-sandbox with EXACTLY THE
FEATURES ITS PROVIDER'S ENTRY NAMES (amendment 6, `sandbox`): `filesystem`, linux-sandbox's mount namespace (the
action's directory, which holds its declared inputs, the image's `/bin`, `/usr`, `/lib`, `/lib64` and user database,
the agent's directory, a GPU worker's device nodes; nothing else of the container), and `network`, its own network
namespace; `[]`, the hardened container alone. The desk and a box run both; Modal `[]` -- under its gVisor runtime
neither holds (the live proof of 2026-11-29: an action wrote `/usr`, linux-sandbox's read-only binds not holding and the
sandbox's root not read-only; its own network namespace mounts a sysfs gVisor refuses), so its actions run
in the hardened sandbox alone, its firewall holding it to the router and BuildBuddy. A provider's entry names only the
features its actions hold (`sandbox_holds`; an entry naming another is refused): a declared feature is a guarantee. Measured on the desk (2026-11-29, WSL, Docker Desktop): an action
under linux-sandbox in a warm worker container starts in 9-19 ms, against 0.45-0.7 s for a container an action.

**The desk worker's work directory is emptied when the worker starts** (`worker_program.clear_work`, before NativeLink
runs): a folder a killed or crashed action left is never collected otherwise, and piled up. Its store is bounded by
`router.router.desk.work_gb` and evicts least recently used first ([where the caches live](../machine/disk.md#the-cache-tiers)).
`work_gb` bounds the whole folder, the store and its executable copies (`<cas>.exec`, [the input
staging](#the-input-staging)): see there.

### <a id="the-image-prune"></a>The image prune

**The worker images of older layers are pruned** (`worker.prune_images`, `container.Docker.prune_shell`): each layer is a new image
(`fsla-worker:<16 hex digits of the layer's digest>`) and none is otherwise removed. Where a worker has started -- the desk's, after
its container runs the current image (`router.DeskWorkers.start`), so its image is in use -- and in a box's recipe after its image is
built (`gpu.prepare_script`), the images of THIS family alone (`worker.IMAGE_FAMILY`, the repository `fsla-worker` with a tag of
exactly 16 hex digits; never a name pattern that reaches another project's images) other than the current one and the one built
before it (by creation time) are removed with the runtime's own `rmi`, the one shell text on the desk and on a box. Never forced:
an image a container, running or stopped, still uses is left and said (`kept <tag>: a container still uses it`). A runtime's
failure is said (`not removed <tag>: why`, `not pruned: why`) and never fails the start. `python -m fsla_devtools.graph.worker
prune --dry-run` prints what would go and removes nothing; without `--dry-run` it prunes.

### <a id="the-input-staging"></a>The input staging

**No worker caches its input directories** (Blake, 2026-12-09): no worker config the router writes, the desk's
(`router.desk_worker_config`) nor a box's (`gpu.worker_config`), carries NativeLink's `directory_cache`, so the worker
lays out each action's inputs by one hard link a file from its store -- an executable input from the blob's one
executable copy (`<cas>.exec/<digest>`, made once and kept across a worker's start), any other from the store's file
-- and fetches into the store only what it lacks. Measured on the desk (2026-12-09, WSL2 ext4, a private router, one
action at a time over a warm store, the worker's `setupTime` from Bazel's execution log), over a tree of `fsla_env.venv`'s
shape (its 22,047 paths and 1,802 folders, each file small and distinct but the 59 `INSTALLER`s, nine folders below the
action's root like a kernel's oracle test): the cache with subtrees and 270 entries, the first action 36.6 s and the
six after it 25.0 to 37.4 s (median 32.4); with 20,000 entries 53.5 s, then 25.1 to 45.9 s; caching whole input roots
only, 8.2 s, then 6.4 to 7.6 s; NO CACHE, 1.0 s, then 1.1 to 1.9 s (median 1.3), about 25 times faster. Without torch's
9,529 headers (12,518 files) no cache took 0.7 s, then 0.7 to 0.9 s. fsla's real tree (24,706 files, 6.6 GB) under the
270-entry cache took 34.0 to 71.1 s an action (median 40.6). The cache was slower because every new action built an
entry for each folder from its input root down to the shared environment -- nine for an oracle test, none ever reused --
each a hard-link pass over the whole tree, before the pass into the action's own folder.

**The executable copies count within the disk's bound.** An executable copy is as large as its blob, so a worker's disk bound
(`router.router.desk.work_gb` on the desk, `gpu.BOX_CAS_GB` on a box) holds the store AND its copies: the store's own
`eviction_policy.max_bytes` is half of it (`worker.store_bytes`), so the store and the copies of the blobs in it never
exceed the bound. The copy of a blob the store evicted is deleted (`worker_program.prune_exec`: where a copy's `<sha256>-<size>`
names no blob of `<cas>/d2`), before NativeLink starts and every five minutes while it runs, never one made within the last
ten minutes; an action's tree that links the copy keeps its bytes until it ends.

<a id="the-link-bound"></a>**A blob's links are its copies in the trees of the actions in flight.** ext4 gives one file at
most 65,000 names; every name of a blob is its store file or executable copy and one link a copy in each running action's
tree, removed when the action ends. rules_python's `INSTALLER` (53 bytes, `https://github.com/bazel-contrib/rules_python#pipstar`),
in every wheel's `.dist-info`, is 59 copies in an fsla device test's tree, so a worker of N slots holds at most 59 N + 1
names of it. Under the cache (2026-12-09) each action left nine kept entries of all 59 -- 531 names an action -- and a
box's worker failed every action with `Too many links (os error 31)` after its 96th GPU step, at 64,954 names.

A worker started with no cache configured never opens `<state>/directory_cache` (the fork builds the cache only from a
configured `directory_cache`), so a cache an earlier worker left there would stay on its disk, its hard links keeping evicted blobs' bytes. A worker whose config names no `directory_cache` therefore deletes that folder when it starts (`worker_program.clear_work`, in the container, as the user that owns the files), on the desk (`<state>/directory_cache`) and on a box (`/var/lib/fsla-box/directory_cache`) alike.
The ruling of 2026-11-29 that turned the cache on had an input made of directories laid out once per digest and MOUNTED
read-only into each action; the fork's cache never mounts one: it hard-links each cached file into the action's folder
(`hardlink_directory_tree`), and its read-only mounts are a separate option (`experimental_readonly_input_mounts`) that
needs NativeLink's own mount namespaces, which our actions, in linux-sandbox's, do not use.

## Why

Blake (2026-12-09), shown the measured setup times with the directory cache and without: "turn it off".
