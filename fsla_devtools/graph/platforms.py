"""THE MACHINE'S EXECUTION PLATFORMS, written by the front door from the dev config: a device test declares what it
needs (`pytest_tier(..., needs = ["sm_90a"])`, `bazel/private/build/gpu.bzl`), the machine declares what it offers, and
Bazel resolves (docs/specs/router/gpu-routing.md#gpu-routing). No repository names a GPU provider; switching one is a dev
config change.

The front door writes `@host_platforms` (`--inject_repository`, a directory named by its content under the build cache)
and registers its platforms in order (`--extra_execution_platforms`), each the first a test can take when the ones
before it cannot serve it:
- Bazel's own host platform first, as every build has it: every action that needs no GPU stays on it, so its
  execution configuration, its cache keys and the remote executor's default platform are what they were;
- `local`, this machine's device (`machine.devices`: its architecture from the compute capability; its grants are
  `machine.device_grants`, declared in the config and trusted, never probed -- by default `gpu_exclusive`, since the GPU
  lock admits one exclusive holder, and not the counters -- and `gpu_clock_lock` exactly when this machine's host agent
  offers its clock lock (fsla_devtools.agent), never declared);
- each entry of `router.gpu_platforms`, ONE PLATFORM PER NEED SET (Blake, 2026-11-29: placement lives in the router, not
  Bazel): its architecture, its result-changing grants, the image its actions run in and a card model where a
  measurement names one (`card`), with its own `exec_properties` (a pool's, its resources) -- never a provider: any of
  the router's provider entries may serve it, and the router places each step on one at dispatch, starting a stopped
  box on demand (fsla_devtools.graph.placement), so a result is one cache entry whichever provider ran it. Registered
  while Bazel has an executor (`host.remote_executor`, or the router's), since with none Bazel would run its test on
  this machine's device, in the config's order. A provider's platform granting `gpu_clock_lock` keeps
  its grant (a need set's); the router places such a step only on a box whose host agent offers the clock lock
  (fsla_devtools.graph.placement, by the box state's `agent` offer).

EVERY GPU PLATFORM'S EXEC PROPERTIES ARE ITS PASS'S KEY: the Command of an action on it carries them, and the action's
digest (and this machine's action cache) holds the Command. So each carries its architecture and grants
(`fsla_devtools.graph.router.routing_properties`, by which the router also routes a provider's platform to its boxes)
beside its own, and `local` also this machine's devices (`DEVICES_PROPERTY`, `machine.devices` as the config names them):
a test run here is keyed on this machine's cards, one run on a pool on that pool's. Bazel's host platform carries
none of them, so no action without a GPU moves.

THE NEED SETS SERVED (`served`): every set of needs one of the registered GPU platforms satisfies, which the front door
sets as `//platforms:served` FOR A COMMAND THAT ASKS FOR GPU WORK alone (`served_flags`; Blake, 2026-12-10: GPU work is
opt-in, the front door's `--gpu_work`, `gpu_work_flag`), never in the workspace's rc: every other command serves none, as
the gate does, so a device test, and every target that has one among its dependencies, is incompatible (gpu.bzl's
`needs_compatibility`): a pattern skips it and a command naming it is refused by Bazel naming
`//platforms:no_platform_serves_<its need set>`, the front door's hint after it naming the opt-in (`unserved_hint`).

THE BACKENDS, registered with them (`--extra_toolchains`): an executor's platform's (`//platforms:executor`), whose
test is that executor's action in its own isolation, and this machine's (`@host_platforms//:local_toolchain`, written
here), whose test runs in Bazel's linux-sandbox on this machine and nowhere else -- the platform's strategies are the
sandbox's alone (`--allowed_strategies_by_exec_platform`). Under the router (the one build path) the desk's cards are the
router's (`routed_cards`), so `local` holds no device: what runs there is the results store's step, which writes this
machine's store (fsla_devtools.results.store_step). THE LOCAL SANDBOX sees what a test needs of the host and nothing
else (`sandbox_lines`): the lock directory, writable, where
a CPU tier's shards take the machine's quiet lock beside every other holder on it, and where the machine has a device its
driver's user-space libraries and device nodes (`driver_mounts`) and the host agent's directory (`agent.agent_dir`), whose
socket is the one way a device test takes the machine's GPU lock and clock lock beside every other holder; each one a
`mounts` entry of `bazel/hermetic.json` with why, or the rc is refused. A test's dev config is an input, never the
checkout's link: a CPU tier's (on any platform, the flag `//platforms:dev_config`) and a device test's on `local` are the
locks' keys of this machine's config (`LOCK_KEYS`, `@host_platforms//:local_config/readers/agent.json`), so a changed
lock setting
reruns its tests; a device test's on an executor's platform is none -- the defaults, and the GPU lock held by the
platform's step (its worker's entrypoint holds its card's lock: fsla_devtools.graph.worker). A CPU tier runs on the
router's workers.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from pathlib import Path

from fsla_devtools import config
from fsla_devtools.graph import devices

#: THE VOCABULARY, `//platforms`' constraint values (gpu.bzl's `NEEDS`): a device's compute capability to its
#: architecture, the capabilities a platform may grant, and the backend kinds a dev config may name
ARCHS = {"8.6": "sm_86", "9.0": "sm_90a", "10.0": "sm_100a"}
GRANTS = ("gpu_counters", "gpu_clock_lock", "gpu_exclusive", "host_quiet")
#: THE CARD MODELS, each to its architecture (gpu.bzl's `CARDS`, a test holds the two to one list; warpline's card slugs:
#: a slug starts with its model's word, `h100-80gb-hbm3` is `h100`): the need `card_<model>` (`card_need`) is a target
#: that must run on one model, told from another of its architecture; a platform's `card` is one of them
CARDS = {"rtx_3080_ti": "sm_86", "h100": "sm_90a", "h200": "sm_90a", "b200": "sm_100a", "gb200": "sm_100a"}
CARD_PREFIX = "card_"
#: the need words of the card models, in `CARDS`' order
CARD_NEEDS = tuple(CARD_PREFIX + c for c in CARDS)
#: the words of a device's name that name no model: the vendor and the product line
_VENDOR_WORDS = ("nvidia", "geforce", "tesla", "quadro")
#: A QUIET HOST (Blake, 2026-11-29: a declared need, result-changing, in the cache key): a measurement that needs no
#: other step of ours beside it on its machine. A platform of a machine whose host agent offers the quiet lock grants it
#: -- a rented box's, the desk's cards' -- the router drains the machine for the step and holds it full while it runs
#: (fsla_devtools.graph.placement), and the step's worker holds the machine's quiet lock exclusive, every other action
#: of ours on it holding it shared (fsla_devtools.graph.worker: the machine's own guarantee)
QUIET = "host_quiet"
#: the need of a device of any architecture (gpu.bzl's `NEEDS`): every platform with an architecture satisfies it, so it is
#: no grant a config declares nor a routing property, only a need set's word, named between the architecture and the grants
DEVICE_NEED = "gpu_device"
#: a need that needs another (gpu.bzl's `REQUIRES`): a step that locks the clock needs the device to itself
REQUIRES = {"gpu_clock_lock": "gpu_exclusive"}
#: the router's routing property of a platform's architecture (`fsla_devtools.graph.router.ARCH_PROPERTY`), and the
#: property of this machine's devices on `local`: they and the grants' names are no entry's own exec properties
ROUTING_ARCH = "gpu_arch"
DEVICES_PROPERTY = "gpu_devices"
#: the routing properties of the image a provider's platform runs its actions in and of a platform's card model
#: (fsla_devtools.graph.router.IMAGE_PROPERTY, CARD_PROPERTY)
ROUTING_IMAGE = "gpu_image"
ROUTING_CARD = "gpu_card"
#: Bazel's reserved exec property prefix (`resources:<name>`: its own resource manager's request) and the GPU-sharing
#: property a platform names instead (`fsla_devtools.graph.router.SLOTS`)
BAZEL_RESOURCES = "resources:"
SLOTS = "gpu_slots"
BACKENDS = ("executor",)
#: a `router.gpu_platforms` entry's keys: the required ones, then the optional ones
REQUIRED = ("name", "arch", "backend")
OPTIONAL = ("grants", "exec_properties", "card")
#: the platforms' repository, as the root module sees it, and the name of this machine's own platform
REPO = "host_platforms"
LOCAL = "local"
#: the module whose `//platforms` the written platforms name
MODULE = "@fsla_devtools//platforms"
#: Bazel's own host platform (an alias of `@platforms//host`, the default every build runs its actions on), visible to
#: every root module
HOST = "@bazel_tools//tools:host_platform"
#: the platform HOST resolves to, by its canonical name, as a flag names it in every workspace whether or not the root
#: module sees `@platforms` (Bazel 9.3.1 names the module's repository `platforms`, not `platforms+`: `bazel mod
#: dump_repo_mapping ""` in fsla and here)
HOST_RESOLVED = "@@platforms//host:host"
#: THE STRATEGIES OF BAZEL'S HOST PLATFORM under a router of boxes alone (no default route): the workspace's hermetic
#: sandbox, then local for an action tagged out of it, never the router, which serves its GPU platforms alone (checked
#: on Bazel 9.3.1: the alias HOST names no resolved platform and keeps nothing here)
HOST_STRATEGIES = "linux-sandbox,local"
#: the module's default allowlist, whose `mounts` name this machine's platform's host inputs
ALLOWLIST = Path(__file__).resolve().parents[2] / "bazel" / "hermetic.json"
#: THIS MACHINE'S PLATFORM BY ITS CANONICAL NAME, as `--allowed_strategies_by_exec_platform` takes it: Bazel 9.3.1 names
#: an injected repository `+local_repository+<name>` (`bazel mod dump_repo_mapping ""`), and silently ignores the flag
#: given the apparent `@host_platforms//:local` or `@@+inject+host_platforms//:local` (a test's spawns stayed
#: linux-sandbox under `...=local`; under the canonical name they ran local)
LOCAL_RESOLVED = f"@@+local_repository+{REPO}//:{LOCAL}"
#: ITS STRATEGIES: the workspace's hermetic sandbox alone -- never the remote executor, never outside the sandbox
LOCAL_STRATEGIES = "linux-sandbox"
#: THE STORE STEP'S MNEMONIC (store.bzl's `store_action`) and ITS STRATEGY: the spawn strategies (`remote,local`) hold no
#: sandbox, and Bazel keeps of them only what this platform allows, so the store step names linux-sandbox by its mnemonic
STORE_MNEMONIC = "ResultsStore"
STORE_STRATEGY = f"build --strategy={STORE_MNEMONIC}={LOCAL_STRATEGIES}"
#: the backend toolchain of this machine's platform, written into `@host_platforms` beside it
LOCAL_TOOLCHAIN = f"@{REPO}//:local_toolchain"
#: THE DEV CONFIG A TEST RUN HERE READS: the locks' keys of the `agent` file (fsla_devtools.locks: every lock the host
#: agent's, so its directory and no lock directory), an input of the test as
#: `@host_platforms//:local_config/readers/agent.json`, laid out as the config directory is (`readers/agent.json`, its
#: directory's parent the test's `FSLA_DEV_CONFIG`), so a test is keyed on them and reads no other
LOCK_KEYS = ("agent_dir", "nice", "locks_trace")
LOCAL_CONFIG = f"local_config/{config.SPLIT_DIR}/agent.json"
#: THE DRIVER ON LINUX: its user-space libraries are the files of the loader's directory named for its version
#: (`libcuda.so.<driver>`, `libnvidia-<part>.so.<driver>`) and the links that name them (`libcuda.so.1`), each mounted
#: at its name in `DRIVER_DIR`, which a device test names as its `LD_LIBRARY_PATH`; its device nodes are `/dev/nvidia*`.
#: Bazel 9.3.1 mounts only onto a target that exists on the machine ("Mount target ... does not exist"), and a file
#: mounted at its own path in the loader's directory, the shell layer's in the sandbox, fails ("Invalid cross-device
#: link"), so each target is an empty placeholder the front door makes in `DRIVER_DIR` on the machine: in the sandbox it
#: is the driver's file, on the machine it stays empty
LINUX_LIBRARIES = "/usr/lib/x86_64-linux-gnu"
DRIVER_DIR = "/var/tmp/fsla-driver"
_DRIVER_LIBRARY = re.compile(r"lib(?:cuda|nvidia-[\w-]+)\.so(?:\.[\d.]+)?")
#: THE DRIVER UNDER WSL (`front_door.wsl_lib`): the Windows driver's Linux libraries at their own directory, which a device
#: test names as its `LD_LIBRARY_PATH` (this machine's backend's environment), the driver store beside them (libcuda there
#: opens the store's own; without it CUDA finds no driver) and the paravirtualized GPU's one device node
WSL_DEVICE = "/dev/dxg"
#: THE RESULTS MOUNT: the store's records (`store.root`'s `records/`, the data repository's checkout) at one fixed path in
#: the sandbox, the same on every machine, which the store step writes (bazel/private/build/store.bzl's `RECORDS`): the
#: one host directory a sandboxed action writes into. Bazel 9.3.1 mounts only onto a path the machine has, so the front
#: door makes the empty directory there; it is writable in the sandbox, where `RESULTS_CONSTRAINT` routes the store step
RESULTS_DIR = "/var/tmp/fsla-results"
RESULTS_RECORDS = f"{RESULTS_DIR}/records"
RESULTS_ARTIFACTS = f"{RESULTS_DIR}/artifacts"
#: the constraint value this machine's platform carries while the records are mounted, and the flag that says so
#: (`//platforms:results_served`), by which a store target is compatible
RESULTS_CONSTRAINT = "results_mounted"
RESULTS_FLAG = "results_served"
#: THE STORE'S IDENTITY, an input of every store step (the label flag `//platforms:results_store` names the file in
#: `@host_platforms`): the records directory mounted and its checkout's HEAD, so a step runs again where the machine
#: points at another store or the store's checkout moved -- Bazel's local action cache keeps a `no-cache` action's result
#: (2026-11-29: a second build of a store target hit it), and the mount is in no action's key
RESULTS_IDENTITY = "results/store.json"
RESULTS_IDENTITY_FLAG = "results_store"
_NAME = re.compile(r"[a-z][a-z0-9_]*")


def card_need(card: str) -> str:
    """A card model's need word (`b200` -> `card_b200`)."""
    return CARD_PREFIX + card


def card_of(name: str) -> str:
    """A card's model from its device's name (nvidia-smi's, `NVIDIA H100 80GB HBM3`): the model of `CARDS` whose words
    start the name's words once the vendor's and the product line's are dropped (`h100`; `NVIDIA GeForce RTX 3080 Ti` is
    `rtx_3080_ti`), else the name's words themselves joined by `_` -- a card of no model of the vocabulary, which no
    need names (the card a platform's `card` names and the desk's cards compare by it)."""
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", name.lower()).split() if w not in _VENDOR_WORDS]
    for model in sorted(CARDS, key=lambda m: -len(m.split("_"))):
        head = model.split("_")
        if words[:len(head)] == head:
            return model
    return "_".join(words) or "gpu"


def invalid(value: object) -> str | None:
    """Why a `router.gpu_platforms` value is refused, or None: a list of entries, each a name, an architecture of
    `ARCHS`, a backend of `BACKENDS`, its grants of `GRANTS` and its exec properties (strings)."""
    if not isinstance(value, list):
        return "a list of platforms"
    names = []
    for entry in value:
        if not isinstance(entry, dict):
            return f"an entry is an object, got {entry!r}"
        missing, unknown = [k for k in REQUIRED if k not in entry], sorted(set(entry) - set(REQUIRED + OPTIONAL))
        if missing or unknown:
            return f"an entry holds {list(REQUIRED)} and may hold {list(OPTIONAL)}; {entry!r} " + (
                f"lacks {missing}" if missing else f"holds {unknown}")
        name = entry["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name == LOCAL:
            return f"a name is lowercase letters, digits and _, never {LOCAL!r}: got {name!r}"
        names.append(name)
        if entry["arch"] not in ARCHS.values():
            return f"{name}: arch is one of {sorted(ARCHS.values())}, got {entry['arch']!r}"
        if entry["backend"] not in BACKENDS:
            return (f"{name}: backend is one of {list(BACKENDS)} (a serverless shim has no backend yet), got "
                    f"{entry['backend']!r}")
        grants = entry.get("grants", [])
        if not isinstance(grants, list) or not set(grants) <= set(GRANTS) or len(set(grants)) != len(grants):
            return f"{name}: grants are distinct ones of {list(GRANTS)}, got {grants!r}"
        card = entry.get("card")
        if card is not None and card not in CARDS:
            return f"{name}: card is a card model of {sorted(CARDS)} (gpu.bzl's `CARDS`), got {card!r}"
        if card is not None and CARDS[card] != entry["arch"]:
            return f"{name}: the card {card} is {CARDS[card]}, and the platform's arch is {entry['arch']}"
        props = entry.get("exec_properties", {})
        if not isinstance(props, dict) or not all(isinstance(k, str) and "=" not in k and isinstance(v, str)
                                                  for k, v in props.items()):
            return f"{name}: exec_properties is an object of strings, got {props!r}"
        bazels = sorted(k for k in props if k.startswith(BAZEL_RESOURCES))
        if bazels:
            return (f"{name}: exec_properties {bazels} are under Bazel's reserved {BAZEL_RESOURCES!r} prefix, which Bazel "
                    "reads as its own resource manager's request, also for a remote action, and refuses where it tracks "
                    f"no such resource; a GPU platform's share of its box is {SLOTS!r} (a count)")
        reserved = sorted(set(props) & {ROUTING_ARCH, ROUTING_IMAGE, ROUTING_CARD, DEVICES_PROPERTY, *GRANTS})
        if reserved:
            return (f"{name}: exec_properties {reserved} are the routing properties and the devices', written from arch, "
                    "grants, card, the box image and machine.devices")
    if len(set(names)) != len(names):
        return f"the names are distinct, got {names}"
    return None


#: the grant this machine's own platform holds exactly when its host agent offers it, never by declaration
AGENT_GRANT = "gpu_clock_lock"


def grants_invalid(value: object) -> str | None:
    """Why a `machine.device_grants` value is refused, or None: a list of distinct grants of `GRANTS`, never a lock --
    `AGENT_GRANT` and `QUIET` -- which the host agent's offers grant."""
    if not isinstance(value, list) or not set(value) <= set(GRANTS) or len(set(value)) != len(value):
        return f"distinct grants of {list(GRANTS)} expected, got {value!r}"
    if AGENT_GRANT in value:
        return (f"{AGENT_GRANT} is never declared: this machine's platform grants it exactly when its host agent offers "
                "its clock lock (`bazel --agent status`)")
    if QUIET in value:
        return (f"{QUIET} is never declared: this machine's cards grant it exactly when its host agent offers its quiet "
                "lock (locks are per machine, offered through the platforms: `bazel --agent status`)")
    return None


def grants_without_device(grants: list | None, found: list[dict]) -> str | None:
    """Why `machine.device_grants` is refused beside `machine.devices`, or None: a platform with no device grants nothing."""
    if grants and not found:
        return f"machine.device_grants {grants} grants a device's capabilities, and machine.devices names no device"
    return None


def local(found: list[dict], grants: list[str] | None = None, offered: list[str] | None = None,
          results: bool = False) -> dict:
    """This machine's platform from its devices: their one architecture (none where it names no device, or a compute
    capability `ARCHS` lacks) and its grants, which are `machine.device_grants` as the config declares them (`grants`
    stands in for it in a test): trusted, never verified; by default `gpu_exclusive` with a device and none without --
    and `gpu_clock_lock` exactly when this machine's host agent offers `lock_clock` (`offered` stands in for its offer).
    `results`: its sandbox mounts the store's records (`results_mount`), so it carries `RESULTS_CONSTRAINT`."""
    if found and routed_cards():
        #: THE DESK'S CARDS ARE THE ROUTER'S (fsla_devtools.graph.router.desk_gpus): this machine's own platform runs no
        #: device test -- each card is a provider the router places a need set's step on -- so it holds no architecture,
        #: and its cards may be of several (Blake, 2026-11-29: a machine may list GPUs of different kinds)
        return {"name": LOCAL, "arch": None, "cap": None, "grants": [], "backend": "local", "results": results,
                "exec_properties": {}}
    declared = config.machine("machine.device_grants") if grants is None else grants
    why = grants_without_device(declared, found)
    if why:
        raise SystemExit(why)
    caps = sorted({d["compute_cap"] for d in found})
    if len(caps) > 1:
        raise SystemExit(f"machine.devices names devices of compute capabilities {caps}: one platform holds one "
                         "architecture; name the devices of one")
    cap = caps[0] if caps else None
    if offered is None:
        from fsla_devtools import agent

        offered = agent.offers() if found else []
    own_grants = list(declared) if declared is not None else (["gpu_exclusive"] if found else [])
    if found and "lock_clock" in offered:
        own_grants.append(AGENT_GRANT)
    own = {"name": LOCAL, "arch": ARCHS.get(cap) if cap else None, "cap": cap,
           "grants": own_grants, "backend": "local", "results": results}
    #: ITS CARD MODEL, where its devices are all of one model of the vocabulary: a target that needs the model runs here
    models = {card_of(d["name"]) for d in found}
    if len(models) == 1 and models <= set(CARDS) and CARDS[next(iter(models))] == own["arch"]:
        own["card"] = next(iter(models))
    return own | {"exec_properties": _keyed(own, {DEVICES_PROPERTY: devices.encoded(found)} if found else {})}


def routed_cards() -> bool:
    """Whether this machine's cards are the router's (the desk running steps: fsla_devtools.graph.router.desk_gpus), so a
    device test runs on a need set's platform the router places, never on `local`."""
    from fsla_devtools.graph import router

    return router.desk_runs(router.settings())


def _keyed(p: dict, own: dict) -> dict[str, str]:
    """A GPU platform's exec properties: its own, then its architecture and grants (the routing properties)."""
    from fsla_devtools.graph import router

    return {**own, **router.routing_properties(p)}


def remote() -> list[dict]:
    """The remote GPU platforms registered: `router.gpu_platforms`' entries while the router serves an executor
    (`fsla_devtools.graph.router.executor`), in the config's order, each with
    its routing properties -- a platform the router's providers serve also the image their boxes run its actions in
    (`router.box_image`) -- and then the need sets the desk's cards serve that none of them declares
    (`router.desk_platforms`). Whether a box is up is the router's at dispatch, never Bazel's."""
    from fsla_devtools.graph import router

    if not router.executor():
        return []
    routing = router.settings()
    routed = router.provider_platforms(routing)
    out = []
    for entry in router.gpu_platforms_of(routing):
        p = {"grants": [], "exec_properties": {}} | entry
        if p["name"] in routed:
            p["image"] = router.box_image()
        out.append(p | {"exec_properties": _keyed(p, p["exec_properties"])})
    return out


def need_set(needs: list[str]) -> str:
    """A need set's name, as gpu.bzl's `need_set` writes it: its architecture, its card model, then its grants in
    `GRANTS`' order, joined by `+`."""
    return "+".join([n for n in needs if n in ARCHS.values()] + [n for n in CARD_NEEDS if n in needs]
                    + [g for g in (DEVICE_NEED, *GRANTS) if g in needs])


def served(platforms: list[dict]) -> list[str]:
    """Every need set one of `platforms` satisfies: each non-empty subset of a platform's architecture (or its card model,
    which a need set names instead of the architecture) and grants that a test may declare (none holding a need without
    the need it needs, `REQUIRES`)."""
    out = set()
    for p in platforms:
        heads = [p["arch"], *([card_need(p["card"])] if p["arch"] and p.get("card") in CARDS else [])]
        for head in heads:
            values = ([head, DEVICE_NEED] if head else []) + list(p["grants"])
            for bits in range(1, 1 << len(values)):
                subset = [v for i, v in enumerate(values) if bits & (1 << i)]
                if all(REQUIRES[n] in subset for n in subset if n in REQUIRES):
                    out.add(need_set(subset))
    return sorted(out)


#: THE OPT-IN TO GPU WORK (Blake, 2026-12-10: a plain or tag-filtered command builds no device work; the gate serves none,
#: and so does every command that does not ask): the front door's own flag, which no Bazel command sees
GPU_WORK_FLAG = "--gpu_work"
_YES, _NO = ("", "1", "true", "yes"), ("0", "false", "no")
#: the flag that serves need sets to one command (`//platforms:served`), as the front door writes it
SERVED_FLAG = f"--{MODULE}:served="


def gpu_work_flag(rest: list[str]) -> tuple[list[str], bool | None]:
    """The front door's `--gpu_work` taken out of a command's arguments (before its `--`): True where the command asks for
    GPU work (`--gpu_work`, `--gpu_work=true`), False where it refuses it (`--nogpu_work`, `--gpu_work=false`), None where
    it says neither; the last one written wins."""
    kept, asked, patterns = [], None, False
    for word in rest:
        if patterns:
            kept.append(word)
            continue
        if word == f"--no{GPU_WORK_FLAG[2:]}":
            asked = False
        elif word == GPU_WORK_FLAG or word.startswith(GPU_WORK_FLAG + "="):
            value = word[len(GPU_WORK_FLAG) + 1:].lower()
            if value not in _YES + _NO:
                raise SystemExit(f"front door: {GPU_WORK_FLAG} is a yes or a no ({GPU_WORK_FLAG}, "
                                 f"{GPU_WORK_FLAG}=false, --no{GPU_WORK_FLAG[2:]}), got {word!r}")
            asked = value in _YES
        else:
            kept.append(word)
            patterns = word == "--"
    return kept, asked


def served_flags() -> list[str]:
    """The flag that serves this machine's GPU platforms to one command that asks for GPU work: `//platforms:served` set to
    every need set one of them satisfies (`served`), empty where none does (so the flag says the command asked)."""
    return [SERVED_FLAG + ",".join(served([local(devices.configured()), *remote()]))]


def serves(argv: list[str]) -> bool:
    """Whether a Bazel command line asked for GPU work: it carries the front door's `served_flags`."""
    return any(word.startswith(SERVED_FLAG) for word in argv)


#: Bazel's refusal of a test that no registered platform serves: the constraint it names holds the test's need set
UNSERVED = re.compile(r"no_platform_serves_([A-Za-z0-9_+]+)")


def _offer(p: dict) -> str:
    head = ([p["arch"]] if p["arch"] else []) + ([card_need(p["card"])] if p.get("card") in CARDS else [])
    return f"{p['name']} ({'+'.join(head + list(p['grants'])) or 'no architecture, no grants'})"


def unserved_hint(output: str, asked: bool = True) -> str | None:
    """THE HINT FOR AN UNSERVED NEED: where Bazel's output refuses a directly requested target as incompatible with
    `//platforms:no_platform_serves_<needs>` (the bare message says nothing of what to do), the longer message the front
    door prints after it, or None where the output holds no such refusal. A command that did not ask for GPU work
    (`asked` false: no `served_flags`) is told the opt-in, `--gpu_work`; one that asked is told this machine's platforms
    and the config keys that add one (`router.gpu_platforms`, the router's executors). Reads the dev config's platforms
    and executors only, never a credential."""
    from fsla_devtools.graph import router

    found = UNSERVED.findall(output)
    if not found or "incompatible" not in output:
        return None
    needs = sorted(dict.fromkeys(found))
    if not asked:
        return (f"front door: this command serves no GPU platform, so a target that needs {', '.join(needs)} -- or has "
                f"one among its dependencies -- is refused when named (a pattern skips it). GPU work is opt-in: add "
                f"{GPU_WORK_FLAG} to serve this machine's GPU platforms (`bazel test {GPU_WORK_FLAG} //pkg:target`, "
                f"`bazel build {GPU_WORK_FLAG} ...`, `bazel run {GPU_WORK_FLAG} ...`); a command whose every pattern "
                "names a target, no wildcard, is served without it where one of them reaches a device target. The gate "
                "configuration (--config=gate) serves none.")
    own = local(devices.configured())
    offered = ([own] if own["arch"] or own["grants"] else []) + remote()
    named = [e["name"] for e in config.machine("router.gpu_platforms") or []]
    executors = [f"{router.kind_of(e)} -> {', '.join(e['platforms']) or 'none'}"
                 for e in router.settings()["executors"]]
    asked = sorted({n for need in needs for n in need.split("+") if n in CARD_NEEDS})
    held = sorted({card_need(p["card"]) for p in offered if p.get("card") in CARDS})
    cards = [f"  the card model{'s' if len(asked) > 1 else ''} {', '.join(asked)}: no platform carries "
             f"{'it' if len(asked) == 1 else 'them'} (the card models served: {', '.join(held) or 'none'}); a card "
             "model is carried by a platform whose `card` names it (`router.gpu_platforms`) or a desk card of that model"
             ] if [a for a in asked if a not in held] else []
    return "\n".join([
        f"front door: no platform on this machine serves {', '.join(needs)}, so a test that needs it is refused when "
        "named (a suite skips it).", *cards,
        "  this machine's platforms: " + (", ".join(_offer(p) for p in offered) or "none (machine.devices names no device and "
                                          "no remote platform is registered)"),
        "  router.gpu_platforms names: " + (", ".join(named) or "none") + (
            "; they register only while the router serves an executor"
            if named and not router.executor() else ""),
        "  router executors (router.router.executors): " + ("; ".join(executors) or "none"),
        "  A platform that has the needs is added by a router.gpu_platforms entry "
        "(docs/specs/router/gpu-routing.md#gpu-routing), served by an "
        "executor key of the router (a provider entry's platforms; the router places each step on a provider and starts "
        "its box on demand)."])


def _platform(p: dict) -> str:
    values = ([f'"{MODULE}:{p["arch"]}"', f'"{MODULE}:{DEVICE_NEED}"'] if p["arch"] else []) + (
        [f'"{MODULE}:{card_need(p["card"])}"'] if p.get("card") in CARDS else []) + [
        f'"{MODULE}:{g}"' for g in p["grants"]] + [
        f'"{MODULE}:backend_{p["backend"]}"'] + ([f'"{MODULE}:{RESULTS_CONSTRAINT}"'] if p.get("results") else [])
    props = "".join(f"        {json.dumps(k)}: {json.dumps(v)},\n" for k, v in sorted(p["exec_properties"].items()))
    return (f'platform(\n    name = "{p["name"]}",\n    constraint_values = [\n'
            + "".join(f"        {v},\n" for v in values) + "    ],\n"
            + (f"    exec_properties = {{\n{props}    }},\n" if props else "")
            + f'    parents = ["{MODULE}:host"],\n)\n')


def _local_backend(library_dir: str | None) -> str:
    where = json.dumps(library_dir)
    env = f"    env = {{\"LD_LIBRARY_PATH\": {where}, \"TRITON_LIBCUDA_PATH\": {where}}},\n" if library_dir else ""
    return ("#: this machine's backend: a test resolved onto `local` reads the locks' keys of this machine's config, an\n"
            "#: input, and finds the driver's libraries (the loader's, Triton's) where the sandbox mounts them\n"
            f'gpu_backend(\n    name = "local_backend",\n    config = "{LOCAL_CONFIG}",\n{env})\n\n'
            f'toolchain(\n    name = "local_toolchain",\n    exec_compatible_with = ["{MODULE}:backend_local"],\n'
            f'    toolchain = ":local_backend",\n    toolchain_type = "{MODULE}:backend",\n)\n\n')


def build_file(own: dict, remotes: list[dict], library_dir: str | None = None) -> str:
    """The `@host_platforms` BUILD file: this machine's backend (its config, and the directory of the driver's libraries a
    test names where the loader does not search it) and platform, and the remote ones."""
    return ("# written by fsla_devtools.graph.platforms from the dev config (machine.devices,"
            " router.gpu_platforms); never edited\n"
            + 'load("@fsla_devtools//bazel/private/build:gpu.bzl", "gpu_backend")\n\n'
            + 'package(default_visibility = ["//visibility:public"])\n\n'
            + _local_backend(library_dir)
            #: the store's identity (`RESULTS_IDENTITY`), which a label flag names from another package
            + (f'exports_files(["{RESULTS_IDENTITY}"])\n\n' if own.get("results") else "")
            + "\n".join(_platform(p) for p in [own, *remotes]))


def local_config() -> str:
    """`LOCAL_CONFIG`: the locks' keys of this machine's config (`LOCK_KEYS`), as a test run here reads them."""
    return json.dumps({key: config.machine(f"agent.{key}") for key in LOCK_KEYS}, indent=1, sort_keys=True) + "\n"


def driver_mounts(found: list[dict], host: Path = Path("/")) -> tuple[list[tuple[str, str]], str | None]:
    """The driver's host inputs for a sandboxed device test, as (source, target) pairs, and the directory of its
    libraries a test names (`LD_LIBRARY_PATH`): none without a device; under WSL (`front_door.wsl_lib`) that directory, the
    driver store beside it and `/dev/dxg`, each at itself; on Linux every `/dev/nvidia*` node at itself and the driver's
    libraries -- the version `machine.devices` names picks them; a link is mounted as the file it names -- at their names in
    `DRIVER_DIR`. `host` is the machine's root (a test's own)."""
    if not found:
        return [], None
    wsl = config.machine("front_door.wsl_lib")
    if wsl:
        paths = [Path(wsl), Path(wsl).parent / "drivers", Path(WSL_DEVICE)]
        missing = [str(p) for p in paths if not (host / str(p).lstrip("/")).exists()]
        if missing:
            raise SystemExit(f"front_door.wsl_lib {wsl}: the driver's {missing} are absent, so no device test can reach it")
        return [(str(host / str(p).lstrip("/")), str(p)) for p in paths], wsl
    drivers = sorted({d["driver"] for d in found})
    if len(drivers) != 1:
        raise SystemExit(f"machine.devices names drivers {drivers}: one machine runs one driver")
    libraries = host / LINUX_LIBRARIES.lstrip("/")
    named = sorted(p for p in libraries.glob("lib*.so*") if _DRIVER_LIBRARY.fullmatch(p.name)
                   and p.resolve().name.endswith(f".so.{drivers[0]}")) if libraries.is_dir() else []
    if not any(p.name.startswith("libcuda.so") for p in named):
        raise SystemExit(f"machine.devices names driver {drivers[0]}, and {libraries} holds no libcuda.so.{drivers[0]}: the "
                         "driver a device test loads is not there")
    nodes = sorted((host / "dev").glob("nvidia*"))
    return ([(str(n), "/" + str(n.relative_to(host))) for n in nodes]
            + [(str(p.resolve()), f"{DRIVER_DIR}/{p.name}") for p in named]), DRIVER_DIR


def declared(pair: tuple[str, str], mounts: dict[str, str]) -> bool:
    """Whether a `mounts` entry names the host input `pair`: `host:<source>` at itself, `host:<source>:<target>`, or
    `host:<source>:<directory>/` at a name in that directory -- the source a pattern (`fnmatch`'s)."""
    source, target = pair
    for entry in mounts:
        if not entry.startswith("host:"):
            continue
        pattern, sep, where = entry[len("host:"):].partition(":")
        if not fnmatch.fnmatchcase(source, pattern):
            continue
        if (not sep and target == source) or (sep and target == where) or (
                sep and where.endswith("/") and target.startswith(where) and "/" not in target[len(where):]):
            return True
    return False


def results_mount(host: Path = Path("/")) -> tuple[str, str] | None:
    """THE RESULTS MOUNT, (source, target): the records directory of the store's checkout (`store.root`'s `records/`) at
    `RESULTS_RECORDS`, or None where the dev config names no store or its checkout has no `records/` -- then nothing of
    the store is in the sandbox, and no platform carries `RESULTS_CONSTRAINT`. `host` is the machine's root (a test's
    own)."""
    root = config.machine("store.root")
    if not root:
        return None
    records = Path(root).expanduser() / "records"
    return (str(records), RESULTS_RECORDS) if (host / str(records).lstrip("/")).is_dir() else None


def results_identity(host: Path = Path("/")) -> str | None:
    """`results/store.json` of `@host_platforms`: the records directory the sandbox mounts and the HEAD of its checkout
    (null where git reads none), or None where nothing is mounted (`results_mount`)."""
    mount = results_mount(host)
    if mount is None:
        return None
    import subprocess

    checkout = host / str(Path(mount[0]).parent).lstrip("/")
    done = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True)
    head = done.stdout.strip() if done.returncode == 0 else None
    return json.dumps({"records": mount[0], "head": head}, indent=1, sort_keys=True) + "\n"


def sandbox_lines(found: list[dict], mounts: dict[str, str] | None = None, host: Path = Path("/")) -> list[str]:
    """THE LOCAL SANDBOX's rc lines: the host agent's directory (`agent.agent_dir`, which the agent makes: the front door
    starts it first), where every test takes the machine's locks -- a CPU tier's shard the quiet lock, a device test the
    GPU lock and the clock lock; the store's records where the dev config names a store (`results_mount`, its
    placeholder made here), writable, which the store step alone is routed to write; where `found` names a device, also
    the driver's mounts (a library's placeholder made here); each one a `mounts` entry (`mounts`, by default
    `bazel/hermetic.json`'s) names, else refused; and this machine's platform's strategies, the sandbox's alone. No lock
    directory is mounted, and the agent's directory is added as no writable path: a test connects to its socket (Bazel
    9.3.1 mounts a pair writable; as root the directory is root's, which a test cannot write); the store step's own
    strategy is the sandbox (`STORE_STRATEGY`), so the platform's leave it one. The mounts are no part of
    an action's key (the workspace rc's mount set is, `front_door.sandbox_key`): a device test here is keyed on the
    platform's devices and driver (`gpu_devices`), and an action that opens no device does not move with the machine's
    driver."""
    allow = json.loads(ALLOWLIST.read_text()).get("mounts", {}) if mounts is None else mounts
    strategies = [STORE_STRATEGY, f"build --allowed_strategies_by_exec_platform={LOCAL_RESOLVED}={LOCAL_STRATEGIES}"]
    pairs = driver_mounts(found, host)[0]
    agent_dir = config.machine("agent.agent_dir")
    pairs.append((agent_dir, agent_dir))
    results = results_mount(host)
    if results:
        pairs.append(results)
        # Large, immutable artifacts survive the action cache and stay outside the data repository.
        artifacts = Path(str(Path(results[0]).parent) + ".artifacts")
        pairs.append((str(artifacts), RESULTS_ARTIFACTS))
    undeclared = [f"{s}:{t}" for s, t in pairs if not declared((s, t), allow)]
    if undeclared:
        raise SystemExit(f"the local sandbox would mount {undeclared}, which no `mounts` entry of fsla-devtools' "
                         "bazel/hermetic.json names (`host:<source>[:<target>]`) with why")
    if not Path(agent_dir).is_dir():
        raise SystemExit(f"agent.agent_dir {agent_dir} is absent, so a test here could reach no host agent: `bazel "
                         "--agent start` (the front door starts it before every command)")
    for _, target in pairs:
        placeholder = host / target.lstrip("/")
        if target.startswith(DRIVER_DIR + "/") and not placeholder.exists():
            #: the placeholder a driver library is mounted onto: empty on the machine, the driver's file in the sandbox
            placeholder.parent.mkdir(parents=True, exist_ok=True)
            placeholder.touch()
    if results:
        (host / str(artifacts).lstrip("/")).mkdir(parents=True, exist_ok=True)
        for target in (RESULTS_RECORDS, RESULTS_ARTIFACTS):
            (host / target.lstrip("/")).mkdir(parents=True, exist_ok=True)
    return ([f"build --sandbox_add_mount_pair={s}:{t}" for s, t in pairs]
            + ([f"build --sandbox_writable_path={p}" for p in (RESULTS_RECORDS, RESULTS_ARTIFACTS)] if results else [])
            + strategies)


def repository(root: Path, host: Path = Path("/")) -> Path:
    """The `@host_platforms` directory under `root`, named by its content (written once, through renames)."""
    found = devices.configured()
    identity = results_identity(host)
    text, own_config = build_file(local(found, results=identity is not None), remote(),
                                  driver_mounts(found, host)[1]), local_config()
    where = root / hashlib.sha256((text + own_config + (identity or "")).encode()).hexdigest()[:16]
    if not (where / "BUILD.bazel").is_file():
        (where / LOCAL_CONFIG).parent.mkdir(parents=True, exist_ok=True)
        (where / "results").mkdir(exist_ok=True)
        (where / "REPO.bazel").write_text("")
        tag = hashlib.sha256(str(where).encode()).hexdigest()[:8]
        files = [(LOCAL_CONFIG, own_config), *([(RESULTS_IDENTITY, identity)] if identity else []),
                 ("BUILD.bazel", text)]
        for name, content in files:
            tmp = where / f"{name}.{tag}.tmp"
            tmp.write_text(content)
            tmp.replace(where / name)
    return where


def rc_lines(root: Path, host: Path = Path("/"), mounts: dict[str, str] | None = None) -> list[str]:
    """The workspace rc's lines: the repository injected, its platforms registered in order, the backends' toolchains
    and the local sandbox (`sandbox_lines`; `host` and `mounts` a test's own). No need set is served here: a command that
    asks for GPU work is served by its own flag (`served_flags`)."""
    where = repository(root, host)
    found = devices.configured()
    results = results_mount(host) is not None
    own, remotes = local(found, results=results), remote()
    platforms = [HOST, *(f"@{REPO}//:{p['name']}" for p in [own, *remotes])]
    toolchains = [LOCAL_TOOLCHAIN, f"{MODULE}:executor"]
    from fsla_devtools.graph import router

    routing = router.settings()
    #: Bazel's host platform's, under a router of boxes alone (no desk worker, no BuildBuddy); this machine's own is the
    #: local sandbox's
    #: (`sandbox_lines`), by its canonical name, which binds the tests routed to it alone: Bazel 9.3.1 filters a test's
    #: spawn by its `test` exec group's platform (a line for the host platform moved a local test's build actions, not
    #: its test; one for `local` moved neither a test routed to a pool's platform; 2026-11-29)
    kept = ([f"build --allowed_strategies_by_exec_platform={HOST_RESOLVED}={HOST_STRATEGIES}"]
            if router.provider_platforms(routing) and not router.buildbuddy(routing) and not router.desk_runs(routing)
            else [])
    return [f"common --inject_repository={REPO}={where}",
            f"common --extra_execution_platforms={','.join(platforms)}",
            f"common --extra_toolchains={','.join(toolchains)}",
            *kept,
            *([f"common --{MODULE}:{RESULTS_FLAG}", f"common --{MODULE}:{RESULTS_IDENTITY_FLAG}=@{REPO}//:{RESULTS_IDENTITY}"]
              if results else []),
            f"common --{MODULE}:dev_config=@{REPO}//:{LOCAL_CONFIG}", *sandbox_lines(found, mounts, host)]


__all__ = ["ARCHS", "BACKENDS", "CARDS", "CARD_NEEDS", "CARD_PREFIX", "DEVICES_PROPERTY", "DEVICE_NEED",
           "DRIVER_DIR", "GPU_WORK_FLAG", "GRANTS", "HOST", "LOCAL", "LOCAL_CONFIG", "LOCAL_RESOLVED", "LOCK_KEYS",
           "QUIET", "REPO", "RESULTS_CONSTRAINT", "RESULTS_DIR", "RESULTS_FLAG", "RESULTS_IDENTITY",
           "RESULTS_IDENTITY_FLAG", "RESULTS_RECORDS", "SERVED_FLAG", "STORE_MNEMONIC", "STORE_STRATEGY",
           "build_file", "card_need", "card_of", "declared", "driver_mounts", "gpu_work_flag", "invalid", "local",
           "local_config", "need_set", "rc_lines", "remote", "repository", "results_identity", "results_mount",
           "sandbox_lines", "served", "served_flags", "serves"]
