"""THE GPU BOX, on the router (docs/specs/router/gpu-boxes.md#gpu-boxes): a box of a router's provider
(fsla_devtools.graph.boxes) whose NativeLink worker serves that provider's GPU platforms,
`bazel --gpu start|status|stop|destroy|image|prepare|ssh`.

The router serves each provider entry (`router.router`'s `{"<kind>": {settings}, "platforms": [names], "reads": [tiers],
"writes": [tiers]}`) as a simple scheduler and one server on 127.0.0.1 at `worker_port` (the router's port + 10 + the
entry's index): the worker API, the tiers of this machine the entry reads as the boxes' CAS, and the router's AC
(fsla_devtools.graph.router: `providers`, `worker_properties`, the contract this module writes the worker from; the
store chains, fsla_devtools.graph.cache_reach). The box runs NativeLink's worker (`worker_config`), which dials that
server through the tunnel the front door opens, and keeps the CAS it executes from on its own disk (seeded by the
prepared image, so the environment's gigabytes do not cross the home link again): a blob it lacks it reads from the
tiers its entry reads, nearest first, and its outputs it writes to the tiers its entry writes -- never BuildBuddy's,
which the router fills on demand -- its action results to the router's AC. Which provider's box runs a step is the
router's at dispatch (fsla_devtools.graph.placement), which starts a box on demand (`start --for-secs`, the step's
timeout); under a router of boxes alone (no default route) an action of Bazel's host platform stays on this machine
(fsla_devtools.graph.platforms.rc_lines).

A STEP'S TIME on a box: its own timeout, which the worker enforces (a test's REAPI timeout; a device action's
`action_timeout_s`, by the entrypoint: `boxes.STEP_TIMEOUT`), and at most the box's lifetime, its start's `minutes`
(the worker's `max_action_timeout_s`) -- never a constant of its own -- and never past the box's end: the placer places a
step by its expected run, so the entrypoint kills one still running at the box's end, less `boxes.END_MARGIN_SECS`, as a
timeout (`boxes.DEADLINE`, the end each start writes on the box, `boxes.END_FILE`).

THE TUNNEL is ssh from this machine, the box needing no port but ssh: `-R <worker_port>`, so the worker reaches the
router's server at 127.0.0.1 on the box, and on the first, `-L <own_port>`, so the router reaches the box's own disk
(its worker's NativeLink serves it read-only at `BOX_OWN`: a live copy of what the box made, which Bazel reads last,
fsla_devtools.graph.cache_reach). It is opened after the box is verified up and closed before it stops or is destroyed.

CPU WORK ON A BOX: an entry that serves Bazel's host platform (`"host"`) takes CPU steps the router places on its box
while it is up, in the same image, at most `cpu_slots` of them beside its GPU slots (the worker's `max_inflight_tasks`).

THE PREPARED IMAGE (`prepare_script`, run on a box by `bazel --gpu prepare`, saved by `bazel --gpu image FAMILY`): the
provider's GPU image (its driver) with Docker and the NVIDIA runtime, the pinned devbox_base an action runs in
(`fsla-box-action`, the worker's entrypoint: the GPU's libraries and devices mounted read-only by the runtime, no
network; the host agent's directory mounted at its own path, its socket the one host input an action reaches beside the
driver and devices; each step run holding the agent's quiet lock, exclusive for a step whose platform grants
`host_quiet` and shared for every other, `boxes.QUIET_HOLD`), the pinned NativeLink, the host agent as a system service
on every box (fsla_devtools.agent, root: the quiet lock, so a quiet host is the box's guarantee and not only the
router's model), and what its platforms grant: the driver's counters open to every user at boot (`gpu_counters`), and
the agent's clock lock (`gpu_clock_lock`; else its clock backend is none -- the worker's entrypoint locks it for each
action that needs it, fsla_devtools.graph.worker, and nothing locks it at boot; an earlier recipe's sudoers rule for
the clock is removed). An action never gets another
privilege. THE BOX-SIDE IDLE GUARD (`fsla-box-idle.service`, `boxes.IDLE_GUARD`): the box powers itself off once no
action is in flight and none began for its idle hold (written to the box at its start and at each change of it,
`boxes.HOLD_FILE`) plus `boxes.IDLE_MARGIN_SECS`, whatever becomes of this machine -- the minder and the watchdog run
here, and a desk asleep, rebooted or shut down runs neither; the box's own `shutdown -h` at its start's cap is its
absolute end. A box an earlier recipe prepared (`RECIPE_MARK`) is prepared again before its worker starts, and its
start reads what its agent offers (its state's `agent`): the router places a step that locks the clock only on a box whose
agent offers the clock lock (fsla_devtools.graph.placement).

A PROVIDER WITH NO PREPARED IMAGE (Modal, fsla_devtools.graph.box_modal) brings its own: its `setup` script goes in
over ssh before the worker starts, its `worker` commands replace systemd's, its `volume` (a filesystem that outlives the
box) is a CAS tier between the box's disk and the router, and its session's end (`worker["end"]`: the Volume's last use
and its bound) runs before it is destroyed.

THE WARM-UP (fsla_devtools.graph.warmup, `warm`): a cold start -- the provider makes or resumes the box -- has the
provider fetch the workspaces' pinned archives from their origins, unpack them and store their files by digest in its
own store before its worker starts (a box over ssh into its worker's CAS; Modal into its Volume from a sandbox of its
own, before the GPU sandbox mounts it).

THE IDLE HOLD (Blake, 2026-12-10: "any constants of the provider is part of its configuration we need to tune
properly"): every start arms a minder on this machine (`mind`), which, for a box that does not end itself, stops it once
no action ran for the hold -- its entry's `idle_secs` (`boxes.hold`), never past the box's lifetime or the money left
(`hold_bound`). Modal's sandbox is given its hold at start and ends itself there.

THE LIFETIME: a start on demand (the router's placement) is for one step (`--for-secs`, its timeout), and is refused
where its worst case -- the start (its entry's `start_secs` of its kind), the step and the idle hold, at the provider's
price -- passes what is left under the provider's spend cap (fsla_devtools.graph.spend: its spend ever, its report and
the router's session log); a start by hand, for its whole lifetime. Each box's sessions, running and stopped, are the
session log's (`spend.LOG`), opened and closed by the actions here. The provider's watchdog ends the box at `minutes`,
and the box holds its own `shutdown -h` at the same cap; `stop` keeps its disk where the provider bills a stopped box
for its disk alone, and `start` resumes it; `destroy` closes its session. One box an instance: `--provider KIND` names
one, by default the router's first; each its box in the router's memory (`boxctl.MEMORY`), which the router's placement
reads (a box up is a warm worker).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from fsla_devtools import config, pinned
from fsla_devtools.graph import box_sandbox, boxes, boxlog, spend, warmup

#: the box's layout: its CAS and the actions' directories on one filesystem (the worker hardlinks between them)
BOX_ROOT = "/var/lib/fsla-box"
BOX_CONFIG = "/etc/fsla-box/worker.json"
BOX_CAS_GB = 40
#: the box worker's health listener, on the box's loopback
BOX_HEALTH = 50081
#: THE BOX'S OWN DISK AS A LIVE COPY (the presence rule's, for outputs: fsla_devtools.graph.cache_reach): its worker's
#: NativeLink serves its working store read-only here, on the box's loopback, and the first tunnel forwards the router's
#: `own_port` to it (`tunnel_argv`)
BOX_OWN = 50082
#: the worker's connections to the router through the tunnel: a blob it lacks costs a round trip or two to the desk, so
#: its fetches are many in flight at once over several connections, not one (measured on Modal, 2026-11-29: one
#: connection fetched 36 blobs a second)
TUNNEL_CONNECTIONS = 16
#: THE WORKER'S OWN PING ON ITS CONNECTIONS TO THE ROUTER (T393): its client pings every interval and drops a connection
#: whose answer takes past the timeout; the fork's default, 20 s, is what killed healthy uploads behind a queued window
#: (`router.ping_wait_secs`), so the timeout is several times that wait; a dead tunnel is still found by ssh's
#: `ServerAlive` (`TUNNEL_OPTIONS`) and the router's own pings (`router.upload_listener`)
WORKER_PING_SECS, WORKER_PING_TIMEOUT_SECS = 30, 60
#: THE TUNNELS: ssh connections, each its own TCP flow (one flow carried ~10 MB/s at Modal's 77 ms, the channels of one
#: connection sharing it; 16 connections 18 MB/s, and the line ~50 MB/s to a near edge: fsla-scratch workflows/c7074ef4/
#: cold-inputs-progress.md, 2026-11-29); the first forwards the worker API's port, each other its own port on the box
TUNNELS = 16
#: the box's loopback ports of the tunnels past the first: this plus the tunnel's index
TUNNEL_PORT_BASE = 51100
#: THE TUNNELS' OPEN (`open_tunnel`). A tunnel closed by a cause a wait cures -- the box's sshd not answering its key
#: exchange yet (a box still booting, or sshd dropping connections that arrive together past its MaxStartups) or a port
#: still held (on this machine, the router's end of the box's own disk; on the box, a forward of an earlier session) -- is
#: opened again until the start's budget (`boxes.start_secs` of its kind; `TUNNEL_BUDGET_SECS` where none is given) is
#: spent, each tunnel's next try `TUNNEL_BACKOFF_SECS` after its close, doubling to the second value; a close of any other
#: cause is tried `TUNNEL_TRIES` times in all
TUNNEL_TRIES = 4
TUNNEL_BUDGET_SECS = 120.0
TUNNEL_BACKOFF_SECS = (1.0, 8.0)
#: the tunnels started together, a wave each `TUNNEL_WAVE_SECS`: fewer than sshd's MaxStartups (10 unauthenticated
#: connections by default, past which it drops new ones at random)
TUNNEL_WAVE = 8
TUNNEL_WAVE_SECS = 1.0
#: a tunnel alive this long after its start is open: one whose forward failed has exited by then (`ExitOnForwardFailure`)
TUNNEL_SETTLE_SECS = 3.0
GIB = 1024**3


def _lock(name: str):
    """The lock over one instance's box (`boxctl.Memory.lock`): every action on it holds it, and each instance has its
    own, so a second box of a provider starts while the first does (`max_boxes`)."""
    from fsla_devtools.graph import boxctl

    return boxctl.MEMORY.lock(name)


# -- what the router serves ------------------------------------------------------------------------------------------


def provider_entry(routing: dict | None) -> dict | None:
    """The router's first provider entry (`router.providers`: kind, settings, platforms, scheduler, worker_port), or
    None."""
    from fsla_devtools.graph import router

    if not routing:
        return None
    found = router.providers(routing)
    return found[0] if found else None


def grants_of(names: list[str]) -> set[str]:
    """The grants of the `router.gpu_platforms` entries named."""
    return {g for p in config.machine("router.gpu_platforms") or [] if p["name"] in names for g in p.get("grants", [])}


def tunnel_ports(provider: dict) -> list[int]:
    """The box's loopback ports the tunnels forward to the provider's server, the worker API's first."""
    return [provider["worker_port"], *(TUNNEL_PORT_BASE + i for i in range(1, TUNNELS))]


def worker_config(provider: dict, volume: str | None = None) -> dict:
    """NativeLink's config on the box, from the router's contract: its CAS derived from its entry's reach
    (fsla_devtools.graph.cache_reach.worker_chain: `provider["reach"]`) -- its own disk (the working store) first, its
    own tiers (a `volume`, a filesystem that outlives the box, evicting nothing itself: its provider bounds it), this
    machine's tiers it reads through the router's server (the tunnels), BuildBuddy itself last where it reads it
    (`router.direct`: read-only, on the providers' key, its place `router._key`, filled at the worker's start into
    memory alone: `_worker_up`), what it reads there never copied to the router; its outputs written to the tiers it
    writes and its action results to the router's AC, the worker on that server's worker API with
    `router.worker_properties`, each action through the one entrypoint (fsla_devtools.graph.worker), in the box's worker
    container (`worker_spec`) or Modal's sandbox."""
    from fsla_devtools.graph import cache_reach, router
    from fsla_devtools.graph import worker as one

    desk = f"grpc://127.0.0.1:{provider['worker_port']}"
    #: one endpoint a tunnel (`tunnel_ports`): each its own TCP flow, which one ssh connection's channels share
    grpc = {"instance_name": "", "endpoints": [{"address": f"grpc://127.0.0.1:{port}",
                                                "http2_keepalive_interval_s": WORKER_PING_SECS,
                                                "http2_keepalive_timeout_s": WORKER_PING_TIMEOUT_SECS}
                                               for port in tunnel_ports(provider)],
            "connections_per_endpoint": max(1, TUNNEL_CONNECTIONS // TUNNELS)}
    names = [p["name"] for p in provider["platforms"]]
    #: a step's longest run on the box: the box's lifetime (its start's cap), each step's own timeout enforced within it
    lifetime = boxes.filled(boxes.schema(provider["kind"], provider["settings"]), provider["settings"])["minutes"] * 60
    direct = provider.get("buildbuddy")
    disk = {"filesystem": {"content_path": f"{BOX_ROOT}/cas", "temp_path": f"{BOX_ROOT}/tmp-cas",
                           "eviction_policy": {"max_bytes": one.store_bytes(BOX_CAS_GB * GIB)}}}
    own = {"disk": {"ref_store": {"name": "BOX_DISK"}}}
    #: the volume's store is a named store the chain reaches by ref_store: NativeLink's ref_store does not claim
    #: file-update optimization and a bare filesystem store does, which would have the action's output file moved into
    #: the Volume out of `work_directory`, a rename across devices; behind a ref the chain streams a copy to it
    volume_store = None
    if volume:
        volume_store = {"name": "VOLUME", "filesystem": {"content_path": f"{volume}/cas", "temp_path": f"{volume}/tmp-cas",
                                                         "eviction_policy": {"max_bytes": 0}}}
        own["volume"] = {"ref_store": {"name": "VOLUME"}}
    missing = [n for n in provider["reach"]["reads"] if n in provider["reach"]["own"] and n not in own]
    if missing:
        raise SystemExit(f"the {provider['kind']} entry reads {missing}, which its boxes do not have")
    bb_cas = {"grpc": {"instance_name": "", "endpoints": [router._endpoint(direct["endpoint"])], "store_type": "cas",
                       "connections_per_endpoint": cache_reach.BUILDBUDDY_CONNECTIONS,
                       "headers": {router.HEADER: router._key(direct["key_file"])}}} if direct else None
    box_cas = cache_reach.worker_chain(provider["kind"], provider["reach"], own, {"ref_store": {"name": "ROUTER_CAS"}},
                                       bb_cas)
    settings = boxes.filled(boxes.schema(provider["kind"], provider["settings"]), provider["settings"])
    gpu_slots = max((int(v["values"][0]) for k, v in router.worker_properties(provider).items()
                     if k in router.CONSUMABLE), default=1)
    return {
        "stores": [
            {"name": "BOX_DISK", **disk},
            *([volume_store] if volume_store else []),
            {"name": "ROUTER_CAS", "grpc": {**grpc, "store_type": "cas"}},
            {"name": "ROUTER_AC", "grpc": {**grpc, "store_type": "ac"}},
            {"name": "BOX_CAS", **box_cas},
        ],
        "workers": [{"local": {
            "name": "-".join(names) + "-",
            "worker_api_endpoint": {"uri": desk},
            "cas_fast_slow_store": "BOX_CAS",
            "upload_action_result": {"ac_store": "ROUTER_AC"},
            "work_directory": f"{BOX_ROOT}/work",
            "entrypoint": f"{one.LAYER}/bin/fsla-action",
            "max_action_timeout_s": lifetime,
            "additional_environment": {**boxes.STEP_ENV, **one.NEEDS_ENV},
            "platform_properties": router.worker_properties(provider),
            #: a box running CPU work runs its CPU slots beside its GPU slots, and no more
            **({"max_inflight_tasks": settings["cpu_slots"] + gpu_slots} if provider.get("cpu") else {}),
        }}],
        "servers": [{"name": "health", "listener": {"http": {"socket_address": f"127.0.0.1:{BOX_HEALTH}"}},
                     "services": {"health": {}}},
                    {"name": "own", "listener": {"http": {"socket_address": f"127.0.0.1:{BOX_OWN}"}},
                     "services": {"cas": [{"instance_name": "", "cas_store": "BOX_DISK"}],
                                  "bytestream": [{"instance_name": "", "cas_store": "BOX_DISK"}],
                                  "capabilities": [{"instance_name": ""}]}}],
    }


# -- the prepared image ----------------------------------------------------------------------------------------------

#: THE BOX'S WORKER CONTAINER (the one shape, fsla_devtools.graph.worker): its name, where its image's tag is written by
#: the recipe, the layer's folder on the box (what the image copies), and the worker's settings folder mounted at
#: `worker.ETC` and the relays' sockets
WORKER_CONTAINER = "fsla-worker"
WORKER_IMAGE_FILE = "/etc/fsla-box/worker-image"
LAYER_DIR = "/var/lib/fsla-box-layer"
WORKER_ETC = "/etc/fsla-box/worker-etc"
SOCK = f"{BOX_ROOT}/sock"
HOST_RELAYS = "/etc/fsla-box/host-relays.json"
#: BUILDBUDDY THROUGH THE BOX'S RELAY (A0, GPU session 4: under `--network none` the container resolved no BuildBuddy, so
#: an input held there alone was MISSING): its endpoint's name is the container's loopback, where its relay listens
#: (`BUILDBUDDY_PORT`) and carries each connection to the box's own `remote` relay, which connects to BuildBuddy itself
#: (fsla_devtools.graph.worker_program.ALLOWED_REMOTES, an allowlist of one); TLS end to end
BUILDBUDDY_HOST, BUILDBUDDY_PORT = "remote.buildbuddy.io", 443
BUILDBUDDY_HOSTS = {BUILDBUDDY_HOST: "127.0.0.1"}


def worker_spec(image: str = "@IMAGE@"):
    """THE BOX'S WORKER CONTAINER (fsla_devtools.graph.container.Spec): the one image (`image`: the recipe's tag, read
    from `WORKER_IMAGE_FILE` when it starts), every GPU, the box's root and its marks, its settings and the host agent's
    directory mounted, the box's security options (`box_sandbox.BOX_OPTS`), its worker on `BOX_CONFIG`."""
    from fsla_devtools.graph import container, worker

    agent = server_dir()
    return container.Spec(
        name=WORKER_CONTAINER, image=image,
        command=[f"{worker.LAYER}/bin/fsla-worker", "run", "--nativelink", f"{worker.LAYER}/bin/nativelink", BOX_CONFIG,
                 f"{worker.ETC}/relays.json"],
        mounts=[(BOX_ROOT, BOX_ROOT, False), (boxes.MARKS, boxes.MARKS, False), ("/etc/fsla-box", "/etc/fsla-box", True),
                (WORKER_ETC, worker.ETC, True), (agent, agent, True)],
        gpu="all", pids=None, opts_file=box_sandbox.BOX_OPTS, ipc_host=True, hosts=dict(BUILDBUDDY_HOSTS), cdi=True)


#: THE SANDBOX'S CHECK in the worker's own container shape (the recipe's `sandbox-check` step): Bazel's linux-sandbox
#: running a trivial command with the entrypoint's features (`worker.ACTION`: its own mount, pid, user and network
#: namespaces, a fresh proc), refused at the prepare with the container's proc mounts where it cannot -- on stderr,
#: which the start's report keeps (`refreshed`) -- never first found by an action (GPU session 4)
SANDBOX_CHECK = ("mkdir -p /tmp/r/w && @LS@ -h /tmp/r -W /tmp/r/w -M /bin -m /bin -M /usr -m /usr -M /lib -m /lib "
                 "-M /lib64 -m /lib64 -N -H -R -- /bin/true || { echo 'the sandbox check failed; the proc mounts:' >&2; "
                 "grep ' /proc' /proc/self/mountinfo >&2; exit 1; }")


def sandbox_check_spec(image: str = "@IMAGE@"):
    """The worker container's spec (`worker_spec`) running the sandbox's check (`SANDBOX_CHECK`) once."""
    import dataclasses

    from fsla_devtools.graph import worker

    return dataclasses.replace(worker_spec(image), name="fsla-sandbox-check", command=[
        "/bin/sh", "-c", SANDBOX_CHECK.replace("@LS@", f"{worker.LAYER}/bin/linux-sandbox")])


#: A BOX'S CARD as its entrypoint names it: the machine's one card, by the uuid its host agent knows (a Modal sandbox's,
#: a one-card box's), so its GPU lock is that card's as on the desk; every card where the box has several
MACHINE_CARD = "machine"


def worker_files(provider: dict) -> dict[str, str]:
    """The box worker's settings, written at each start beside its config: its entrypoint's (`worker.action_env`: its
    provider's sandbox, its card (`MACHINE_CARD`), its slots, the idle marks) and its relays, the container's and the
    box's."""
    from fsla_devtools.graph import router, worker

    slots = max((int(v["values"][0]) for k, v in router.worker_properties(provider).items() if k in router.CONSUMABLE),
                default=1)
    dial = tunnel_ports(provider)
    expose = {BOX_OWN: BOX_OWN, BOX_HEALTH: BOX_HEALTH}
    remote = buildbuddy_remote(provider)
    return {f"{WORKER_ETC}/action.env": worker.action_env(f"{BOX_ROOT}/work", provider.get("sandbox", []),
                                                          server_dir(), MACHINE_CARD, slots, marks=True,
                                                          name=f"the {provider['kind']} box"),
            f"{WORKER_ETC}/relays.json": worker.relays(SOCK, dial, expose, server_dir(), remote),
            HOST_RELAYS: worker.relays(SOCK, dial, expose, remote=remote)}


def buildbuddy_remote(provider: dict) -> dict[int, str] | None:
    """The box worker's relay to BuildBuddy itself where its entry reads it directly (`provider["buildbuddy"]`:
    `router.direct`), {port: "host:port"}; None else. An endpoint other than `BUILDBUDDY_HOST` is refused: the
    container's host name for it and the relay's allowlist name that one."""
    from urllib.parse import urlsplit

    direct = provider.get("buildbuddy")
    if not direct:
        return None
    url = urlsplit(direct["endpoint"])
    if (url.hostname, url.port or BUILDBUDDY_PORT) != (BUILDBUDDY_HOST, BUILDBUDDY_PORT):
        raise SystemExit(f"the {provider['kind']} entry reads BuildBuddy at {direct['endpoint']}: a box's worker reaches "
                         f"grpcs://{BUILDBUDDY_HOST} alone, through its relay (its container has no network)")
    return {BUILDBUDDY_PORT: f"{BUILDBUDDY_HOST}:{BUILDBUDDY_PORT}"}


#: THE BOX-SIDE IDLE GUARD's unit: from every boot, whatever this machine does (`boxes.IDLE_GUARD`)
_IDLE_UNIT = """[Unit]
Description=fsla box: power off once no action ran for the idle hold, whatever the desk does

[Service]
ExecStart=/usr/local/bin/fsla-box-idle
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""

_WORKER_UNIT = """[Unit]
Description=fsla box: the worker's container (NativeLink's worker of the one image), dialing the router through its relays
After=@AFTER@ network-online.target fsla-box-relay.service
ConditionPathExists=@CONFIG@

[Service]
ExecStartPre=-@STOP@
ExecStartPre=@CDI@
ExecStart=/bin/bash -c 'exec @RUN@'
ExecStop=@STOP@
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
"""
#: the box's end of the worker container's relays (fsla_devtools.graph.worker_program `host`): the tunnels' ports and the
#: worker's own store and health, through the sockets in the box's root
_RELAY_UNIT = """[Unit]
Description=fsla box: the worker container's relays to the tunnels (its only way out)
ConditionPathExists=@RELAYS@

[Service]
ExecStart=/usr/bin/python3 -I @LAYER@/bin/fsla-worker host @RELAYS@
Restart=always
RestartSec=2

[Install]
WantedBy=multi-user.target
"""

#: THE gpu_clock_lock GRANT on a box: steps here may lock the SM clock (Blake, 2026-11-29) -- the host agent as a system
#: service (fsla_devtools.agent: root, its socket in the agent's directory, counted by its holders' connections: the
#: first locks, the last one out resets, a dead holder's clock reset at once); nothing locks it at boot. An earlier
#: recipe's grant, a sudoers rule allowing the worker's user nvidia-smi -lgc and -rgc, is removed
CLOCK_SUDOERS = "/etc/sudoers.d/fsla-box-clock"
AGENT_UNIT = "/etc/systemd/system/fsla-host-agent.service"
_AGENT_UNIT = """[Unit]
Description=fsla box: the host agent (the box's quiet lock and, granted, its SM clock lock, over its socket in @DIR@)
Before=fsla-box-worker.service

[Service]
ExecStart=@ARGV@
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
"""
#: the worker's user: the image names none, so root (an executor never overrides the image's user)
WORKER_USER = "root"
#: the guard a box of an earlier recipe held at boot (the clock locked at its maximum), removed and its clock reset
_OLD_CLOCK = ("systemctl disable --now fsla-box-clock.service 2>/dev/null || true\n"
              "rm -f /usr/local/bin/fsla-box-clock /etc/systemd/system/fsla-box-clock.service\n"
              "systemctl daemon-reload\n")
#: the recipe's digest on a prepared box: a box whose image an earlier recipe prepared is prepared again
RECIPE_MARK = "/etc/fsla-box/recipe"
#: the NativeLink release a box holds, its archive's digest (the pin's `asset_sha256`)
NATIVELINK_MARK = "/etc/fsla-box/nativelink-release"


#: THE BOX'S TCP (T396): one upload flow through a tunnel moved 0.3 MB/s at ~175 ms (T393: ~60 KB in flight, two flows
#: each at the rate, so per flow, not the line; the relays copy 256 KiB blocks unwaited, ssh's channel window is 2 MiB =
#: 11 MB/s at 175 ms, so neither is the limit). The sender of an upload is the box's sshd: its CUBIC window collapses
#: on the WAN's loss/reordering (Mathis: 1448 B / 0.175 s * 1.22 / sqrt(p) = 0.3 MB/s at p = 0.1 %), so the box sends
#: with BBR (a rate estimate, not a loss halving) under fq, and its buffers may grow to what 175 ms of 100 MB/s holds
BOX_NET_CONF = "/etc/sysctl.d/90-fsla-box-net.conf"
BOX_NET_SYSCTL = (
    "net.core.default_qdisc = fq",
    "net.ipv4.tcp_congestion_control = bbr",
    "net.core.rmem_max = 67108864",
    "net.core.wmem_max = 67108864",
    "net.ipv4.tcp_rmem = 4096 131072 67108864",
    "net.ipv4.tcp_wmem = 4096 262144 67108864",
)


def net_step() -> str:
    """The recipe's `net` step: BBR under fq and large TCP buffers, now and at every boot (a kernel without BBR keeps its
    congestion control; the step says which one the box has)."""
    lines = "\n".join(BOX_NET_SYSCTL)
    return ("step net\n"
            "modprobe tcp_bbr 2>/dev/null || true\n"
            "echo tcp_bbr > /etc/modules-load.d/fsla-box-net.conf\n"
            f"cat > {BOX_NET_CONF} <<'FSLA_EOF'\n{lines}\nFSLA_EOF\n"
            f"sysctl -q -p {BOX_NET_CONF} 2>&1 || true\n"
            "dev=$(ip -o route show default 2>/dev/null | sed -n 's/.* dev \\([^ ]*\\).*/\\1/p' | head -1); "
            "[ -z \"$dev\" ] || tc qdisc replace dev \"$dev\" root fq 2>/dev/null || true\n"
            "echo \"tcp: $(sysctl -n net.ipv4.tcp_congestion_control) $(sysctl -n net.core.default_qdisc)\"\n")


def prepare_script(grants: set[str]) -> str:
    """The prepared image's recipe, run as root on a box (idempotent): the container runtime and its GPU support where
    the image lacks them, the pinned devbox_base, the pinned NativeLink, the worker image (the base and the worker layer,
    fsla_devtools.graph.worker), the worker's and its relays' units, and the guards the platforms grant."""
    from fsla_devtools.graph import container, worker

    #: a box's runtime is the default one (a provider's machine is its own; this machine's config names its own)
    runtime = container.runtime(container.DEFAULT)
    image = worker.base_image()
    tag = worker.image_tag()
    nl = pinned.read_pin("nativelink")

    def heredoc(path: str, text: str, mode: str = "0644") -> str:
        return f"cat > {path} <<'FSLA_EOF'\n{text.rstrip()}\nFSLA_EOF\nchmod {mode} {path}\n"

    from fsla_devtools import agent

    argv = " ".join([str(agent.INSTALLED), "serve", "--idle-secs", "0", "--gpu-slots",
                     str(config.MACHINE["agent"]["gpu_shared_slots"].default),
                     *(f'"--level={card}={mhz}"' for card, mhz in sorted(config.LEVELS.items()))])
    #: THE HOST AGENT ON EVERY BOX (Blake, 2026-11-29: one host agent serves every lock, on every machine that builds):
    #: the quiet lock every action's entrypoint holds (`boxes.QUIET_HOLD`), and the clock lock where the platforms grant
    #: `gpu_clock_lock` -- else its clock backend is none, so it offers no clock lock
    if "gpu_clock_lock" not in grants:
        argv += " --clock none"
    clock = ("step agent\n" + _OLD_CLOCK + f"rm -f {CLOCK_SUDOERS}\nnvidia-smi -rgc >/dev/null\n"
             "command -v python3 >/dev/null || (apt-get update -qq && apt-get install -y -qq python3-minimal >/dev/null)\n"
             + heredoc(str(agent.INSTALLED), agent.SERVER.read_text(), "0755")
             + heredoc(AGENT_UNIT, _AGENT_UNIT.replace("@DIR@", server_dir()).replace("@ARGV@", argv))
             + "systemctl daemon-reload; systemctl enable fsla-host-agent.service; systemctl restart "
             "fsla-host-agent.service\n"
             f"for i in $(seq 50); do {agent.INSTALLED} offers >/dev/null && break; sleep 0.2; done\n"
             f"{agent.INSTALLED} offers\n")
    counters = (
        "step counters\n"
        "echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' > /etc/modprobe.d/fsla-box-profiling.conf\n"
        "if grep -q 'RmProfilingAdminOnly: 1' /proc/driver/nvidia/params 2>/dev/null; then\n"
        "  # the setting is read at the module's load: reloaded now where nothing holds it, else at the next boot\n"
        "  (systemctl stop nvidia-persistenced 2>/dev/null; rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia && "
        "modprobe nvidia && modprobe nvidia_uvm; systemctl start nvidia-persistenced 2>/dev/null; true)\n"
        "fi\n"
        "grep RmProfilingAdminOnly /proc/driver/nvidia/params || true\n") if "gpu_counters" in grants else ""
    body = (
        "#!/bin/bash\n"
        "# THE BOX'S PREPARED IMAGE (fsla_devtools.graph.gpu.prepare_script, `bazel --gpu prepare`): run as root on a box\n"
        "# booted from the provider's GPU image or one this made; idempotent\n"
        "set -euo pipefail\nexport DEBIAN_FRONTEND=noninteractive\n"
        "step() { echo \"== $1 ($(date -u +%T))\"; }\n"
        f"mkdir -p {BOX_ROOT}/cas {BOX_ROOT}/tmp-cas {BOX_ROOT}/work /etc/fsla-box\n"
        f"step {runtime.name}\n"
        + runtime.install_shell() +
        "step image\n"
        f"{runtime.pull_shell(image)}\n"
        "step nativelink\n"
        #: the release installed is named by its archive's digest: every fork release says the same `--version` (live,
        #: 2026-11-29: a box's image held fsla.1 under a pin of fsla.5, and a version check never replaced it)
        f"if [ \"$(cat {NATIVELINK_MARK} 2>/dev/null)\" != {nl['asset_sha256']} ]; then\n"
        f"  curl -fsSL -o /tmp/nativelink.tar.gz {nl['release_url']}\n"
        f"  echo '{nl['asset_sha256']}  /tmp/nativelink.tar.gz' | sha256sum -c - >/dev/null\n"
        "  rm -rf /tmp/nativelink && mkdir -p /tmp/nativelink && tar -xzf /tmp/nativelink.tar.gz -C /tmp/nativelink\n"
        "  # a release with no folder of its own unpacks its binary at the top (fsla_devtools.pinned.install)\n"
        f"  b=/tmp/nativelink/{nl['archive_root']}/{nl['binary_path']}\n"
        f"  [ -f \"$b\" ] || b=/tmp/nativelink/{nl['binary_path']}\n"
        "  install -m 0755 \"$b\" /usr/local/bin/nativelink\n"
        f"  echo {nl['asset_sha256']} > {NATIVELINK_MARK}\n"
        "fi\n"
        "/usr/local/bin/nativelink --version\n"
        "step worker-image\n"
        "command -v python3 >/dev/null || (apt-get update -qq && apt-get install -y -qq python3-minimal >/dev/null)\n"
        + worker.layer_shell(LAYER_DIR)
        + f"{runtime.has_image_shell(tag)} || {runtime.build_shell(image, LAYER_DIR, worker.LAYER, tag)}\n"
        f"echo {tag} > {WORKER_IMAGE_FILE}\n"
        f"({runtime.prune_shell(worker.IMAGE_FAMILY, tag)}) || true\n"
        f"mkdir -p {WORKER_ETC} {SOCK}\n"
        "step profiles\n"
        + heredoc(box_sandbox.BOX_SECCOMP, box_sandbox.seccomp_text())
        #: docker's masks move into the AppArmor profile only where it is loaded; a host without AppArmor keeps them
        + "if [ -d /sys/module/apparmor ]; then\n"
        "  if [ -e /etc/apparmor.d/abi/4.0 ]; then\n"
        + heredoc(box_sandbox.BOX_APPARMOR, box_sandbox.apparmor_profile(True))
        + "  else\n"
        + heredoc(box_sandbox.BOX_APPARMOR, box_sandbox.apparmor_profile(False))
        + "  fi\n"
        f"  apparmor_parser -r {box_sandbox.BOX_APPARMOR}\n"
        f"  echo '{' '.join(box_sandbox.security_opts(True))}' > {box_sandbox.BOX_OPTS}\n"
        "else\n"
        f"  echo '{' '.join(box_sandbox.security_opts(False))}' > {box_sandbox.BOX_OPTS}\n"
        "fi\n"
        f"cat {box_sandbox.BOX_OPTS}\n"
        "step gpu-cdi\n"
        f"{runtime.cdi_shell()}\n"
        "step sandbox-check\n"
        + runtime.run_shell(sandbox_check_spec()).replace("'@IMAGE@'", "@IMAGE@").replace(
            "@IMAGE@", f"$(cat {WORKER_IMAGE_FILE})") + "\n"
        "step units\n"
        + heredoc(boxes.DEADLINE_BIN, boxes.deadline_script(), "0755")
        + "rm -f /usr/local/bin/fsla-box-action /etc/fsla-box/action-image\n"
        + heredoc("/etc/systemd/system/fsla-box-worker.service", _WORKER_UNIT.replace("@CONFIG@", BOX_CONFIG).replace(
            "@AFTER@", runtime.unit_after()).replace("@STOP@", runtime.stop_shell(WORKER_CONTAINER)).replace(
            "@CDI@", f"/bin/bash -c '{runtime.cdi_shell()}'").replace(
            "@RUN@", runtime.run_shell(worker_spec()).replace("'@IMAGE@'", "@IMAGE@").replace(
                "@IMAGE@", f"$(cat {WORKER_IMAGE_FILE})")))
        + heredoc("/etc/systemd/system/fsla-box-relay.service", _RELAY_UNIT.replace("@RELAYS@", HOST_RELAYS).replace(
            "@LAYER@", LAYER_DIR))
        + heredoc("/usr/local/bin/fsla-box-idle", boxes.idle_guard(BOX_ROOT, "systemctl poweroff"), "0755")
        + heredoc("/etc/systemd/system/fsla-box-idle.service", _IDLE_UNIT)
        + "systemctl daemon-reload; systemctl enable fsla-box-relay.service fsla-box-worker.service fsla-box-idle.service\n"
        #: the guard runs from now on a box prepared while it runs, not only from its next boot
        + "systemctl restart fsla-box-idle.service\n"
        + net_step()
        + clock + counters
        + "step check\n"
        f"{runtime.check_shell(tag, 'nvidia-smi --query-gpu=name,driver_version --format=csv,noheader')}\n"
        "echo prepared\n")
    return body + f"echo {recipe_digest(body)} > {RECIPE_MARK}\n"


def server_dir() -> str:
    """The host agent's directory on a box: the default, root's alone (fsla_devtools.agent.server.DEFAULT_DIR)."""
    from fsla_devtools.agent import server

    return server.DEFAULT_DIR


def recipe_digest_of(grants: set[str]) -> str:
    """The digest a box the recipe for `grants` prepared holds."""
    script = prepare_script(grants)
    return script.rsplit("\n", 2)[-2].split()[1]


def recipe_digest(body: str) -> str:
    """The recipe's digest, which a box it prepared holds (`RECIPE_MARK`)."""
    import hashlib

    return hashlib.sha256(body.encode()).hexdigest()[:16]


# -- the state -------------------------------------------------------------------------------------------------------


def _kinds() -> list[str]:
    """The kinds of the router's provider entries, in their order (none off the router)."""
    from fsla_devtools.graph import router

    routing = router.settings()
    return [router.kind_of(e) for e in routing["executors"] if router.is_provider(e)] if routing else []


def _kind(kind: str | None) -> str:
    if kind:
        return kind
    kinds = _kinds()
    return kinds[0] if kinds else "box"


def log_dir() -> Path:
    """Where a box's logs are (`gpu/` in THE ROUTER'S state directory, `router.state_dir()`): its tunnels', its
    minder's, its recipe's run and what it read from BuildBuddy. A BOX IS ITS ROUTER'S (T52): a router's state directory
    is what makes it one, and its boxes are those its providers list labelled with its id (`router.ident`)."""
    from fsla_devtools.graph import router

    folder = router.state_dir() / "gpu"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def other_box_ids(name: str) -> set[str]:
    """The ids of the boxes the router's other instances hold in its memory: a start never takes one."""
    from fsla_devtools.graph import boxctl

    found = set()
    for other in boxctl.MEMORY.names():
        state = boxctl.MEMORY.get(other) if other != name else None
        if state and (state.get("box") or {}).get("id"):
            found.add(str(state["box"]["id"]))
    return found


def read_state(kind: str | None = None) -> dict | None:
    """Instance `kind`'s box as the router's memory holds it (`boxctl.MEMORY`), a copy; None where it holds none."""
    from fsla_devtools.graph import boxctl

    return boxctl.MEMORY.get(_kind(kind))


def write_state(state: dict | None, kind: str | None = None) -> None:
    from fsla_devtools.graph import boxctl

    boxctl.MEMORY.put(_kind(kind), state)


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


#: `up`'s state where its caller gives none: read from this machine's state (a state read as None is no box)
_READ: dict = {}


def _stopped_under(provider, box) -> bool:
    """The provider says (by two reads) that a box that stops is STOPPED."""
    seen = provider.status(box)
    return bool(provider.stops and seen.state == "STOPPED" and seen.verified)


def up(state: dict | None = _READ, kind: str | None = None) -> bool:
    """Whether the box is up for its platforms: running, by this machine's state, and its tunnel open. A state given as
    None is no box -- never the first provider's, which a second provider's start once read as its own."""
    state = read_state(kind) if state is _READ else state
    return bool(state) and state.get("state") == "running" and _alive(state.get("tunnel"))


# -- ssh and the tunnel ----------------------------------------------------------------------------------------------

SSH_OPTIONS = ("-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
               "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15")


#: A TUNNEL'S SSH SURVIVES A STALLED FLOW (T379): it pings every 15 s and is given 8 unanswered (two minutes) before it is
#: dropped, not ssh's default 3 (45 s), which a busy home link's stall (an upload beside others' builds) can exceed
TUNNEL_OPTIONS = ("-o", "ServerAliveCountMax=8", "-o", "TCPKeepAlive=yes")


def _host_port(address: str) -> tuple[str, list[str]]:
    """A box's address, `host` or `host:port` (a box reached through its provider's TCP tunnel), as ssh takes it."""
    host, _, port = address.rpartition(":") if address.count(":") == 1 else (address, "", "")
    return host, (["-p", port] if port else [])


def ssh_argv(settings: dict, address: str, *command: str, user: str = "root") -> list[str]:
    host, port = _host_port(address)
    return ["ssh", "-i", settings["ssh_key"], *port, *SSH_OPTIONS, f"{user}@{host}", *command]


def ssh(settings: dict, address: str, command: str, timeout: int = 600, stdin: str | None = None,
        user: str = "root") -> subprocess.CompletedProcess:
    return subprocess.run(ssh_argv(settings, address, command, user=user), input=stdin, capture_output=True, text=True,
                          timeout=timeout)


def reach(settings: dict, address: str, tries: int = 40, ended=None) -> bool:
    """Root's ssh answers; where only the image's user does, root is given its key. `ended` (a callable, asked every third
    try) says the box is gone from under the ssh (a spot box preempted, 2026-12-02: the loop ran 11 minutes against a
    stopped box): True ends the wait."""
    for i in range(tries):
        if ended and i % 3 == 2 and ended():
            return False
        try:
            if ssh(settings, address, "true", 30).returncode == 0:
                return True
            if i % 3 == 2 and ssh(settings, address, "sudo mkdir -p /root/.ssh && sudo cp ~/.ssh/authorized_keys "
                                  "/root/.ssh/ && sudo systemctl restart ssh", 60, user="ubuntu").returncode == 0:
                continue
        except subprocess.TimeoutExpired:
            pass
        time.sleep(6)
    return False


def tunnel_argv(settings: dict, address: str, worker_port: int, box_port: int | None = None,
                own_port: int | None = None) -> list[str]:
    """A tunnel: the provider's server on the router (its worker API, CAS and AC), at `box_port` (by default the same
    port) on the box's loopback; with `own_port`, the box's own disk (`BOX_OWN`) at that port on this machine's."""
    host, port = _host_port(address)
    own = ["-L", f"127.0.0.1:{own_port}:127.0.0.1:{BOX_OWN}"] if own_port else []
    return ["ssh", "-i", settings["ssh_key"], *port, *SSH_OPTIONS, *TUNNEL_OPTIONS, "-N", "-o", "ExitOnForwardFailure=yes",
            "-R", f"{box_port or worker_port}:127.0.0.1:{worker_port}", *own, f"root@{host}"]


#: WHY A TUNNEL CLOSED, by its ssh's stderr (`_closed_by`): sshd not answering its key exchange yet; this machine's
#: end of a local forward (`-L`) held; the box's end of a remote forward (`-R`) held
_SSHD_NOT_ANSWERING = ("kex_exchange_identification", "ssh_exchange_identification", "banner exchange",
                       "Connection refused", "Connection reset", "Connection closed by", "Connection timed out",
                       "No route to host", "Network is unreachable")
_LOCAL_PORT_HELD = ("Could not request local forwarding", "cannot listen to port")
_BOX_PORT_HELD = ("remote port forwarding failed",)


def _closed_by(said: list[str]) -> str | None:
    """Why a tunnel's ssh closed, by what it said: `sshd` (sshd did not answer its key exchange), `local` (this
    machine's end of its local forward was held), `box` (the box's end of its remote forward was held), or None (any
    other cause, which no wait cures)."""
    text = "\n".join(said)
    for why, marks in (("local", _LOCAL_PORT_HELD), ("box", _BOX_PORT_HELD), ("sshd", _SSHD_NOT_ANSWERING)):
        if any(mark in text for mark in marks):
            return why
    return None


class _Tunnel:
    """One tunnel's ssh: its stderr copied line by line into the tunnels' log under its box port, its last lines kept
    for why it closed (`_closed_by`)."""

    def __init__(self, argv: list[str], log: Path, box_port: int, began: float):
        self.began, self.said = began, []
        self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, start_new_session=True)
        self.copied = threading.Thread(target=self._copy, args=(log, box_port), daemon=True, name="tunnel-log")
        self.copied.start()

    def _copy(self, log: Path, box_port: int) -> None:
        with contextlib.suppress(OSError, ValueError), self.proc.stderr:
            for raw in self.proc.stderr:
                line = raw.decode(errors="replace").rstrip()
                self.said = [*self.said[-19:], line]
                with open(log, "a") as out:
                    out.write(f"{box_port}: {line}\n")

    def ended(self) -> list[str]:
        """What it said, once it has exited (its stderr read to its end)."""
        self.copied.join(2)
        return self.said


def _tunnel_like(pid: int) -> list[str] | None:
    """The command line of process `pid` where it is a tunnel's ssh (`tunnel_argv`), else None."""
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return None
    argv = [w.decode(errors="replace") for w in words if w]
    if argv and Path(argv[0]).name == "ssh" and "-N" in argv and "ExitOnForwardFailure=yes" in argv:
        return argv
    return None


def tunnels_to(worker_port: int, own_port: int | None = None) -> list[int]:
    """Every tunnel's ssh of this machine (`tunnel_argv`) that forwards the server at `worker_port` (its `-R`) or, with
    `own_port`, this machine's `own_port` (its `-L`): the router's own, since both ports are its."""
    mark, local = f":127.0.0.1:{worker_port}", f"127.0.0.1:{own_port}:" if own_port else None
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        argv = None if int(proc.name) == os.getpid() else _tunnel_like(int(proc.name))
        if argv and any(w.endswith(mark) or (local and w.startswith(local)) for w in argv):
            found.append(int(proc.name))
    return found


def _port_held(port: int, mine: set[int]) -> str:
    """THIS MACHINE'S PORT A LOCAL FORWARD NEEDS, HELD: a tunnel's ssh not among `mine` (an earlier tunnel of ours left
    running) is ended, and said; any other holder -- a connection whose own end the port is (the ephemeral range is any
    connection's to take), or another process -- is waited out. Returns what held it."""
    from fsla_devtools.graph import router

    held, pid = router.holder(port)
    if not held:
        return "by nothing once its ssh had closed"
    if pid is not None and pid not in mine and _tunnel_like(pid):
        end_process(pid)
        print(f"gpu: this machine's port {port} was held by an earlier tunnel's ssh (pid {pid}): ended", file=sys.stderr)
        return f"by an earlier tunnel's ssh (pid {pid}), ended"
    return f"by {router._holder(pid)}" if pid is not None else "by a socket no process of this user holds"


def open_tunnel(settings: dict, address: str, entry: dict, kind: str | None = None,
                budget: float | None = None) -> list[int]:
    """THE TUNNELS (`tunnel_ports`), each an ssh of its own; their pids, the worker API's first. An earlier tunnel of
    ours to the same server or port still running is ended first (one left by a start that stopped short holds the
    box's end of its forward and this machine's); they open in waves (`TUNNEL_WAVE`), and one that closes is opened
    again as its cause allows (`_closed_by`, `TUNNEL_TRIES`), until each has stayed open `TUNNEL_SETTLE_SECS` or the
    budget (seconds; `TUNNEL_BUDGET_SECS` where none is given) is spent."""
    log = log_dir() / f"tunnel-{_kind(kind)}.log"
    ports = tunnel_ports(entry)
    own_port = entry.get("own_port")
    for pid in tunnels_to(entry["worker_port"], own_port):
        end_process(pid)
        print(f"gpu: an earlier tunnel's ssh (pid {pid}) to the {_kind(kind)} server still ran: ended", file=sys.stderr)
    budget = TUNNEL_BUDGET_SECS if budget is None else budget
    began = time.monotonic()
    tunnels: list[_Tunnel | None] = [None] * len(ports)
    #: each tunnel's closes, its closes of a cause no wait cures, when its next try may start, and its last close (its
    #: exit, its cause, what it said, what held the port)
    closes, others, due = [0] * len(ports), [0] * len(ports), [began] * len(ports)
    last: list[tuple] = [(None, None, [], "")] * len(ports)
    wave = None
    try:
        while True:
            now = time.monotonic()
            for i, t in enumerate(tunnels):
                if t is None or t.proc.poll() is None:
                    continue
                said = t.ended()
                why = _closed_by(said)
                held = _port_held(own_port, {x.proc.pid for x in tunnels if x}) if why == "local" and own_port else ""
                closes[i] += 1
                others[i] += why is None
                last[i] = (t.proc.returncode, why, said, held)
                due[i] = now + min(TUNNEL_BACKOFF_SECS[0] * 2 ** (closes[i] - 1), TUNNEL_BACKOFF_SECS[1])
                tunnels[i] = None
                if others[i] >= TUNNEL_TRIES:
                    raise SystemExit(_tunnels_failed(address, ports, last[i], i, sum(t is None for t in tunnels),
                                                     now - began, log))
            unopened = [i for i, t in enumerate(tunnels) if t is None or now - t.began < TUNNEL_SETTLE_SECS]
            if not unopened:
                return [t.proc.pid for t in tunnels]
            if now - began >= budget:
                failed = next((i for i in unopened if closes[i]), unopened[0])
                raise SystemExit(_tunnels_failed(address, ports, last[failed], failed, len(unopened), now - began,
                                                 log))
            if wave is None or now - wave >= TUNNEL_WAVE_SECS:
                starting = [i for i, t in enumerate(tunnels) if t is None and due[i] <= now][:TUNNEL_WAVE]
                for i in starting:
                    tunnels[i] = _Tunnel(tunnel_argv(settings, address, entry["worker_port"], ports[i],
                                                     own_port if i == 0 else None), log, ports[i], now)
                wave = now if starting else wave
            time.sleep(0.25)
    except BaseException:
        for t in tunnels:
            if t is not None and t.proc.poll() is None:
                t.proc.terminate()
        raise


def _tunnels_failed(address: str, ports: list[int], last: tuple, i: int, unopened: int, secs: float, log: Path) -> str:
    """Why the tunnels to `address` did not open (`unopened` of them not open): tunnel `i`'s last close (`last`), its
    cause in words."""
    code, why, said, held = last
    cause = {"sshd": "the box's sshd did not answer its key exchange",
             "local": f"this machine's port of the box's own disk was held, {held}",
             "box": "the box's end of its forward was held (an earlier session's)"}.get(why, "its ssh closed")
    return (f"{unopened} of the {len(ports)} tunnels to {address} not open after {secs:.0f} s; the one at box port "
            f"{ports[i]}: {cause} (exit {code}: {said[-1] if said else 'it said nothing'}); {log}")


def close_tunnel(state: dict) -> None:
    pids = [state.get("tunnel"), *state.get("tunnels", [])]
    for pid in pids:
        if _alive(pid):
            os.kill(pid, signal.SIGTERM)
    for pid in pids:
        for _ in range(50):
            if not _alive(pid):
                break
            time.sleep(0.1)
    state["tunnel"], state["tunnels"] = None, []


def stray_tunnels(name: str) -> list[int]:
    """THE TUNNELS AN EARLIER PROCESS OF THIS ROUTER LEFT to instance `name`'s box (a restart ends the router's process,
    never its tunnels' ssh): every ssh of this machine whose command line is a tunnel (`tunnel_argv`) to the instance's
    worker port or its own port, which are this router's own (`tunnels_to`). The boot ends them before it opens its own
    (`boxctl.Controller.boot`), and so does every open of the tunnels (`open_tunnel`)."""
    try:
        _, _, _, entry = _served(name)
    except SystemExit:
        return []
    return tunnels_to(entry["worker_port"], entry.get("own_port"))


def end_process(pid: int) -> None:
    """A process ended: TERM, then KILL after 5 s."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if not _alive(pid):
            return
        time.sleep(0.1)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal.SIGKILL)


# -- the lifecycle ---------------------------------------------------------------------------------------------------


def _served(kind: str | None = None) -> tuple[str, dict, list[str], dict]:
    """A provider entry of the router (`kind`'s, by default the first): its kind, its settings filled, its platforms'
    names, and the entry. `kind` may name one of an entry's boxes (`max_boxes`, `router.instance_name`: `nebius-2`); the
    kind alone is its first. The entry's `name` is the box's, its memory's and its logs' (`log_dir`)."""
    from fsla_devtools.graph import router

    routing = router.settings()
    found = [e for e in (router.providers(routing) if routing else []) if kind in (None, e["kind"], e["name"])]
    if not found:
        raise SystemExit(f"bazel --gpu: router.router serves no {kind or 'box'} provider "
                         "(docs/specs/router/gpu-boxes.md#gpu-boxes)")
    entry = found[0]
    kind = entry["kind"]
    settings = boxes.filled(boxes.schema(kind, entry["settings"]), entry["settings"])
    return kind, settings, [p["name"] for p in entry["platforms"]], entry


def _commands(provider: object) -> dict:
    """The worker's commands on the provider's boxes (`boxes.WORKER`, systemd's, unless the provider has its own)."""
    return getattr(provider, "worker", boxes.WORKER)


def _mark(state: dict, phase: str) -> None:
    box = state["box"]
    #: a phase seen again (a second start's reach) keeps its first time, the later one numbered
    n = sum(1 for k in box["phases"] if k == phase or k.startswith(phase + " "))
    phase = phase if not n else f"{phase} {n + 1}"
    box["phases"][phase] = round(time.time() - box["created"], 1)
    print(f"gpu: {phase} at {box['phases'][phase]:.0f} s", file=sys.stderr)


#: THE PROVIDERS' KEY ON A BOX (Blake, 2026-11-29: in memory alone, never its disk): the filled config in a tmpfs, the
#: worker's config path a link to it; a provider whose box holds the key itself (`key_env`, Modal's secret) gets the
#: config with this place for it, filled there
BOX_MEMORY_CONFIG = "/run/fsla-box/worker.json"
KEY_PLACE = "@@BUILDBUDDY_KEY@@"
#: the worker's start, on the box (the BuildBuddy count's epoch: `buildbuddy_egress`)
STARTED = "/run/fsla-box/worker-started"


def _worker_failed(done: subprocess.CompletedProcess) -> str:
    """What a failed worker start says (T429: it said nothing but 'did not start' for an empty stderr): the ssh's exit
    code (255 is ssh's own: the connection), its stdout and stderr, bounded, and the step the box's command reached
    (its exit code: 9 the key's place, else the restart's)."""
    step = {255: "the ssh connection (dropped or refused)", 9: "the config's key place (no tmpfs, or no key)"}.get(
        done.returncode, "the box's command (config written, worker restart or its check)")
    out, err = (done.stdout or "")[-600:].strip(), (done.stderr or "")[-600:].strip()
    return (f"the worker did not start on the box: ssh exit {done.returncode} at {step}; "
            f"stderr: {err or '(empty)'}; stdout: {out or '(empty)'}")


def _worker_up(settings: dict, address: str, entry: dict, provider: object | None = None) -> None:
    """The worker's config on the box and the worker restarted on it; a config holding the providers' key
    (`router.direct`) goes to the box's memory, never its disk (`BOX_MEMORY_CONFIG`, `KEY_PLACE`)."""
    from fsla_devtools.graph import router
    from fsla_devtools.graph import worker as one

    text = json.dumps(worker_config(entry, getattr(provider, "volume", None)), indent=1)
    #: the worker's settings beside its config (no key in them): the container's and its relays' on a box, the
    #: entrypoint's alone in a sandbox that is the container (Modal's)
    files = worker_files(entry)
    if hasattr(provider, "setup"):
        files = {f"{one.ETC}/action.env": files[f"{WORKER_ETC}/action.env"]}
    written = "".join(f"mkdir -p {Path(path).parent} && cat > {path} <<'FSLA_WORKER_EOF'\n{body}FSLA_WORKER_EOF\n"
                      for path, body in files.items())
    restart = f"touch {STARTED} && {_commands(provider)['restart']}"
    restart = f"{{ {written}}} && {restart}"
    if not router._PLACEHOLDER.search(text):
        command, stdin = f"mkdir -p /etc/fsla-box /run/fsla-box && cat > {BOX_CONFIG} && {restart}", text
    elif getattr(provider, "key_env", None):
        command = f"mkdir -p /etc/fsla-box /run/fsla-box && cat > {BOX_CONFIG} && {restart}"
        stdin = router._PLACEHOLDER.sub(json.dumps(KEY_PLACE), text)
    else:
        stdin, _ = router.filled(text)
        command = (f"mkdir -p /etc/fsla-box /run/fsla-box && [ \"$(stat -f -c %T /run/fsla-box)\" = tmpfs ] || "
                   "{ echo 'the box has no tmpfs at /run: the key is not written' >&2; exit 9; }; "
                   f"(umask 077 && cat > {BOX_MEMORY_CONFIG}) && ln -sfn {BOX_MEMORY_CONFIG} {BOX_CONFIG} && {restart}")
    done = ssh(settings, address, command, 120, stdin=stdin)
    del stdin
    if done.returncode:
        raise SystemExit(_worker_failed(done))


#: THE WARM-UP ON A BOX (fsla_devtools.graph.warmup): where its program is written, and how long it may take before the
#: start goes on without it (what it has not stored comes over the link, as without it)
WARM_AT = "/run/fsla-box/warm"
WARM_SECS = 1200


def warm(kind: str, provider: object, settings: dict, address: str) -> dict | None:
    """THE PROVIDER'S WARM-UP, a step of its start before its worker starts (fsla_devtools.graph.warmup): every
    archive the workspaces recorded (`warmup.manifest`) fetched from its origin by the box itself, over ssh at
    `address`, and stored by digest in its own store that outlives it -- the worker's CAS on its disk (`BOX_ROOT`), or
    the provider's own (`warm_store`: Modal's Volume). Its window (`began`, `ended`) and what it did; None where nothing
    is recorded. A failed warm-up fails no start."""
    from fsla_devtools.graph import worker

    held = warmup.manifest()
    if not held["archives"]:
        return None
    began = time.time()
    cas, cap = getattr(provider, "warm_store", (f"{BOX_ROOT}/cas", worker.store_bytes(BOX_CAS_GB * GIB)))
    try:
        done = ssh(settings, address, "bash -s", WARM_SECS, stdin=warmup.program(held, cas, cap, WARM_AT))
        found = warmup.report(done.stdout) or {"error": f"exit {done.returncode}: {done.stderr.strip()[-300:]}"}
    except subprocess.TimeoutExpired:
        found = {"error": f"not done in {WARM_SECS} s: the worker starts on what it stored"}
    ended = time.time()
    out = {"began": round(began, 1), "ended": round(ended, 1), "secs": round(ended - began, 1),
           **{k: found[k] for k in ("archives", "skipped", "fetched", "failed", "bound", "fetched_bytes",
                                     "blobs_written", "bytes_written", "bytes_after", "error") if k in found}}
    said = (f"error: {found['error']}" if "error" in found else
            f"{found.get('fetched', 0)} of {found.get('archives', 0)} archives fetched "
            f"({found.get('fetched_bytes', 0) / 1e6:.0f} MB from their origins), {found.get('skipped', 0)} held, "
            f"{found.get('failed', 0)} failed; {found.get('bytes_written', 0) / 1e6:.0f} MB stored")
    print(f"gpu: the {kind} provider's warm-up, {out['secs']:.0f} s: {said}", file=sys.stderr)
    return out


#: THE BUILDBUDDY COUNT on the box: the blobs its own CAS took since the worker started (`STARTED`) that a Volume did
#: not hold before it, by name (`<hash>-<size>-<generation>`); the router's copy is subtracted on this machine
_EGRESS = r"""
import json, os, sys
root, volume, started = sys.argv[1], sys.argv[2], os.stat(sys.argv[3]).st_mtime
def names(top, newer):
    out = {}
    for d, _, files in os.walk(top):
        for f in files:
            try:
                st = os.stat(os.path.join(d, f))
            except OSError:
                continue
            if (st.st_mtime >= started) == newer:
                out[f.rsplit("-", 1)[0]] = st.st_size
    return out
taken = names(root + "/cas", True)
held = names(volume + "/cas", False) if volume != "-" else {}
print(json.dumps({k: v for k, v in taken.items() if k not in held}))
"""


#: FindMissingBlobs is a unary REAPI call. The router runs under the machine's standard-library Python. Use curl's
#: HTTP/2 client on loopback, with one uncompressed gRPC message each way. Both messages repeat Digest in field 2.
#: Each SHA-256 Digest fits a one-byte length. Match replies against the batch, so a bad or partial reply loses the
#: reading instead of counting a cache hit as a BuildBuddy read.
EGRESS_BATCH = 1024


def _digest_field(key: str) -> bytes:
    digest, size = key.split("-")
    if len(digest) != 64 or not 0 <= int(size) < 1 << 63:
        raise ValueError("invalid blob name")
    data = bytearray(b"\x0a\x40" + digest.encode("ascii"))
    n = int(size)
    if n:
        data.append(0x10)
        while n >= 128:
            data.append(128 | (n & 127))
            n >>= 7
        data.append(n)
    return bytes((0x12, len(data))) + data


def _missing(port: int, keys: list[str], deadline: float) -> list[str]:
    """The worker port serves just this machine's tiers. The Bazel port would also find BuildBuddy's own copies."""
    fields = {_digest_field(key): key for key in keys}
    body = b"".join(fields)
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    reply = subprocess.run(
        ["curl", "-q", "-fsSi", "--noproxy", "*", "--http2-prior-knowledge", "-H", "content-type: application/grpc",
         "-H", "te: trailers", "--data-binary", "@-",
         f"http://127.0.0.1:{port}/build.bazel.remote.execution.v2.ContentAddressableStorage/FindMissingBlobs"],
        input=b"\x00" + len(body).to_bytes(4, "big") + body, timeout=left, capture_output=True, check=True)
    _, _, frame = reply.stdout.partition(b"\r\n\r\n")
    end = 5 + int.from_bytes(frame[1:5], "big")
    if frame[:1] != b"\x00" or b"grpc-status: 0" not in frame[end:].splitlines():
        raise ValueError("no successful FindMissingBlobs reply")
    missing = []
    pos = 5
    while pos < end:
        following = pos + 2 + frame[pos + 1]
        if following > end:
            raise ValueError("truncated digest")
        missing.append(fields.pop(frame[pos:following]))
        pos = following
    return missing


def _local_port() -> int | None:
    """Use a worker endpoint covering all local tiers or skip this reading. Never enumerate a live CAS directory."""
    from fsla_devtools.graph import router

    routing = router.settings()
    tiers = {t["name"] for t in routing["cache"] if "path" in t}
    return next((p["worker_port"] for p in router.providers(routing) if tiers.issubset(p["reach"]["reads"])), None)


#: THE BUILDBUDDY COUNT'S BOUND AT A STOP (`stop`): the count scans the box's CAS over ssh (six minutes once, while the
#: box's own guard was powering it off), so a stop counts beside its provider's stop, never before it, for at most this
EGRESS_STOP_SECS = 60
#: THE COUNT'S BOUND AT A STATUS (`status`): a status that prints a line and waits for the box's CAS scan hung past 150 s
#: once, so it counts for at most this, and says so where the box did not answer in time
EGRESS_STATUS_SECS = 30


def buildbuddy_egress(settings: dict, address: str, provider: object | None = None, secs: int = 300) -> dict | None:
    """THE BUILDBUDDY COUNT (Blake, 2026-11-29: count and log what the providers read from BuildBuddy): what the box's
    CAS took since its worker started that neither the router's copy nor a Volume held -- read from BuildBuddy
    directly, its egress -- `{"blobs", "bytes"}`; None if the box or the local index cannot answer in time."""
    deadline = time.monotonic() + secs
    volume = getattr(provider, "volume", None) or "-"
    try:
        done = ssh(settings, address, f"python3 -I - {BOX_ROOT} {volume} {STARTED}", secs, stdin=_EGRESS)
        if done.returncode:
            return None
        taken = json.loads(done.stdout.strip().splitlines()[-1])
        port = _local_port()
        if port is None:
            return None
        keys = list(taken)
        direct = [key for i in range(0, len(keys), EGRESS_BATCH)
                  for key in _missing(port, keys[i:i + EGRESS_BATCH], deadline)]
        return {"blobs": len(direct), "bytes": sum(taken[k] for k in direct)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError, TypeError):
        return None


def _log_egress(name: str, kind: str, settings: dict, state: dict, provider: object, secs: int = 300) -> None:
    """The count, printed and appended to `gpu/<kind>-buildbuddy.log` (one JSON line a reading), the box given `secs`
    to answer."""
    from fsla_devtools.graph import router

    box = state["box"]
    if state.get("state") != "running" or not box.get("address") or not router.direct(router.settings(), kind):
        return
    count = buildbuddy_egress(settings, box["address"], provider, secs)
    if count is None:
        print("gpu: the BuildBuddy count is unavailable", file=sys.stderr)
        return
    print(f"gpu: read from BuildBuddy since the worker started: {count['bytes'] / 1e6:.1f} MB in {count['blobs']} "
          "blobs", file=sys.stderr)
    with open(log_dir() / f"{name}-buildbuddy.log", "a") as log:
        log.write(json.dumps({"t": round(time.time()), "box": box["id"], **count}) + "\n")
    state["buildbuddy"] = count


def registered(settings: dict, address: str, secs: int = 120, provider: object | None = None) -> bool:
    """The box's worker connected to the router's worker API (its own log says so)."""
    deadline = time.time() + secs
    while time.time() < deadline:
        done = ssh(settings, address, _commands(provider)["registered"], 60)
        if done.returncode == 0 and done.stdout.strip() not in ("", "0"):
            return True
        time.sleep(3)
    return False


# -- the idle hold ---------------------------------------------------------------------------------------------------

#: how often the minder reads a box's marks, seconds
MIND_SECS = 15


def marks_command() -> str:
    """What the minder reads on a box: its last action's time, whether an action is in its work directory, and the
    box's clock."""
    m = boxes.MARKS
    #: one line a mark, whatever newline each command ends in (`$(...)` drops it)
    return (f"echo \"$(stat -c %Y {m}/last-action 2>/dev/null)\"; "
            f"echo \"$(ls -A {BOX_ROOT}/work 2>/dev/null | head -1)\"; date +%s")


def read_marks(text: str) -> dict:
    """`marks_command`'s reply: `last` (its last action's start, or None), `busy`, `now` (the box's clock), every time
    on this machine's clock."""
    lines = (text.split("\n") + [""] * 3)[:3]
    last, busy, now = (line.strip() for line in lines)
    offset = time.time() - float(now) if now else 0.0
    return {"last": float(last) + offset if last else None, "busy": bool(busy), "now": time.time()}


def write_hold(settings: dict, address: str, hold: int) -> bool:
    """The idle hold written to the box (`boxes.HOLD_FILE`), which its own idle guard reads."""
    try:
        return ssh(settings, address, f"mkdir -p {Path(boxes.HOLD_FILE).parent} && echo {int(hold)} > {boxes.HOLD_FILE}",
                   60).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _arm_minder(name: str) -> object:
    """The minder, a thread of the router's process (`boxctl.arm_minder`): `mind`."""
    from fsla_devtools.graph import boxctl

    return boxctl.arm_minder(name, log_dir() / f"minder-{name}.log")


def priced_provider(kind: str, settings: dict) -> object:
    """The provider with its real price read (`price`: Nebius's spot price, Modal's rates), so that `cost` counts actual
    dollars (Blake, 2026-12-02); a price that is not read leaves `cost` at the provider's cap prices, said once."""
    provider = boxes.provider(kind, settings)
    if not hasattr(provider, "price"):
        return provider
    try:
        found = provider.price()
        if found.source.startswith("estimate"):
            print(f"gpu: {kind}'s real price was not read ({found.source}): its cap prices stand in", file=sys.stderr)
    except (OSError, SystemExit, ValueError, subprocess.SubprocessError) as unread:
        print(f"gpu: {kind}'s real price was not read ({unread}): its cap prices stand in", file=sys.stderr)
    return provider


def hold_bound(kind: str, provider: object, settings: dict, box: dict, minutes: float,
               now: float | None = None) -> float:
    """The most a box may hold idle, seconds: what is left of its lifetime (its start's `minutes` from its making) and
    of the money left under its provider's spend cap (`spend.left`: the session log already counts this box's running
    session), at the provider's price of a running second; none where no money can be counted."""
    now = now or time.time()
    life = box["created"] + minutes * 60 - now
    left = spend.left(kind, settings, now)[0] or 0.0
    per_sec = provider.cost(1, 1) / 60
    return max(0.0, min(life, left / per_sec if per_sec > 0 else life))


def mind(kind: str | None = None, token: object | None = None) -> int:
    """THE MINDER of a provider's box, from its start until it is down (`bazel --gpu start` arms it): for a box that
    ends itself (`ends_idle`) it watches for its end and closes its session, clearing its state (`settle_gone`); for one
    that does not, it stops it -- or destroys one its provider never stops -- once no action is in flight and none began
    for the idle hold (`boxes.hold`, its entry's `idle_secs`, bounded by `hold_bound`). A thread of the router's process
    (`_arm_minder`); one armed again for the same box replaces it (`token`, `boxctl.minding`)."""
    from fsla_devtools.graph import boxctl

    kind, settings, _, entry = _served(kind)
    name = entry["name"]
    provider = priced_provider(kind, settings)
    first = read_state(name)
    if not first:
        return 0
    box, since, said = first["box"]["id"], time.time(), None
    #: THE LEASE THE BOX'S OWN GUARD HOLDS while a command's planned GPU steps keep it (`boxlog.PlanBook.pending`): the
    #: hold last written to the box for it, and the commands it was kept for
    lease, kept_for = None, []
    #: what its box pool knows (`boxpool.book_of`, the router's events in memory): the idle holds commands asked
    #: (`--gpu_idle_hold_min`), the steps placed on the box and the commands' plans
    from fsla_devtools.graph import boxpool

    watch = boxpool.book_of(kind)
    shown, shown_busy = "unset", None
    while True:
        time.sleep(MIND_SECS)
        if not boxctl.minding(name, token):
            print(f"gpu: the {name} box {box} is minded by a newer minder: this one ends", flush=True)
            return 0
        state = read_state(name)
        #: a box that ended itself closed its own tunnel: its end is looked for BEFORE the tunnel's closing ends the
        #: minder, or its session is never closed nor its end logged (T241: Modal's sandbox, ended by its guard)
        if getattr(provider, "ends_idle", False) and state and state["box"]["id"] == box \
                and settle_gone(name, provider, settings, box):
            return 0
        if not up(state) or state["box"]["id"] != box:
            print(f"gpu: the {name} box {box} is down: the minder ends", flush=True)
            if state and state["box"]["id"] == box:
                #: its tunnel closed under it: the router hears the box is not up (its memory still says running)
                boxpool.box_changed(name, state)
            return 0
        bound = hold_bound(kind, provider, settings, state["box"], state.get("minutes") or settings["minutes"])
        asked = watch.asked(name)
        hold = commanded(boxes.hold(settings, bound), asked, bound)
        if hold != said:
            #: the box's own guard holds the same hold, whatever becomes of this minder
            wrote = getattr(provider, "ends_idle", False) or write_hold(settings, state["box"]["address"], hold)
            print(f"gpu: the {name} box {box}'s idle hold {hold} s" + ("" if wrote else " (not written to the box: "
                  "its guard keeps the last)"), flush=True)
            said = hold
            boxlog.event("hold", kind, box, state["box"].get("name", ""), hold=hold,
                         asked=None if asked is None else asked[0])
        try:
            done = ssh(settings, state["box"]["address"], marks_command(), 60)
        except subprocess.TimeoutExpired:
            continue
        if done.returncode:
            continue
        marks = read_marks(done.stdout)
        #: THE BOX'S IDLE TIME in the router's log: idle since its last action began (or the minder's start), and busy again
        seen = None if marks["busy"] else round(max(since, marks["last"] or 0.0))
        #: the box's clock is read in whole seconds against this machine's, so the same last action reads a second apart
        #: from one poll to the next: that is no new idle (T241: the idle counter that seemed to reset)
        if seen is not None and shown is not None and shown != "unset" and not shown_busy and abs(seen - shown) <= 2:
            seen = shown
        if (seen, marks["busy"]) != (shown, shown_busy):
            boxlog.event("busy" if marks["busy"] else "idle", kind, box, state["box"].get("name", ""),
                         **({} if marks["busy"] else {"since": seen, "hold": hold}))
            shown, shown_busy = seen, marks["busy"]
        idle = time.time() - max(since, marks["last"] or 0.0)
        #: A COMMAND'S GPU STEPS STILL TO RUN (the machine scheduler's plans): a living command that has used this box
        #: and has planned steps not yet done that it serves -- its entry's platforms and the grants this box's agent
        #: offers (`boxlog.box_serves`) -- keeps it past its idle hold -- while what is left of its life and money
        #: covers one more hold (`bound`) -- and the box's own guard one hold ahead of its idle time, a lease this
        #: minder renews (a sandbox that ends itself reads the same file): a desk gone stops the renewal, and the guard
        #: ends the box a hold after
        #: (a busy box is no idle one: its lease, where it holds one, stands until it is idle again)
        pending = [] if marks["busy"] else watch.pending(entry.get("scheduler", ""),
                                                         serves=lambda need_set, now=state: boxlog.box_serves(need_set, now))
        kept = bool(pending) and bound > hold
        if kept:
            if lease is None or lease - idle < hold / 2:
                lease = int(idle + hold)
                write_hold(settings, state["box"]["address"], lease)
            if pending != kept_for:
                boxlog.event("held", kind, box, state["box"].get("name", ""), commands=pending, idle=round(idle),
                             hold=hold)
                kept_for = pending
        elif (lease is not None or kept_for) and not marks["busy"]:
            #: THE KEEP ENDS AT ONCE: the last planned step it serves done, or the command ended -- the renewal stops,
            #: the box's own guard holds its own hold again from its last step, and the log says no command keeps it
            write_hold(settings, state["box"]["address"], hold)
            boxlog.event("held", kind, box, state["box"].get("name", ""), commands=[], idle=round(idle), hold=hold)
            lease, kept_for = None, []
        if getattr(provider, "ends_idle", False):
            #: it ends itself; the minder watches for its end (`settle_gone`), so its state never outlives it
            continue
        #: a command's hold of none waits for an action that began after the ask (the box's first step is still to come)
        waiting = bool(asked and asked[0] == 0 and (marks["last"] or 0.0) < asked[1])
        #: A STEP PLACED ON THE BOX, NOT YET BEGUN THERE (T404, `boxlog.PLACED_SECS`): in flight, though the box shows no
        #: action yet -- stopping the box under it sends it to another box and a cold start
        placed = watch.placed(entry.get("scheduler", ""))
        if not marks["busy"] and idle >= hold and not waiting and not placed and not kept:
            print(f"gpu: the {name} box {box} idle {idle:.0f} s, its hold {hold} s: "
                  f"{'stopping' if provider.stops else 'destroying'} it", flush=True)
            with _lock(name):
                state = read_state(name)
                if not up(state) or state["box"]["id"] != box:
                    return 0
                #: the box's last use, which its stop writes on it (`boxes.LAST_USED_LABEL`)
                state["last_used"] = round(time.time() - idle, 1)
                write_state(state, name)
            #: THE SCALER'S DOWN (T415): an extra box is destroyed at its idle hold's end, the provider's last is stopped
            return stop(name) if provider.stops and not extra(name) else destroy(name)


def extra(name: str) -> bool:
    """Whether box `name` (`router.instance_name`) is an EXTRA box of its provider, as the router's controller reads its
    provider's listing (`boxctl.Controller.extra`): another box of the router's was used more recently. False where no
    controller runs in this process or its listing names no box of this router for it: the box is then stopped, its
    disk kept."""
    from fsla_devtools.graph import boxctl, router

    controller = boxctl.controller_of(router.kind_of_name(name))
    return bool(controller is not None and controller.extra(name))


def commanded(hold: int, asked: tuple[int, float] | None, bound: float | None = None) -> int:
    """The idle hold a box keeps: the default `hold`, or, where a recent command asked one (`boxlog.PlanBook.asked`: the
    longest), that -- a 0 is `boxlog.ZERO_HOLD_SECS` -- never past `bound` (`hold_bound`)."""
    if asked is None:
        return hold
    secs = max(asked[0], boxlog.ZERO_HOLD_SECS) if asked[0] == 0 else asked[0]
    return int(min(secs, bound) if bound is not None else secs)


def settle_gone(name: str, provider: object, settings: dict, box_id: str) -> bool:
    """Whether the recorded box `box_id` of box `name` (`router.instance_name`) ended itself (its provider's two reads
    agree it is GONE): then its
    session is closed and its state cleared (GPU session 4: a Modal sandbox that ended itself stayed `running` in its
    state until a destroy by hand)."""
    from fsla_devtools.graph import router

    kind = router.kind_of_name(name)
    state = read_state(name)
    if not state or state["box"]["id"] != box_id:
        return False
    box = boxes.Box.from_json(state["box"])
    seen = provider.status(box)
    if not (seen.state == "GONE" and seen.verified):
        return False
    with _lock(name):
        state = read_state(name)
        if not state or state["box"]["id"] != box_id:
            return True
        close_tunnel(state)
        box = boxes.Box.from_json(state["box"])
        if box.running_since:
            box.running_secs += max(0.0, time.time() - box.running_since)
            box.running_since = None
        _end_session(kind, provider, state, box, True, "it ended itself")
        write_state(None, name)
    print(f"gpu: the {name} box {box_id} ended itself (two reads): its session closed, its state cleared", flush=True)
    return True


def worst_minutes(provider: object, settings: dict, minutes: int, for_secs: int | None, resume: bool = False,
                  rebuild: bool = False) -> float:
    """A start's worst case, minutes: for one step (`for_secs`, a start on demand) the start it makes (its entry's
    `start_secs` of its kind, `boxes.start_secs`: a resume, a create, a rebuild of the image), the step and the idle hold
    after it -- the hold, the lease that ends the box, is bounded and the box's own guard holds it -- never past the cap;
    by hand, the cap and its margin past it (a minute where the provider ends the box itself, else five: its guest
    power-off, its watchdog)."""
    margin = 1 if getattr(provider, "ends_at_cap", False) else 5
    if not for_secs:
        return minutes + margin
    wait, _ = boxes.start_secs(settings, resume, rebuild)
    return min(minutes + margin, (wait + for_secs + boxes.hold(settings) + boxes.IDLE_MARGIN_SECS) / 60.0)


#: A PREEMPTION IS RETRIED AT ONCE (T373, Blake 2026-12-02: spot boxes stay, made resumable): a start whose box the provider
#: reclaimed (`boxes.Preempted`) resumes it again, or, where the resume is refused for capacity, starts a new box; this
#: many times, no hold between
PREEMPT_RETRIES = 3


def spent(state: dict, minutes: int, for_secs: int | None, now: float) -> bool:
    """Whether a box's lifetime cannot hold a start: what is left of it (its making plus its start's `minutes`, the end
    every step on it is killed before, `boxes.END_FILE`) is less than the step the start is for (`for_secs`; none: any
    step at all) and the end's margin (`boxes.END_MARGIN_SECS`)."""
    left = state["box"]["created"] + (state.get("minutes") or minutes) * 60 - now
    return left < (for_secs or 0) + boxes.END_MARGIN_SECS


def start(minutes: int | None, kind: str | None = None, for_secs: int | None = None, command: str | None = None,
          pid: int | None = None, idle_hold: int | None = None) -> int:
    """`_start_once`, a spot preemption under it retried at once (`PREEMPT_RETRIES`); one that outlasts the retries exits
    `boxes.PREEMPTED_EXIT`, which the placer holds no provider unhealthy for (a preemption is no fault)."""
    from fsla_devtools.graph import boxpool

    fresh = False
    for attempt in range(PREEMPT_RETRIES + 1):
        #: THE START'S ROW (`boxpool.cold_begin`, made where the start asks a box), its outcome written at its end
        _COLD.row = None
        try:
            code = _start_once(minutes, kind, for_secs, command, pid, idle_hold, new_box=fresh)
        except boxes.Preempted as gone:
            boxpool.cold_finish(_COLD.row, "preempted")
            print(f"gpu: preempted (attempt {attempt + 1} of {PREEMPT_RETRIES + 1}): {gone}", file=sys.stderr)
            if attempt == PREEMPT_RETRIES:
                raise
            fresh = gone.capacity
            print("gpu: " + ("a new box (the resume was refused for capacity)" if fresh else "resuming it at once"),
                  file=sys.stderr)
            continue
        except BaseException as failed:
            boxpool.cold_finish(_COLD.row, f"failed: {failed}"[:300])
            raise
        boxpool.cold_finish(_COLD.row, f"exit {code}" if code else "no worker registered")
        return code
    return 1


#: the start under way in this thread's row of `cold_starts` (`start`, `_start_once`)
_COLD = threading.local()


def listed_box(provider: object, kind: str, settings: dict, name: str, names: list[str],
               state: dict | None, listed: list[dict] | None = None) -> dict | None:
    """THE START FINDS ITS BOX BY ITS LABELS (Blake, 2026-12-10: "anything that is related to life state is live
    queried"): the provider's listing (`listed`, read now where not given), not the router's memory, says which box is
    this instance's. A memory naming a box the listing lacks, which the provider's own status read confirms gone, is
    closed and dropped; with none, the listed box of this router labelled with this instance (`boxes.INSTANCE_LABEL`;
    the newest where several) is taken, its memory made from the listing and its labels. A listing that does not answer
    leaves the memory as it is."""
    from fsla_devtools.graph import boxctl, router

    if listed is None:
        try:
            listed = provider.listing() if hasattr(provider, "listing") else None
        except (OSError, SystemExit, ValueError, subprocess.SubprocessError):
            listed = None
    if listed is None:
        return state
    if state and state.get("box") and state["box"].get("id") not in {i["id"] for i in listed}:
        gone = boxes.Box.from_json(state["box"])
        seen = provider.status(gone)
        if seen.state == "GONE" and seen.verified:
            close_tunnel(state)
            if gone.running_since:
                gone.running_secs += max(0.0, time.time() - gone.running_since)
                gone.running_since = None
            _end_session(kind, provider, state, gone, True, "no longer listed: gone")
            write_state(None, name)
            print(f"gpu: the router's memory names box {gone.id} as {name}, which {kind} no longer lists (gone, two "
                  "reads): its session closed, its memory dropped", file=sys.stderr)
            state = None
    ident = router.ident()
    ours = [i for i in listed if (i.get("labels") or {}).get(boxes.ROUTER_LABEL) == ident
            and (i.get("labels") or {}).get(boxes.INSTANCE_LABEL) == name]
    if state is None and ours:
        item = max(ours, key=lambda i: float(i.get("created") or 0.0))
        labels = item.get("labels") or {}
        created = float(item.get("created") or time.time())
        try:
            minutes = max(1, round((float(labels[boxes.END_LABEL]) - created) / 60))
        except (KeyError, ValueError):
            minutes = None
        box = boxes.Box(kind=kind, id=str(item["id"]), name=item.get("name", ""), created=created)
        state = {"kind": kind, "box": box.to_json(), "state": "running" if item.get("state") in boxctl.UP_STATES
                 else "stopped", "platforms": names, "tunnel": None, "minutes": minutes,
                 "command": labels.get(boxes.COMMAND_LABEL), "recipe": labels.get(boxes.RECIPE_LABEL)}
        print(f"gpu: {kind} lists box {box.id} as this router's {name}: it is taken", file=sys.stderr)
        write_state(state, name)
    return state


def _start_once(minutes: int | None, kind: str | None = None, for_secs: int | None = None, command: str | None = None,
                pid: int | None = None, idle_hold: int | None = None, new_box: bool = False) -> int:
    from fsla_devtools.graph import boxpool

    asked = time.time()
    #: THE STARTING COMMAND's id (`--command`, which the router's placer passes: `placement.COMMAND_HEADER`) and its
    #: process: in the box's name (`boxes.box_name`) and the router's box log (`boxlog`); none owns the box
    kind, settings, names, entry = _served(kind)
    name = entry["name"]
    provider = priced_provider(kind, settings)
    minutes = minutes or settings["minutes"]
    worst = worst_minutes(provider, settings, minutes, for_secs, rebuild=rebuild_owed(entry, None))
    with _lock(name):
        state = read_state(name)
        #: a stopped box its provider refused to resume for capacity: its record dropped, a new box below, the old one
        #: ended once the new one runs
        orphan = None
        if new_box and state and state.get("state") == "stopped":
            orphan = boxes.Box.from_json(state["box"])
            write_state(None, name)
            state = None
        #: a start is cold when its provider makes or resumes the box (`warm` runs then)
        cold_now = False
        #: a box this machine already has, taken again (resumed, or reached again): the same box in the router's log
        resumed = False
        if up(state):
            print(f"gpu: the {kind} box {state['box']['id']} is up ({state['box']['address']})")
            return 0
        state = listed_box(provider, kind, settings, name, names, state)
        if state and state.get("state") == "running":
            #: a box this machine started whose tunnel is closed (a start that stopped short, a dropped tunnel): the
            #: same box, never a second one
            box = boxes.Box.from_json(state["box"])
            seen = provider.status(box)
            if seen.state == "GONE" and seen.verified:
                #: it ended itself (its idle end, its cap: a Modal sandbox, a box its guard powered off and its provider
                #: deleted) -- its session closed, its state cleared, and a new one started below, never a failed start (the
                #: placer would fault the provider for it: GPU session 4)
                close_tunnel(state)
                if box.running_since:
                    box.running_secs += max(0.0, time.time() - box.running_since)
                    box.running_since = None
                _end_session(kind, provider, state, box, True, "it ended itself")
                write_state(None, name)
                print(f"gpu: the {kind} box {box.id} ended itself (two reads): its session closed, a new one starts",
                      file=sys.stderr)
                state = None
            elif seen.state == "STOPPED" and seen.verified and provider.stops:
                #: its own idle guard (or its cap's shutdown) powered it off: stopped, its disk kept, resumed below
                close_tunnel(state)
                state["state"] = "stopped"
                box.running_secs += max(0.0, time.time() - box.running_since) if box.running_since else 0.0
                box.running_since = None
                state["box"] = box.to_json()
                _session(kind, name, provider, box, "stopped")
                print(f"gpu: the {kind} box {box.id} stopped itself (its idle guard, or its cap): resuming it",
                      file=sys.stderr)
        if state and state.get("state") == "stopped" and spent(state, minutes, for_secs, asked):
            #: A STOPPED BOX WHOSE LIFETIME CANNOT HOLD THIS START (`spent`): never resumed -- every step on it would be
            #: killed at its end (`boxes.DEADLINE`) -- its record dropped, a new box below, the old one ended once the new
            #: one runs
            orphan = boxes.Box.from_json(state["box"])
            print(f"gpu: the stopped {kind} box {orphan.id} is at the end of its lifetime (made "
                  f"{round((asked - orphan.created) / 60)} min ago, its cap {state.get('minutes') or minutes} min): a new "
                  "box starts and it is ended", file=sys.stderr)
            write_state(None, name)
            state = None
        if state and state.get("state") == "running":
            resumed = True
            box = boxes.Box.from_json(state["box"])
            seen = provider.status(box)
            if seen.state != "RUNNING" or not seen.address:
                raise SystemExit(f"gpu: box {box.id} is {seen.state} (verified {seen.verified}), not running: "
                                 f"`bazel --gpu --provider {kind} status`, or `bazel --gpu --provider {kind} destroy`")
            box.address = seen.address
        elif state and state.get("state") == "stopped":
            resumed = True
            worst = worst_minutes(provider, settings, minutes, for_secs, resume=True, rebuild=rebuild_owed(entry, state))
            spend.refuse(kind, settings, provider.cost(worst, worst))
            cold_now = True
            _COLD.row = boxpool.cold_begin(kind, name, boxes.start_secs(settings, True, rebuild_owed(entry, state))[1],
                                           asked)
            box = provider.resume(boxes.Box.from_json(state["box"]))
            state["state"], state["box"] = "running", box.to_json()
            state["command"] = command
            _mark(state, "resumed, running")
        else:
            spend.refuse(kind, settings, provider.cost(worst, worst))
            cold_now = True
            _COLD.row = boxpool.cold_begin(kind, name, boxes.start_secs(settings, False, rebuild_owed(entry, state))[1],
                                           asked)
            #: a provider whose box holds the providers' key itself (`key_env`) is handed the key file's path
            provider.direct = entry.get("buildbuddy")
            try:
                box = provider.start(settings.get("image"), minutes, command=command, instance=name,
                                     taken=other_box_ids(name),
                                     labels=boxes.labels(name, command, recipe=saved_recipe(kind)))
            except boxes.Preempted as gone:
                if gone.box is not None:
                    #: reclaimed while it booted: its record kept as stopped, so the retry resumes it
                    write_state({"kind": kind, "box": gone.box.to_json(), "state": "stopped", "platforms": names,
                                 "tunnel": None, "minutes": minutes, "command": command}, name)
                    _session(kind, name, provider, gone.box, "stopped")
                raise
            if orphan is not None:
                with contextlib.suppress(BaseException):
                    provider.destroy(orphan)
                spend.LOG.end(orphan.id, "ended for the new box")
            state = {"kind": kind, "box": box.to_json(), "state": "running", "platforms": names, "tunnel": None,
                     "minutes": minutes, "command": command, "recipe": saved_recipe(kind)}
        write_state(state, name)
        #: RUNNING: its billing begins, and its session (`spend.LOG`) with it
        try:
            _session(kind, name, provider, box, "running")
        except sqlite3.Error:
            # This start paid for a box before accounting failed. Release it before returning a failed start.
            if cold_now:
                if provider.stops:
                    provider.stop(box)
                    state["state"], state["box"] = "stopped", box.to_json()
                    write_state(state, name)
                else:
                    provider.destroy(box)
                    write_state(None, name)
            raise
        boxpool.cold_mark(getattr(_COLD, "row", None), box=box.id, billing_began=time.time())
        boxlog.event("start", kind, box.id, box.name, command=command, pid=pid, minutes=minutes,
                     resumed=resumed)
        print(f"gpu: {kind} box {box.id} ({box.name}) at {box.address}: about ${provider.cost(worst, worst):.2f} at "
              f"most{' for its step and idle hold' if for_secs else ''}, capped at {minutes} min", file=sys.stderr)
        if not reach(settings, box.address, ended=lambda: _stopped_under(provider, box)):
            if provider.stops and _stopped_under(provider, box):
                #: PREEMPTED (a spot box its provider stopped, disk kept): its state says stopped, as the next start's own
                #: check would find, and nothing is destroyed
                close_tunnel(state)
                if box.running_since:
                    box.running_secs += max(0.0, time.time() - box.running_since)
                    box.running_since = None
                state["state"], state["box"] = "stopped", box.to_json()
                write_state(state, name)
                _session(kind, name, provider, box, "stopped")
                raise boxes.Preempted(f"gpu: the {kind} box {box.id} was stopped under the start (preempted: {kind} says "
                                      "STOPPED by two reads, no stop of ours): its disk is kept, its state set to stopped, "
                                      "and the next start resumes it", box)
            raise SystemExit(f"gpu: the box {box.id} took no ssh key: `bazel --gpu --provider {kind} destroy` ends it")
        _mark(state, "reached")
        #: THE BOX'S OWN BACKSTOP: a guest power-off at the cap (a stopped box, never restarted); and THE BOX'S END, the
        #: end the placer fits a step's expected run within, which every step on the box is killed before
        #: (`boxes.END_FILE`, `boxes.DEADLINE`)
        end = box.created + (state.get("minutes") or minutes) * 60
        ssh(settings, box.address, f"shutdown -h +{minutes} >/dev/null 2>&1 || true; {boxes.end_line(end)}", 60)
        if hasattr(provider, "setup"):
            #: a box that ends itself holds the hold it is given now, bounded by its lifetime and the money
            bound = hold_bound(kind, provider, settings, state["box"], minutes)
            hold = commanded(boxes.hold(settings, bound), None if idle_hold is None else (idle_hold, time.time()), bound)
            done = ssh(settings, box.address, "bash -s", 120, stdin=provider.setup(BOX_ROOT, hold))
            if done.returncode:
                raise SystemExit(f"gpu: the box's setup failed (exit {done.returncode}): {done.stderr[-600:]}")
        from fsla_devtools.graph import worker as one

        prepared = (f"test -x {one.LAYER}/bin/fsla-action" if hasattr(provider, "setup") else
                    f"test \"$(cat {RECIPE_MARK} 2>/dev/null)\" = {recipe_digest_of(grants_of(names))}")
        if ssh(settings, box.address, prepared, 60).returncode and refreshed(name, provider, settings, names, state, box):
            #: THE BOX IMAGE IS A CACHED BUILD OUTPUT (amendment 8): the start prepared the stale image's box itself and
            #: saved it as the family's newest; the box resumed from it, prepared
            box = boxes.Box.from_json(state["box"])
            if not reach(settings, box.address):
                raise SystemExit(f"gpu: the box {box.id} took no ssh key after its image was saved")
        if ssh(settings, box.address, prepared, 60).returncode:
            #: a box booted from an image this recipe has not prepared: its warm-up is owed to the start that finds it
            #: prepared (it runs before the worker, never here)
            state["warm_owed"] = cold_now or state.get("warm_owed", False)
            print("gpu: the box's image is not prepared by this recipe: `bazel --gpu prepare` runs it on the box",
                  file=sys.stderr)
            write_state(state, name)
            return 3
        if not hasattr(provider, "setup"):
            #: WHAT THE BOX'S HOST AGENT OFFERS: its platforms grant the clock lock exactly when it offers it
            from fsla_devtools import agent

            said = ssh(settings, box.address, f"{agent.INSTALLED} offers 2>/dev/null || true", 60).stdout.strip()
            state["agent"] = None
            with contextlib.suppress(ValueError, IndexError):
                state["agent"] = json.loads(said.splitlines()[-1])
            hello = state["agent"] or {}
            print(f"gpu: the box's host agent: {agent.describe(hello) if hello.get('ok') else 'none'}", file=sys.stderr)
            #: the box's own idle guard holds this hold from now, whatever becomes of this machine
            bound = hold_bound(kind, provider, settings, state["box"], minutes)
            write_hold(settings, box.address, commanded(
                boxes.hold(settings, bound), None if idle_hold is None else (idle_hold, time.time()), bound))
        owed = bool(state.pop("warm_owed", False))
        if cold_now or owed:
            #: THE WARM-UP on the box, before its worker starts (its store loads what is on its disk at its start); a
            #: start that stopped at an unprepared image owes it to this one (live, 2026-11-29: a fresh box from an
            #: image of an earlier recipe was prepared by hand and its worker started on a store nothing warmed)
            warm(kind, provider, settings, box.address)
            write_state(state, name)
        #: NO ROUTER START HERE (T337): a start on demand is the router's own (its placer's child, the router's code), and
        #: a start by hand is the owner's code after the front door's `router.ensure` (`front_door.main`); box code that
        #: started the router would restart it from inside it, and ran the front door's hand-off under the router
        #: THE TUNNELS' BUDGET is the start's own (its entry's seconds of the start it made): a box whose sshd answers late
        #: (booting, or dropping connections that arrive together) is waited for within it, never failed at once
        pids = open_tunnel(settings, box.address, entry, name, budget=boxes.start_secs(settings, resumed)[0])
        state["tunnel"], state["tunnels"] = pids[0], pids[1:]
        write_state(state, name)
        try:
            _worker_up(settings, box.address, entry, provider)
        except SystemExit:
            #: a box with no worker is no warm worker: its tunnel closed, so the router never places a step on it
            close_tunnel(state)
            write_state(state, name)
            raise
        if not registered(settings, box.address, provider=provider):
            print("gpu: the worker has not registered yet (`bazel --gpu status`)", file=sys.stderr)
        else:
            _mark(state, "worker registered")
            boxlog.event("ready", kind, box.id, box.name)
            boxpool.cold_mark(getattr(_COLD, "row", None), ready=time.time(), outcome="up")
            state["registered_at"] = time.time()
        write_state(state, name)
        _arm_minder(name)
    return 0


def label(provider: object, box: boxes.Box, labels: dict[str, str]) -> bool:
    """LABELS ADDED TO A BOX on its provider (`boxes.labels`' names: its recipe, its last use), what the router reads of
    it from the provider's listing; a provider that labels nothing, or a call that fails, is said and fails nothing."""
    if not hasattr(provider, "label"):
        return False
    try:
        done = bool(provider.label(box, labels))
    except (OSError, SystemExit, ValueError, subprocess.SubprocessError) as failed:
        print(f"gpu: the {box.kind} box {box.id}'s labels {labels} were not written: {failed}", file=sys.stderr)
        return False
    if not done:
        print(f"gpu: the {box.kind} box {box.id}'s labels {labels} were not written (its provider refused)",
              file=sys.stderr)
    return done


def _box(state: dict | None) -> boxes.Box:
    if not state:
        raise SystemExit("bazel --gpu: no box (bazel --gpu start)")
    return boxes.Box.from_json(state["box"])


def listed_stopped(kind: str, box_id: str) -> bool:
    """Whether the router's last listing of `kind`'s boxes (`boxctl.Controller.listed`) has `box_id` STOPPED."""
    from fsla_devtools.graph import boxctl

    controller = boxctl.controller_of(kind)
    found = (controller.listed.get(kind) if controller is not None else None) or []
    return any(i.get("id") == box_id and i.get("state") == "STOPPED" for i in found)


def stop(kind: str | None = None) -> int:
    kind, settings, _, entry = _served(kind)
    name = entry["name"]
    provider = priced_provider(kind, settings)
    with _lock(name):
        state = read_state(name)
        box = _box(state)
        if not provider.stops:
            raise SystemExit(f"a {kind} box is not stopped (its provider bills a stopped one, or has none): "
                             f"bazel --gpu --provider {kind} destroy")
        #: THE STOP FIRST (2026-12-13: a stop waited six minutes behind the count while the box's guard powered it off):
        #: the count runs beside the provider's stop, bounded (`EGRESS_STOP_SECS`), and not at all where the provider
        #: already lists the box stopped
        counting = None
        if not listed_stopped(kind, box.id):
            counting = threading.Thread(target=_log_egress, args=(name, kind, settings, state, provider,
                                                                  EGRESS_STOP_SECS), daemon=True, name="egress")
            counting.start()
        close_tunnel(state)
        status = provider.stop(box)
        if counting is not None:
            counting.join(EGRESS_STOP_SECS)
        stopped = time.time()
        #: ITS LAST USE ON THE PROVIDER (Blake, 2026-12-10: a `fsla-last-used` label at each of our stops, "Ok"): the
        #: minder's record of the box's last action, else now
        label(provider, box, {boxes.LAST_USED_LABEL: str(int(state.get("last_used") or stopped))})
        minutes = (stopped - box.created) / 60.0
        running = (box.running_secs + (stopped - box.running_since if box.running_since else 0.0)) / 60.0
        _session(kind, name, provider, box, "stopped")
        boxlog.event("stop", kind, box.id, box.name, minutes=round(minutes, 1), running_minutes=round(running, 1),
                     dollars=provider.cost(running, minutes))
        state["state"], state["box"] = "stopped", box.to_json()
        _mark(state, "stopped")
        write_state(state, name)
        print(f"gpu: box {box.id} {status.state} (verified {status.verified}); `bazel --gpu start` resumes it")
    return 0


def _end(settings: dict, provider: object, box: boxes.Box, state: dict) -> None:
    """The session's end on a running box whose provider has one (`worker["end"]`), its reply printed and kept."""
    command = _commands(provider).get("end")
    if not command or state.get("state") != "running" or not box.address:
        return
    try:
        done = ssh(settings, box.address, command, 900)
    except subprocess.TimeoutExpired:
        print("gpu: the session's end timed out on the box", file=sys.stderr)
        return
    reply = (done.stdout.strip().splitlines() or [""])[-1]
    print(f"gpu: the session's end (exit {done.returncode}): {reply or done.stderr[-300:]}", file=sys.stderr)
    with contextlib.suppress(ValueError):
        state["end"] = json.loads(reply)


def destroy(kind: str | None = None, *, expired: str | None = None, found: dict | None = None) -> int:
    """Destroy the box. `expired` (the router's spare rule: `boxctl.Controller.expired`) names why it is destroyed
    unasked, and then the box is destroyed only if, under the box's lock, it is still STOPPED (two reads): a start that
    resumed it meanwhile wins. `found` is the box as its provider lists it: where this instance's state names another
    box, or none, that box is destroyed and the state left as it is."""
    kind, settings, _, entry = _served(kind)
    name = entry["name"]
    provider = priced_provider(kind, settings)
    with _lock(name):
        state = read_state(name)
        mine = found is None or bool(state and (state.get("box") or {}).get("id") == found["id"])
        if mine:
            box = _box(state)
        else:
            box = boxes.Box(kind=kind, id=str(found["id"]), name=found.get("name", ""),
                            created=float(found.get("created") or time.time()))
            state = {"state": "stopped" if found.get("state") == "STOPPED" else "running", "box": box.to_json()}
        if expired:
            seen = provider.status(box)
            if not (seen.state == "STOPPED" and seen.verified and state.get("state") in ("stopped", "running")):
                print(f"gpu: the {name} box {box.id} is no longer stopped ({seen.state}): not destroyed", flush=True)
                return 1
            state["destroyed_for"] = expired
        _log_egress(name, kind, settings, state, provider)
        _end(settings, provider, box, state)
        close_tunnel(state)
        gone = provider.destroy(box)
        minutes, running, dollars = _end_session(kind, provider, state, box, gone, "destroyed")
        if not gone:
            if mine:
                state["box"] = box.to_json()
                write_state(state, name)
            raise SystemExit(f"gpu: box {box.id} or its disk STILL PRESENT after the deletes: its watchdog stays armed; "
                             "delete them by hand")
        if mine:
            write_state(None, name)
        print(f"gpu: {kind} box {box.id} gone (two reads), {minutes:.1f} min ({running:.1f} running), about "
              f"${dollars:.2f}; {_money(kind, settings)}")
    return 0


def _session(kind: str, name: str, provider: object, box: boxes.Box, what: str) -> None:
    """Box `box` of instance `name` reads `what` (`running`, `stopped`) from now: its session in the session log
    (`spend.LOG`), at the provider's price of a running hour, or of a stopped one."""
    from fsla_devtools.graph import boxpool

    running, stopped, source = spend.rates(provider, kind)
    spend.LOG.begin(kind, name, box.id, box.name, what, running if what == "running" else stopped, source)
    if what == "stopped":
        boxpool.cold_ended(box.id)


def _end_session(kind: str, provider: object, state: dict, box: boxes.Box, gone: bool,
                 why: str) -> tuple[float, float, float]:
    """A box's end (`destroy`, and a box found ended itself): its session in the session log closed, and its `end` in
    the box log with its minutes, running minutes and dollars at the provider's price (no decision reads them)."""
    minutes = (time.time() - box.created) / 60.0
    running = box.running_secs / 60.0
    if getattr(provider, "ends_at_cap", False) and state.get("minutes"):
        #: a box its provider ends at the cap (Modal's sandbox) ran no longer than the cap, however late its end is seen
        minutes, running = min(minutes, state["minutes"] + 1), min(running, state["minutes"] + 1)
    from fsla_devtools.graph import boxpool

    dollars = provider.cost(running, minutes)
    spend.LOG.end(box.id, why)
    boxpool.cold_ended(box.id)
    boxlog.event("end", kind, box.id, box.name, minutes=round(minutes, 1), running_minutes=round(running, 1),
                 dollars=dollars, gone=gone, **({"by": "stopped_expiry", "reason": state["destroyed_for"]}
                                                 if state.get("destroyed_for") else {}))
    return minutes, running, dollars


def note_image(kind: str, recipe: str) -> None:
    """The recipe a saved image was prepared by, in the router's memory for the placer (it prices an image rebuild
    without listing the provider's images); a router's boot knows none, and unknown is not priced."""
    from fsla_devtools.graph import boxctl

    boxctl.MEMORY.images[kind] = recipe


def saved_recipe(kind: str) -> str | None:
    from fsla_devtools.graph import boxctl

    return boxctl.MEMORY.images.get(kind)


def rebuild_owed(entry: dict, state: dict | None) -> bool:
    """WHETHER A START ON THIS ENTRY WOULD REBUILD THE IMAGE: the recipe now (`recipe_digest_of` its platforms' grants)
    is not the one that prepared what the start boots -- a stopped box's own (`state["recipe"]`), else the provider's
    newest saved image (`note_image`; a box of no record is judged by it). False where none is recorded: unknown is not
    priced."""
    kind = entry["kind"]
    have = (state or {}).get("recipe") if (state or {}).get("state") == "stopped" else None
    have = have or saved_recipe(kind)
    if not have:
        return False
    names = [p["name"] for p in entry.get("platforms") or [] if isinstance(p, dict) and "name" in p]
    return have != recipe_digest_of(grants_of(names))


def image(family: str, kind: str | None = None) -> int:
    kind, settings, names, entry = _served(kind)
    name = entry["name"]
    provider = priced_provider(kind, settings)
    with _lock(name):
        state = read_state(name)
        box = _box(state)
        if state.get("state") == "running" and box.address:
            ssh(settings, box.address, "systemctl stop fsla-box-worker.service; docker ps -q | xargs -r docker stop; "
                "shutdown -c 2>/dev/null; sync", 180)
        close_tunnel(state)
        made = provider.save_image(box, family, recipe_digest_of(grants_of(names)))
        note_image(kind, recipe_digest_of(grants_of(names)))
        label(provider, box, {boxes.RECIPE_LABEL: recipe_digest_of(grants_of(names))})
        state["state"], state["box"], state["image"] = "stopped", box.to_json(), made
        _session(kind, name, provider, box, "stopped")
        state["recipe"] = recipe_digest_of(grants_of(names))
        boxlog.event("stop", kind, box.id, box.name, image=made)
        _mark(state, "image saved")
        write_state(state, name)
        print(f"gpu: image {made} of family {family} from box {box.id}'s disk; the box is stopped")
    return 0


def refreshed(name: str, provider: object, settings: dict, names: list[str], state: dict, box: boxes.Box) -> bool:
    """A STALE IMAGE PREPARED AND SAVED BY THE START ITSELF (amendment 8): a box of a provider that saves images
    (`save_image`, Nebius) booted from an image an earlier recipe prepared runs this recipe now (`prepare_script`), is
    saved as its family's newest image labelled by the recipe's digest, the family pruned to its last two
    (`prune_images`), and resumed from its own disk -- so the next start boots prepared; False where the provider saves
    no image (Modal's sandbox is set up at every start) or the recipe failed (the start then stops naming `prepare`)."""
    if hasattr(provider, "setup") or not hasattr(provider, "save_image") or not settings.get("image"):
        return False
    grants = grants_of(names)
    print("gpu: the box's image is of an earlier recipe: the start prepares it and saves the new image", file=sys.stderr)
    done = subprocess.run(ssh_argv(settings, box.address, "bash -s"), input=prepare_script(grants), text=True,
                          capture_output=True, timeout=1800)
    if done.returncode:
        #: the whole run kept beside the box's state, its last step's diagnosis (the sandbox check's proc mounts) printed
        kept = log_dir() / f"prepare-{name}.log"
        kept.write_text(done.stdout + "\n-- stderr --\n" + done.stderr)
        print(f"gpu: the recipe failed on the box (exit {done.returncode}); its output is in {kept}; the end of its "
              f"stderr:\n{done.stderr[-4000:]}", file=sys.stderr)
        return False
    close_tunnel(state)
    made = provider.save_image(box, settings["image"], recipe_digest_of(grants))
    pruned = provider.prune_images(settings["image"]) if hasattr(provider, "prune_images") else []
    resumed = provider.resume(box)
    state["box"], state["image"] = resumed.to_json(), made
    #: THE START REBUILT THE IMAGE: the placer finds the image and this box at the recipe now
    state["recipe"] = recipe_digest_of(grants)
    note_image(box.kind, recipe_digest_of(grants))
    label(provider, resumed, {boxes.RECIPE_LABEL: recipe_digest_of(grants)})
    _mark(state, "image saved")
    write_state(state, name)
    print(f"gpu: image {made} saved to family {settings['image']} (recipe {recipe_digest_of(grants)[:12]}); "
          f"{len(pruned)} older deleted; the box resumed", file=sys.stderr)
    return True


def prepare(kind: str | None = None) -> int:
    kind, settings, names, entry = _served(kind)
    name = entry["name"]
    state = read_state(name)
    box = _box(state)
    if state.get("state") != "running" or not box.address:
        raise SystemExit("bazel --gpu prepare: the box is not running")
    grants = grants_of(names)
    t0 = time.time()
    done = subprocess.run(ssh_argv(settings, box.address, "bash -s"), input=prepare_script(grants), text=True,
                          capture_output=True, timeout=1800)
    print(done.stdout + done.stderr, end="", file=sys.stderr)
    print(f"gpu: the recipe ran {time.time() - t0:.0f} s, exit {done.returncode}", file=sys.stderr)
    if done.returncode == 0:
        state["recipe"] = recipe_digest_of(grants)
        write_state(state, name)
        label(boxes.provider(kind, settings), box, {boxes.RECIPE_LABEL: recipe_digest_of(grants)})
    return done.returncode


def status(kind: str | None = None) -> int:
    kind, settings, names, entry = _served(kind)
    name = entry["name"]
    state = read_state(name)
    if not state:
        print(f"gpu: no {name} box")
        return 0
    box = boxes.Box.from_json(state["box"])
    provider = priced_provider(kind, settings)
    seen = provider.status(box)
    print(f"gpu: {name} box {box.id} ({box.name}): {seen.state} at {seen.address} (verified {seen.verified}); this "
          f"machine says {state['state']}; tunnel "
          f"{'open, pid ' + str(state['tunnel']) if _alive(state.get('tunnel')) else 'closed'}; "
          f"platforms {names} {'registered' if up(state) else 'not registered'}")
    print("gpu: phases (s from the ask): " + ", ".join(f"{k} {v}" for k, v in box.phases.items()))
    if seen.state == "RUNNING" and seen.address:
        worker = ssh(settings, seen.address, f"{_commands(provider)['active']}; "
                     f"curl -s -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{BOX_HEALTH}/status", 60)
        print(f"gpu: worker {' '.join(worker.stdout.split())}")
        _log_egress(name, kind, settings, state, provider, EGRESS_STATUS_SECS)
    if state.get("state") == "running":
        #: the session so far, at the real price (the session log counts it toward the spend)
        running = box.running_secs + (time.time() - box.running_since if box.running_since else 0.0)
        found = getattr(provider, "price_read", None)
        print(f"gpu: this session so far ${provider.cost(running / 60, (time.time() - box.created) / 60):.2f}, "
              f"counted at " + (f"${found.dph:.2f} a running hour ({found.source})" if found else "the cap prices"))
    print(f"gpu: {_money(kind, settings)}")
    return 0


def _money(kind: str, settings: dict) -> str:
    """The provider's money as one line: the one computation the placer refuses a step by, its placed steps' holds
    counted (`boxpool.summary`)."""
    from fsla_devtools.graph import boxpool

    return boxpool.summary(kind, settings)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bazel --gpu", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", help="the provider entry of this kind, or one of its boxes (`nebius-2`; default: the first)")
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("start", help="start (or resume) the box, open the tunnel, start its worker")
    p.add_argument("--minutes", type=int, help="this start's cap (default: the provider's `minutes`)")
    p.add_argument("--command", help="the id of the command whose step this start is for (the router's placer passes "
                   "it): in the box's name and the router's box log")
    p.add_argument("--idle-hold", type=int, help="seconds this start's command asked the box to stay after its last step "
                   "(0: none; the router's placer passes it, `--gpu_idle_hold_min`): a box that ends itself is given it")
    p.add_argument("--pid", type=int, help="that command's front door's process, for the router's box log")
    p.add_argument("--for-secs", type=int, help="a start on demand for one step of this timeout: its worst case is the "
                   "start (its entry's start_secs), the step and the idle hold (the router's placement)")
    p = sub.add_parser("boxes", help="the boxes the router's log says are up now, with their state and idle time")
    p.add_argument("--json", action="store_true")
    sub.add_parser("price", help="the provider's price: its source of truth's, else its estimate, and the config's")
    sub.add_parser("status", help="the box by its provider's two reads, the tunnel and the worker")
    sub.add_parser("stop", help="close the tunnel and stop the box, keeping its disk")
    sub.add_parser("destroy", help="end its session, close the tunnel, destroy the box and its disk (two reads) and "
                   "close its session")
    p = sub.add_parser("image", help="stop the box and save its boot disk as an image of FAMILY (the warm image)")
    p.add_argument("family")
    sub.add_parser("prepare", help="run the prepared image's recipe on the running box")
    p = sub.add_parser("ssh", help="run a command on the box as root")
    p.add_argument("command", nargs=argparse.REMAINDER)
    return ap


#: THE ACTIONS THE ROUTER RUNS (`run`, in its process: `boxctl.run_op`), which `bazel --gpu` asks for over the placer's
#: socket (`box_run`) and follows in the instance's log
ROUTED = ("start", "status", "stop", "destroy", "image", "prepare")


def run(argv: list[str]) -> int:
    """An action of `bazel --gpu` (`ROUTED`) run IN THE ROUTER'S PROCESS, whose memory holds its boxes
    (`boxctl.MEMORY`): a start on demand (the placer's) or by hand (`box_run`), a stop, a destroy, an image, a prepare,
    a status."""
    a = _parser().parse_args(argv)
    if a.action == "start":
        return start(a.minutes, a.provider, a.for_secs, a.command, a.pid, a.idle_hold)
    if a.action == "image":
        return image(a.family, a.provider)
    if a.action == "status" and not a.provider:
        #: every box of every provider entry (`max_boxes`), each by its own name
        from fsla_devtools.graph import router

        routing = router.settings()
        found = [e["name"] for e in (router.providers(routing) if routing else [])]
        return max([status(name) for name in found] or [status(None)])
    if a.action not in ROUTED:
        raise SystemExit(f"bazel --gpu {a.action} is no action the router runs")
    return {"status": status, "stop": stop, "destroy": destroy, "prepare": prepare}[a.action](a.provider)


def spend_status(kind: str | None, why: str) -> int:
    """`bazel --gpu status` where no router answers: each pool's spend (or `kind`'s) as the router's database last
    counted it -- its reports' last reads and its sessions (fsla_devtools.graph.spend) -- and no box's state."""
    from fsla_devtools.graph import router

    print(f"gpu: no router answered ({why}): each pool's spend from the router's database, no box's state")
    spend.load_reports()
    routing = router.settings()
    entries = router.providers(routing) if routing else []
    for entry in entries:
        spend.MEMBERS.setdefault(entry["settings"].get("account") or entry["kind"], set()).add(entry["kind"])
    for entry in entries:
        if kind is None or entry["kind"] == kind:
            print(f"gpu: {spend.summary(entry['kind'], entry['settings'])}")
    return 0


#: how often `bazel --gpu` reads the router's log of an action it follows, and asks whether it has ended
FOLLOW_SECS = 0.5


def _routed(argv: list[str]) -> int:
    """`bazel --gpu ACTION` of `ROUTED`: the router runs it (the placer's `box_run`) and this follows its log until it
    ends, exiting as it did; a router that does not answer runs nothing."""
    from fsla_devtools.graph import placement, router

    folder = router.state_dir()
    answer = placement.ask(folder, {"op": "box_run", "argv": argv}, timeout=30)
    if "refused" in answer:
        if argv and argv[0] == "status":
            #: THE SPEND WITH NO ROUTER RUNNING: each pool's from the router's database (`spend.load_reports`)
            return spend_status(_parser().parse_args(argv).provider, answer["refused"])
        raise SystemExit(f"bazel --gpu: the router did not take the action ({answer['refused']}): the router runs every "
                         "action on a box (`bazel --router start`)")
    log, offset = Path(answer["log"]), int(answer["offset"])
    while True:
        done = placement.ask(folder, {"op": "box_op", "id": answer["id"]}, timeout=30)
        if log.exists():
            with open(log, "rb") as f:
                f.seek(offset)
                text = f.read()
            offset += len(text)
            sys.stdout.write(text.decode(errors="replace"))
            sys.stdout.flush()
        if "refused" in done or done.get("unknown"):
            print(f"bazel --gpu: the router no longer knows action {answer['id']} "
                  f"({done.get('refused') or 'a router restarted since'}): its log is {log}", file=sys.stderr)
            return 1
        if done.get("exit") is not None:
            return int(done["exit"])
        time.sleep(FOLLOW_SECS)


def main(argv: list[str]) -> int:
    """`bazel --gpu [--provider KIND] start [--minutes N] | boxes | status | stop | destroy | image FAMILY | prepare | ssh
    COMMAND`: the router runs each action on a box (`ROUTED`, `_routed`); `boxes`, `price` and `ssh` run
    here."""
    a = _parser().parse_args(argv)
    if a.action in ROUTED:
        return _routed(argv)
    if a.action == "boxes":
        code = boxlog.report(a.json)
        if not a.json:
            #: THE SESSION LOG'S FIXES of the last day (fsla_devtools.graph.spend: never silent)
            for fix in spend.corrections(time.time() - 86400):
                print(f"session log {time.strftime('%Y-%m-%d %H:%M', time.localtime(fix['t']))}: {fix['op']} "
                      f"{fix.get('kind', '')} session of box {fix['box']}: {fix['corrected']}")
        return code
    if a.action == "price":
        kind, settings, _, _ = _served(a.provider)
        found = boxes.provider(kind, settings).price()
        print(f"gpu: {kind}'s price ${found.dph:.4f} a running hour ({found.source})"
              + (f"; the machine config's price_dph ${settings['price_dph']:.4f} replaces it"
                 if settings.get("price_dph") is not None else ""))
        return 0
    #: ssh: the box's address from the router's memory (`box_state`)
    from fsla_devtools.graph import placement, router

    _, settings, _, entry = _served(a.provider)
    answer = placement.ask(router.state_dir(), {"op": "box_state", "name": entry["name"]}, timeout=30)
    box = _box(answer.get("state"))
    #: the words as one remote command line, as ssh takes it (a quoted word stays quoted)
    return subprocess.run(ssh_argv(settings, box.address, " ".join(a.command))).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = ["BOX_ROOT", "ROUTED", "grants_of", "main", "prepare_script", "provider_entry", "run", "tunnel_argv", "up",
           "worker_config"]
