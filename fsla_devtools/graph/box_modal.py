"""THE MODAL BOX PROVIDER (fsla_devtools.graph.boxes' interface): a Modal Sandbox holding one GPU, billed by the
second, reached like any box (docs/specs/router/gpu-boxes.md#gpu-boxes). Its calls go through Modal's own client, run by
that client's interpreter (`box_modal_sdk`, `settings["python"]`), which reads its token from its own config: this module
reads no credential.

THE SANDBOX (measured 2026-11-29, fsla-scratch workflows/c7074ef4/modal-provider-progress.md): the thin image -- the
pinned devbox_base by its digest, openssh-server added without upgrading any of its packages, the pinned NativeLink --
so it changes only with those pins; sshd on an unencrypted port through Modal's TCP tunnel (an H100 sandbox answers
ssh about 3 s after the ask), its network open -- a feature a provider cannot give is declared absent, never emulated
(Blake, 2026-12-03: "if we can't have a per-action sandbox, then there is no sandbox"), so Modal's actions hold no network
namespace (`sandbox_holds`) and the container is not cut off either;
Modal ends it at the start's cap (`minutes`), whatever this machine does. Everything else -- the action's entrypoint,
the worker's launcher, the idle watcher and the end of a session -- goes in over ssh at start (`setup_script`), so
devtools' code is never an image layer.

THE CAS THE WORKER EXECUTES FROM is its entry's reach (fsla_devtools.graph.cache_reach, its `reads` and `writes`,
fsla_devtools.graph.gpu.worker_config): the sandbox's own disk first, its own tier `volume` -- a filesystem store on a
Modal Volume (`settings["volume"]`, v2, mounted at `MOUNT`: it outlives every sandbox, so a blob crosses the home link
once) -- where the entry reads it, then the tiers of this machine and BuildBuddy it reads. Its outputs go to the tiers
it writes, its action results to the router.

THE VOLUME'S BOUND (`cache_max_gb`): NativeLink evicts nothing there (its filesystem store keys eviction on the files'
atime, which it never sets). At a session's end (`fsla-box-end`: `bazel --gpu destroy`, or the sandbox's own idle end)
the sandbox stops its worker, records each blob's last use as its mtime on the Volume -- every blob its own disk's CAS
holds, which is what the session read or wrote -- evicts the least recently used until the Volume's CAS is under the
cap, and syncs the Volume. No in-flight read loses a blob: the worker is stopped first, and another sandbox sees only
its mount's snapshot (Modal refuses a reload while a file is open, and NativeLink never reloads).

THE WARM-UP (fsla_devtools.graph.warmup, `gpu.warm`): the GPU sandbox has its network, so it warms the Volume itself, as a
Nebius box warms its own disk: over ssh, before its worker starts, `warm_store.py` fetches the archives its Volume's
markers (`warm/<sha256>.json`, in the Volume beside `cas`) do not name from their origins and stores their blobs in
`warm_store` (the Volume's CAS), so a blob crosses the home link once and a start whose archives are all marked fetches
nothing. The session's end drops the marker of an archive the sweep evicted a blob of. (A separate CPU warm-up sandbox
with a baked snapshot image and a prefetch emulated a cut-off network and measured no saving, so the warm-up runs
on the GPU sandbox alone.)

THE IDLE END: with no action in flight and none started for the idle hold it is given at start
(fsla_devtools.graph.gpu.start: its entry's `idle_secs`, bounded by its lifetime and the money), the sandbox ends its
session itself and stops; its tunnel closes, so its platforms stop registering, and the router closes its session.

ITS CONSTANTS (`boxes.hold_settings`), each tuned in its entry: the idle hold `IDLE_SECS` and its one start, a create
(`START_SECS`), measured under the worker of 2026-12-10 (NativeLink's release of digest 9baf1eaabe3e): a sandbox on the
warm Volume 130 s from the ask to its first step, the median of its last five; the idle hold the same, the start it
avoids. A sandbox is never stopped, so it has no resume, and it saves no image, so no rebuild.

THE MONEY: `cost` counts ACTUAL DOLLARS (Blake, 2026-12-02): every running minute at Modal's own rates (as `price` last
read them; the settings' `gpu_dph`, `cpu_dph` a core, `mem_dph` a GiB where its rates do not answer). ITS PRICE (`price`)
is Modal's own rates (`Workspace.billing.rates()`: a sandbox's GPU-hour, core-hour and GiB-hour, each by its key,
`rate_keys`), a key its rates lack the settings' rate, and the settings' estimate where its rates do not answer; Modal's
monthly credits are spend like any other (Blake, 2026-12-10), so a step is priced at that price. ITS REPORT OF ITS SPEND
EVER (`reported`) is the workspace's cost report (`billing.report`, every object's rows), BEFORE ITS CREDITS (Blake,
2026-12-10: "Ok"): daily from a year back -- the farthest Modal reports -- to today, then hourly to the last whole
hour, its end; its data lands within minutes, the entry's `report_lag_secs`. THE HISTORY BEFORE THE CURRENT MONTH IS READ
ONCE AND KEPT (`SpendBook`: in the provider's file beside its API log, so a restart of the router does not read a year
again; spend older than a year, which Modal stops reporting, stays counted) and each read asks Modal for this month's days
and today's hours alone, its calls paced and backed off where Modal's rate limit refuses (`REPORT_PAUSE_SECS`,
`BACKOFF_SECS`).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
import time
from collections.abc import Collection
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from fsla_devtools.graph.boxes import (
    DEADLINE_BIN,
    END_LABEL,
    HOLD_FILE,
    Box,
    Price,
    Reported,
    Setting,
    Status,
    arm_watchdog,
    box_name,
    deadline_script,
    hold_settings,
    idle_guard,
    report_settings,
)

#: ITS CONSTANTS' DEFAULTS (the module's docstring): its idle hold and its one start's seconds
IDLE_SECS = 130
START_SECS = {"create": 130}
#: its report's: read every 15 minutes (thirteen calls of its client in one process), and its data lands within minutes
#: of the hour it holds (Modal's documentation), so the session log counts its last 15 minutes again
REPORT_SECS = 900
REPORT_LAG_SECS = 900

SETTINGS = {
    "key_file": Setting("path", None, "Modal's own token file (its client's config: checked by existence and mode, "
                        "never read here)"),
    "log": Setting("path", None, "the API log: every call to Modal, its arguments, exit code and reply"),
    "ssh_key": Setting("path", None, "the ssh key root in the sandbox takes (its `.pub` beside it)"),
    "app": Setting("str", "fsla-box", "the Modal app the sandboxes belong to"),
    "volume": Setting("str", "fsla-box-cas", "the Modal Volume (v2) holding the CAS between sandboxes"),
    "cache_max_gb": Setting("int", 200, "the Volume's CAS is evicted to this many GiB, least recently used first, at "
                            "each session's end (Modal bills a Volume above 1 TiB)"),
    "gpu": Setting("str", "H100!", "Modal's GPU type (the ! takes no automatic upgrade to another card); \"none\": a "
                   "sandbox of cores alone, which fills the Volume at a fraction of a GPU's price (`gpu_dph` 0)"),
    "cpu": Setting("int", 4, "the sandbox's cores"),
    "memory_gib": Setting("int", 32, "the sandbox's memory, GiB"),
    "gpu_dph": Setting("float", 3.95, "dollars a GPU-hour (Modal's rate), counted where Modal's rates do not answer"),
    "cpu_dph": Setting("float", 0.1419, "dollars a core-hour (Modal's sandbox rate)"),
    "mem_dph": Setting("float", 0.024, "dollars a GiB-hour (Modal's sandbox rate)"),
    "minutes": Setting("int", 15, "a start's maximum lifetime: Modal ends the sandbox at it, whatever runs (an "
                       "H100 minute is about $0.09 with its cores and memory)"),
    "python": Setting("path", "~/.local/share/uv/tools/modal/bin/python", "the interpreter of Modal's own client"),
    **hold_settings(IDLE_SECS, START_SECS),
    **report_settings(REPORT_SECS, REPORT_LAG_SECS),
}

#: MODAL'S SANDBOX MAXIMUM: a sandbox lives at most 24 hours (Modal's limit on a Sandbox's `timeout`); a start's
#: `minutes` past it is refused
MAX_MINUTES = 24 * 60
#: MODAL'S RATES BY THEIR KEYS (`Workspace.billing.rates()`, client 1.6.4: a mapping of the server's own key names to
#: decimal strings, which the client's types do not name; read from the logged replies of the billing calls,
#: 2026-11-29): `gpu_hour_cost_<gpu>` (t4, l4, l40s, a100_40gb, a100_80gb, h200, b200, b300 in the logs' tails),
#: `cpu_hour_cost` and `mem_gib_hour_cost` (a Function's), `cpu_hour_cost_sandbox` and `mem_gib_hour_cost_sandbox` (a
#: Sandbox's), `egress_gib_cost`, `volume_storage_gib_month_cost` and the endpoints' token prices. A sandbox is priced
#: by its GPU-hour, core-hour and GiB-hour, each in dollars an hour, its GPU's key named from the settings' `gpu`
#: (`rate_keys`)
GPU_RATE, CPU_RATE, MEM_RATE = "gpu_hour_cost_{gpu}", "cpu_hour_cost_sandbox", "mem_gib_hour_cost_sandbox"
#: where the Volume is mounted in the sandbox (the worker's middle CAS tier is under it)
MOUNT = "/vol"
#: the sandbox's own scripts (`setup_script`) and its worker's log
LOG = "/var/log/fsla-box-worker.log"
SDK = Path(__file__).with_name("box_modal_sdk.py")
#: how long a create or a terminate may take before it counts as failed
WAIT_SECS = 600


#: THE WORKER'S COMMANDS (fsla_devtools.graph.gpu's): no systemd in a sandbox
WORKER = {
    "restart": "/usr/local/bin/fsla-box-worker restart",
    "registered": f"grep -ciE 'connected to scheduler|worker registered|registered with' {LOG} || true",
    "active": "/usr/local/bin/fsla-box-worker status",
    "end": "/usr/local/bin/fsla-box-end",
}


def _script(path: str, text: str) -> str:
    return f"cat > {path} <<'FSLA_EOF'\n{text.strip()}\nFSLA_EOF\nchmod 0755 {path}\n"


#: AN ACTION IN THE SANDBOX is the one entrypoint every worker runs (fsla_devtools.graph.worker: its layer written in at
#: setup, `layer_script`), no linux-sandbox feature (`Provider.sandbox_holds`), the locks its needs name of the
#: sandbox's host agent: its one card's GPU lock and the quiet lock
#: THE SANDBOX'S HOST AGENT (Blake, 2026-11-29: one host agent serves every lock, on every machine that builds): the
#: agent's own file (fsla_devtools.agent.server: the standard library alone) as root, its clock backend none (a Modal
#: sandbox withholds `gpu_clock_lock`), started detached at setup and serving until the sandbox ends
_AGENT_START = ("if ! pgrep -f '@AGENT_BIN@ serve' >/dev/null; then\n"
                "  setsid nohup @AGENT_BIN@ serve --idle-secs 0 --clock none >> @LOG@ 2>&1 < /dev/null &\n"
                "fi\nfor i in $(seq 50); do @AGENT_BIN@ offers >/dev/null && break; sleep 0.2; done\n"
                "@AGENT_BIN@ offers\n")

_WORKER = """#!/bin/bash
# THE SANDBOX'S WORKER (fsla_devtools.graph.box_modal): NativeLink on the config the front door wrote, detached; the
# providers' BuildBuddy key (the sandbox's secret, @KEY_ENV@) filled into a copy in memory (/dev/shm), never on disk
set -u
pid() { pgrep -f '^/opt/fsla-box/nativelink @CONFIG@' || true; }
case "$1" in
  restart)
    p=$(pid); [ -n "$p" ] && kill $p && sleep 1
    mkdir -p @ROOT@/cas @ROOT@/tmp-cas @ROOT@/work @MOUNT@/cas @MOUNT@/tmp-cas /dev/shm/fsla-box
    [ "$(stat -f -c %T /dev/shm)" = tmpfs ] || { echo "no tmpfs at /dev/shm: the key is not written" >&2; exit 9; }
    (umask 077 && python3 -I -c 'import json, os, sys
key = os.environ.get(sys.argv[1], "")
text = open(sys.argv[2]).read()
if sys.argv[3] in text and not key:
    # an ssh session holds none of the environment the sandbox began with: the secret is in its first process
    try:
        first = dict(e.split("=", 1) for e in open(sys.argv[4]).read().split("\\0") if "=" in e)
    except OSError:
        first = {}
    key = first.get(sys.argv[1], "")
if sys.argv[3] in text and not key:
    sys.exit("the config needs the key and the sandbox holds no " + sys.argv[1])
sys.stdout.write(text.replace(json.dumps(sys.argv[3]), json.dumps(key)))' @KEY_ENV@ /etc/fsla-box/worker.json \
      @KEY_PLACE@ /proc/1/environ > @CONFIG@) || exit 9
    # detached, no stream of the caller's held (else the caller's ssh waits on them)
    RUST_LOG=info NO_COLOR=1 setsid nohup @LAYER@/bin/fsla-worker run --nativelink /opt/fsla-box/nativelink @CONFIG@ \
      >> @LOG@ 2>&1 < /dev/null &
    if ! pgrep -f '^/bin/bash /usr/local/bin/fsla-box-idle' >/dev/null; then
      setsid nohup /usr/local/bin/fsla-box-idle >> @LOG@ 2>&1 < /dev/null &
    fi
    # nativelink is the worker's child, spawned after its own start: on a slow sandbox it is not there after 1 s (it
    # exited silently with status 1 here on three starts in a day); wait for it, and say what the worker's log holds if
    # it never comes
    for i in $(seq 75); do [ -n "$(pid)" ] && exit 0; sleep 0.2; done
    echo "restart: the worker's nativelink is not running 15 s after its start; the log's last lines:" >&2
    tail -n 15 @LOG@ >&2; exit 1 ;;
  stop)
    p=$(pid); [ -z "$p" ] && exit 0; kill $p; for i in $(seq 50); do [ -z "$(pid)" ] && exit 0; sleep 0.2; done; kill -9 $p ;;
  status)
    [ -n "$(pid)" ] && echo active || echo inactive ;;
esac
"""

#: THE SANDBOX'S IDLE END: the box-side idle guard (fsla_devtools.graph.boxes.IDLE_GUARD), which ends the session and
#: then sshd, which ends the sandbox
_IDLE_END = '/usr/local/bin/fsla-box-end; kill "$(cat /run/fsla-box/sshd.pid)"'

#: THE SESSION'S END: the worker stopped, last use recorded on the Volume, the LRU sweep to the cap, the Volume synced
_END = r'''#!/usr/bin/python3 -I
# THE SESSION'S END IN THE MODAL SANDBOX (fsla_devtools.graph.box_modal): stop the worker; record each Volume blob this
# session read or wrote (its local CAS) as used now (mtime); evict the least recently used until the Volume's CAS is
# under @CAP@ GiB, and the warm-up's markers of what it evicted; sync the Volume. Prints one JSON line.
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
t0 = time.time()
subprocess.run(["@WORKER@", "stop"])
local, vol, cap = "@ROOT@/cas", "@MOUNT@/cas", @CAP@ * 1024**3

def blobs(root):
    for d, _, files in os.walk(root):
        for f in files:
            yield os.path.join(d, f)

def key(path, root):
    rel = os.path.relpath(path, root)
    head, _, tail = rel.rpartition("/")
    # a generation's suffix (NativeLink's d2/<hash>-<size>-<generation>, s2/<key>-<generation>) is no part of the blob
    return (head, tail.rsplit("-", 1)[0] if head in ("d2", "s2") else tail)

used = {key(p, local) for p in blobs(local)}
on_vol = {}
for p in blobs(vol):
    try:
        st = os.stat(p)
    except OSError:
        continue
    on_vol[p] = (st.st_mtime, st.st_size)
now = time.time()
touched = [p for p in on_vol if key(p, vol) in used]
with ThreadPoolExecutor(16) as ex:
    list(ex.map(lambda p: os.utime(p, (now, now)), touched))
for p in touched:
    on_vol[p] = (now, on_vol[p][1])
total = sum(s for _, s in on_vol.values())
before, evicted, gone = total, 0, set()
for p, (mtime, size) in sorted(on_vol.items(), key=lambda kv: kv[1][0]):
    if total <= cap or mtime >= now:
        break
    try:
        os.remove(p)
        total -= size
        evicted += 1
        gone.add(p)
    except OSError:
        pass
# a warm-up's marker (fsla_devtools.graph.warm_store) naming a blob the sweep evicted goes too: the Volume's markers
# then name exactly the archives it holds whole, which the next start's warm-up reads
held = {key(p, vol)[1] for p in on_vol if p not in gone and key(p, vol)[0] == "d2"}
unmarked = 0
for name in (os.listdir("@MOUNT@/warm") if gone and os.path.isdir("@MOUNT@/warm") else []):
    try:
        with open(os.path.join("@MOUNT@/warm", name)) as f:
            blobs = json.load(f)["blobs"]
    except (OSError, ValueError, KeyError):
        blobs = None
    if blobs is None or any(s and f"{h}-{s}" not in held for h, s in blobs):
        try:
            os.remove(os.path.join("@MOUNT@/warm", name))
            unmarked += 1
        except OSError:
            pass
t = time.time()
sync = subprocess.run(["sync", "@MOUNT@"]).returncode
print(json.dumps({"used_local": len(used), "volume_blobs": len(on_vol), "touched": len(touched), "evicted": evicted,
                  "volume_gib_before": round(before / 1024**3, 3), "volume_gib_after": round(total / 1024**3, 3),
                  "cap_gib": @CAP@, "unmarked": unmarked, "sync_rc": sync, "sync_s": round(time.time() - t, 2),
                  "end_s": round(time.time() - t0, 1)}))
'''


#: where `setup_script` writes the sandbox's own programs, and the host agent's file
BIN = "/usr/local/bin"
AGENT_BIN = f"{BIN}/fsla-host-agent"


#: THE PROVIDERS' KEY IN THE SANDBOX: Modal's secret, this variable of the sandbox's environment (made from the key file
#: by Modal's client, `box_modal_sdk`), filled into the worker's config in memory (`CONFIG`)
KEY_ENV = "FSLA_BUILDBUDDY_PROVIDERS_KEY"
CONFIG = "/dev/shm/fsla-box/worker.json"


def _fill(text: str, settings: dict, root: str, mount: str, worker_bin: str) -> str:
    from fsla_devtools.graph import gpu, worker

    worker_path = worker_bin
    return (text.replace("@ROOT@", root).replace("@MOUNT@", mount).replace("@LOG@", LOG).replace("@WORKER@", worker_path)
            .replace("@KEY_ENV@", KEY_ENV).replace("@CONFIG@", CONFIG).replace("@KEY_PLACE@", gpu.KEY_PLACE)
            .replace("@CAP@", str(settings["cache_max_gb"])).replace("@AGENT_BIN@", AGENT_BIN)
            .replace("@LAYER@", worker.LAYER))


def end_script(settings: dict, root: str, mount: str = MOUNT, worker: str = f"{BIN}/fsla-box-worker") -> str:
    """The session's end (`fsla-box-end`): the worker stopped, the Volume's last use recorded, its LRU sweep, its sync."""
    return _fill(_END, settings, root, mount, worker)


def setup_script(settings: dict, root: str) -> str:
    """What goes into a fresh sandbox over ssh before its worker starts: the action's entrypoint and the step's
    deadline at the sandbox's end (`boxes.DEADLINE`), the worker's launcher, the idle watcher and the session's end."""
    worker = f"{BIN}/fsla-box-worker"
    hold = int(settings.get("idle_hold_secs", settings.get("idle_secs", IDLE_SECS)))
    from fsla_devtools import agent

    return ("#!/bin/bash\nset -euo pipefail\nmkdir -p /etc/fsla-box /run/fsla-box\n"
            f"echo {hold} > {HOLD_FILE}\n"
            + _script(AGENT_BIN, agent.SERVER.read_text())
            + _fill(_AGENT_START, settings, root, MOUNT, worker)
            + _script(DEADLINE_BIN, deadline_script())
            + layer_script()
            + _script(worker, _fill(_WORKER, settings, root, MOUNT, worker))
            + _script(f"{BIN}/fsla-box-idle", idle_guard(root, _IDLE_END))
            + _script(f"{BIN}/fsla-box-end", end_script(settings, root))
            + "echo set-up\n")


def layer_script() -> str:
    """THE WORKER LAYER in the sandbox (fsla_devtools.graph.worker), written at setup: every file of it but the pinned
    releases, which the image holds (`image_spec`), each linked into the layer's folder."""
    from fsla_devtools.graph import worker

    out = f"mkdir -p {worker.LAYER}/bin\nln -sfn /opt/fsla-box/nativelink {worker.LAYER}/bin/nativelink\n"
    for name, (data, _mode) in sorted(worker.layer_files(releases=False).items()):
        out += _script(f"{worker.LAYER}/{name}", data.decode())
    return out


def image_spec() -> dict:
    """The thin image by its pins: devbox_base's digest, NativeLink's release and Bazel's linux-sandbox (the worker
    layer's releases: fsla_devtools.graph.worker)."""
    from fsla_devtools import pinned
    from fsla_devtools.graph import worker

    base, nl, ls = pinned.read_pin("devbox_base"), pinned.read_pin("nativelink"), pinned.read_pin("linux_sandbox")
    return {"devbox_base": f"{base['image']}@{base['digest']}",
            "nativelink": {"url": nl["release_url"], "sha256": nl["asset_sha256"], "root": nl["archive_root"],
                           "binary": nl["binary_path"]},
            "linux_sandbox": {"url": ls["release_url"], "sha256": ls["asset_sha256"], "member": ls["member"],
                              "member_sha256": ls["member_sha256"], "to": f"{worker.LAYER}/bin/linux-sandbox"}}


def stale_app(name: str, current: str) -> bool:
    """A deployed app this provider made earlier: not `current`, and named by its own forms -- `<current>-...`, or the
    task-named `fsla-t<N>` of before the router dropped task names. Any other app in the workspace is not ours."""
    return name != current and (name.startswith(current + "-") or re.fullmatch(r"fsla-t\d+", name) is not None)


#: THE REPORT'S READS ARE PACED AND BACKED OFF. Modal documents no limit on its billing report (2026-12-11: its guide and
#: client reference name none; its refusal is `ResourceExhaustedError`, "Rate limit exceeded for workspace billing report
#: requests", which the router met on the thirteen calls of its first read), so the reader stays far under any plausible
#: one: a year's history is read once (twelve calls, then kept: `SpendBook`), a read after it asks two calls (this month's
#: days, today's hours), each call `REPORT_PAUSE_SECS` after the one before (at most ten a minute), and a refusal stops
#: every call for `BACKOFF_SECS`, doubled at each refusal in a row to `BACKOFF_MAX_SECS`
REPORT_PAUSE_SECS = 6
BACKOFF_SECS = 1800
BACKOFF_MAX_SECS = 4 * 3600
#: a daily window spans at most 31 days, a year back (Modal's, measured 2026-12-11); an hourly one at most 7
DAILY_DAYS, BACK_DAYS = 31, 365


@dataclass
class SpendBook:
    """THE WORKSPACE'S SPEND THAT NO LATER READ CHANGES, kept: the cost of every whole day from `BACK_DAYS` back to
    `through` (the first of a month, ISO date; `dollars`, a decimal string), read once and added to when a month ends,
    so a read asks only for this month's days and today's hours. Kept in the router's memory by the provider and in a
    file beside its API log (`Modal.book_path`) so a restart of the router reads no year again; the refusal's
    back-off (`retry_at`, epoch seconds; `backoff`, its length) is kept there too, so a restart does not ask
    sooner. A day older than a year, which Modal no longer reports, stays counted: the spend ever only grows."""

    through: str | None = None
    dollars: str = "0"
    retry_at: float = 0.0
    backoff: int = 0

    @classmethod
    def load(cls, path: Path) -> SpendBook:
        try:
            raw = json.loads(path.read_text())
            return cls(raw.get("through"), str(Decimal(str(raw.get("dollars", "0")))), float(raw.get("retry_at", 0.0)),
                       int(raw.get("backoff", 0)))
        except (OSError, ValueError, ArithmeticError, AttributeError):
            return cls()

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"through": self.through, "dollars": self.dollars, "retry_at": self.retry_at,
                                   "backoff": self.backoff}))
        tmp.replace(path)

    def windows(self, today: dt.datetime, hour: dt.datetime, month: dt.datetime) -> list[dict]:
        """The windows a read asks, in order: the history from where it is kept to the first of this month, in daily
        windows of at most 31 days; then this month's days to today and today's hours to the last whole hour."""
        out = []
        at = dt.datetime.fromisoformat(self.through) if self.through else today - dt.timedelta(days=BACK_DAYS)
        at = at.replace(tzinfo=dt.timezone.utc)
        while at < month:
            upto = min(month, at + dt.timedelta(days=DAILY_DAYS))
            out.append({"start": at.isoformat(), "end": upto.isoformat(), "resolution": "d", "keep": True})
            at = upto
        if month < today:
            out.append({"start": month.isoformat(), "end": today.isoformat(), "resolution": "d"})
        if hour > today:
            out.append({"start": today.isoformat(), "end": hour.isoformat(), "resolution": "h"})
        return out

    def take(self, done: list[dict]) -> Decimal:
        """The history extended by the windows read (those kept, in order: `through` moves to each one's end), and the
        total they and the rest of the windows read come to."""
        rest = Decimal(0)
        for window in done:
            cost = Decimal(window["dollars"])
            if window.get("keep"):
                self.dollars = str(Decimal(self.dollars) + cost)
                self.through = dt.datetime.fromisoformat(window["end"]).date().isoformat()
            else:
                rest += cost
        return Decimal(self.dollars) + rest

    def refuse(self, now: float) -> None:
        self.backoff = min(max(self.backoff * 2, BACKOFF_SECS), BACKOFF_MAX_SECS)
        self.retry_at = now + self.backoff

    def settle(self) -> None:
        self.backoff, self.retry_at = 0, 0.0


class Modal:
    kind = "modal"
    stops = False
    #: Modal ends the sandbox at the start's minutes itself (fsla_devtools.graph.boxes: the worst case is the cap)
    ends_at_cap = True
    #: its own tier `volume` (fsla_devtools.graph.cache_reach.OWN), the worker's where the entry reads it
    volume = MOUNT
    worker = WORKER
    #: no clock lock (gVisor: no host control; VM runtime: no GPU) and no counters (gVisor delivers no activity records)
    withholds = ("gpu_clock_lock", "gpu_counters")
    #: THE SANDBOX FEATURES ITS ACTIONS CAN HOLD (amendment 6), none: under gVisor linux-sandbox's read-only binds of the
    #: image's /bin, /usr and /lib do not hold (shown live, 2026-11-29: an action wrote /usr, mountinfo rw) and
    #: the sandbox's root is not read-only, so `filesystem` would be a claim, never a guarantee; its own network
    #: namespace mounts a sysfs gVisor refuses (the check of its network namespace), so `network` neither. An entry
    #: naming one is refused
    #: (fsla_devtools.graph.router); its actions run in the hardened sandbox alone, its firewall holding it to the router
    sandbox_holds: tuple[str, ...] = ()
    #: the sandbox ends itself after the idle hold (`_IDLE_END`, by the box-side idle guard)
    ends_idle = True
    #: the providers' key reaches the sandbox as Modal's secret, not over ssh (fsla_devtools.graph.gpu._worker_up)
    key_env = KEY_ENV
    #: BuildBuddy as the workers read it (`router.direct`, where the entry reads it), set by `bazel --gpu start`
    direct: dict | None = None

    def __init__(self, settings: dict):
        self.s = settings
        #: a running hour's dollars as Modal's rates last gave it (`price`), else None: the settings' rates stand in
        self.rate: float | None = None
        #: the real price `price` last read (None until it reads one, and where it only estimates)
        self.price_read: Price | None = None
        #: the time its report reads against (a test's clock)
        self.now = time.time

    # -- the calls -------------------------------------------------------------------------------------------------

    def call(self, verb: str, arg: dict, timeout: int = WAIT_SECS) -> tuple[int | None, dict, str]:
        """One call through Modal's client, logged whole (its time, arguments, exit code, reply and the error's tail)."""
        argv = [self.s["python"], "-I", str(SDK), verb, json.dumps(arg)]
        code, out, err = None, "", ""
        try:
            done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
            code, out, err = done.returncode, done.stdout, done.stderr
        except subprocess.TimeoutExpired as late:
            err = f"timed out after {timeout} s: {late}"
        except OSError as missing:
            err = f"Modal's client did not run: {missing}"
        log = Path(self.s["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps({"t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "verb": verb,
                                "arg": {k: v for k, v in arg.items() if k != "pubkey"}, "rc": code,
                                "out": out[-2000:], "err": err[-2000:]}) + "\n")
        try:
            reply = json.loads(out.strip().splitlines()[-1]) if code == 0 and out.strip() else {}
        except ValueError:
            reply = {}
        return code, reply, err

    # -- the interface -----------------------------------------------------------------------------------------------

    def cost(self, running_minutes: float, minutes: float) -> float:
        """ACTUAL DOLLARS: the running minutes at Modal's rates as last read (`price`), else the settings' rates. Never
        calls the provider (the placer asks under its lock)."""
        rate = self.capped_rate() if self.rate is None else self.rate
        return round(rate * running_minutes / 60.0, 4)

    def capped_rate(self) -> float:
        """The settings' own rates for the sandbox's shape, a running hour."""
        return self.s["gpu_dph"] + self.s["cpu"] * self.s["cpu_dph"] + self.s["memory_gib"] * self.s["mem_dph"]

    def rate_keys(self) -> dict[str, str | None]:
        """The keys of Modal's rates this sandbox is priced by (`GPU_RATE`, `CPU_RATE`, `MEM_RATE`): its GPU's (none
        for a sandbox of cores alone) by the settings' `gpu`, lower case, `-` read `_`, its `!` dropped (`A100-80GB` is
        `gpu_hour_cost_a100_80gb`)."""
        card = self.s["gpu"].rstrip("!").lower().replace("-", "_")
        return {"gpu": None if card == "none" else GPU_RATE.format(gpu=card), "cpu": CPU_RATE, "mem": MEM_RATE}

    def price(self) -> Price:
        """Modal's own rates for the sandbox's shape (its GPU's, a core's, a GiB's: `rate_keys`), each key Modal's
        rates lack, or that is not a number, the settings' (`gpu_dph`, `cpu_dph`, `mem_dph`); all of them the settings'
        estimate where its rates do not answer."""
        settings = {"gpu": self.s["gpu_dph"], "cpu": self.s["cpu_dph"], "mem": self.s["mem_dph"]}
        estimate = settings["gpu"] + self.s["cpu"] * settings["cpu"] + self.s["memory_gib"] * settings["mem"]
        code, reply, err = self.call("rates", {}, timeout=120)
        rates = reply.get("rates") if code == 0 else None
        if not rates:
            return Price(round(estimate, 4), f"estimate: the settings' rates (Modal's rates did not answer, exit {code}: "
                         f"{err.strip()[-200:]})")
        found, absent = {"gpu": 0.0}, []
        for what, key in self.rate_keys().items():
            if key is None:
                continue
            try:
                found[what] = float(rates[key])
            except (KeyError, TypeError, ValueError):
                found[what] = float(settings[what])
                absent.append(f"{key} (the settings' {what}_dph)")
        dph = found["gpu"] + self.s["cpu"] * found["cpu"] + self.s["memory_gib"] * found["mem"]
        source = "Modal's rates (Workspace.billing.rates)"
        if absent:
            source += f"; absent from them: {', '.join(absent)}"
        self.rate = dph
        self.price_read = Price(round(dph, 4), source, time.time())
        return self.price_read

    #: what its report of its spend covers (`spend.Report.scope`): the workspace's every object, so an account's pools
    #: count it once
    report_scope = "the workspace"

    def reported(self) -> Reported:
        """ITS SPEND EVER, BEFORE ITS CREDITS (the module's docstring): the history before this month read once and
        kept (`SpendBook`), then only this month's days and today's hours each read; no call at all while a refusal's
        back-off runs."""
        source = "Modal's cost report of the workspace (billing.report), before credits"
        now = dt.datetime.fromtimestamp(self.now(), dt.timezone.utc)
        book = SpendBook.load(self.book_path)
        if book.retry_at > now.timestamp():
            return Reported(None, None, source, f"Modal's rate limit refused the report; the next read is at "
                            f"{dt.datetime.fromtimestamp(book.retry_at, dt.timezone.utc):%Y-%m-%dT%H:%MZ}")
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        hour = now.replace(minute=0, second=0, microsecond=0)
        month = today.replace(day=1)
        mine = book.windows(today, hour, month)
        code, reply, err = self.call("spend", {"windows": mine, "pause_secs": REPORT_PAUSE_SECS},
                                     timeout=120 + len(mine) * (REPORT_PAUSE_SECS + 60))
        if code != 0 or "done" not in reply:
            return Reported(None, None, source, f"it did not answer (exit {code}): {err.strip()[-200:]}")
        total = book.take(reply["done"])
        if reply.get("refused"):
            book.refuse(self.now())
            book.save(self.book_path)
            return Reported(None, None, source, f"Modal's rate limit refused the report ({reply['refused']}); "
                            f"{len(reply['done'])} of its {len(mine)} windows were read and the history through "
                            f"{book.through} is kept; the next read is at "
                            f"{dt.datetime.fromtimestamp(book.retry_at, dt.timezone.utc):%Y-%m-%dT%H:%MZ}")
        book.settle()
        book.save(self.book_path)
        return Reported(round(float(total), 4), hour.timestamp(), source)

    @property
    def book_path(self) -> Path:
        """Where its kept history lives: beside its API log."""
        return Path(self.s["log"]).with_suffix(".spend.json")

    @property
    def warm_store(self) -> tuple[str, int]:
        """Where its warm-up stores the archives' blobs (`gpu.warm`): the Volume's CAS, bounded at `cache_max_gb`."""
        return f"{MOUNT}/cas", self.s["cache_max_gb"] * 1024**3

    def setup(self, root: str, hold: int | None = None) -> str:
        """The sandbox's scripts, its idle end at the idle hold it is given (fsla_devtools.graph.gpu.start), else its
        entry's."""
        return setup_script({**self.s, **({"idle_hold_secs": hold} if hold is not None else {})}, root)

    def watchdog_script(self, box: Box) -> str:
        argv = [self.s["python"], "-I", str(SDK), "terminate", json.dumps({"id": box.id})]
        return " ".join(f"'{a}'" for a in argv)

    def start(self, image: str | None, minutes: int, command: str | None = None, instance: str | None = None,
              taken: Collection[str] = (), labels: dict[str, str] | None = None) -> Box:
        if minutes > MAX_MINUTES:
            raise SystemExit(f"modal: a sandbox lives at most {MAX_MINUTES} minutes (Modal's limit), asked {minutes}")
        now = time.time()
        name = box_name(self.kind, dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S"), command, instance)
        pub = Path(self.s["ssh_key"] + ".pub").read_text().strip()
        code, reply, err = self.call("create", {
            "app": self.s["app"], "name": name, "image": image_spec(),
            "gpu": None if self.s["gpu"] == "none" else self.s["gpu"], "cpu": self.s["cpu"],
            "memory_mib": self.s["memory_gib"] * 1024, "timeout_s": minutes * 60, "volume": self.s["volume"],
            "mount": MOUNT, "pubkey": pub,
            **({"tags": {**labels, END_LABEL: str(int(now + minutes * 60))}} if labels else {}),
            **({"buildbuddy": {"endpoint": self.direct["endpoint"], "key_file": self.direct["key_file"],
                               "env": KEY_ENV}} if self.direct else {})})
        if code != 0 or not reply.get("id"):
            raise SystemExit(f"modal: the sandbox was not created (exit {code}): {err[-800:]}")
        #: a sandbox is billed from its creation
        box = Box(kind=self.kind, id=reply["id"], name=name, address=f"{reply['host']}:{reply['port']}", created=now,
                  running_since=now, phases={"created": round(time.time() - now, 1)})
        #: Modal ends the sandbox at `minutes`; this machine's watchdog terminates it a minute after, never disarmed
        box.phases["watchdog pid"] = arm_watchdog(self.watchdog_script(box), minutes * 60 + 60,
                                                  Path(self.s["log"]).with_suffix(".watchdog.log"))
        return box

    def status(self, box: Box) -> Status:
        code, reply, _ = self.call("status", {"id": box.id, "app": self.s["app"]}, timeout=120)
        if code != 0 or "poll" not in reply:
            return Status("UNKNOWN", None, False)
        running, listed = reply["poll"] is None, reply["listed"]
        address = f"{reply['host']}:{reply['port']}" if running and reply.get("host") else None
        if running:
            return Status("RUNNING", address, listed)
        return Status("GONE", None, not listed)

    def listing(self) -> list[dict] | None:
        """The sandboxes Modal lists for the app, each `{"id", "name", "state", "labels", "created"}` (the router's poll;
        its labels the sandbox's tags, its name and creation none Modal's listing gives), or None where it did not
        answer."""
        code, reply, _ = self.call("listing", {"app": self.s["app"]}, timeout=120)
        return [{"id": b["id"], "name": "", "state": "RUNNING", "labels": dict(b.get("tags") or {}), "created": None}
                for b in reply["boxes"]] if code == 0 and "boxes" in reply else None

    def label(self, box: Box, labels: dict[str, str]) -> bool:
        """Tags added to the sandbox (its others kept); whether the call succeeded."""
        code, _, _ = self.call("tag", {"id": box.id, "tags": labels}, timeout=120)
        return code == 0

    def reconcile(self) -> list[str]:
        """THE PROVIDER'S OWN RESOURCES (Blake, 2026-12-02, docs/specs/router/router.md#provider-resources): only this
        provider's current app (`settings["app"]`) stays deployed; each older app of its own making (`stale_app`) is
        stopped, its sandboxes with it, and said like an orphan box. The router calls it each poll and knows no app.
        Returns the names stopped; a call that did not answer stops nothing."""
        code, reply, _ = self.call("apps", {}, timeout=120)
        if code != 0 or "apps" not in reply:
            return []
        stopped = []
        for found in reply["apps"]:
            name = found["name"]
            if not stale_app(name, self.s["app"]):
                continue
            code, _, err = self.call("stop_app", {"name": name}, timeout=120)
            if code == 0:
                stopped.append(name)
                print(f"router: stopped orphan Modal app {name} (the current is {self.s['app']})", file=sys.stderr,
                      flush=True)
        return stopped

    def stop(self, box: Box) -> Status:
        raise SystemExit("a Modal sandbox is not stopped: it is billed by the second and ends (bazel --gpu destroy)")

    def resume(self, box: Box) -> Box:
        raise SystemExit("a Modal sandbox is not resumed: `bazel --gpu start` makes a new one (about 3 s)")

    def save_image(self, box: Box, family: str) -> str:
        raise SystemExit("a Modal sandbox saves no image: its image is the thin one of the pins, its cache the Volume")

    def destroy(self, box: Box) -> bool:
        for attempt in range(5):
            seen = self.status(box)
            if seen.state == "GONE" and seen.verified:
                break
            if seen.state != "GONE":
                self.call("terminate", {"id": box.id}, timeout=120)
            time.sleep(2 * (attempt + 1))
        else:
            seen = self.status(box)
        if box.running_since:
            box.running_secs += time.time() - box.running_since
            box.running_since = None
        return seen.state == "GONE" and seen.verified


__all__ = ["IDLE_SECS", "MAX_MINUTES", "START_SECS", "MOUNT", "Modal", "SETTINGS", "WORKER", "end_script", "image_spec",
           "setup_script"]
