"""WHAT NOTHING USES (2026-12-08): the front door's hourly trim of what is left on the disk by what no longer exists, beside
the repository contents' cap (`fsla_devtools.disk.contents`).

- ORPHANED OUTPUT BASES: a base under a Bazel output user root (`front_door.bazel_output_roots`, by default the user's)
  whose `DO_NOT_BUILD_HERE` names a workspace folder that is gone, and whose server is not running (`server/server.pid.txt`
  names no live process of that base, and an empty file names none; one that cannot be read counts as running), is
  removed, its read-only folders made writable first. No function of `worktrees` can: its `expunge` runs Bazel in the
  workspace, which is not there. A base without the marker is not named, so it stays.
- A BUNDLE CHECKOUT'S OUTPUT BASE (2026-12-08: 71 of them, 17 GiB, and no cap counted them): the checkout of a commit a
  bundle was built from (`<build cache>/bundles/checkouts/<commit>`) stays in the cache but its server is shut down when
  the build ends, so its base is never read again; it is removed once its server is not running and it has been unused
  for `BUNDLE_IDLE` (a bundle's tags build one after another in one checkout and its base). The checkout is rebuilt cold
  if it is ever built again.
- RETIRED BUILD-FOLDER ENTRIES: an entry of the build cache (`machine.build_cache`) whose name `RETIRED` lists, one no code
  of any of the four repositories reads or writes any more, is removed. `pycache` is not one: `fsla_devtools.machine`'s
  `dev-env` points `sys.pycache_prefix` at it.

At most once an `EVERY`, under a lock a second trimmer does not wait for; says one line of what it removed.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import stat
import sys
import time
from pathlib import Path

from fsla_devtools import config
from fsla_devtools.disk import contents, worktrees

EVERY = 3600
GIB = 1024**3
#: how long a bundle checkout's output base must have gone unused before it is removed
BUNDLE_IDLE = 6 * 3600
#: the build cache's entries nothing writes or reads: `keys`, the keyed engine's results (deleted with the engine, commit
#: 79a1187: each commit is built in its own workspace)
RETIRED = ("keys",)


def _delete(path: Path) -> None:
    """`path` gone, every folder under it made writable first (Bazel leaves its repositories and outputs read-only, and a
    file under a read-only folder cannot be unlinked, whatever its own mode); a link is unlinked, not followed."""
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
        return
    pending = [path]
    while pending:
        folder = pending.pop()
        os.chmod(folder, stat.S_IRWXU)
        with os.scandir(folder) as found:
            pending.extend(Path(e.path) for e in found if e.is_dir(follow_symlinks=False))
    shutil.rmtree(path)


def _unused_since(base: Path) -> float:
    """When `base` was last touched: the newest of the base and its `server/` folder (a server's start writes there)."""
    times = []
    for path in (base, base / "server"):
        with contextlib.suppress(OSError):
            times.append(path.stat().st_mtime)
    return max(times, default=0.0)


def orphaned_bases(roots: list[Path], bundles: Path | None = None, now: float | None = None) -> list[Path]:
    """The output bases under `roots` whose workspace folder is gone and whose server is not running, and those of the
    bundle checkouts under `bundles` (`<bundles>/checkouts/<commit>`) whose server is not running and that are unused for
    `BUNDLE_IDLE`."""
    now = time.time() if now is None else now
    checkouts = os.path.realpath(bundles / "checkouts") if bundles is not None else None
    found = []
    for root in roots:
        for base in sorted(root.iterdir()) if root.is_dir() else []:
            try:
                workspace = (base / worktrees.MARKER).read_text().strip()
            except OSError:
                continue
            if not workspace or contents.server_running(base):
                continue
            idle_checkout = (checkouts is not None and os.path.dirname(os.path.realpath(workspace)) == checkouts
                             and _unused_since(base) < now - BUNDLE_IDLE)
            if idle_checkout or not os.path.exists(workspace):
                found.append(base)
    return found


def trim(roots: list[Path], build: Path, now: float | None = None) -> tuple[int, int, int, int]:
    """(orphaned bases removed, their bytes, retired entries removed, their bytes)."""
    bases = size = 0
    for base in orphaned_bases(roots, build / "bundles", now):
        held = worktrees.disk_bytes([base])
        try:
            _delete(base)
        except OSError:
            continue
        bases += 1
        size += held
    retired = freed = 0
    for name in RETIRED:
        path = build / name
        if not (path.exists() or path.is_symlink()):
            continue
        held = worktrees.disk_bytes([path])
        try:
            _delete(path)
        except OSError:
            continue
        retired += 1
        freed += held
    return bases, size, retired, freed


def trim_if_due(now: float | None = None) -> None:
    """At most once an `EVERY`, under a lock nobody waits for, one line when it removed any."""
    build = Path(config.machine("machine.build_cache"))
    stamp = build / "bazel" / "stale-trimmed.stamp"
    now = time.time() if now is None else now
    if not (build / "bazel").is_dir():
        return
    if stamp.is_file() and stamp.stat().st_mtime > now - EVERY:
        return
    with open(build / "bazel" / ".stale-trim.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if stamp.is_file() and stamp.stat().st_mtime > now - EVERY:
            return
        bases, size, retired, freed = trim(worktrees.output_roots(), build, now)
        stamp.touch()
        os.utime(stamp, (now, now))
    if bases:
        print(f"stale trim: {bases} Bazel output bases whose workspace is gone or a bundle's checkout, and whose server is "
              f"not running, removed ({size / GIB:.2f} GiB)", file=sys.stderr)
    if retired:
        print(f"stale trim: {retired} build-cache entries no code uses any more ({', '.join(RETIRED)}) removed "
              f"({freed / GIB:.2f} GiB)", file=sys.stderr)
