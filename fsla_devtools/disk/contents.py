"""THE CONTENTS CAP (2026-11-29): the front door trims the repo contents cache (`front_door.repo_contents_cache`)
least recently used first to under `front_door.repo_contents_max_gb` (20) before a build, beside
Bazel's own age bound (`--repo_contents_cache_gc_max_age`, `front_door.repo_contents_cache_gc_max_age`).

An entry is `contents/<predeclared inputs hash>/<uuid>/` (the extracted repository) with its `<uuid>.recorded_inputs`
beside it; Bazel touches the `.recorded_inputs` on every use, so its modification time is the entry's last use. Never
trimmed: an entry a live Bazel server's output base links to -- each live output base's `external/` symlinks name the
entries its repositories are extracted in, and a server is live when its `server/server.pid.txt` names a running
process. An entry a server does not link to is safe to delete: the next fetch that needs it extracts it again.

Cheap when nothing is due: a stamp's time is all a build reads, and the walk runs at most once an `EVERY`, under a lock
a second trimmer does not wait for. Null `front_door.repo_contents_max_gb` trims nothing.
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
from fsla_devtools.disk import worktrees

#: how often a build looks: one walk of the cache's tree
EVERY = 3600
#: how soon a build looks again when the cap was held over by running servers (they exit after minutes, so a look soon
#: finds fewer of them: the cache sat 19 GiB over its cap for hours, each hourly look landing among the live servers)
RETRY = 900
GIB = 1024**3


def _bazel() -> Path:
    return Path(config.machine("machine.build_cache")) / "bazel"


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _names_base(pid: int, base: Path) -> bool:
    """Whether process `pid` is `base`'s server: a Bazel server's command line carries its output base (its logging
    configuration, its out-of-memory hook). A process whose command line cannot be read is taken to be."""
    try:
        line = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return True
    return str(base) in line or os.path.realpath(base) in line


def server_running(base: Path) -> bool:
    """Whether the output base `base` has a server running: its `server/server.pid.txt` names a running process that is
    that base's server (a pid a later process took over is not). A pid file with nothing in it is a server that never
    finished starting or died on its way up, and names none; one that cannot be read or holds something else counts as
    running, one that is not there as not."""
    pid_file = base / "server" / "server.pid.txt"
    if not pid_file.exists():
        return False
    try:
        text = pid_file.read_text().strip()
        if not text:
            return False
        pid = int(text)
    except (OSError, ValueError):
        return True
    return _running(pid) and _names_base(pid, base)


def live_bases(roots: list[Path]) -> list[Path]:
    """The output bases under `roots` whose server runs (`server_running`)."""
    return [base for root in roots for base in (sorted(root.iterdir()) if root.is_dir() else []) if server_running(base)]


def in_use(contents: Path, bases: list[Path]) -> set[Path]:
    """The entries (`contents/<hash>/<uuid>`) the `external/` symlinks of `bases` point into."""
    root = os.path.realpath(contents)
    used = set()
    for base in bases:
        try:
            names = os.listdir(base / "external")
        except OSError:
            continue
        for name in names:
            try:
                target = os.readlink(base / "external" / name)
            except OSError:
                continue
            parts = Path(os.path.join(base / "external", target)).parts
            rootparts = Path(root).parts
            if parts[:len(rootparts)] == rootparts and len(parts) >= len(rootparts) + 2:
                used.add(Path(*parts[:len(rootparts) + 2]))
    return used


def disk_bytes(path: Path, seen: set[tuple[int, int]]) -> int:
    """The bytes `path` and everything under it holds on disk as `du --block-size=1` counts them: `st_blocks` x 512 of
    every inode (files, directories, symlinks; no link followed), each inode once across `seen` (a hardlink by its
    `(st_dev, st_ino)`), which this adds the inodes it counted to."""
    total = 0

    def count(p: str) -> None:
        nonlocal total
        try:
            st = os.lstat(p)
        except OSError:
            return
        key = (st.st_dev, st.st_ino)
        if key not in seen:
            seen.add(key)
            total += st.st_blocks * 512

    count(str(path))
    for here, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            count(os.path.join(here, name))
    return total


def entries(contents: Path, seen: set[tuple[int, int]] | None = None) -> list[tuple[float, Path, int]]:
    """Every entry as (last use, its directory, bytes), least recently used first; its bytes are its directory tree's
    and its `.recorded_inputs`' own inodes (`disk_bytes`), an inode shared with an earlier entry counted there. The last
    use is the `.recorded_inputs`' time; an entry without one is a write in progress and is not listed."""
    seen = set() if seen is None else seen
    found = []
    for group in sorted(contents.glob("*")):
        if not group.is_dir():
            continue
        for entry in sorted(group.iterdir()):
            if not entry.is_dir() or entry.is_symlink():
                continue
            recorded = entry.with_name(entry.name + ".recorded_inputs")
            try:
                used = recorded.stat().st_mtime
            except OSError:
                continue
            found.append((used, entry, disk_bytes(entry, seen) + disk_bytes(recorded, seen)))
    return sorted(found)


def measure(contents: Path) -> tuple[list[tuple[float, Path, int]], int]:
    """The entries, and the bytes of the cache's inodes no entry holds (the root, the hash directories, a lock): the
    entries and that remainder add up to `du -s --block-size=1 contents`."""
    seen: set[tuple[int, int]] = set()
    listed = entries(contents, seen)
    return listed, disk_bytes(contents, seen)


def _remove(entry: Path) -> None:
    entry.with_name(entry.name + ".recorded_inputs").unlink(missing_ok=True)

    def writable(func, path, _exc):
        os.chmod(path, stat.S_IRWXU)
        func(path)
    shutil.rmtree(entry, onerror=writable)
    with contextlib.suppress(OSError):
        entry.parent.rmdir()


def trim(contents: Path, max_gb: float, bases: list[Path]) -> tuple[int, int, int, int, int]:
    """Delete the least recently used entries no live output base links to until the cache is under `max_gb`; returns
    (how many went, their bytes, the bytes left, how many entries the live bases hold it over the cap by, their bytes):
    the last two are the entries it was over the cap with and could not delete, 0 and 0 where the cap holds."""
    listed, rest = measure(contents)
    total = rest + sum(size for _used, _entry, size in listed)
    cap = max_gb * GIB
    if total <= cap:
        return 0, 0, total, 0, 0
    used = in_use(contents, bases)
    count = freed = held = held_bytes = 0
    for _when, entry, size in listed:
        if total <= cap:
            break
        if Path(os.path.realpath(entry)) in used:
            held += 1
            held_bytes += size
            continue
        _remove(entry)
        total -= size
        freed += size
        count += 1
    return count, freed, total, held, held_bytes


def trim_if_due(now: float | None = None) -> None:
    """The front door's cap: at most once an `EVERY`, under a lock nobody waits for, one line when it deleted any."""
    cap = config.machine("front_door.repo_contents_max_gb")
    bazel = _bazel()
    contents = config.repo_contents_cache()
    stamp = bazel / "contents-trimmed.stamp"
    now = time.time() if now is None else now
    if cap is None or not contents.is_dir():
        return
    if stamp.is_file() and stamp.stat().st_mtime > now - EVERY:
        return
    #: a fresh build cache has no `bazel/` yet (its machine rc is written after this trim): the lock's folder is made
    bazel.mkdir(parents=True, exist_ok=True)
    with open(bazel / ".contents-trim.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if stamp.is_file() and stamp.stat().st_mtime > now - EVERY:
            return
        live = live_bases(worktrees.output_roots())
        count, freed, left, held, held_bytes = trim(contents, cap, live)
        looked = now - EVERY + RETRY if held and left > cap * GIB else now
        stamp.touch()
        os.utime(stamp, (looked, looked))
    if count:
        print(f"contents cap: {count} least recently used repositories deleted from {contents} ({freed / GIB:.2f} GiB, "
              f"{left / GIB:.2f} GiB left, cap {cap} GiB; each is extracted again when a fetch needs it)",
              file=sys.stderr)
    if left > cap * GIB:
        #: NEVER SILENT (2026-12-08: 38 GB against 20, the hourly trim run and not a line said): what the cap could not hold
        print(f"contents cap: {contents} is {(left - cap * GIB) / GIB:.2f} GiB over its cap of {cap} GiB and nothing more "
              f"can be deleted: {held} repositories ({held_bytes / GIB:.2f} GiB) are linked by the output bases of the "
              f"{len(live)} running Bazel servers ({', '.join(b.name[:8] for b in live) or 'none'}), "
              f"{(left - held_bytes) / GIB:.2f} GiB is no repository's; it goes under the cap when those servers end",
              file=sys.stderr)
