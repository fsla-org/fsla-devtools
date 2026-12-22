"""THE CONTENT STORES' REPAIR: every entry of the router's filesystem content stores whose bytes do not hash to its name,
deleted (`bazel run //fsla_devtools/graph:repair_cas`).

NativeLink's filesystem store keeps a blob as the file `<first two hex digits>/<sha256>-<size>-<generation>` under the
tier's `<path>/cas` (`cache_reach.verified` has every write checked since; an entry written before that, from a file
edited while it was being uploaded, may hold other bytes than its name says, and every later copy of that input is
refused by a tier that checks). A file is removed when its length is not the name's size or its sha256 is not the name's
digest; a name that is no blob's (not `<64 hex>-<size>-<generation>`) is reported and left. The tiers are the router's
(`router.json`'s `cache` entries with a `path`), or the folders named by `--cas`.

RUN AT THE ROUTER'S DRAINED RESTART, never while it serves: the router keeps its tiers' index in memory, so the tool
refuses while the router's port answers. `--dry-run` reports what it would remove and removes nothing. One JSON line
at the end: `{"checked", "bytes", "removed": [{"path", "why"}], "unrecognized": [...]}`; the exit status is 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

#: blobs hashed at once (a read and a hash release the interpreter's lock)
PARALLEL = 8
CHUNK = 1 << 20
NAME = re.compile(r"^([0-9a-f]{64})-(\d+)-\d+$")


def verdict(path: Path) -> str | None:
    """Why `path`, a blob file, is not its name's bytes, or None where it is."""
    m = NAME.match(path.name)
    digest, size = m.group(1), int(m.group(2))
    have = path.stat().st_size
    if have != size:
        return f"{have} bytes, the name says {size}"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    if h.hexdigest() != digest:
        return f"sha256 {h.hexdigest()}, the name says {digest}"
    return None


def repair(folders: list[Path], dry_run: bool = False) -> dict:
    """Check every blob under `folders` (a store's `content_path`) and delete each that is not its name's bytes."""
    files, other = [], []
    for folder in folders:
        for root, _, names in os.walk(folder):
            for n in names:
                (files if NAME.match(n) else other).append(Path(root, n))

    def one(path: Path):
        try:
            return path, verdict(path), path.stat().st_size
        except FileNotFoundError:
            return path, None, 0

    removed, total = [], 0
    with ThreadPoolExecutor(PARALLEL) as pool:
        for path, why, size in pool.map(one, files):
            total += size
            if why:
                removed.append({"path": str(path), "why": why})
                if not dry_run:
                    path.unlink(missing_ok=True)
    return {"checked": len(files), "bytes": total, "dry_run": dry_run, "removed": removed,
            "unrecognized": [str(p) for p in other]}


def serving(port: int) -> bool:
    """Whether something answers on the router's port."""
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cas", action="append", default=[], help="a store's content_path, instead of the router's tiers")
    p.add_argument("--dry-run", action="store_true", help="report what would be removed, remove nothing")
    a = p.parse_args(argv)
    if a.cas:
        folders = [Path(c) for c in a.cas]
    else:
        from fsla_devtools.graph import router

        settings = router.settings()
        if serving(settings["port"]) and not a.dry_run:
            sys.exit(f"the router answers on port {settings['port']}: run this at its drained restart, never while it "
                     "serves (--dry-run reads only)")
        folders = [Path(x["path"]) / "cas" for x in settings["cache"] if "path" in x]
    missing = [str(f) for f in folders if not f.is_dir()]
    if missing:
        sys.exit(f"no content store at {missing}")
    print(json.dumps(repair(folders, a.dry_run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
