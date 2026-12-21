#!/usr/bin/env python3
"""THE WORKER'S LAUNCHER (`fsla-worker`, the worker layer's, fsla_devtools.graph.worker; the standard library alone):
the one program a worker runs on every provider (Blake, 2026-11-29: every worker its own process on the machine that
executes, one program, one worker protocol) -- the desk's one worker, a box's and Modal's.

    fsla-worker run --nativelink BIN CONFIG [RELAYS]   # in the worker's container: its relays, then NativeLink's worker
    fsla-worker host RELAYS                            # beside the container: the relays' other ends
    fsla-worker agent LISTEN TARGET                    # an action's own door to the host agent's socket

THE ROUTER IS THE CONTAINER'S ONLY WAY OUT (the hardened container, amendment 2): a worker's container has no network
but its loopback (`--network none`), and a folder of unix sockets mounted from the machine (`RELAYS`' `sock`) is its one
door, each socket one port:
- `dial`: a port on the machine's loopback the worker dials (the router's worker API, its CAS, the tunnels to it): in
  the container `run` listens on 127.0.0.1:<port> and carries each connection to `dial-<port>.sock`, which `host`
  listens on and carries to the machine's 127.0.0.1:<port>;
- `expose`: a port the worker serves in the container that the machine reaches (its own store, its health), `{inside:
  outside}`: `run` listens on `expose-<inside>.sock` and carries each connection to the container's 127.0.0.1:<inside>;
  `host` listens on the machine's 127.0.0.1:<outside> and carries it to that socket.
- `remote`: BUILDBUDDY ITSELF, the presence rule's last tier a provider's worker reads directly (the providers'
  read-only key; Blake's ruled order: its own store, the router's copy, then BuildBuddy as the last resort), `{port:
  "host:port"}`: `run` listens on 127.0.0.1:<port> and carries each connection to `remote-<port>.sock`, which `host`
  carries to the named host and port -- only one `ALLOWED_REMOTES` names (an allowlist of one), any other refused at
  the start. The container still has no network: its BuildBuddy host name is its own loopback (the container's
  `hosts`, fsla_devtools.graph.gpu.BUILDBUDDY_HOSTS), and TLS runs end to end through the relay to BuildBuddy itself.
A provider whose machine is the container (Modal's sandbox, its network open, the tunnels and BuildBuddy reached
directly) has no relays: `run` with no RELAYS starts NativeLink alone.

THE HOST AGENT'S SOCKET INSIDE AN ACTION'S SANDBOX (RELAYS' `agent`, `{"listen", "target"}`): linux-sandbox's user
namespace maps the container's root alone, so a socket the machine's user owns (the desk's agent, the user's) refuses an
action's connect; `run` serves a door, a socket the container's root owns (fsla_devtools.graph.worker.AGENT_DOOR), carried
to the agent's, which every action's sandbox mounts at the agent's own path -- the quiet lock a CPU tier's shard takes,
the clock lock a device step takes itself. `agent LISTEN TARGET` is the same door alone.

`run` first empties the work directory its config names (`clear_work`): the folders a killed or crashed action left, and, where
the config names no `directory_cache`, the `directory_cache` folder an earlier worker left beside it.

`run` also holds each filesystem store's executable copies (`<content_path>.exec/`, one `d2/<sha256>-<size>` a
blob an action ran) to the blobs the store holds (`prune_exec`): before NativeLink starts, and then every `EXEC_EVERY` seconds.

`run` ends when NativeLink does, with its exit code, and stops NativeLink on SIGTERM; `host` and `agent` serve until
ended.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

#: THE ONE REMOTE A RELAY CARRIES TO (`remote`): BuildBuddy's cache endpoint
ALLOWED_REMOTES = ("remote.buildbuddy.io:443",)
#: one copy's buffer, and how many connections a listener holds waiting
CHUNK = 256 * 1024
BACKLOG = 128


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(CHUNK)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s, how in ((dst, socket.SHUT_WR), (src, socket.SHUT_RD)):
            with contextlib.suppress(OSError):
                s.shutdown(how)


def _carry(client: socket.socket, connect) -> None:
    try:
        upstream = connect()
    except OSError:
        client.close()
        return
    if upstream.family == socket.AF_INET:
        upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if client.family == socket.AF_INET:
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    back = threading.Thread(target=_pipe, args=(upstream, client), daemon=True)
    back.start()
    _pipe(client, upstream)
    back.join()
    client.close()
    upstream.close()


def _tcp(port: int, host: str = "127.0.0.1"):
    return lambda: socket.create_connection((host, port))


def _unix(path: str):
    def connect() -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(path)
        return s
    return connect


def _listen_tcp(port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen(BACKLOG)
    return s


def _listen_unix(path: str) -> socket.socket:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    #: the container's root and the machine's user are two users: either end connects
    os.chmod(path, 0o777)
    s.listen(BACKLOG)
    return s


def _serve(listener: socket.socket, connect) -> None:
    def loop() -> None:
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=_carry, args=(client, connect), daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()


def relays(spec: dict, side: str) -> list[socket.socket]:
    """Every relay of `spec` (`{"sock", "dial": [port], "expose": {inside: outside}, "remote": {port: "host:port"}}`) on
    `side` ("run": the container's, "host": the machine's), listening; each connection carried on a thread of its own.
    A remote no `ALLOWED_REMOTES` names is refused."""
    refused = sorted(t for t in spec.get("remote", {}).values() if t not in ALLOWED_REMOTES)
    if refused:
        raise SystemExit(f"fsla-worker: a relay carries to {list(ALLOWED_REMOTES)} alone, not {refused}")
    #: the sockets by their names in their folder, the process's own directory: a socket's path is at most 107 bytes,
    #: and a machine's folder may be deeper
    os.chdir(spec["sock"])
    out = []
    for port in spec.get("dial", []):
        path = f"dial-{port}.sock"
        if side == "run":
            out.append((_listen_tcp(int(port)), _unix(path)))
        else:
            out.append((_listen_unix(path), _tcp(int(port))))
    for inside, outside in spec.get("expose", {}).items():
        path = f"expose-{inside}.sock"
        if side == "run":
            out.append((_listen_unix(path), _tcp(int(inside))))
        else:
            out.append((_listen_tcp(int(outside)), _unix(path)))
    for port, target in spec.get("remote", {}).items():
        path = f"remote-{port}.sock"
        if side == "run":
            out.append((_listen_tcp(int(port)), _unix(path)))
        else:
            name, _, at = target.rpartition(":")
            out.append((_listen_unix(path), _tcp(int(at), name)))
    if side == "run" and spec.get("agent"):
        #: the door to the host agent (the module docstring), by its folder's own name
        door = spec["agent"]
        os.makedirs(os.path.dirname(door["listen"]), exist_ok=True)
        out.append((_listen_unix(door["listen"]), _unix(door["target"])))
    for listener, connect in out:
        _serve(listener, connect)
    return [listener for listener, _ in out]


def _remove_tree(path: str) -> None:
    """A folder with every directory made writable first (an action's or a cache's may hold read-only ones)."""
    for top, dirs, _files in os.walk(path):
        for d in [top, *(os.path.join(top, x) for x in dirs)]:
            with contextlib.suppress(OSError):
                os.chmod(d, 0o700)
    shutil.rmtree(path, ignore_errors=True)


def clear_work(config: str) -> list[str]:
    """THE WORKER'S LEFTOVERS: every work directory its config names (`workers[].local.work_directory`) holds a folder a
    killed or crashed action left, which nothing collects; they are emptied before NativeLink starts, when no action of
    this worker runs. A worker whose config names no `directory_cache` also loses `directory_cache`, the work directory's
    sibling in its state folder, which a worker that cached its input directories left (hard links that keep evicted blobs'
    bytes on the disk); this runs as the user that owns those files. Returns the entries removed."""
    gone = []
    for w in json.loads(Path(config).read_text()).get("workers", []):
        local = w.get("local", {})
        folder = local.get("work_directory")
        if not folder:
            continue
        cache = os.path.join(os.path.dirname(folder.rstrip("/")), "directory_cache")
        if "directory_cache" not in local and os.path.isdir(cache) and not os.path.islink(cache):
            _remove_tree(cache)
            gone.append(cache)
        if not os.path.isdir(folder):
            continue
        for entry in os.listdir(folder):
            path = os.path.join(folder, entry)
            if os.path.isdir(path) and not os.path.islink(path):
                _remove_tree(path)
            else:
                os.unlink(path)
            gone.append(path)
    return gone


#: how often a running worker prunes the executable copies of the blobs its store evicted, and how long a copy is left
#: before it counts as one (a copy made just now is never deleted under the worker that is making it)
EXEC_EVERY = 300
EXEC_GRACE = 600


def _blob_keys(store: str) -> set[str]:
    """`<sha256>-<size>` of every blob the store at `store` holds (its `d2/<sha256>-<size>-<generation>` files)."""
    try:
        return {"-".join(name.split("-")[:2]) for name in os.listdir(os.path.join(store, "d2"))}
    except OSError:
        return set()


def prune_exec(config: str, grace: float = 0.0) -> list[str]:
    """THE EXECUTABLE COPIES WITHIN THE STORE: a filesystem store's executable copies (`<content_path>.exec/d2/<digest>`, as
    large as the blobs, made once) are kept only for the blobs the store still holds; the copy of a blob it evicted is deleted
    (a copy an action's tree links to stays that action's until it ends), one modified within `grace` seconds never. With the
    store bounded at half its disk's bound (`worker.store_bytes`) the store and its copies stay within the bound. Returns the
    copies removed."""
    gone = []
    try:
        stores = json.loads(Path(config).read_text()).get("stores", [])
    except (OSError, ValueError):
        return gone
    for s in stores:
        path = s.get("filesystem", {}).get("content_path")
        if not path:
            continue
        folder = os.path.join(path.rstrip("/") + ".exec", "d2")
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        held = _blob_keys(path)
        for name in names:
            copy = os.path.join(folder, name)
            if "-".join(name.split("-")[:2]) in held:
                continue
            try:
                if grace and time.time() - os.lstat(copy).st_mtime < grace:
                    continue
                os.unlink(copy)
                gone.append(copy)
            except OSError:
                pass
    return gone


def _prune_loop(config: str) -> None:
    while True:
        time.sleep(EXEC_EVERY)
        prune_exec(config, EXEC_GRACE)


def run(nativelink: str, config: str, relay_file: str | None) -> int:
    gone = clear_work(config)
    if gone:
        print(f"fsla-worker: cleared {len(gone)} leftovers (action folders, an old directory cache)", file=sys.stderr)
    dropped = prune_exec(config)
    if dropped:
        print(f"fsla-worker: removed {len(dropped)} executable copies of blobs its store no longer holds", file=sys.stderr)
    threading.Thread(target=_prune_loop, args=(config,), daemon=True).start()
    if relay_file:
        relays(json.loads(Path(relay_file).read_text()), "run")
    env = {**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "info"), "NO_COLOR": "1"}
    child = subprocess.Popen([nativelink, config], env=env)

    def stop(*_: object) -> None:
        child.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return child.wait()


def host(relay_file: str) -> int:
    relays(json.loads(Path(relay_file).read_text()), "host")
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    threading.Event().wait()
    return 0


def agent(listen: str, target: str) -> int:
    folder, name = os.path.split(listen)
    os.chdir(folder)
    _serve(_listen_unix(name), _unix(target))
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    threading.Event().wait()
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["run"] and len(argv) in (4, 5) and argv[1] == "--nativelink":
        return run(argv[2], argv[3], argv[4] if len(argv) == 5 else None)
    if argv[:1] == ["host"] and len(argv) == 2:
        return host(argv[1])
    if argv[:1] == ["agent"] and len(argv) == 3:
        return agent(argv[1], argv[2])
    raise SystemExit("usage: fsla-worker run --nativelink BIN CONFIG [RELAYS] | fsla-worker host RELAYS | "
                     "fsla-worker agent LISTEN TARGET")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
