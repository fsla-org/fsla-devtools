"""Synchronous entry-worker lifetimes for device actions. A timing pass owns exactly one worker."""
from __future__ import annotations

import contextlib
import json
import os
import selectors
import subprocess
import time

from ..process import stop_tree


class EntryWorker:
    def __init__(self, env: dict) -> None:
        self.began = time.perf_counter()
        self.start_s = 0.0
        self.poisoned = False
        vars_ = {k: v for k, v in (("PYTHONPATH", env.get("pythonpath")),) if v}
        self.process = subprocess.Popen([env["python"], "-m", "fsla_devtools.timing.entry_worker"], cwd=env["cwd"],
                                        env={**os.environ, **vars_}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, start_new_session=True)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def __enter__(self) -> EntryWorker:
        try:
            self.ask({"op": "ping"}, "the entry worker's start")
        except BaseException:
            self.close(ask=False)
            raise
        self.start_s = time.perf_counter() - self.began
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close(ask=not self.poisoned and exc is None)

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def ask(self, request: dict, what: str) -> dict:
        """The worker's reply to `request`; its error reply raises."""
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as ex:
            raise RuntimeError(f"{what}: the entry worker is gone (exit {self.process.poll()})") from ex
        self.selector.select()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"{what}: the entry worker exited (exit {self.process.wait()})")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"{what}: {request['op']} failed:\n{reply['error']}")
        return reply

    def close(self, ask: bool = True) -> None:
        """The process stopped: asked to exit and waited for, or, not `ask`ed (a poisoned process), stopped at once."""
        if ask:
            with contextlib.suppress(BrokenPipeError, ValueError, OSError):
                self.process.stdin.write(json.dumps({"op": "exit"}) + "\n")
                self.process.stdin.flush()
            try:
                self.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                stop_tree(self.process)
        else:
            stop_tree(self.process)
        self.selector.close()
        for pipe in (self.process.stdin, self.process.stdout):
            with contextlib.suppress(OSError):
                pipe.close()
