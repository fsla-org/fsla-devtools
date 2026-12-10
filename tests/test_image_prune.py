"""The worker's stale images are pruned (fsla_devtools.graph.worker.prune_images, container.Docker.prune_shell), against a
fake runtime: a `docker` program over a state file that lists images, lets `rmi` refuse an image a container uses, and
fails on demand. No test here touches a real runtime."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from fsla_devtools.graph import container, worker

FAKE = r'''#!/usr/bin/env python3
import json, os, sys
path = os.environ["FAKE_DOCKER_STATE"]
state = json.load(open(path))
args = sys.argv[1:]
if state.get("down"):
    print("Cannot connect to the Docker daemon", file=sys.stderr); sys.exit(1)
if args[:2] == ["image", "ls"]:
    print("\n".join(i["tag"] for i in state["images"]))
elif args[:2] == ["image", "inspect"]:
    print(next(i["created"] for i in state["images"] if i["tag"] == args[-1]))
elif args[0] == "rmi":
    image = next(i for i in state["images"] if i["tag"] == args[-1])
    if "-f" in args or "--force" in args:
        print("forced", file=sys.stderr); sys.exit(2)
    if image.get("used"):
        print(f"Error response from daemon: conflict: unable to delete {image['tag']} (cannot be forced) - "
              "image is being used by running container abc", file=sys.stderr)
        sys.exit(1)
    if image.get("broken"):
        print("Error response from daemon: disk on fire", file=sys.stderr); sys.exit(1)
    state["images"].remove(image)
    json.dump(state, open(path, "w"))
else:
    sys.exit(3)
'''

CURRENT = "fsla-worker:" + "c" * 16


def tag(n: int) -> str:
    return "fsla-worker:" + f"{n:016x}"


class Prune(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        binary = self.dir / "docker"
        binary.write_text(FAKE)
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        self.state = self.dir / "state.json"
        os.environ["FAKE_DOCKER_STATE"] = str(self.state)
        self.addCleanup(os.environ.pop, "FAKE_DOCKER_STATE", None)
        self.runtime = container.Docker(str(binary))

    def images(self, extra=(), **state):
        base = [{"tag": CURRENT, "created": "2026-12-10T00:00:00Z"}] + [
            {"tag": tag(n), "created": f"2026-12-0{n}T00:00:00Z"} for n in range(1, 6)] + list(extra)
        self.state.write_text(json.dumps({"images": base, **state}))

    def left(self):
        return sorted(i["tag"] for i in json.loads(self.state.read_text())["images"])

    def prune(self, **kw):
        said = []
        lines = worker.prune_images(self.runtime, CURRENT, say=said.append, **kw)
        self.assertEqual(lines, said)
        return lines

    def test_the_current_and_the_one_before_it_are_kept_and_older_ones_removed(self):
        self.images()
        lines = self.prune()
        self.assertEqual(self.left(), sorted([CURRENT, tag(5)]))
        self.assertEqual(sorted(lines), sorted(f"removed {tag(n)}" for n in range(1, 5)))

    def test_the_dry_form_says_what_would_go_and_removes_nothing(self):
        self.images()
        lines = self.prune(dry=True)
        self.assertEqual(len(self.left()), 6)
        self.assertEqual(sorted(lines), sorted(f"would remove {tag(n)}" for n in range(1, 5)))

    def test_an_image_a_container_uses_is_left_and_said_never_forced(self):
        self.images(extra=[{"tag": tag(0), "created": "2026-11-01T00:00:00Z", "used": True}])
        lines = self.prune()
        self.assertIn(f"kept {tag(0)}: a container still uses it", lines)
        self.assertEqual(self.left(), sorted([CURRENT, tag(0), tag(5)]))

    def test_another_familys_images_are_untouched(self):
        others = [{"tag": t, "created": "2020-01-01T00:00:00Z"} for t in
                  ("fsla-worker-other:" + "a" * 16, "other/fsla-worker:" + "a" * 16, "fsla-worker:latest",
                   "fsla-worker:" + "a" * 15, "ubuntu:22.04", "fsla-workers:" + "a" * 16)]
        self.images(extra=others)
        self.prune()
        for o in others:
            self.assertIn(o["tag"], self.left())

    def test_a_removal_the_runtime_fails_is_said_and_the_rest_go(self):
        self.images(extra=[{"tag": tag(0), "created": "2026-11-01T00:00:00Z", "broken": True}])
        lines = self.prune()
        self.assertIn(f"not removed {tag(0)}: Error response from daemon: disk on fire", lines)
        self.assertEqual(self.left(), sorted([CURRENT, tag(0), tag(5)]))

    def test_a_runtime_that_is_down_is_reported_and_raises_nothing(self):
        self.images(down=True)
        lines = self.prune()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("not pruned: docker image ls failed: Cannot connect"))
        self.assertEqual(len(self.left()), 6)

    def test_a_runtime_that_is_absent_is_reported_and_raises_nothing(self):
        lines = worker.prune_images(container.Docker(str(self.dir / "none" / "docker")), CURRENT, say=lambda _: None)
        self.assertEqual(lines, [f"not pruned: {self.dir / 'none' / 'docker'} is not runnable"])

    def test_the_box_recipe_runs_the_same_text(self):
        self.images()
        text = self.runtime.prune_shell(worker.IMAGE_FAMILY, CURRENT)
        env = {**os.environ, "PATH": f"{self.dir}{os.pathsep}{os.environ['PATH']}"}
        done = subprocess.run(["sh", "-c", f"({text}) || true"], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(self.left(), sorted([CURRENT, tag(5)]))

    def test_the_family_is_the_workers_own_repository(self):
        self.assertTrue(worker.image_tag().startswith(worker.IMAGE_FAMILY + ":"))


if __name__ == "__main__":
    unittest.main()
