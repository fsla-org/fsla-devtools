"""THE MACHINE'S COMMANDS (fsla_devtools.machine): the declaration is read strictly, the front door runs the commands, the
commit hooks are wired to the declared path per worktree (and a checkout with no venv is left alone), the shared hook refuses
where nothing is wired, `init` writes only what differs, `show` and `get` print the resolved settings, an undeclared config
file is a red `check`, and the clock's lock is proven before it is recorded. Each test runs in a temporary directory with its
own git repository and dev config: no machine setting, hook, unit or scheduled task is touched.
`python -m unittest tests.test_machine`"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fsla_devtools import config, machine
from fsla_devtools.graph import front_door


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


class Machine(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name).resolve()
        self.config = self.tmp / "config"
        self.config.mkdir()
        saved = os.environ.get(config.POINTER)
        os.environ[config.POINTER] = str(self.config)
        config.reload()

        def restore():
            os.environ.pop(config.POINTER, None) if saved is None else os.environ.__setitem__(config.POINTER, saved)
            config.reload()

        self.addCleanup(restore)
        self.root = self.tmp / "repo"
        self.root.mkdir()
        git(self.root, "init", "-q")
        git(self.root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "start")

    def declare(self, **keys) -> None:
        (self.root / ".github").mkdir(exist_ok=True)
        (self.root / machine.DECLARATION).write_text(json.dumps(keys))

    def give_venv(self, checkout: Path) -> Path:
        """What `dev-env` leaves: `venv-<checkout>` beside the checkout, with the environment's marker."""
        venv = machine.dev_venv(checkout)
        site = venv / "lib" / "python3.11" / "site-packages"
        site.mkdir(parents=True)
        (site / machine.ENV_PTH).write_text("/env\n")
        return venv

    def run_quiet(self, fn, *args) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = fn(*args)
        return code, out.getvalue()


class Declaration(Machine):
    def test_a_repository_with_none_declares_nothing(self):
        self.assertEqual(machine.declared(self.root), {})

    def test_the_declared_keys_are_read_and_an_unknown_one_is_refused(self):
        self.declare(hooks="tools/git-hooks", tools=["nsight_systems"])
        self.assertEqual(machine.declared(self.root), {"hooks": "tools/git-hooks", "tools": ["nsight_systems"]})
        self.declare(hookz="x")
        with self.assertRaises(SystemExit) as why:
            machine.declared(self.root)
        self.assertIn("hookz", str(why.exception))


class FrontDoor(Machine):
    def test_the_front_door_runs_the_machine_commands_in_the_workspace(self):
        with mock.patch.object(machine, "main", return_value=3) as ran:
            self.assertEqual(front_door.main(["--machine", "show"], self.root), 3)
        ran.assert_called_once_with(["show"], self.root)

    def test_the_front_door_runs_the_reproducibility_readings(self):
        from fsla_devtools.graph import repro

        with mock.patch.object(repro, "main", return_value=1) as ran:
            self.assertEqual(front_door.main(["--repro", "compare", "a.json", "b.json"], self.root), 1)
        ran.assert_called_once_with(["compare", "a.json", "b.json"])

    def test_a_machine_command_needs_the_front_door_workspace(self):
        with self.assertRaises(SystemExit) as why:
            machine.main(["clock", "--mhz", "1"], None)
        self.assertIn("bazel --machine clock", str(why.exception))


class Hooks(Machine):
    def test_the_hooks_path_and_the_venv_are_set_for_the_worktree_only(self):
        venv = self.give_venv(self.root)
        machine.wire_hooks(self.root, "tools/git-hooks")
        self.assertEqual(git(self.root, "config", "--worktree", "--get", "core.hooksPath"), "tools/git-hooks")
        self.assertEqual(git(self.root, "config", "--worktree", "--get", "fsla.venv"), str(venv))
        self.assertEqual(machine.named_venv(self.root), str(venv))
        self.assertEqual(git(self.root, "config", "--local", "--get", "extensions.worktreeConfig"), "true")
        local = subprocess.run(["git", "-C", str(self.root), "config", "--local", "--get", "core.hooksPath"],
                               capture_output=True, text=True)
        self.assertNotEqual(local.returncode, 0)

    def test_a_checkout_without_a_venv_is_refused(self):
        with self.assertRaises(SystemExit) as why:
            machine.wire_hooks(self.root, "tools/git-hooks")
        self.assertIn("//:dev_env", str(why.exception))

    def test_the_shared_hook_refuses_a_commit(self):
        machine.refuse_unwired(self.root)
        hook = self.root / ".git" / "hooks" / "pre-commit"
        self.assertTrue(os.access(hook, os.X_OK))
        done = subprocess.run([str(hook)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn("not wired", done.stderr)


class Init(Machine):
    def init(self, *, linked=(), force=False):
        with mock.patch.object(machine.hooks_install, "install") as install, \
                mock.patch.object(machine, "cmd_check", return_value=0), \
                mock.patch.object(machine, "slices_needed", return_value=(3, 0, "")), \
                mock.patch.object(machine.pinned, "ensure") as ensure, \
                mock.patch.object(machine, "link_packages", return_value=list(linked)):
            code, text = self.run_quiet(machine.cmd_init, self.root, force)
        return code, text, install, ensure

    def test_init_installs_the_declared_tools_the_dispatcher_and_the_unwired_hook(self):
        hooks = self.root / "tools" / "git-hooks"
        hooks.mkdir(parents=True)
        (hooks / "pre-commit").write_text("#!/bin/sh\n")
        (hooks / "pre-commit").chmod(0o755)
        self.declare(hooks="tools/git-hooks", tools=["nsight_systems"])
        code, text, install, ensure = self.init()
        self.assertEqual(code, 0)
        ensure.assert_called_once_with("nsight_systems")
        self.assertIn("no venv of its own", text)
        self.assertTrue(os.access(self.root / ".git" / "hooks" / "pre-commit", os.X_OK))
        install.assert_called_once_with(machine.dispatcher_roots(self.root), 3)
        written = json.loads((self.config / "store.json").read_text())
        self.assertEqual(written, {"root": str(self.tmp / "fsla-results")})

    def test_init_wires_the_hooks_of_a_checkout_that_has_a_venv(self):
        hooks = self.root / "tools" / "git-hooks"
        hooks.mkdir(parents=True)
        (hooks / "pre-commit").write_text("#!/bin/sh\n")
        (hooks / "pre-commit").chmod(0o755)
        self.declare(hooks="tools/git-hooks")
        self.give_venv(self.root)
        self.init()
        self.assertEqual(git(self.root, "config", "--worktree", "--get", "core.hooksPath"), "tools/git-hooks")

    def test_a_repository_that_declares_no_hooks_gets_none_wired(self):
        self.give_venv(self.root)
        self.init()
        self.assertFalse((self.root / ".git" / "hooks" / "pre-commit").exists())
        self.assertNotEqual(subprocess.run(["git", "-C", str(self.root), "config", "--get", "core.hooksPath"],
                                           capture_output=True).returncode, 0)

    def test_a_value_the_machine_already_has_is_kept_unless_forced(self):
        (self.config / "store.json").write_text(json.dumps({"root": "/elsewhere"}))
        self.init()
        self.assertEqual(json.loads((self.config / "store.json").read_text()), {"root": "/elsewhere"})
        self.init(force=True)
        self.assertEqual(json.loads((self.config / "store.json").read_text()), {"root": str(self.tmp / "fsla-results")})

    def test_the_dispatcher_roots_are_the_checkouts_and_the_worktrees_folder_unless_configured(self):
        self.assertEqual(machine.dispatcher_roots(self.root), sorted({str(self.root), str(self.tmp / "worktrees")}))
        (self.config / "workspace.json").write_text(json.dumps({"hook_roots": ["/b", "/a"]}))
        config.reload()
        self.assertEqual(machine.dispatcher_roots(self.root), ["/a", "/b"])

    def test_the_dispatcher_roots_hold_every_repository_s_checkouts_and_worktrees_wherever_they_are(self):
        other = self.tmp / "warpline"
        other.mkdir()
        git(other, "init", "-q")
        git(other, "remote", "add", "origin", "https://github.com/fsla-org/warpline.git")
        git(other, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "start")
        git(other, "worktree", "add", "-q", "--detach", str(self.tmp / "elsewhere" / "w1"))
        roots = machine.dispatcher_roots(self.root)
        for want in (self.root, other, self.tmp / "elsewhere" / "w1", self.tmp / "worktrees"):
            self.assertIn(str(want), roots)


class Settings(Machine):
    def test_show_and_get_print_the_resolved_settings_and_their_source(self):
        (self.config / "store.json").write_text(json.dumps({"root": "/r"}))
        code, text = self.run_quiet(machine.cmd_show)
        self.assertEqual(code, 0)
        self.assertIn(f'store.root = "/r"  [{self.config / "store.json"}]', text)
        self.assertIn("workspace.worktrees = null  [default]", text)
        self.assertEqual(self.run_quiet(machine.cmd_get, "store.root"), (0, "/r\n"))

    def test_the_venvs_bytecode_prefix_is_read_from_the_machines_file_alone(self):
        (self.config / "toolchain.json").write_text("{}")
        self.assertEqual(machine.pycache_prefix(), Path(config.machine("machine.build_cache")) / "pycache")
        with self.assertRaises(SystemExit):
            machine.load()

    def test_an_undeclared_config_file_is_a_red_check_naming_it(self):
        (self.config / "toolchain.json").write_text("{}")
        code, text = self.run_quiet(machine.cmd_check, self.root)
        self.assertEqual(code, 1)
        self.assertIn("RED  config: ", text)
        self.assertIn("toolchain.json", text)
        self.assertIn("dev check: 1 red", text)

    def test_the_worktrees_folder_is_beside_the_checkout_unless_configured(self):
        self.assertEqual(machine.worktrees_folder(self.root), self.tmp / "worktrees")
        inside = self.tmp / "worktrees" / "t1"
        self.assertEqual(machine.worktrees_folder(inside), self.tmp / "worktrees")
        (self.config / "workspace.json").write_text(json.dumps({"worktrees": "/w"}))
        config.reload()
        self.assertEqual(machine.worktrees_folder(self.root), Path("/w"))


class Clock(Machine):
    def cfg(self):
        return {"ghz": 1.665, "lock": ["lock"], "unlock": ["unlock"], "read": ["read"]}

    def clock(self, read: str):
        calls = []

        def run(argv, **kw):
            calls.append(argv[0])
            return subprocess.CompletedProcess(argv, 0, stdout=read, stderr="")

        with mock.patch.object(machine, "_clock_linux", return_value=self.cfg()), \
                mock.patch.object(machine.subprocess, "run", side_effect=run), mock.patch.object(machine.time, "sleep"):
            return calls, self.run_quiet(machine.cmd_clock, 1665)

    def test_a_held_lock_is_released_and_recorded(self):
        calls, (code, text) = self.clock("1665\n")
        self.assertEqual((code, calls), (0, ["lock", "read", "unlock"]))
        self.assertIn("lock proven: 1665 MHz", text)
        self.assertEqual(json.loads((self.config / "clock.json").read_text())["ghz"], 1.665)

    def test_a_lock_the_driver_does_not_report_is_refused_and_not_recorded(self):
        with self.assertRaises(SystemExit) as why:
            self.clock("900\n")
        self.assertIn("the lock did not hold", str(why.exception))
        self.assertFalse((self.config / "clock.json").exists())


if __name__ == "__main__":
    unittest.main()
