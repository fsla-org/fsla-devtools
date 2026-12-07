"""THE AGENT HOOKS (fsla_devtools.hooks): each refuses what its rule refuses and passes what the rule allows, the guidance
hook's two keys fire where they are keyed, and the dispatcher's install is idempotent."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from fsla_devtools import graph_policy
from fsla_devtools.hooks import dispatcher, graph_only, guidance, install, no_polling, no_verify

REDIRECTS = {tool: f"`bazel run //:{tool}`" for tool in graph_policy.HOOK_TOOLS} | {
    "pip install": "`bazel run //:dev_env`", "git worktree": "`bazel --worktree add`",
    "cargo": "`bazel --heavy -C <dir> -- cargo ...`"}


def run(hook, call: dict, *args) -> dict | None:
    """The hook's output (its `hookSpecificOutput`) for the call, or None where it says nothing."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), unittest.mock.patch("sys.stdin", io.StringIO(json.dumps(call))):
        hook.main(*args)
    return json.loads(out.getvalue())["hookSpecificOutput"] if out.getvalue().strip() else None


def bash(command: str) -> dict:
    return {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": command}}


class NoPolling(unittest.TestCase):
    def test_a_wait_by_polling_is_refused(self) -> None:
        for command in ("sleep 60", "until pgrep -f x; do sleep 2; done", "while true; do ps aux | grep x; done", "watch ps",
                        "timeout 700 tail --pid=5 -f /dev/null", "sleep 1m", "sleep infinity"):
            with self.subTest(command=command):
                self.assertEqual(run(no_polling, bash(command))["permissionDecision"], "deny")

    def test_a_bounded_wait_a_short_sleep_a_plain_loop_and_the_override_pass(self) -> None:
        for command in ("timeout 600 tail --pid=5 -f /dev/null", "sleep 5", "for i in 1 2; do echo $i; done", "ls",
                        "POLL_OVERRIDE=why sleep 100"):
            with self.subTest(command=command):
                self.assertIsNone(run(no_polling, bash(command)))


class NoVerify(unittest.TestCase):
    def test_a_commit_that_routes_around_the_hooks_is_refused(self) -> None:
        for command in ("git commit --no-verify -m x", "git commit -nm x", "git push --no-verify",
                        "git -c core.hooksPath=/dev/null commit -m x", "git -C /x commit -n", "git commit -anm msg"):
            with self.subTest(command=command):
                self.assertEqual(run(no_verify, bash(command))["permissionDecision"], "deny")

    def test_an_ordinary_commit_a_message_naming_the_flag_and_the_override_pass(self) -> None:
        for command in ("git commit -m x", "git commit -m 'a -n b'", "git push", "git commit -am msg",
                        "NO_VERIFY_AUTHORIZED=yes git commit -n"):
            with self.subTest(command=command):
                self.assertIsNone(run(no_verify, bash(command)))


class GraphOnly(unittest.TestCase):
    def test_a_toolchain_or_install_command_is_refused_with_the_declared_target(self) -> None:
        for command, target in [
            ("nvcc -arch=sm_90a x.cu", "//:nvcc"), ("/opt/cuda/bin/cuobjdump -sass f", "//:cuobjdump"),
            ("cd build && make -j8", "//:make"), ("CUDA_VISIBLE_DEVICES=0 sudo ncu ./x", "//:ncu"),
            ("pip install x", "//:dev_env"), ("uv pip install x", "//:dev_env"), ("python3 -m pip install -U x", "//:dev_env"),
            ("git worktree add ../w origin/master", "--worktree add"),
            ("git -C /r worktree remove --force ../w", "--worktree add"),
            ("cargo test", "--heavy"), ("cargo +nightly --locked clippy --all-targets", "--heavy"),
            ("nice -n 5 cargo build --release", "--heavy"), ("timeout 3600 cargo nextest run", "--heavy"),
            ("systemd-run --user --scope -- cargo build", "--heavy"),
        ]:
            with self.subTest(command=command):
                out = graph_only.decide(command, REDIRECTS)
                self.assertEqual(out["permissionDecision"], "deny")
                self.assertIn(target, out["permissionDecisionReason"])
                self.assertIn("GRAPH_OVERRIDE", out["permissionDecisionReason"])

    def test_a_graph_command_text_or_override_passes(self) -> None:
        for command in ("bazel run //tools:kernels -- nvcc", 'echo "nvcc is a compiler"', "git log | grep nvcc",
                        "cat > f.txt <<'EOF'\nnvcc x.cu\nEOF", 'GRAPH_OVERRIDE="probe" nvcc x.cu', "pip list",
                        "python3 -m pytest tests/unit", "git worktree list", "bazel --worktree add ../w HEAD",
                        "systemd-run --user --scope --slice=fsla-build.slice -- cargo test", "cargo fmt --check",
                        "cu++filt foo", 'GRAPH_OVERRIDE="nothing else builds" cargo test'):
            with self.subTest(command=command):
                self.assertIsNone(graph_only.decide(command, REDIRECTS))

    def test_the_hook_reads_the_redirects_of_the_repository_s_declaration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "d.json").write_text(json.dumps({"doc": "x.md", "redirects": REDIRECTS, "allowlist": []}))
            out = run(graph_only, bash("nvcc x.cu"), root, "d.json")
            self.assertIn("`bazel run //:nvcc`", out["permissionDecisionReason"])
            (root / "e.json").write_text("{")
            self.assertIsNone(run(graph_only, bash("nvcc x.cu"), root, "e.json"))


class Guidance(unittest.TestCase):
    TABLE = {"checker": {"step_rolled": {"guidance": "unroll the step", "triggers": ["for \\(int r"],
                                         "rules": ["kernels/mma"]}}}

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "bazel").mkdir()
        (self.root / "bazel" / "table.json").write_text(json.dumps(self.TABLE))
        (self.root / "csrc").mkdir()
        (self.root / "tools").mkdir()
        (self.root / "tools" / "old.py").write_text("")

    def call(self, tool: str, path: str, **args) -> dict | None:
        return run(guidance, {"tool_name": tool, "tool_input": {"file_path": str(self.root / path), **args}}, self.root,
                   "bazel/table.json")

    def test_a_kernel_edit_whose_text_matches_a_trigger_is_given_that_rules_guidance(self) -> None:
        out = self.call("Edit", "csrc/a.cu", new_string="for (int r = 0; r < n; ++r) {}")
        self.assertIn("- step_rolled (kernels/mma): unroll the step", out["additionalContext"])
        self.assertNotIn("permissionDecision", out)

    def test_a_kernel_edit_that_matches_nothing_and_a_file_outside_the_kernels_say_nothing(self) -> None:
        self.assertIsNone(self.call("Edit", "csrc/a.cu", new_string="int x;"))
        self.assertIsNone(self.call("Edit", "docs/a.md", new_string="for (int r"))

    def test_a_new_file_under_tools_bazel_or_measure_is_given_the_ownership_rule(self) -> None:
        for path in ("tools/new.py", "bazel/new.bzl", "measure/new.py"):
            with self.subTest(path=path):
                out = self.call("Write", path, content="x = 1\n")
                self.assertIn("Does this already exist in warpline", out["additionalContext"])
                self.assertIn("docs/rules/structure/ownership.md", out["additionalContext"])
                self.assertEqual(len(out["additionalContext"].splitlines()), 3)

    def test_the_ownership_rule_is_for_a_created_file_under_those_directories_only(self) -> None:
        self.assertIsNone(self.call("Write", "tools/old.py", content="x = 1\n"))
        self.assertIsNone(self.call("Edit", "tools/new.py", new_string="x = 1\n"))
        self.assertIsNone(self.call("Write", "docs/new.md", content="x = 1\n"))
        self.assertIsNone(self.call("Write", "../elsewhere/tools/new.py", content="x = 1\n"))

    def test_a_repository_with_no_table_gets_the_path_key_alone(self) -> None:
        call = {"tool_name": "Write", "tool_input": {"file_path": str(self.root / "tools/new.py"), "content": ""}}
        out = run(guidance, call, self.root)
        self.assertIn("ownership", out["additionalContext"])


class Dispatcher(unittest.TestCase):
    def test_the_install_writes_the_dispatcher_the_settings_entry_and_the_roots_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            checkout = home / "work" / "repo"
            self.assertEqual(install.state(checkout, home), (False, False, False))
            with contextlib.redirect_stdout(io.StringIO()):
                install.install([str(home / "work")], home)
            self.assertEqual(install.state(checkout.resolve(), home), (True, True, True))
            settings = (home / "settings.json").read_text()
            with contextlib.redirect_stdout(io.StringIO()) as said:
                install.install([str(home / "work")], home)
            self.assertEqual(said.getvalue(), "")
            self.assertEqual((home / "settings.json").read_text(), settings)
            self.assertEqual((home / "hooks" / "repo_hooks.py").read_bytes(), Path(dispatcher.__file__).read_bytes())

    def test_a_settings_file_that_does_not_parse_is_refused_not_rewritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "settings.json").write_text("{")
            with self.assertRaisesRegex(SystemExit, "does not parse"):
                install.install([], home)
            self.assertEqual((home / "settings.json").read_text(), "{")

    def test_a_checkout_outside_the_listed_roots_runs_no_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp) / "repo"
            (top / ".claude").mkdir(parents=True)
            call = {"tool_name": "Edit", "tool_input": {"file_path": str(top / "a")}}
            self.assertEqual(dispatcher.checkouts(call, [Path(tmp) / "x"]), [])


if __name__ == "__main__":
    unittest.main()
