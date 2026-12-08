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

    def bash(self, command: str, cwd: Path | None = None) -> dict | None:
        call = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd or self.root)}
        return run(guidance, call, self.root, "bazel/table.json")

    def test_a_call_whose_parameters_reference_a_kernel_source_is_given_the_guidance_its_text_fires(self) -> None:
        rewrite = (f"python3 - {self.root}/csrc/a.cu <<'EOF'\nfrom pathlib import Path\nimport sys\np = Path(sys.argv[1])\n"
                   "p.write_text(p.read_text().replace('int x;', 'for (int r = 0; r < n; ++r) {}'))\nEOF")
        for name, out in {
            "heredoc, the file an argument": self.bash(rewrite, Path("/")),
            "sed": self.bash("sed -i 's/for (int r = 0;/for (int r = 1;/' csrc/a.cu"),
            "relative to a cd": self.bash(f"cd {self.root}/csrc && sed -i 's/for (int r/for (int s/' a.cu", Path("/")),
            "grep over the directory": self.bash("grep -rn 'for (int r' csrc/"),
            "edit": run(guidance, {"tool_name": "Edit", "cwd": "/", "tool_input": {
                "file_path": f"{self.root}/csrc/a.cu", "new_string": "for (int r = 0; r < n; ++r) {}"}},
                self.root, "bazel/table.json"),
        }.items():
            with self.subTest(name):
                self.assertIn("- step_rolled (kernels/mma): unroll the step", out["additionalContext"])

    def test_a_call_that_references_no_kernel_source_or_whose_text_fires_nothing_says_nothing(self) -> None:
        self.assertIsNone(self.bash("echo 'for (int r = 0; r < n; ++r) {}' > /tmp/x.txt"))
        self.assertIsNone(self.bash("grep -rn 'for (int r' docs/"))
        self.assertIsNone(self.bash("cat csrc/a.cu"))
        #: a path only the body of an inline script or a prompt names is not a reference
        script = f"python3 - <<'EOF'\np = '{self.root}/csrc/a.cu'\nx = 'for (int r = 0; r < n; ++r) {{}}'\nEOF"
        self.assertIsNone(self.bash(script, Path("/")))
        self.assertIsNone(run(guidance, {"tool_name": "Agent", "cwd": "/", "tool_input": {
            "prompt": f"In {self.root}/csrc/a.cu make the loop `for (int r = 0; r < n; ++r)` rolled"}},
            self.root, "bazel/table.json"))
        self.assertIsNone(run(guidance, {"tool_name": "Read", "tool_input": {"file_path": str(self.root / "csrc/a.cu")}},
                              self.root, "bazel/table.json"))

    def test_a_command_that_creates_a_file_under_tools_bazel_or_measure_is_given_the_ownership_rule(self) -> None:
        for command in ("cat > tools/new.py <<'EOF'\nx = 1\nEOF", "echo x >> bazel/new.bzl", "echo x>measure/new.py",
                        "touch tools/new.py", "echo x | tee tools/new.py", "cp /tmp/a.py tools/new.py",
                        "mv /tmp/a.py bazel/new.py", "python3 -c \"open('tools/new.py', 'w').write('x')\"",
                        "python3 -c \"from pathlib import Path; Path('tools/new.py').write_text('x')\"",
                        f"cd {self.root}/tools && touch new.py"):
            with self.subTest(command):
                out = self.bash(command, Path("/tmp") if command.startswith("cd ") else None)
                self.assertIn("Does this already exist in warpline", out["additionalContext"])
                self.assertIn("new.", out["additionalContext"])

    def test_a_command_that_only_reads_or_writes_an_existing_or_other_file_gets_no_ownership_rule(self) -> None:
        for command in ("cat tools/old.py", "echo x > tools/old.py", "touch docs/new.md", "cp tools/old.py /tmp/b.py",
                        "ls tools > /tmp/list.txt", "make 2>&1 | tail -3"):
            with self.subTest(command):
                self.assertIsNone(self.bash(command))

    def test_a_call_that_cannot_be_read_says_nothing(self) -> None:
        for call in ({"tool_name": "Bash", "tool_input": {"command": 5}}, {"tool_name": "Bash", "tool_input": []},
                     {"tool_name": "Grep", "tool_input": {"path": None}}):
            self.assertIsNone(run(guidance, call, self.root, "bazel/table.json"))


class Dispatcher(unittest.TestCase):
    def test_the_paths_of_a_tool_s_own_path_fields_and_of_a_command_line_s_arguments_are_read(self) -> None:
        cwd = Path("/work/a")
        cases = {
            "read": ({"tool_name": "Read", "tool_input": {"file_path": "/work/b/csrc/k.cu"}}, "/work/b/csrc/k.cu"),
            "grep path": ({"tool_name": "Grep", "tool_input": {"pattern": "x", "path": "/work/b/csrc"}}, "/work/b/csrc"),
            "grep glob": ({"tool_name": "Grep", "tool_input": {"pattern": "x", "glob": "csrc/**/*.cu"}},
                          "/work/a/csrc/**/*.cu"),
            "glob": ({"tool_name": "Glob", "tool_input": {"pattern": "/work/b/csrc/*.cuh"}}, "/work/b/csrc/*.cuh"),
            "mcp nested": ({"tool_name": "mcp__s__t", "tool_input": {"a": [{"path": "tools/x.py:12"}]}},
                           "/work/a/tools/x.py"),
            "edit": ({"tool_name": "Edit", "tool_input": {"file_path": "/work/b/csrc/k.cu", "new_string": "x"}},
                     "/work/b/csrc/k.cu"),
            "bash": ({"tool_name": "Bash", "tool_input": {"command": "sed -i s/a/b/ --in-place=csrc/k.cu"}},
                     "/work/a/csrc/k.cu"),
            "bash cd": ({"tool_name": "Bash", "tool_input": {"command": "cd /work/b && cat csrc/k.cu"}}, "/work/b/csrc/k.cu"),
            "bash git -C": ({"tool_name": "Bash", "tool_input": {"command": "git -C /work/b checkout -- csrc/k.cu"}},
                            "/work/b/csrc/k.cu"),
            "bash heredoc, the file an argument": ({"tool_name": "Bash", "tool_input": {
                "command": "python3 - /work/b/csrc/k.cu <<'EOF'\nopen('/work/c/k.cu', 'w')\nEOF"}}, "/work/b/csrc/k.cu"),
            "bash cd then a tool": ({"tool_name": "Bash", "tool_input": {"command": "cd /work/b && tool csrc/k.cu"}},
                                    "/work/b/csrc/k.cu"),
            "git diff of paths": ({"tool_name": "Bash", "tool_input": {"command": "git diff --stat a/x.py b/y.py"}},
                                  "/work/a/b/y.py"),
            "bare name": ({"tool_name": "Bash", "tool_input": {"command": "vim k.cu"}}, "/work/a/k.cu"),
        }
        for name, (call, want) in cases.items():
            with self.subTest(name):
                self.assertIn(Path(want), dispatcher.referenced({**call, "cwd": str(cwd)}))
        quiet = {"tool_name": "Bash", "cwd": "/work/a", "tool_input": {"command": "echo hi"}}
        self.assertEqual(dispatcher.referenced(quiet), [])

    def test_only_a_path_used_as_a_parameter_is_a_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp).resolve()
            for folder in ("bazel", "csrc"):
                (cwd / folder).mkdir()
            (cwd / "csrc/k.cu").write_text("")

            def paths(tool: str, tool_input: dict) -> list[str]:
                return [str(p.relative_to(cwd)) if cwd in p.parents or p == cwd else str(p)
                        for p in dispatcher.referenced({"tool_name": tool, "tool_input": tool_input, "cwd": str(cwd)})]

            def shell(command: str) -> list[str]:
                return paths("Bash", {"command": command})

            #: nothing: the program, a subcommand, a branch, a word of a message, a label, a URL
            for command in ("bazel --worktree remove", "python3 -c 'print(1)'",
                            "git checkout -b bazel", 'git commit -m "the bazel folder and csrc"',
                            "bazel build //bazel:defs.bzl", "bazel test //csrc/...", "curl https://example.com/csrc/k.cu",
                            "time nohup timeout 5 env A=1 bazel"):
                with self.subTest(command):
                    self.assertEqual(shell(command), [])
            self.assertEqual(shell("cd /nonexistent && bazel --worktree remove"), ["/nonexistent"])
            self.assertEqual(shell("python3 tool.py"), ["tool.py"])
            self.assertEqual(shell("ls bazel"), ["bazel"])
            self.assertEqual(shell("git add -- csrc"), ["csrc"])
            self.assertEqual(shell("grep -n x csrc/k.cu"), ["csrc/k.cu"])
            self.assertEqual(sorted(shell("sort csrc/k.cu > out/log.txt 2>&1")), ["csrc/k.cu", "out/log.txt"])
            self.assertEqual(shell("cd csrc && cat k.cu"), ["csrc", "csrc/k.cu", "k.cu"])
            #: text a command carries is no parameter: an inline script, a heredoc body, a message, quoted prose
            for command in ("bash -c 'cat csrc/k.cu'", "bash -lc \"cat csrc/k.cu\"", "python3 -c 'open(\"tools/new.py\")'",
                            "python3 - <<'EOF'\nopen('tools/new.py', 'w')\nbazel and csrc\nEOF",
                            "git commit -m 'edit tools/new.py'", "git commit -am 'edit tools/new.py'",
                            "git commit --message 'tools/new.py' --allow-empty", "echo 'the file csrc/k.cu is slow'",
                            "gh pr create --body 'see csrc/k.cu and docs/x.md'", "perl -e 'print \"tools/new.py\"'"):
                with self.subTest(command):
                    self.assertEqual(shell(command), [])
            self.assertEqual(shell("python3 - tools/new.py <<'EOF'\nopen('docs/x.md')\nEOF"), ["tools/new.py"])
            self.assertEqual(shell("git commit -m 'tools/new.py' csrc/k.cu"), ["csrc/k.cu"])
            self.assertEqual(shell("git diff --stat csrc bazel"), ["csrc", "bazel"])
            #: a pattern that is only wildcards names no place; one anchored in a place is that place's folder
            for command in ("ls /abs/dir/*.out /abs/dir/*.log 2>/dev/null", "ls *.out *.log", "grep -c x *", "ls ?",
                            "ls **/*", "ls ./*.log"):
                with self.subTest(command):
                    self.assertEqual([p for p in shell(command) if not p.startswith(("/abs/dir", "/dev/null"))], [])
            self.assertEqual(shell("ls csrc/*.cu"), ["csrc/*.cu"])
            self.assertEqual(shell("ls docs/rules/*.md"), ["docs/rules/*.md"])
            self.assertEqual(shell("ls /abs/dir/*.out"), ["/abs/dir/*.out"])
            self.assertEqual(paths("Glob", {"pattern": "**/*.py"}), [])
            self.assertEqual(paths("Glob", {"pattern": "**/*.py", "path": "csrc"}), ["csrc"])
            self.assertEqual(paths("Grep", {"pattern": "x", "glob": "*.cu"}), [])
            #: a tool field that names a path, and prose that does not
            self.assertEqual(paths("Read", {"file_path": "csrc/k.cu"}), ["csrc/k.cu"])
            grep = {"pattern": "bazel", "path": "csrc", "glob": "*.cu"}
            self.assertEqual(sorted(paths("Grep", grep)), ["csrc", "csrc/*.cu"])
            self.assertEqual(paths("Glob", {"pattern": "csrc/**/*.cuh"}), ["csrc/**/*.cuh"])
            self.assertEqual(paths("Agent", {"prompt": "the bazel folder, csrc, and /abs/to/file.cuh; also csrc/k.cu"}), [])
            self.assertEqual(paths("mcp__s__t", {"note": "see csrc/k.cu", "file_path": "csrc/k.cu"}), ["csrc/k.cu"])

    def test_the_paths_one_call_is_read_for_are_capped(self) -> None:
        text = " ".join(f"/work/b/f{n}.py" for n in range(dispatcher.MAX_PATHS + 50))
        call = {"tool_name": "Bash", "cwd": "/work/a", "tool_input": {"command": f"cat {text}"}}
        self.assertEqual(len(dispatcher.referenced(call)), dispatcher.MAX_PATHS)

    def test_a_referenced_checkout_runs_only_the_hooks_that_declare_references_and_a_worked_in_one_runs_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            for name in ("a", "b"):
                top = tmp / name
                (top / ".claude" / "hooks").mkdir(parents=True)
                (top / ".claude" / "hooks" / "say.py").write_text(
                    "import json, os\nprint(json.dumps({'hookSpecificOutput': {'additionalContext': "
                    "'say ' + os.environ['CLAUDE_PROJECT_DIR'].rsplit('/')[-1]}}))\n")
                (top / ".claude" / "hooks" / "refuse.py").write_text(
                    "import json\nprint(json.dumps({'hookSpecificOutput': {'permissionDecision': 'deny', "
                    "'permissionDecisionReason': 'no'}}))\n")
                (top / ".claude" / "action-hooks.json").write_text(json.dumps({"PreToolUse": [
                    {"matcher": ".*", "command": ".claude/hooks/say.py", "references": True},
                    {"matcher": "Bash", "command": ".claude/hooks/say.py"} if name == "a" else
                    {"matcher": "Bash", "command": ".claude/hooks/refuse.py"}]}))
            roots = tmp / "roots.json"
            roots.write_text(json.dumps([str(tmp)]))

            def fire(call: dict) -> dict:
                out = io.StringIO()
                with (contextlib.redirect_stdout(out), unittest.mock.patch("sys.argv", ["d", "--roots", str(roots)]),
                      unittest.mock.patch("sys.stdin", io.StringIO(json.dumps(call)))):
                    dispatcher.main()
                said = json.loads(out.getvalue())["hookSpecificOutput"] if out.getvalue() else {}
                return {k: v for k, v in said.items() if k != "hookEventName"}

            #: a Grep of b from a session in a: b is only referenced, so only its declared-references hook runs
            read = {"tool_name": "Grep", "cwd": str(tmp / "a"), "tool_input": {"pattern": "x", "path": str(tmp / "b")}}
            self.assertEqual(fire(read), {"additionalContext": "say b"})
            #: a Bash command in a naming b's file: a's hooks (worked in), b's declared-references hook only
            bash = {"tool_name": "Bash", "cwd": str(tmp / "a"), "tool_input": {"command": f"sed -i s/a/b/ {tmp}/b/x.cu"}}
            self.assertEqual(fire(bash), {"additionalContext": "say a\nsay a\nsay b"})
            #: in b the refusing hook runs, as it did: the command is worked in b
            self.assertEqual(fire({**bash, "cwd": str(tmp / "b")}).get("permissionDecision"), "deny")
            #: a Read of a file works where the file is
            self.assertEqual(fire({"tool_name": "Read", "cwd": str(tmp / "a"), "tool_input": {
                "file_path": str(tmp / "b" / "x.cu")}}), {"additionalContext": "say b"})
            #: a call that names nothing of a checkout, in a folder that is none, runs nothing
            self.assertEqual(fire({"tool_name": "Grep", "cwd": str(tmp), "tool_input": {"pattern": "x"}}), {})
            #: an Edit works where its file is, as before
            edit = {"tool_name": "Edit", "cwd": str(tmp), "tool_input": {"file_path": str(tmp / "b" / "x.cu")}}
            self.assertEqual(fire(edit), {"additionalContext": "say b"})

    def test_the_places_a_command_works_in_are_the_same_as_ever(self) -> None:
        call = {"tool_name": "Bash", "cwd": "/w/a", "tool_input": {"command": "cd /w/b && cat /w/c/x.cu; git -C d status"}}
        self.assertEqual(dispatcher.places(call), [Path("/w/a"), Path("/w/b"), Path("/w/b/d")])
        self.assertEqual(dispatcher.places({"tool_name": "Read", "cwd": "/w/a", "tool_input": {"file_path": "/w/c/x"}}),
                         [Path("/w/c/x")])
        self.assertEqual(dispatcher.places({"tool_name": "Grep", "cwd": "/w/a", "tool_input": {"path": "/w/c"}}), [])

    def test_the_install_writes_the_dispatcher_the_settings_entry_and_the_roots_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            checkout = home / "work" / "repo"
            self.assertEqual(install.state(checkout, home), (False, False, False))
            with contextlib.redirect_stdout(io.StringIO()):
                install.install([str(home / "work")], 3, home)
            self.assertEqual(install.state(checkout.resolve(), home), (True, True, True))
            settings = (home / "settings.json").read_text()
            with contextlib.redirect_stdout(io.StringIO()) as said:
                install.install([str(home / "work")], 3, home)
            self.assertEqual(said.getvalue(), "")
            self.assertEqual((home / "settings.json").read_text(), settings)
            self.assertEqual((home / "hooks" / "repo_hooks.py").read_bytes(), Path(dispatcher.__file__).read_bytes())

    def test_the_install_replaces_the_one_run_wiring_with_the_parts_and_keeps_the_other_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            old = {"matcher": "", "hooks": [{"type": "command", "command": 'python3 "$HOME/.claude/hooks/repo_hooks.py"'}]}
            other = {"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 other.py"}]}
            (home / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [other, old]}, "theme": "x"}))
            with contextlib.redirect_stdout(io.StringIO()):
                install.install([], 3, home)
            settings = json.loads((home / "settings.json").read_text())
            commands = [h["command"] for g in settings["hooks"]["PreToolUse"] for h in g["hooks"]]
            self.assertEqual(commands[0], "python3 other.py")
            self.assertEqual(commands[1:], [f'python3 "$HOME/.claude/hooks/repo_hooks.py" --part {i} --parts 3'
                                            for i in range(3)])
            self.assertEqual(settings["theme"], "x")

    def test_a_settings_file_that_does_not_parse_is_refused_not_rewritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "settings.json").write_text("{")
            with self.assertRaisesRegex(SystemExit, "does not parse"):
                install.install([], 3, home)
            self.assertEqual((home / "settings.json").read_text(), "{")

    def test_a_checkout_outside_the_listed_roots_runs_no_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp) / "repo"
            (top / ".claude").mkdir(parents=True)
            call = {"tool_name": "Edit", "tool_input": {"file_path": str(top / "a")}}
            self.assertEqual(dispatcher.checkouts(call, [Path(tmp) / "x"]), [])


if __name__ == "__main__":
    unittest.main()
