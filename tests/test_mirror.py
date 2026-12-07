"""The declarations (fsla_devtools.mirror), in a throwaway git repository: every tracked path is under a `ships`
entry, and the tripwire's shapes refuse agent files and private-shaped strings, including in the tool's own text."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from fsla_devtools import mirror

#: a home-directory path, joined so this file carries none; the fixtures below split their other private shapes the same
#: way, so the file passes the tripwire it tests
SOMEONES_HOME = "/".join(("", "home", "someone"))
DECLARED = {"ships": [".github", "README.md", "src"], "allow": {}}


class Declarations(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        (self.repo / "src").mkdir(parents=True)
        (self.repo / ".github").mkdir(parents=True)
        (self.repo / "README.md").write_text("a repository\n")
        (self.repo / "src" / "code.py").write_text("print('hi')\n")
        (self.repo / ".github" / "declarations.json").write_text(json.dumps(DECLARED))
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", "c")
        self.cwd = os.getcwd()
        os.chdir(self.repo)

    def tearDown(self) -> None:
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def git(self, *args: str) -> None:
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True)

    def test_a_path_is_declared_by_an_entry_it_is_or_falls_under(self):
        self.assertTrue(mirror.declared(".github/declarations.json", DECLARED))
        self.assertTrue(mirror.declared("README.md", DECLARED))
        self.assertTrue(mirror.declared("src/code.py", DECLARED))
        self.assertFalse(mirror.declared("srcx/code.py", DECLARED))
        self.assertFalse(mirror.declared("docs/a.md", DECLARED))
        self.assertEqual(mirror.main(["--check"]), 0)

    def test_an_undeclared_tracked_path_refuses(self):
        (self.repo / "notes.txt").write_text("n\n")
        self.git("add", "notes.txt")
        self.assertEqual(mirror.main(["--check"]), 1)

    def test_the_tripwire_refuses_private_shaped_files_but_not_its_own_text(self):
        decl = {**DECLARED, "agent_files": True, "emails": []}
        own = {"tool/mirror.py": mirror.whole(Path(mirror.__file__).read_text())}
        self.assertEqual(mirror.scan_files(own, decl), [])
        for name, text, finding in [("csrc/CLAUDE.md", "notes", "an agent file"),
                                    ("docs/a/.claude/settings.json", "{}", "an agent file"),
                                    ("docs/x.md", f"built at {SOMEONES_HOME}/fsla", "a home directory"),
                                    ("docs/y.md", "contact someone" + "@gmail.com", "a personal email address"),
                                    ("tools/x.py", "token = 'ghp_" + "a" * 36 + "'", "a credential")]:
            found = mirror.scan_files({name: mirror.whole(text)}, decl)
            self.assertTrue(any(f.startswith(name) and f.endswith(finding) for f in found), (name, found))

    def test_an_allowed_shape_passes_but_a_credential_can_never_be_allowed(self):
        scan = Path(self.tmp.name) / "scan"
        scan.mkdir()
        record = {"r.json": mirror.whole(f'{{"fsla_file": "{SOMEONES_HOME}/fsla/__init__.py"}}')}
        self.assertEqual(mirror.scan_files(record, {**DECLARED, "agent_files": True, "emails": [],
                                                    "allow": ["a home directory"]}), [])
        bad = scan / "declarations.json"
        bad.write_text('{"ships": [], "allow": {"a credential": "no"}}')
        with self.assertRaisesRegex(SystemExit, "no allowable shape"):
            mirror.declarations(bad)

    def test_an_agent_file_a_repository_ships_names_no_machine_path(self):
        decl = {**DECLARED, "agent_files": False, "emails": []}
        shapes = {"home": SOMEONES_HOME + "/x", "users": "/".join(("", "Users", "someone", "x")),
                  "mount": "/".join(("", "mnt", "c", "x")),
                  "root": "/".join(("", "root", "x")), "drive": "C" + ":" + chr(92) + "x"}
        for shape, path in shapes.items():
            found = mirror.scan_files({".claude/hooks/a.py": mirror.whole(f"open('{path}')")}, decl)
            self.assertTrue(any("machine's path in an agent file" in f for f in found), (shape, found))
        for name in ("CLAUDE.md", "docs/CLAUDE.md"):
            self.assertTrue(mirror.scan_files({name: mirror.whole(shapes["mount"])}, decl), name)
        clean = "see $CLAUDE_PROJECT_DIR/tools and docs/a.md, ${HOME}/x, a/home/ is no path"
        self.assertEqual(mirror.scan_files({".claude/hooks/a.py": mirror.whole(clean)}, decl), [])
        self.assertEqual(mirror.scan_files({"docs/a.md": mirror.whole(shapes["mount"])}, decl), [])

    def test_the_check_reads_the_tracked_agent_files_whole(self):
        decl = {**DECLARED, "ships": [*DECLARED["ships"], ".claude"], "agent_files": False}
        (self.repo / ".github" / "declarations.json").write_text(json.dumps(decl))
        (self.repo / ".claude").mkdir()
        (self.repo / ".claude" / "a.md").write_text("fine\n")
        self.git("add", "-A")
        self.assertEqual(mirror.main(["--check"]), 0)
        (self.repo / ".claude" / "a.md").write_text("fine\nat " + "/".join(("", "mnt", "c", "x")) + "\n")
        self.git("add", "-A")
        self.assertEqual(mirror.main(["--check"]), 1)

    def test_the_retired_fields_are_no_declarations(self):
        for retired in ({"public": "owner/repo"}, {"private": []}):
            (self.repo / ".github" / "declarations.json").write_text(json.dumps({**DECLARED, **retired}))
            with self.assertRaisesRegex(SystemExit, "fields must be"):
                mirror.declarations()


if __name__ == "__main__":
    unittest.main()
