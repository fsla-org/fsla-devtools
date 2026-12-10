"""A check over a copy of the tree (`tree_test(git = True)`) makes the copy a git index of its own files even inside a commit
hook: the hook's `GIT_INDEX_FILE` (a partial commit's index, `<gitdir>/index.lock` under `git commit -a`) names the commit's
index, which `git add -A` in the copy would lock and write (`<gitdir>/index.lock.lock`: "Unable to create", exit 128 where
the checks cannot write the repository). The test commits with `-a` in a temporary repository whose hook runs the copy's git
step as the check's script does, with the hook's index handed on, and holds the copy's own index to hold the copy's files and
the commit's index to hold nothing of the copy. `python -m unittest tests.test_tree_test_git`"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

TREE = Path("bazel/private/build/tree.bzl")


def git_step() -> str:
    """The shell the rule runs to make the copy a git index (`_TREE_GIT`), read from the rule's file."""
    found = re.search(r'^_TREE_GIT = "(.*)"$', TREE.read_text(), re.MULTILINE)
    assert found, "tree.bzl states no _TREE_GIT"
    return found.group(1).replace("\\n", "\n").replace('\\"', '"')


class TreeTestGit(unittest.TestCase):
    def test_the_copy_is_its_own_index_under_a_commit_hook_that_names_the_commits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, copy = Path(tmp, "repo"), Path(tmp, "copy")
            copy.mkdir()
            (copy / "mine.txt").write_text("m\n")
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            who = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
                   "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org"}
            env.update(who)

            def run(*cmd: str, cwd: Path = repo, check: bool = True, **more: str) -> subprocess.CompletedProcess:
                return subprocess.run(cmd, cwd=cwd, env={**env, **more}, capture_output=True, text=True, check=check)

            repo.mkdir()
            run("git", "init", "-q")
            (repo / "f").write_text("a\n")
            run("git", "add", "f")
            run("git", "commit", "-qm", "first")
            (repo / "f").write_text("b\n")
            hook = repo / ".git" / "hooks" / "pre-commit"
            hook.write_text(f"#!/bin/bash\nset -eu\nexport GIT_INDEX_FILE\ncd '{copy}'\n{git_step()}")
            hook.chmod(0o755)
            done = run("git", "commit", "-qam", "second", check=False)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(run("git", "ls-files").stdout.split(), ["f"], "the commit's index holds nothing of the copy")
            self.assertEqual(run("git", "ls-files", cwd=copy, GIT_DIR=str(copy / ".git")).stdout.split(), ["mine.txt"])
            self.assertTrue((copy / ".git" / "index").is_file(), "the copy has an index of its own")


if __name__ == "__main__":
    unittest.main()
