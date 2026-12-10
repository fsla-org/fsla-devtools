"""THE COMMIT HOOK, every FSLA repository's pre-commit: its tracked hook runs `bazel/bazel --pre-commit`, which runs this,
from the fsla-devtools commit the repository pins. Two steps, and the commit is REFUSED where either fails:

1. the content tripwire over the staged diff (`fsla_devtools.tripwire --staged`);
2. THE COMMIT CHECKS: the whole graph filtered by the `commit` tag (docs/guides/gate.md#the-commit-hook), the cheap lints that
   are never red mid-work --

       bazel test //... --test_tag_filters=commit --build_tests_only --keep_going

   through the front door; each failing check is printed with the one command that reruns it. Not `--config=gate`: the
   gate keeps no analysis state after its build, so a warm commit would analyse the graph again.

No bypass is added: a red hook is fixed, not skipped (the shared rule `agent/never-no-verify`). Bazel's output is kept in
`.bazel/commit-checks.log`, its build event stream in `.bazel/commit-checks.bep.json`, both ignored.

A partial commit's index (`git commit <path>`, `-a`) is not the checkout's: git hands the hook `GIT_INDEX_FILE`, which reaches
the `tree` repository (the tracked files' list) as Bazel's environment and the checks that run in the checkout as their
test environment; the checkout's own index is dropped from it, so an ordinary commit reads the tree the developer's
commands read and refetches nothing. A check over a copy of the tree (`tree_test(git = True)`) makes the copy its own git
index with git's repository variables dropped, so the commit's index is read by the checks in the checkout and written by none.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from fsla_devtools import tripwire

#: the command the hook runs: every test tagged `commit`, building nothing else
COMMAND = ["test", "//...", "--test_tag_filters=commit", "--build_tests_only", "--keep_going", "--test_output=errors"]
LOG = ".bazel/commit-checks.log"
EVENTS = ".bazel/commit-checks.bep.json"
#: Bazel's exit when the filter selects no test: a repository with no `commit` check passes
NO_TESTS = 4


def environment(root: Path) -> dict[str, str]:
    """The hook's environment for Bazel: git's `GIT_INDEX_FILE` kept only where it names another index than the checkout's
    own (a partial commit's), so an ordinary commit's tree is the one every other command reads."""
    env = dict(os.environ)
    given = env.get("GIT_INDEX_FILE")
    if given:
        #: git's own index, asked without the variable (which `--git-path index` would answer with)
        bare = {k: v for k, v in env.items() if k != "GIT_INDEX_FILE"}
        own = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-path", "index"],
                             capture_output=True, text=True, check=True, env=bare).stdout.strip()
        if Path(root, given).resolve() == Path(own).resolve():
            del env["GIT_INDEX_FILE"]
        else:
            env["GIT_INDEX_FILE"] = str(Path(root, given).resolve())
    return env


def failures(events: Path) -> list[str]:
    """The checks that failed, from Bazel's build event stream: a test whose summary is not a pass, and a target that did
    not build."""
    failed = []
    if not events.is_file():
        return failed
    for line in events.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        ident = event.get("id", {})
        if "testSummary" in ident and event.get("testSummary", {}).get("overallStatus") not in (None, "PASSED", "FLAKY"):
            failed.append(ident["testSummary"]["label"])
        if "targetCompleted" in ident and event.get("completed", {}).get("success") is False:
            failed.append(ident["targetCompleted"]["label"])
        if "targetCompleted" in ident and "aborted" in event:
            failed.append(ident["targetCompleted"]["label"])
    return sorted(set(failed))


def commit_checks(root: Path) -> int:
    bazel = shutil.which("bazel")
    if bazel is None:
        print("pre-commit: refusing -- no `bazel` (the pinned bazelisk) on PATH to run the commit checks: "
              "python3 bazel/bazel --bootstrap", file=sys.stderr)
        return 1
    log, events = root / LOG, root / EVENTS
    log.parent.mkdir(parents=True, exist_ok=True)
    events.unlink(missing_ok=True)
    began = time.monotonic()
    env = environment(root)
    #: a partial commit's index reaches the checks that run in the checkout too
    index = ["--test_env=GIT_INDEX_FILE"] if "GIT_INDEX_FILE" in env else []
    with open(log, "w") as sink:
        done = subprocess.run([bazel, *COMMAND[:1], f"--build_event_json_file={events}", *COMMAND[1:], *index], cwd=root,
                              env=env, stdout=sink, stderr=subprocess.STDOUT)
    took = time.monotonic() - began
    if done.returncode in (0, NO_TESTS):
        print(f"pre-commit: the commit checks pass ({took:.0f} s; `bazel {' '.join(COMMAND[:3])}`)", file=sys.stderr)
        return 0
    failed = failures(events)
    print(f"pre-commit: REFUSED -- the commit checks failed ({took:.0f} s; Bazel's output in {LOG}):", file=sys.stderr)
    for label in failed:
        print(f"  {label}: rerun with `bazel test {label}`", file=sys.stderr)
    if not failed:
        print("  no check ran to its end (a loading or analysis error); the end of Bazel's output:", file=sys.stderr)
        for line in log.read_text().splitlines()[-15:]:
            print(f"    {line}", file=sys.stderr)
        print(f"  rerun with `bazel {' '.join(COMMAND)}`", file=sys.stderr)
    return 1


def main(argv: list[str], workspace: Path) -> int:
    if argv:
        raise SystemExit("bazel/bazel --pre-commit takes no arguments: it is the repository's pre-commit hook")
    if tripwire.main(["--staged"]):
        return 1
    return commit_checks(workspace)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], Path.cwd()))
