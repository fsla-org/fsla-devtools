"""Refuse a Bash command that runs a toolchain or install command by hand in a checkout; the build graph runs them
(Blake, 2026-11-21, "what runs outside the graph moves into it"): `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `ncu`, `nsys`,
`compute-sanitizer`, `cmake`, `make`, `ninja`, and `pip install` (also `uv pip install`, `python -m pip install`), as a command
word, by name or by a path ending in one; and `git worktree add|remove`, which the machine's worktree tool does under its cap
(Blake, 2026-11-27); and a cargo build (`cargo build`, `test`, `bench`, `check`, `clippy`, `run`, `doc`, `install`,
`nextest`), heavy work that is no Bazel action, which runs inside the build's slice through fsla-devtools' `bazel
--heavy` (heavy non-Bazel work ran outside the build's memory bound; the NativeLink fork builds outside Bazel). A word
inside a quoted string, a heredoc body or an argument (`git log | grep nvcc`,
`echo "nvcc is a compiler"`) is text, not a command, and a `bazel` command passes whatever its arguments (`bazel run
//tools:kernels -- nvcc`). The refusal names the target that does it, which the repository's declaration holds
(`fsla_devtools.graph_policy`: the gate lint reads the same file). Override: `GRAPH_OVERRIDE="<why>"` in the command. Fired by
the repo's dispatcher; the repository's `.claude/hooks/graph_only.py` runs `main` from the fsla-devtools commit it pins."""
import json
import re
import sys
from pathlib import Path

from fsla_devtools import graph_policy
from fsla_devtools.hooks.shell import HEREDOC, base, commands

OVERRIDE = re.compile(r"\bGRAPH_OVERRIDE=\S")


def pip_install(words: list[str]) -> bool:
    """`pip install`, `pip3 install`, `uv pip install`, `python -m pip install`, with any options between."""
    name = base(words[0])
    rest = [w for w in words[1:] if not w.startswith("-")]
    if re.fullmatch(r"pip[\d.]*", name):
        return rest[:1] == ["install"]
    if name == "uv":
        return rest[:2] == ["pip", "install"]
    if re.fullmatch(r"python[\d.]*", name) and "-m" in words:
        after = [w for w in words[words.index("-m") + 1:] if not w.startswith("-")]
        return after[:2] == ["pip", "install"]
    return False


def git_worktree(words: list[str]) -> bool:
    """`git worktree add` or `git worktree remove`, with git's own options (`-C DIR`, `-c k=v`) before the subcommand."""
    if base(words[0]) != "git":
        return False
    rest, i = [], 1
    while i < len(words):
        if words[i] in ("-C", "-c"):
            i += 2
            continue
        if not words[i].startswith("-"):
            rest.append(words[i])
        i += 1
    return rest[:1] == ["worktree"] and rest[1:2] in (["add"], ["remove"])


def cargo_build(words: list[str]) -> str | None:
    """A cargo command's subcommand where it compiles: its first word after the toolchain (`+nightly`) and cargo's own
    options; a `systemd-run` into the build's slice is the slice's, and one outside it is looked through."""
    if base(words[0]) == "systemd-run":
        if "--slice=fsla-build.slice" in words or "--" not in words:
            return None
        words = words[words.index("--") + 1:]
    if not words or base(words[0]) != "cargo":
        return None
    i = 1
    while i < len(words):
        w = words[i]
        if w in graph_policy.CARGO_VALUED:
            i += 2
        elif w.startswith(("+", "-")):
            i += 1
        else:
            return w if w in graph_policy.CARGO_HEAVY else None
    return None


def problem(command: str, redirects: dict[str, str]) -> str:
    """The redirect for the first toolchain or install command the text runs, or an empty string."""
    for words in commands(HEREDOC.sub(" ", command)):
        #: an assignment, a prefix word, and a prefix's own options and numbers (`nice -n 5`)
        while words and (re.fullmatch(r"\w+=.*|-\S*|\d+", words[0]) or base(words[0]) in graph_policy.PREFIX
                         or words[0] == "timeout"):
            words = words[2:] if words[0] == "timeout" and len(words) > 1 else words[1:]
        if not words:
            continue
        name = base(words[0])
        if name in ("bazel", "bazelisk"):
            continue
        if name in graph_policy.HOOK_TOOLS:
            return f"`{name}` runs by hand; run {redirects[name]}"
        if pip_install(words):
            return f"an install by hand; run {redirects['pip install']}"
        if git_worktree(words):
            return f"a worktree made or removed by hand, past the machine's cap; run {redirects['git worktree']}"
        if sub := cargo_build(words):
            return f"`cargo {sub}` runs by hand, outside the build's slice; run {redirects['cargo']}"
    return ""


def decide(command: str, redirects: dict[str, str]) -> dict | None:
    """The hook's output for a Bash command: the denial naming the graph target, or None where the command passes."""
    if OVERRIDE.search(command) or not (why := problem(command, redirects)):
        return None
    return {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": (
            f"The graph runs the toolchain, the installs and the worktrees, never a command typed in a checkout: "
            f"{why}. A justified "
            'exception (a probe the graph has no target for): put `GRAPH_OVERRIDE="<why>"` in the command.'
        ),
    }


def main(root: Path, declaration: str) -> int:
    """The hook of the checkout `root`, whose `declaration` (a path from the root) holds the redirects."""
    try:
        data = json.load(sys.stdin)
        redirects = graph_policy.load(root / declaration).redirects
    except Exception:
        return 0
    out = decide((data.get("tool_input") or {}).get("command") or "", redirects)
    if out:
        print(json.dumps({"hookSpecificOutput": out}))
    return 0
