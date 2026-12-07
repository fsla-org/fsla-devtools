"""Refuse a git command that routes around the commit hooks (a commit bypasses the hooks
only with an explicit per-commit authorization; red hooks are fixed, never routed around): `git commit` or `git push`
with `--no-verify`, `git commit` with `-n` (alone or in a cluster such as `-nm`), and any `git -c core.hooksPath=...`.
Override: `NO_VERIFY_AUTHORIZED=<the owner's words>` in the command. Fired by the repo's dispatcher; the repository's
`.claude/hooks/no_verify.py` runs `main` from the fsla-devtools commit it pins."""
import json
import re
import sys
from pathlib import Path

from fsla_devtools.hooks.shell import HEREDOC, commands

OVERRIDE = re.compile(r"\bNO_VERIFY_AUTHORIZED=\S")
#: commit's options that take a value, as a letter of a short cluster and as long names
SHORT_VALUE = set("mFCct")
LONG_VALUE = {"--message", "--file", "--author", "--date", "--reuse-message", "--reedit-message", "--fixup", "--squash",
              "--template", "--cleanup", "--trailer"}
#: git's own options that take the next word
GIT_VALUE = {"-C", "--git-dir", "--work-tree", "--namespace", "--exec-path"}


def problem(command: str) -> str:
    """Why the command bypasses the hooks, or an empty string."""
    for words in commands(HEREDOC.sub(" ", command)):
        while words and re.fullmatch(r"\w+=.*", words[0]):
            words = words[1:]
        if not words or words[0].rsplit("/", 1)[-1] != "git":
            continue
        rest, i = words[1:], 0
        while i < len(rest) and rest[i].startswith("-"):
            option = rest[i]
            value = rest[i + 1] if option == "-c" and i + 1 < len(rest) else option[2:] if option.startswith("-c") else (
                option.split("=", 1)[1] if option.startswith("--config-env=") else "")
            if value.lower().startswith("core.hookspath") or option.lower().startswith("--config-env=core.hookspath"):
                return "`git -c core.hooksPath=...` swaps the repository's hooks for others"
            i += 2 if option in GIT_VALUE or option == "-c" else 1
        if i >= len(rest) or rest[i] not in ("commit", "push"):
            continue
        sub, flags, skip = rest[i], rest[i + 1:], False
        for flag in flags:
            if skip:
                skip = False
            elif flag == "--no-verify":
                return f"`git {sub} --no-verify` skips the hooks"
            elif flag in LONG_VALUE:
                skip = True
            elif sub == "commit" and re.fullmatch(r"-[A-Za-z]+", flag):
                for letter in flag[1:]:
                    if letter == "n":
                        return "`git commit -n` is `--no-verify`"
                    if letter in SHORT_VALUE:
                        skip = letter == flag[-1]
                        break
    return ""


def main(root: Path | None = None) -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    command = (data.get("tool_input") or {}).get("command") or ""
    if not OVERRIDE.search(command) and (why := problem(command)):
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": (
                f"A commit never bypasses the hooks: {why}. A red hook "
                "is fixed -- the hook, or the tree -- never routed around; run the failing check "
                "(`bazel test --config=gate //...`), read it and fix what it names. Only the owner's explicit, per-commit "
                "authorization naming the pre-existing failure and the stage that fixes it allows a bypass: "
                "put `NO_VERIFY_AUTHORIZED=<the owner's words>` in the command."),
        }}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
