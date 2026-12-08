#!/usr/bin/env python3
"""A checkout's own action hooks fire from any session (Blake, 2026-11-17: "detect the path, find the hooks, engage
them dynamically"). This dispatcher holds no rule. On a tool call it finds each checkout the call touches (an edited
file's path, a command's directory and each `cd` / `git -C` in it), reads that checkout's tracked manifest
`.claude/action-hooks.json` -- `{"PreToolUse": [{"matcher": "<regex of tool names>", "command": "<path in the
checkout>"}]}` -- and runs each matching hook with the call on stdin, in the checkout, `CLAUDE_PROJECT_DIR` set to it.
A hook's refusal is returned at once; hooks' added context is joined. Only checkouts under a root listed in
`~/.claude/repo_hooks_roots.json` (or `--roots FILE`) run code: a cloned stranger's manifest is never executed.

A checkout is also TOUCHED by a tool call that merely REFERENCES one of its files: every string of any tool's input (a Read's
path, a Grep's `path` and `glob`, a Bash command's whole text heredoc bodies included, an Agent's prompt, an MCP tool's
fields) is read for the paths it names (`referenced`), and a path inside a checkout touches it. Over-matching is accepted,
under-matching is the defect. A merely touched checkout runs only the manifest entries that declare `"references": true`
(the context-injecting hooks); the refusing hooks run where a call works (`places`) exactly as before.
This file is fsla-devtools' one copy: `fsla_devtools.hooks.install` installs it as the user's
`~/.claude/hooks/repo_hooks.py`. It imports nothing of the package: it runs from the user's directory."""
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

MANIFEST = Path(".claude") / "action-hooks.json"
SPLIT = re.compile(r"\s*(?:&&|\|\||;|\||\n)\s*")
CHDIR = re.compile(r"^(?:cd|pushd)\s+(\S+)$")
GIT_C = re.compile(r"\bgit\s+-C\s+(\S+)")
#: a path-like word of a text: letters, digits, `_ . / ~ * ?` and `-` (a quote, space, bracket, `=`, `:` or `,` ends one)
WORD = re.compile(r"[\w./~*?-]+")
#: an option glued to its path (`-I/x`, `-C~/x`)
GLUED = re.compile(r"^-+[A-Za-z](?=[/~])")
#: the extensions that make a word without a slash a file name (a bare word is also one where it exists beside the call)
FILE_EXTENSIONS = frozenset({
    "c", "cc", "cpp", "cu", "cuh", "h", "hpp", "py", "pyi", "md", "json", "jsonl", "bzl", "bazel", "txt", "yml", "yaml",
    "toml", "sh", "cmake", "cfg", "ini", "lock", "csv", "ipynb", "rs", "go", "js", "ts"})
#: how many distinct paths one call is read for, and how many characters of its strings
MAX_PATHS = 400
MAX_TEXT = 400_000


def strings(value, found: list[str] | None = None, depth: int = 0) -> list[str]:
    """Every string value of a tool input, nested, in order (a tool's own list of fields is never kept)."""
    found = [] if found is None else found
    if isinstance(value, str):
        found.append(value)
    elif depth < 12 and isinstance(value, dict):
        for item in value.values():
            strings(item, found, depth + 1)
    elif depth < 12 and isinstance(value, list):
        for item in value:
            strings(item, found, depth + 1)
    return found


def command_places(command: str, start: Path) -> Iterator[tuple[str, list[Path]]]:
    """A command's parts, each with the directories its relative paths may be relative to: the directory the command has
    reached by `cd` / `pushd`, a `git -C` directory, and `start` (read as text, nothing is run)."""
    here = start
    for part in SPLIT.split(command):
        part = part.strip().lstrip("( ")
        bases = [here, start]
        if m := GIT_C.search(part):
            bases.insert(0, here / os.path.expanduser(m.group(1).strip("'\"")))
        yield part, bases
        if m := CHDIR.match(part):
            here = here / os.path.expanduser(m.group(1).strip("'\""))


def referenced(call: dict) -> list[Path]:
    """The paths a tool call names, absolute and normalised, each once, in order of appearance: every word of every string
    of its input that is a path (an absolute or `~` one, one with a `/`, or a file name), taken relative to the call's
    working directory, to each directory a Bash command `cd`s into and to each `git -C` directory. A word that is unsure
    is taken. At most MAX_PATHS paths, and MAX_TEXT characters of text, are read."""
    start = Path(call.get("cwd") or os.getcwd())
    args = call.get("tool_input") or {}
    home = str(Path.home())
    out: dict[str, None] = {}
    budget = [MAX_TEXT]

    def take(text: str, bases: list[Path]) -> None:
        text = text.replace("${HOME}", home).replace("$HOME", home)
        for word in WORD.findall(text):
            word = GLUED.sub("", word).rstrip(".,-")
            if len(word) < 2 or len(out) >= MAX_PATHS:
                continue
            slashed = "/" in word or word.startswith("~")
            if slashed and not word.strip("/."):
                continue
            expanded = os.path.expanduser(word)
            named = slashed or word.rsplit(".", 1)[-1] in FILE_EXTENSIONS and "." in word
            for base in bases:
                path = os.path.normpath(os.path.join(base, expanded))
                if named or os.path.lexists(path):
                    out.setdefault(path, None)

    command = args.get("command") if call.get("tool_name") == "Bash" else None
    for text in strings(args):
        budget[0] -= len(text)
        if budget[0] < 0:
            break
        if text is command:
            for part, bases in command_places(text, start):
                take(part, bases)
        else:
            take(text, [start])
    return [Path(p) for p in out]


def places(call: dict) -> list[Path]:
    """Where a tool call works: an edited file's path, or a command's directory and each `cd` / `git -C` in it."""
    args = call.get("tool_input") or {}
    here = Path(call.get("cwd") or os.getcwd())
    if call.get("tool_name") != "Bash":
        path = args.get("file_path") or args.get("notebook_path")
        return [here / path] if path else []
    out = [here]
    for part in SPLIT.split(args.get("command", "")):
        part = part.strip().lstrip("( ")
        if m := CHDIR.match(part):
            here = here / os.path.expanduser(m.group(1).strip("'\""))
            out.append(here)
        elif m := GIT_C.search(part):
            out.append(here / os.path.expanduser(m.group(1).strip("'\"")))
    return out


def checkouts(call: dict, roots: list[Path], touched: bool = False) -> list[Path]:
    """The listed checkouts a call works in (`places`), or with `touched` those it references (`referenced`)."""
    found, tops = [], {}
    for place in referenced(call) if touched else places(call):
        place = Path(os.path.realpath(place))
        for d in (place, *place.parents):
            if d not in tops:
                tops[d] = (d / MANIFEST).is_file()
            if tops[d]:
                if d not in found and any(d == r or r in d.parents for r in roots):
                    found.append(d)
                break
    return found


def main() -> int:
    try:
        call = json.loads(sys.stdin.read())
        listed = Path(sys.argv[sys.argv.index("--roots") + 1]) if "--roots" in sys.argv else (
            Path.home() / ".claude" / "repo_hooks_roots.json")
        roots = [Path(r).resolve() for r in json.loads(listed.read_text())]
    except Exception:
        return 0
    event, tool, context = call.get("hook_event_name") or "PreToolUse", str(call.get("tool_name") or ""), []
    own = checkouts(call, roots)
    try:
        touched = [top for top in checkouts(call, roots, touched=True) if top not in own]
    except Exception:  # advice only: a call that cannot be read for paths is a call that works where it works
        touched = []
    for top in [*own, *touched]:
        try:
            entries = json.loads((top / MANIFEST).read_text()).get(event, [])
        except Exception as ex:
            context.append(f"{top / MANIFEST} does not parse ({ex}): its hooks did not run")
            continue
        for entry in entries:
            if not re.fullmatch(entry.get("matcher") or ".*", tool):
                continue
            if top in touched and entry.get("references") is not True:
                continue
            script = (top / entry["command"]).resolve()
            if top not in script.parents or not script.is_file():
                context.append(f"{top / MANIFEST}: `{entry['command']}` is not a file of the checkout")
                continue
            try:
                ran = subprocess.run([sys.executable, str(script)], input=json.dumps(call), capture_output=True,
                                     text=True, timeout=5, cwd=top, env={**os.environ, "CLAUDE_PROJECT_DIR": str(top)})
                said = json.loads(ran.stdout) if ran.stdout.strip().startswith("{") else {}
            except Exception as ex:
                context.append(f"{script} failed ({ex})")
                continue
            out = said.get("hookSpecificOutput") or {}
            if out.get("permissionDecision") == "deny":
                print(json.dumps(said))
                return 0
            if out.get("additionalContext"):
                context.append(out["additionalContext"])
    if context:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": "\n".join(context)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
