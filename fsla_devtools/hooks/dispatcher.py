#!/usr/bin/env python3
"""A checkout's own action hooks fire from any session (Blake, 2026-11-17: "detect the path, find the hooks, engage
them dynamically"). This dispatcher holds no rule. On a tool call it finds each checkout the call touches (an edited
file's path, a command's directory and each `cd` / `git -C` in it), reads that checkout's tracked manifest
`.claude/action-hooks.json` -- `{"PreToolUse": [{"matcher": "<regex of tool names>", "command": "<path in the
checkout>"}]}` -- and runs each matching hook with the call on stdin, in the checkout, `CLAUDE_PROJECT_DIR` set to it.
A hook's refusal is returned at once; hooks' added context is joined.
A hook's added context over 10,000 characters is saved to a file by Claude Code and only a preview reaches the agent, each
hook output being measured on its own: so the user's settings run this dispatcher PARTS times (`--part I --parts N`), and a
manifest entry marked `"parts": true` delivers its block in N slices, slice I from part I (the `FSLA_HOOK_PART` and
`FSLA_HOOK_PARTS` of its environment); the other entries run in part 0 alone. Only checkouts under a root listed in
`~/.claude/repo_hooks_roots.json` (or `--roots FILE`) run code: a cloned stranger's manifest is never executed.

A checkout is also TOUCHED by a tool call that REFERENCES one of its files: a path the call USES AS A PARAMETER (a Read's
path, a Grep's `path` and `glob`, a command's arguments, a redirection's target, a `cd` directory; a token written as a path
in a prompt or a heredoc: `referenced`) touches the checkout it is inside. The program a command runs, a subcommand, a
flag, a branch, a Bazel label and a word of prose are not references. Where it is unclear whether a word is a parameter
naming a path it is taken: over-matching is accepted, under-matching is the defect, but a pattern that is only wildcards
(`*`, `*.log`, `**/*`, `?`) names no place and is no reference; `docs/*.md` is the folder `docs`.
A merely touched checkout runs only the manifest entries that declare `"references": true` (the context-injecting
hooks); the refusing hooks run where a call works (`places`) exactly as before.
This file is fsla-devtools' one copy: `fsla_devtools.hooks.install` installs it as the user's
`~/.claude/hooks/repo_hooks.py`. It imports nothing of the package: it runs from the user's directory."""
import json
import os
import re
import shlex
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
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")
ASSIGN = re.compile(r"^[A-Za-z_]\w*=")
NUMBER = re.compile(r"^[\d.]+[smhd]?$")
QUOTED = re.compile(r"[\"']([^\"'\n]{2,300})[\"']")
LINE = re.compile(r":\d+(?::\d+)?$")
#: the tool fields whose job is to name a path (a Glob's `pattern` too)
PATH_FIELDS = frozenset({"file_path", "notebook_path", "path", "paths", "glob", "files", "file_paths", "directory", "dir"})
#: the words before the command that runs: skipped, with their own flags and numbers
WRAPPERS = frozenset({"timeout", "env", "sudo", "xargs", "time", "nohup", "nice", "command", "exec", "stdbuf", "ionice"})
SHELLS = frozenset({"bash", "sh", "zsh", "dash"})
#: the commands whose plain-word arguments name files and folders; git's subcommands that do
PATH_COMMANDS = frozenset({
    "ls", "find", "tree", "du", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "rg", "ag", "fd", "sed", "awk", "cp",
    "mv", "rm", "mkdir", "rmdir", "touch", "chmod", "chown", "stat", "file", "diff", "cmp", "less", "more", "bat", "tar",
    "zip", "unzip",
    "rsync", "ln", "readlink", "realpath", "tee", "sort", "uniq", "cut", "xxd", "od", "df", "lsof", "cd", "pushd", "source"})
GIT_PATHS = frozenset({"add", "rm", "mv", "diff", "status", "restore", "blame", "ls-files", "grep", "clean", "log", "show"})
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


def flatten(command: str) -> tuple[str, list[str]]:
    """A command's text with each unquoted newline made a `;`, each line continuation joined and each heredoc body cut out of
    it: the text and the bodies (script text a command carries)."""
    out, bodies, quote, i, pending = [], [], "", 0, []
    while i < len(command):
        c = command[i]
        if quote:
            out.append(c)
            if c == "\\" and quote == '"' and i + 1 < len(command):
                out.append(command[i + 1])
                i += 1
            elif c == quote:
                quote = ""
        elif c == "\\" and command[i + 1 : i + 2] == "\n":
            i += 1
        elif c == "\\":
            out.append(command[i : i + 2])
            i += 1
        elif c in "'\"":
            quote = c
            out.append(c)
        elif c == "\n":
            out.append(" ; ")
            if pending:
                end = i + 1
                for delimiter in pending:
                    body = []
                    while end < len(command):
                        line_end = command.find("\n", end)
                        line_end = len(command) if line_end < 0 else line_end
                        line = command[end:line_end]
                        end = line_end + 1
                        if line.strip() == delimiter:
                            break
                        body.append(line)
                    bodies.append("\n".join(body))
                pending, i = [], end - 1
        else:
            if c == "<" and command[i : i + 2] == "<<" and command[i + 2 : i + 3] != "<" and (m := HEREDOC.match(command, i)):
                pending.append(m.group(2))
            out.append(c)
        i += 1
    return "".join(out), bodies


def tokens(text: str) -> list[str]:
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return text.split()


def parameters(command: str, start: Path) -> Iterator[tuple[str, list[Path], str]]:
    """What a shell command passes as a parameter, as (text, the directories it may be relative to, kind): kind `path` a
    word that names a path (a redirection's target, a `cd` directory, a word with a `/` or a file extension), `bare` a
    word that may be a name beside the call, `free` an argument of several words or a heredoc body (script or prose text).
    Not parameters: a command's own name (a path-like one is), the words of its subcommand and flags, a Bazel label, a URL."""
    text, bodies = flatten(command)
    here, bases_seen = start, [start]
    for words in segments(tokens(text)):
        bases = [here, start]
        words, targets = redirections(words)
        for target in targets:
            yield target, bases, "path"
        while words and ASSIGN.match(words[0]):
            words = words[1:]
        while words and words[0] in WRAPPERS:
            words = [w for w in words[1:] if not ASSIGN.match(w)]
            while words and (words[0].startswith("-") or NUMBER.match(words[0])):
                words = words[1:]
        if not words:
            continue
        name, args = words[0], words[1:]
        if "/" in name:
            yield name, bases, "path"
        base = os.path.basename(name)
        if base in ("cd", "pushd") and args:
            there = [a for a in args if not a.startswith("-")][:1]
            if there:
                yield there[0], bases, "path"
                here = here / os.path.expanduser(there[0])
                bases_seen.append(here)
            continue
        sub = ""
        if base == "git":
            if "-C" in args and args.index("-C") + 1 < len(args):
                bases.insert(0, here / os.path.expanduser(args[args.index("-C") + 1]))
                bases_seen.append(bases[0])
            sub = next((a for a in args if not a.startswith("-") and a != (args[args.index("-C") + 1] if "-C" in args and
                                                                         args.index("-C") + 1 < len(args) else None)), "")
        after_dashes = False
        for n, arg in enumerate(args):
            if arg == "--":
                after_dashes = True
            elif arg.startswith("-") and not after_dashes:
                value = arg.split("=", 1)[1] if "=" in arg else GLUED.sub("", arg) if GLUED.match(arg) else ""
                if value and ("/" in value or value.startswith("~")):
                    yield value, bases, "path"
                if base in SHELLS and "c" in arg.lstrip("-") and not arg.startswith("--") and n + 1 < len(args):
                    yield from parameters(args[n + 1], here)
                    args = [*args[: n + 1], "", *args[n + 2 :]]
            elif arg and arg != sub:
                yield arg, bases, kind_of(arg, base, sub, after_dashes)
    for body in bodies:
        yield body, bases_seen, "free"


def nameless(word: str) -> bool:
    """A word that is only wildcards: no directory with a literal name and no literal stem in any segment (`*`, `*.log`,
    `**/*`, `?`, `./*.out`). It names no place, so it is no reference; `docs/*.md` and `/abs/dir/*.out` name one."""
    segments = [s for s in word.split("/") if s not in ("", ".")]
    return bool(segments) and all(not re.sub(r"[*?\[\]]+|\.[^./*?\[\]]*$", "", s).strip(".") for s in segments) and any(
        c in word for c in "*?[")


def kind_of(arg: str, command: str, sub: str, after_dashes: bool) -> str:
    """How a word of a command's arguments is read: `free` text of several words, `path` for a word with a `/` or a file
    extension, `bare` for a plain word (a folder only for a command that takes paths)."""
    if re.search(r"\s", arg):
        return "free"
    if "/" in arg or arg.startswith("~") or arg.rsplit(".", 1)[-1] in FILE_EXTENSIONS and "." in arg:
        return "path"
    if command == "git":
        return "folder" if after_dashes or sub in GIT_PATHS else "bare"
    return "folder" if command in PATH_COMMANDS else "bare"


def segments(words: list[str]) -> Iterator[list[str]]:
    """The simple commands of a token list: split at `;`, `&&`, `||`, `|`, `&` and parentheses, a redirection kept in its
    command."""
    current: list[str] = []
    for word in words:
        if word and not word.strip(";&|()") and not set(word) & set("<>"):
            if current:
                yield current
            current = []
        else:
            current.append(word)
    if current:
        yield current


def redirections(words: list[str]) -> tuple[list[str], list[str]]:
    """A command's words without its redirections, and the redirections' targets."""
    kept, targets, i = [], [], 0
    while i < len(words):
        word = words[i]
        if word and set(word) <= set("<>&|;0123456789") and set(word) & set("<>"):
            target = words[i + 1] if i + 1 < len(words) else ""
            if target and "<<" not in word and not target.isdigit() and not target.startswith("&"):
                targets.append(target)
            i += 2
        else:
            kept.append(word)
            i += 1
    return kept, targets


def referenced(call: dict) -> list[Path]:
    """The paths a tool call uses as a PARAMETER, absolute and normalised, each once, in order of appearance: a field whose
    job is to name a path (a `file_path`, a `path`, a `glob`, a Glob's `pattern`, a `notebook_path`); in a Bash command a
    redirection's target, a `cd` / `pushd` / `git -C` directory, a path-like argument and a plain-word argument of a command
    that takes paths (a folder) or that exists beside the call (a file); in a heredoc body, an argument of several words or
    any other text, a token written as a path (a `/` and an absolute one, an existing file or a file extension, or a quoted
    string that names one). NOT a reference: a command's own name (`bazel`, `python3`), a subcommand, a flag, a branch or a
    word of prose that equals a name, a Bazel label (`//pkg:target`: it names a build target and not a file, and a target
    reaches its docs by the files an edit names), a URL. Where it is unsure a word is taken. At most MAX_PATHS paths, and
    MAX_TEXT characters of text, are read."""
    start = Path(call.get("cwd") or os.getcwd())
    args = call.get("tool_input") or {}
    home = str(Path.home())
    out: dict[str, None] = {}
    budget = [MAX_TEXT]

    def add(word: str, bases: list[Path], kind: str) -> None:
        word = word.replace("${HOME}", home).replace("$HOME", home)
        word = LINE.sub("", GLUED.sub("", word)).rstrip(".,;")
        if len(word) < 2 or len(out) >= MAX_PATHS or "://" in word or word.startswith(("//", "@")):
            return
        if kind in ("free", "text"):
            quoted = [m.group(1) for m in QUOTED.finditer(word)] if kind == "free" else []
            for piece in [*quoted, *WORD.findall(word)]:
                slashed = "/" in piece or piece.startswith("~")
                if slashed and piece.strip("/.") and not piece.startswith("//"):
                    if nameless(piece):
                        continue
                    absolute = piece.startswith(("/", "~"))
                    for base in bases:
                        path = os.path.normpath(os.path.join(base, os.path.expanduser(piece)))
                        if absolute or piece in quoted or os.path.isfile(path) or piece.rsplit(".", 1)[-1] in FILE_EXTENSIONS:
                            out.setdefault(path, None)
            return
        slashed = "/" in word or word.startswith("~")
        if slashed and not word.strip("/.") or nameless(word):
            return
        expanded = os.path.expanduser(word)
        for base in bases:
            path = os.path.normpath(os.path.join(base, expanded))
            if kind in ("param", "path") or slashed or os.path.isfile(path) or (kind == "folder" and os.path.lexists(path)):
                out.setdefault(path, None)

    def walk(value, key: str, tool: str, depth: int = 0) -> None:
        if depth > 12:
            return
        if isinstance(value, dict):
            joined = tool == "Grep" and isinstance(value.get("glob"), str) and isinstance(value.get("path"), str)
            if joined:
                add(value["path"] + "/" + value["glob"], [start], "param")
            for k, v in value.items():
                if not (joined and k == "glob"):
                    walk(v, k, tool, depth + 1)
        elif isinstance(value, list):
            for v in value:
                walk(v, key, tool, depth + 1)
        elif isinstance(value, str):
            budget[0] -= len(value)
            if budget[0] < 0:
                return
            if key in PATH_FIELDS or (tool == "Glob" and key == "pattern"):
                add(value, [start], "param")
            elif tool == "Bash" and key == "command":
                for text, bases, kind in parameters(value, start):
                    add(text, bases, kind)
            else:
                add(value, [start], "text")

    walk(args, "", str(call.get("tool_name") or ""))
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
    part, parts = 0, 1
    try:
        part = int(sys.argv[sys.argv.index("--part") + 1]) if "--part" in sys.argv else 0
        parts = int(sys.argv[sys.argv.index("--parts") + 1]) if "--parts" in sys.argv else 1
    except (ValueError, IndexError):
        return 0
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
            if part and entry.get("parts") is not True:  # a later part runs only the hooks that deliver in parts
                continue
            script = (top / entry["command"]).resolve()
            if top not in script.parents or not script.is_file():
                context.append(f"{top / MANIFEST}: `{entry['command']}` is not a file of the checkout")
                continue
            try:
                env = {**os.environ, "CLAUDE_PROJECT_DIR": str(top), "FSLA_HOOK_PART": str(part),
                       "FSLA_HOOK_PARTS": str(parts)}
                ran = subprocess.run([sys.executable, str(script)], input=json.dumps(call), capture_output=True,
                                     text=True, timeout=5, cwd=top, env=env)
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
