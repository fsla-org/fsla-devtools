"""The guidance hooks' edit-time notes, every repository's. Two keys, each advisory context and never a refusal:

- ITS TEXT TRIGGERS (a repository's data file, `bazel/checker_guidance.json` in fsla): when ANY tool call references a kernel
  source (`csrc/**/*.cu*`; a referenced directory that holds some counts) -- by a path field of its input or an argument of the
  command line (`fsla_devtools.hooks.dispatcher.referenced`; the body of a script is no reference) -- inject the lines of the
  file whose `triggers` -- regexes over source -- the call's text matches, each
  the rule of warpline's checker (the entry's key) and the repository's `guidance` for it: the atom or practice, the standards
  anchor, the record of its evidence. A malformed table or an unreadable file injects nothing. The text is an Edit's
  `new_string`, a MultiEdit's every `new_string` and a Write's `content`; for any other call, every string of its input (a
  Bash command's whole text, heredoc bodies included: they decide which lines fire, never whether the call is read).
- ITS PATH: when a Write, or a Bash command (`>`, `>>`, `tee`, `touch`, `cp`, `mv`, `install`, a Python `open(path, "w")` or
  `.write_text`), creates a file under a repository's `tools/`, `bazel/` or `measure/`, inject the ownership rule in
  three lines -- does this already exist in warpline or fsla-devtools? -- and the rule page's path
  (`docs/rules/structure/ownership.md`, fsla-devtools'). For a command it is best effort and over-matching: a named
  destination that does not exist counts.

Fired by the repo's dispatcher; the repository's `.claude/hooks/guidance.py` runs `main` from the fsla-devtools commit it
pins."""
import fnmatch
import json
import os
import re
import sys
from pathlib import Path

from fsla_devtools.hooks import shell
from fsla_devtools.hooks.dispatcher import command_places, referenced, strings

#: the repository's kernel sources, by path
KERNEL_SOURCES = ("csrc/*.cu", "csrc/*.cuh")
#: the directories a repository's own tools live in: a new file under one is held to the ownership rule
OWNED_DIRECTORIES = ("tools", "bazel", "measure")
OWNERSHIP_NOTE = (
    "A new file under tools/, bazel/ or measure/ ({path}): a job lives in the repository that owns it, once, derived where it "
    "can be and on one path.\n"
    "Does this already exist in warpline (it reads or judges compiled code or a profile) or in fsla-devtools (the build "
    "graph's machinery: hooks, lints, worktrees, the results store)? Extend it there; where the owner lacks it, build it "
    "there.\n"
    "The rule: docs/rules/structure/ownership.md in fsla-devtools."
)


#: the tools whose input is an edit: its text is the edit's new text, not the whole input
EDITS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
#: where a command or a script writes: a redirect, a Python `open(path, "w")` or `.write_text(...)`
REDIRECT = re.compile(r"(?<![<&\d])>>?\s*([^\s;&|<>()]+)")
PY_OPEN = re.compile(r"""open\(\s*["']([^"'\n]+)["']\s*,\s*["'][wax]""")
PY_WRITE = re.compile(r"""["']([^"'\n]+)["']\s*\)\s*\.write_(?:text|bytes)""")
#: a command's destination: the last word of these, every word of those
LAST = ("cp", "mv", "install", "ln", "rsync")
EVERY = ("tee", "touch")
#: the paths a note names
NAMED = 5
#: the characters of added context the guidance notes may take of a call's first slice (the rest is the rules block's: see
#: `fsla_devtools.rules.hook.GUIDANCE_ROOM`)
ROOM = 1400


def new_text(args: dict) -> str:
    """What the call writes: an Edit's `new_string`, a MultiEdit's `new_string`s, a Write's `content`."""
    parts = [args.get("new_string"), args.get("content"), *(e.get("new_string") for e in args.get("edits") or [])]
    return "\n".join(p for p in parts if isinstance(p, str))


def call_text(call: dict) -> str:
    """The text a call brings: an edit's new text, else every string of its input."""
    args = call.get("tool_input") or {}
    if call.get("tool_name") in EDITS:
        return new_text(args)
    return "\n".join(strings(args))


def relative(path: str, root: Path) -> str | None:
    """`path` relative to the checkout `root`, or None for a path outside it."""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def kernel_source(path: str, root: Path) -> bool:
    """Whether `path` is a kernel source of the checkout `root` (`fnmatch`'s `*` crosses directories, so `**` is one `*`), or
    a directory that holds some."""
    found = relative(path, root)
    if found is None:
        return False
    if any(fnmatch.fnmatchcase(found, pattern) for pattern in KERNEL_SOURCES):
        return True
    below = found.split("/")
    wild = next((i for i, seg in enumerate(below) if any(c in seg for c in "*?[")), None)
    if wild is None and not Path(path).is_dir():
        return False
    below = below[:wild] if wild is not None else below
    for pattern in KERNEL_SOURCES:
        literal = pattern.split("/")[: next(i for i, seg in enumerate(pattern.split("/")) if "*" in seg or "?" in seg)]
        if literal[: len(below)] == below[: len(literal)]:
            return True
    return False


def fired(entries: dict, text: str) -> list[str]:
    """The guidance lines of the entries one of whose triggers matches `text`, in the section's order; an entry names the rows
    it serves."""
    lines = []
    for rule, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        for trigger in entry.get("triggers") or []:
            try:
                hit = re.search(trigger, text, re.M)
            except re.error:
                continue
            if hit:
                served = f" ({', '.join(entry.get('rules') or [])})" if entry.get("rules") else ""
                lines.append(f"- {rule}{served}: {entry['guidance']}")
                break
    return lines


def text_note(call: dict, root: Path, table: str) -> str:
    """The note of the text key: the table's lines the call's text fires, for a call that references a kernel source; else
    empty."""
    if not any(kernel_source(str(path), root) for path in referenced(call)):
        return ""
    lines = fired(json.loads((root / table).read_text())["checker"], call_text(call))
    return (f"This call touches kernel code the checker holds to rules; fsla's guidance ({table}):\n" + "\n".join(lines)
            if lines else "")


def created(call: dict) -> list[Path]:
    """The files a call creates or may create: a Write's `file_path`, and for a Bash command each redirect, `tee` / `touch` /
    `cp` / `mv` destination and Python write named in its text, relative to each directory the command works in."""
    args = call.get("tool_input") or {}
    if call.get("tool_name") == "Write":
        return [Path(args["file_path"])] if args.get("file_path") else []
    command = args.get("command")
    if call.get("tool_name") != "Bash" or not isinstance(command, str):
        return []
    start, out = Path(call.get("cwd") or "."), []
    for part, bases in command_places(command, start):
        names = [m.group(1) for m in [*REDIRECT.finditer(part), *PY_OPEN.finditer(part), *PY_WRITE.finditer(part)]]
        for words in shell.commands(part):
            args_ = [w for w in words[1:] if not w.startswith("-") or w.startswith(">")]
            if shell.base(words[0]) in EVERY:
                names += args_
            elif shell.base(words[0]) in LAST and args_:
                names.append(args_[-1])
        out += [base / os.path.expanduser(n.strip("'\"")) for n in names if n for base in bases]
    return out


def path_note(call: dict, root: Path) -> str:
    """The note of the path key: the ownership rule, for a call that creates a file under `tools/`, `bazel/` or `measure/`."""
    new = []
    for path in created(call):
        found = relative(str(path), root)
        if found is not None and found.split("/")[0] in OWNED_DIRECTORIES and not path.exists() and found not in new:
            new.append(found)
    if not new:
        return ""
    return OWNERSHIP_NOTE.format(path=", ".join(new[:NAMED]) + (f", and {len(new) - NAMED} more" if len(new) > NAMED else ""))


def main(root: Path, table: str | None = None) -> int:
    """The hook of the checkout `root`: the note of its table's text triggers (`table`, a path from the root; none for a
    repository with no table) and the note of the path key."""
    try:
        call = json.loads(sys.stdin.read())
    except Exception:
        return 0
    keys = ([lambda: text_note(call, root, table)] if table else []) + [lambda: path_note(call, root)]
    notes = []
    for key in keys:
        try:
            notes.append(key())
        except Exception:
            continue
    context = "\n\n".join(note for note in notes if note)
    if len(context) > ROOM:  # the call's one slice of added context carries the rules block too: whole lines, then a count
        lines = context.split("\n")
        while len("\n".join(lines)) > ROOM - 120:
            lines.pop()
        context = "\n".join(lines) + f"\n(more guidance lines were cut: {table or 'the repository'}'s table holds them all)"
    if context:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": context}}))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path.cwd()))
