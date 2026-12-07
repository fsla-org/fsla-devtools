"""The guidance hooks' edit-time notes, every repository's. Two keys, each advisory context and never a refusal:

- ITS TEXT TRIGGERS (a repository's data file, `bazel/checker_guidance.json` in fsla): when an edit's new text lands in a
  kernel source (`csrc/**/*.cu*`), inject the lines of the file whose `triggers` -- regexes over source -- that text matches,
  each the rule of warpline's checker (the entry's key) and the repository's `guidance` for it: the atom or practice, the
  standards anchor, the record of its evidence. A malformed table or an unreadable file injects nothing. The new text is an
  Edit's `new_string`, a MultiEdit's every `new_string` and a Write's `content`.
- ITS PATH: when a Write creates a file under a repository's `tools/`, `bazel/` or `measure/`, inject the ownership rule in
  three lines -- does this already exist in warpline or fsla-devtools? -- and the rule page's path
  (`docs/rules/structure/ownership.md`, fsla-devtools').

Fired by the repo's dispatcher; the repository's `.claude/hooks/guidance.py` runs `main` from the fsla-devtools commit it
pins."""
import fnmatch
import json
import re
import sys
from pathlib import Path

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


def new_text(args: dict) -> str:
    """What the call writes: an Edit's `new_string`, a MultiEdit's `new_string`s, a Write's `content`."""
    parts = [args.get("new_string"), args.get("content"), *(e.get("new_string") for e in args.get("edits") or [])]
    return "\n".join(p for p in parts if isinstance(p, str))


def relative(path: str, root: Path) -> str | None:
    """`path` relative to the checkout `root`, or None for a path outside it."""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def kernel_source(path: str, root: Path) -> bool:
    """Whether `path` is a kernel source of the checkout `root` (`fnmatch`'s `*` crosses directories, so `**` is one `*`)."""
    found = relative(path, root)
    return found is not None and any(fnmatch.fnmatchcase(found, pattern) for pattern in KERNEL_SOURCES)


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
    """The note of the text key: the table's lines the edit's new text fires, for an edit of a kernel source; else empty."""
    args = call.get("tool_input") or {}
    path = str(args.get("file_path") or "")
    if not path or not kernel_source(path, root):
        return ""
    lines = fired(json.loads((root / table).read_text())["checker"], new_text(args))
    return (f"This edit adds kernel code the checker holds to rules; fsla's guidance ({table}):\n" + "\n".join(lines)
            if lines else "")


def path_note(call: dict, root: Path) -> str:
    """The note of the path key: the ownership rule, for a Write that creates a file under `tools/`, `bazel/` or `measure/`."""
    args = call.get("tool_input") or {}
    path = str(args.get("file_path") or "")
    found = relative(path, root) if path else None
    if call.get("tool_name") != "Write" or found is None or found.split("/")[0] not in OWNED_DIRECTORIES:
        return ""
    if Path(path).exists():
        return ""
    return OWNERSHIP_NOTE.format(path=found)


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
    if context:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": context}}))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path.cwd()))
