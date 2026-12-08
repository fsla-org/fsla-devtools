"""THE RULES HOOK, a Claude Code hook every repository wires through its own hook dispatcher: on ANY tool call that
references a path of the repository -- an Edit, a Read, a Grep's `path`, a Bash command's text, an Agent's prompt, any tool's
string fields (`fsla_devtools.hooks.dispatcher.referenced`) -- the full text of every rule and spec whose `applies-to`
matches a referenced path (a referenced directory or glob: whose globs reach under it) is put in the agent's context, once a
session and agent; on a compaction (SessionStart, source `compact`) that agent's shown set is cleared, so the next call
that references an in-scope path shows them again. A call that references many paths shows each DISTINCT doc once, naming
the paths it covers (at most NAMED of them), never a block a path.

The hook reads the call from stdin. Its STATE is one file per (session id, agent id) under `STATE` (`FSLA_RULES_STATE`
overrides it): a subagent's calls carry its parent's session id and its own `agent_id`, the main thread's none (`main`
here), so each agent sees each doc once in its own context. A doc is keyed by its id and its content's digest: a doc
edited since it was shown is shown again. A call with no session id is shown everything and records nothing. The hook
never blocks a call: on any failure it says nothing.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path

from fsla_devtools.hooks.dispatcher import referenced
from fsla_devtools.rules import Doc, glob_match, load

#: the paths one doc names in a block that covers several
NAMED = 6
#: the shown sets, one file per (session, agent); one older than KEEP_DAYS is removed by the next write
STATE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "fsla-devtools" / "rules"
KEEP_DAYS = 7


def state_dir() -> Path:
    return Path(os.environ["FSLA_RULES_STATE"]) if os.environ.get("FSLA_RULES_STATE") else STATE


def state_file(call: dict) -> Path | None:
    """The shown set's file of the call's (session, agent), or None for a call that names no session."""
    session = re.sub(r"[^A-Za-z0-9_-]", "", str(call.get("session_id") or ""))
    if not session:
        return None
    agent = re.sub(r"[^A-Za-z0-9_-]", "", str(call.get("agent_id") or "")) or "main"
    return state_dir() / f"{session}--{agent}.json"


def named(paths: list[str]) -> str:
    """At most NAMED paths of a list, then the count of the rest."""
    return ", ".join(paths[:NAMED]) + (f", and {len(paths) - NAMED} more" if len(paths) > NAMED else "")


def render(path: str | list[str], docs: list[Doc], covers: dict[str, list[str]] | None = None) -> str:
    """The context for a call referencing `path` (or several paths): each doc's statement, its enforcement and guide, and
    its body; for several paths, each doc once and the paths it covers (`covers`, by doc id)."""
    many = isinstance(path, list)
    where = f"{len(path)} PATHS ({named(path)})" if many else path
    out = [f"RULES AND SPECS FOR {where} (each shown once this session; the change keeps every one):"]
    for doc in docs:
        out.append(f"\n== {doc.kind} {doc.id}: {doc.statement}")
        if many and covers:
            out.append(f"(covers {named(covers[doc.id])})")
        about = [f"enforced by {doc.enforced_by}"] if doc.enforced_by else []
        about += [f"guide {doc.guide}"] if doc.guide else []
        if about:
            out.append("(" + "; ".join(about) + ")")
        out.append(doc.body)
    return "\n".join(out)


def _prune(folder: Path) -> None:
    cutoff = time.time() - KEEP_DAYS * 86400
    for old in [*folder.glob("*.json"), *folder.glob("*.lock")]:
        with contextlib.suppress(OSError):
            if old.stat().st_mtime < cutoff:
                old.unlink()


def reaches(glob: str, directory: tuple[str, ...]) -> bool:
    """Whether a glob may match a file under `directory` (segments from the root): its leading segments agree with the
    directory's, up to a `**`."""
    parts = glob.split("/")
    for i, segment in enumerate(directory):
        if i >= len(parts):
            return False
        if parts[i] == "**":
            return True
        if not glob_match(parts[i], segment):
            return False
    return True


def covering(docs: list[Doc], root: Path, path: str) -> list[Doc]:
    """The docs a referenced path of the repository falls under: those matching it, and for a directory or a glob those
    that may match a file under it."""
    segments = tuple(path.split("/"))
    wild = next((i for i, s in enumerate(segments) if any(c in s for c in "*?[")), None)
    if wild is not None:
        return [d for d in docs if any(reaches(g, segments[:wild]) for g in d.applies_to)]
    if (root / path).is_dir():
        return [d for d in docs if any(reaches(g, segments) for g in d.applies_to)]
    return [d for d in docs if d.applies(path)]


def paths_of(call: dict, root: Path) -> list[str]:
    """The call's referenced paths inside the repository at `root`, from its root, each once."""
    found = {}
    for place in referenced(call):
        for candidate, top in ((Path(os.path.realpath(place)), root.resolve()), (place, root)):
            try:
                rel = candidate.relative_to(top).as_posix()
            except ValueError:
                continue
            if rel != ".":
                found.setdefault(rel, None)
            break
    return list(found)


def edit(call: dict, root: Path) -> str | None:
    """The context a call gets: the docs applying to the paths it references, not yet shown to its (session, agent)."""
    paths = paths_of(call, root)
    if not paths:
        return None
    docs, _ = load(root)
    by_doc: dict[str, list[str]] = {}
    ordered: dict[str, Doc] = {}
    for path in paths:
        for doc in covering(docs, root, path):
            by_doc.setdefault(doc.id, []).append(path)
            ordered[doc.id] = doc
    found = sorted(ordered.values(), key=lambda d: (d.kind != "rule", d.id))
    if not found:
        return None
    store = state_file(call)
    new = found
    if store is not None:
        store.parent.mkdir(parents=True, exist_ok=True)
        with open(store.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                shown = set(json.loads(store.read_text()))
            except (OSError, ValueError):
                shown = set()
            new = [d for d in found if f"{d.id}@{d.digest}" not in shown]
            if not new:
                return None
            store.write_text(json.dumps(sorted(shown | {f"{d.id}@{d.digest}" for d in new})))
        _prune(store.parent)
    covered = list(dict.fromkeys(p for d in new for p in by_doc[d.id]))
    if len(covered) == 1:
        return render(covered[0], new)
    return render(covered, new, by_doc)


def reset(call: dict) -> None:
    """A compaction: the (session, agent)'s shown set goes, so its next in-scope edit shows each doc again."""
    store = state_file(call)
    if store is not None:
        store.unlink(missing_ok=True)


def main(root: Path, stdin=None) -> int:
    try:
        call = json.loads((stdin or sys.stdin).read())
        event = call.get("hook_event_name") or "PreToolUse"
        if event == "SessionStart":
            if call.get("source") == "compact":
                reset(call)
            return 0
        context = edit(call, root)
        if context:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}))
    except Exception:  # a hook never blocks a call
        return 0
    return 0
