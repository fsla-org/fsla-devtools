"""THE RULES HOOK, a Claude Code hook every repository wires through its own hook dispatcher: on ANY tool call that
references a path of the repository -- an Edit, a Read, a Grep's `path`, a Bash command's text, an Agent's prompt, any tool's
string fields (`fsla_devtools.hooks.dispatcher.referenced`) -- the full text of every rule and spec whose `applies-to`
matches a referenced path (a referenced directory or glob: whose globs reach under it) is put in the agent's context, once a
session and agent (to a SUBAGENT, a call carrying an `agent_id`, each doc is ONE LINE,
`<kind> <id>: <statement> (<its path>)`, with a header saying the full text is at each path, read where the line is
relevant to the change; a subagent's context is small -- except a doc whose front matter says `subagent: full`, which a
subagent gets whole, in the same slices);
on a compaction (SessionStart, source `compact`) that agent's shown set is cleared, so the next call
that references an in-scope path shows them again. A call that references many paths shows each DISTINCT doc once, naming
the paths it covers (at most NAMED of them), never a block a path.

The hook reads the call from stdin. Its STATE is one file per (session id, agent id) under `STATE` (`FSLA_RULES_STATE`
overrides it): a subagent's calls carry its parent's session id and its own `agent_id`, the main thread's none (`main`
here), so each agent sees each doc once in its own context. A doc is keyed by its id and its content's digest: a doc
edited since it was shown is shown again. A call with no session id is shown everything and records nothing. The hook
never blocks a call: on any failure it says nothing.

Run in N parts (the dispatcher's `--part I --parts N`), the block goes out in slices, the docs ranked most specific first
and, among the docs of one specificity, the pages that state an `order:` first, by it (`ranked`); and the parts END IN
SLICE ORDER: part I returns only once the dispatcher run of part I-1 has ended, or ORDER_WAIT has passed (`part_of`).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import select
import sys
import time
from pathlib import Path

from fsla_devtools.hooks.dispatcher import referenced
from fsla_devtools.rules import Doc, _translate, glob_match, load

#: the paths one doc names in a block that covers several
NAMED = 6
#: the shown sets, one file per (session, agent); one older than KEEP_DAYS is removed by the next write
STATE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "fsla-devtools" / "rules"
KEEP_DAYS = 7
#: a block is delivered in at most FSLA_HOOK_PARTS slices, each under SLICE characters with its header (the harness saves a
#: hook's added context over 10,000 characters to a file and shows 2,000; every hook output is measured on its own)
SLICE = 8000
HEADER = 160
#: room the first slice leaves for the guidance notes the same call's dispatcher part adds, and for the notice of docs left out
GUIDANCE_ROOM = 1400
NOTICE = 3800
#: the piece size of a doc cut to fill the room a slice has left, and the room a slice must have left to take a doc in them
FINE = 2000
#: the room a piece of a doc cut across slices leaves for the line that names the doc, its statement and its place
PIECE_HEADER = 400
#: the text one slice is counted to carry when the slices a block needs are counted (a doc's pieces leave some of each
#: slice empty)
PER_SLICE = 6000
NOTICE_DOCS = 40
#: how long the slices of a call wait in the state folder for the parts that read them
CACHE_SECONDS = 30
#: how long a part with a slice waits, once it holds its slice, for the part before it to end before it prints anyway (the
#: dispatcher gives a hook 5 s, the user's settings give a hook entry 10 s)
ORDER_WAIT = 2.0
#: how often a part looks for the mark of the part before it
ORDER_POLL = 0.002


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


def _prune(folder: Path) -> None:
    cutoff = time.time() - KEEP_DAYS * 86400
    for old in [*folder.glob("*.json"), *folder.glob("*.lock"), *folder.glob("calls/*")]:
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


def largest_block(docs: list[Doc], paths: list[str]) -> tuple[int, str]:
    """The largest block any single file of `paths` can get -- the whole texts of the docs whose patterns match it and the
    block's own header -- and the file that gets it."""
    sized = [([re.compile(_translate(g)) for g in doc.applies_to], len(text_of(doc, None))) for doc in docs]
    best = (0, "")
    for path in paths:
        size = sum(n for patterns, n in sized if any(p.fullmatch(path) for p in patterns))
        if size > best[0]:
            best = (size, path)
    return best[0] + HEADER, best[1]


def parts_for(size: int) -> int:
    """The slices a block of `size` characters is delivered in: as many as carry it, and one more."""
    return -(-size // PER_SLICE) + 1


def specificity(doc: Doc, paths: list[str]) -> int:
    """How closely a doc's globs name the paths it was found for: the most literal leading segments of a glob that matches or
    reaches one, a glob without a wildcard (it names the file) counting most."""
    best = 0
    for glob in doc.applies_to:
        parts = glob.split("/")
        literal = next((i for i, seg in enumerate(parts) if any(c in seg for c in "*?[")), len(parts))
        best = max(best, literal + (50 if literal == len(parts) else 0))
    return best


def ranked(docs: list[Doc], by_doc: dict[str, list[str]]) -> list[Doc]:
    """The order a call's docs are cut into slices: most specific first (`specificity`); among the docs of one specificity
    the pages that state an `order:` first, by it, then those that do not; each tie by kind (rules first), then id."""
    return sorted(docs, key=lambda d: (-specificity(d, by_doc[d.id]), d.order is None, d.order or 0, d.kind != "rule",
                                       d.id))


def text_of(doc: Doc, covers: list[str] | None) -> str:
    """A doc's whole text for the block: its statement, where it covers, its enforcement and guide, its body."""
    out = [f"\n== {doc.kind} {doc.id}: {doc.statement}"]
    if covers:
        out.append(f"(covers {named(covers)})")
    about = [f"enforced by {doc.enforced_by}"] if doc.enforced_by else []
    about += [f"guide {doc.guide}"] if doc.guide else []
    if about:
        out.append("(" + "; ".join(about) + ")")
    out.append(doc.body)
    return "\n".join(out)


def one_line(doc: Doc) -> str:
    """A doc as the one line a subagent gets: the `for` line and the path of the doc's page."""
    return f"\n{doc.kind} {doc.id}: {doc.statement} ({page(doc)})"


def sections(text: str) -> list[str]:
    """A text cut before each heading line outside a code fence."""
    found, current, fenced = [], [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("#") and current:
            found.append("\n".join(current))
            current = []
        current.append(line)
    return [*found, "\n".join(current)]


def chunks(doc: Doc, text: str, limit: int) -> list[str]:
    """A doc's text in pieces of at most `limit` characters: whole where it fits, else cut at its section headings, and a
    section longer than that at its blank lines (outside code fences), then at its lines. The slices of a call reach the agent
    in no fixed order, so every piece stands alone: it opens with the doc's kind, id, statement and its place (`piece 2 of 5`),
    and no piece says it continues or continued."""
    if len(text) <= limit:
        return [text]
    room = limit - PIECE_HEADER
    pieces: list[str] = []
    for section in sections(text):
        if len(section) <= room:
            pieces.append(section)
            continue
        paragraph, fenced = [], False
        for line in section.split("\n"):
            if line.startswith("```"):
                fenced = not fenced
            if len("\n".join([*paragraph, line])) > room and paragraph:
                pieces.append("\n".join(paragraph))
                paragraph = []
            paragraph.append(line)
            if not fenced and not line.strip() and len("\n".join(paragraph)) > room // 2:
                pieces.append("\n".join(paragraph))
                paragraph = []
        pieces.append("\n".join(paragraph))
    out, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > room:
            out.append(current)
            current = ""
        current = f"{current}\n{piece}" if current else piece
    out.append(current)
    head = f"\n== {doc.kind} {doc.id}: {doc.statement}"
    return [f"\n== {doc.kind} {doc.id} (piece {n + 1} of {len(out)}): {doc.statement}"
            + (c[len(head):] if c.startswith(head) else "\n" + c) for n, c in enumerate(out)]


def pack(units: list[tuple[Doc, list[str], list[str]]], capacities: list[int],
         reserve: int) -> tuple[list[list[str]], list[Doc]]:
    """Each doc's pieces placed in order into the slices of `capacities` (the last one's less `reserve`): a doc is placed
    whole or not at all, in one piece where it fits the room left in the slice it reaches, else (for a doc of sections) in
    its smaller pieces, so a slice is filled. The slices' pieces, and the docs that did not fit."""
    room = [*capacities[:-1], capacities[-1] - reserve]
    slices: list[list[str]] = [[]]
    used = [0]
    left = []

    def place(pieces: list[str], index: int, size: int) -> list[tuple[int, str]] | None:
        taken = []
        for piece in pieces:
            while index < len(room) and size and size + len(piece) + 1 > room[index]:
                index, size = index + 1, 0
            if index >= len(room) or len(piece) + 1 > room[index]:
                return None
            taken.append((index, piece))
            size += len(piece) + 1
        return taken

    for doc, whole, fine in units:
        index = len(slices) - 1
        taken = place(whole, index, used[index])
        if (taken is None or taken[0][0] != index and room[index] - used[index] > FINE) and fine != whole:
            taken = place(fine, index, used[index]) or taken
        if taken is None:
            left.append(doc)
            continue
        for index, piece in taken:
            while len(slices) <= index:
                slices.append([])
                used.append(0)
            slices[index].append(piece)
            used[index] += len(piece) + 1
    return slices, left


@contextlib.contextmanager
def locked(store: Path | None):
    """The exclusive lock of a shown set's file (none for a call with no session)."""
    if store is None:
        yield
        return
    store.parent.mkdir(parents=True, exist_ok=True)
    with open(store.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def blocks(call: dict, root: Path, parts: int, part_room: int = SLICE) -> list[str]:
    """The slices a call's block is delivered in, at most `parts`, each under SLICE characters, marking shown (under the
    (session, agent)'s lock) only the docs whose whole text is in them; [] where nothing is to be shown."""
    paths = paths_of(call, root)
    if not paths:
        return []
    docs, _ = load(root)
    by_doc: dict[str, list[str]] = {}
    ordered: dict[str, Doc] = {}
    for path in paths:
        for doc in covering(docs, root, path):
            by_doc.setdefault(doc.id, []).append(path)
            ordered[doc.id] = doc
    found = ranked(list(ordered.values()), by_doc)
    if not found:
        return []
    store = state_file(call)
    with locked(store):
        shown: set[str] = set()
        if store is not None:
            with contextlib.suppress(OSError, ValueError):
                shown = set(json.loads(store.read_text()))
        new = [d for d in found if f"{d.id}@{d.digest}" not in shown]
        if not new:
            return []
        covered = list(dict.fromkeys(p for d in new for p in by_doc[d.id]))
        multi = len(covered) > 1
        title = f"RULES AND SPECS FOR {f'{len(covered)} PATHS ({named(covered)})' if multi else covered[0]}"
        brief = bool(call.get("agent_id"))
        texts = {d.id: one_line(d) if brief and d.subagent != "full" else text_of(d, by_doc[d.id] if multi else None)
                 for d in new}
        units = [(d, chunks(d, texts[d.id], SLICE - HEADER - GUIDANCE_ROOM), chunks(d, texts[d.id], FINE)) for d in new]
        capacities = [SLICE - HEADER - GUIDANCE_ROOM] + [SLICE - HEADER] * (parts - 1)
        placed, left = pack(units, capacities[:parts], 0)
        if left:
            placed, left = pack(units, capacities[:parts], NOTICE)
        delivered = [d for d in new if d not in left]
        if not delivered:
            return []
        count = len(placed)
        out = []
        for n, pieces in enumerate(placed):
            head = (f"{title} (each shown once this session; the change keeps every one; "
                    + ("one line a doc: the full text is at the path in parentheses, read it where the line is relevant to "
                       "your change; " if any(d.subagent != "full" for d in new) and brief else "")
                    + f"part {n + 1} of {count}, parts may arrive in any order):" if n == 0 else
                    f"RULES AND SPECS, part {n + 1} of {count} (parts may arrive in any order):")
            out.append(head + "\n" + "\n".join(pieces))
        if left:
            lines = [f"NOT DELIVERED, too long for {parts} parts (not marked shown: a later call naming their paths shows "
                     "them; read each page): " + "; ".join(f"{d.id} ({page(d)})" for d in left[:NOTICE_DOCS])
                     + (f"; and {len(left) - NOTICE_DOCS} more (`python -m fsla_devtools.rules for PATH` lists them)"
                        if len(left) > NOTICE_DOCS else "")]
            out[-1] += "\n\n" + lines[0]
        if store is not None:
            store.write_text(json.dumps(sorted(shown | {f"{d.id}@{d.digest}" for d in delivered})))
            _prune(store.parent)
        return out


def page(doc: Doc) -> str:
    """Where a doc's page is read from, relative to its repository (a shared rule: in fsla-devtools)."""
    return f"fsla_devtools/rules/{doc.path}" if doc.shared else doc.path


def part_of(call: dict, root: Path, part: int, parts: int, entry: int | None = None) -> str | None:
    """Slice number `part` of `parts` of the block the call gets. The first of the call's parts to run makes the block and
    marks it shown; the others read it from a small file (keyed by the call and the checkout: one call into two checkouts
    runs each one's hook in every part) and the last removes it. With `entry`, the
    process the harness started for this part (the dispatcher's run), the parts END IN SLICE ORDER: a part with a slice
    marks `entry` for the part after it, and returns only once the part before it has ended (`after`) or ORDER_WAIT has
    passed; a part with no slice returns at once."""
    key = hashlib.sha256(json.dumps([str(root.resolve()), call], sort_keys=True).encode()).hexdigest()[:24]
    folder = state_dir() / "calls"
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f"{key}.json"
    with open(folder / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            held = json.loads(cache.read_text()) if time.time() - cache.stat().st_mtime < CACHE_SECONDS else None
        except (OSError, ValueError):
            held = None
        if held is None:
            made = blocks(call, root, parts)
            if not made:
                return None
            held = {"slices": made, "left": parts, "block": os.urandom(6).hex()}
        held["left"] -= 1
        if held["left"] > 0:
            cache.write_text(json.dumps(held))
        else:
            cache.unlink(missing_ok=True)
            folder.joinpath(f"{key}.lock").unlink(missing_ok=True)
    slices = held["slices"]
    if part >= len(slices):
        return None
    if entry is not None:
        marks = folder / f"{key}.{held.get('block', '')}"
        if part + 1 < len(slices):
            mark(Path(f"{marks}.{part}"), entry)
        if part > 0:
            after(Path(f"{marks}.{part - 1}"), entry, time.monotonic() + ORDER_WAIT)
    return slices[part]


def started(pid: int) -> str:
    """A process's start time (Linux's `/proc`), which tells it from a later process given the same id; '' where unknown."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def mark(path: Path, entry: int) -> None:
    """The mark of a part that has its slice: the process whose end the part after it waits for, and its start time."""
    temporary = path.with_name(path.name + f".{os.getpid()}")
    temporary.write_text(f"{entry} {started(entry)}")
    os.replace(temporary, path)


def ended(pid: int, start: str) -> bool:
    """Whether a process has ended: gone, a zombie, or its id now another process's."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return state[0] in ("Z", "X") or bool(start) and state[19] != start
    except (OSError, IndexError):
        return False


def after(previous: Path, entry: int, deadline: float) -> None:
    """Return once the part before has ended -- its mark appears and the process it names (another than `entry`: one
    process running both parts runs them in order) ends -- or at `deadline`, whichever is first. The mark is removed."""
    try:
        while not previous.exists():
            if time.monotonic() >= deadline:
                return
            time.sleep(ORDER_POLL)
        try:
            pid, _, start = previous.read_text().partition(" ")
            pid = int(pid)
        except (OSError, ValueError):
            return
        if pid == entry:
            return
        try:
            handle = os.pidfd_open(pid)
        except ProcessLookupError:
            return
        except (AttributeError, OSError):
            handle = None
        if handle is None:  # no pidfd: look every ORDER_POLL
            while not ended(pid, start) and time.monotonic() < deadline:
                time.sleep(ORDER_POLL)
            return
        try:
            if not ended(pid, start):
                select.select([handle], [], [], max(0.0, deadline - time.monotonic()))
        finally:
            os.close(handle)
    finally:
        previous.unlink(missing_ok=True)


def edit(call: dict, root: Path) -> str | None:
    """The context a call gets from this part (`FSLA_HOOK_PART` of `FSLA_HOOK_PARTS`, default the one of one): its slice of
    the docs applying to the paths it references, not yet shown to its (session, agent)."""
    parts = max(1, int(os.environ.get("FSLA_HOOK_PARTS") or 1))
    part = int(os.environ.get("FSLA_HOOK_PART") or 0)
    if not paths_of(call, root):
        return None
    #: run in parts, the hook is the child of the dispatcher's run the harness started for this part: that run's end is
    #: what the harness sees, so it is the one the next part waits for
    return part_of(call, root, part, parts, os.getppid() if parts > 1 else None)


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
            if stdin is None and int(os.environ.get("FSLA_HOOK_PARTS") or 1) > 1:
                #: a part's process ends as soon as it has printed: the parts end in a chain, and the interpreter's
                #: teardown (some 9 ms) would lengthen every link of it
                sys.stdout.flush()
                os._exit(0)
    except Exception:  # a hook never blocks a call
        return 0
    return 0
