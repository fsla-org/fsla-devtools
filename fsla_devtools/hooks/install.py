"""THE ACTION-HOOK DISPATCHER'S INSTALL: the user-level script (`dispatcher.py`, one copy, fsla-devtools') that fires the
touched checkout's own `.claude/action-hooks.json` from a session started anywhere -- installed as the user's
`~/.claude/hooks/repo_hooks.py`, its PreToolUse entry in the user's settings, and the roots it may run code under. A
repository's machine setup calls `install(roots)` and `state(checkout)`; the roots are the repository's own declaration (its
dev config).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

SOURCE = Path(__file__).with_name("dispatcher.py")
#: the dispatcher runs PARTS times a call (`--part I --parts N`): Claude Code saves a hook's added context over 10,000
#: characters to a file and shows a preview, each hook output measured on its own, so the rules block goes out in N slices,
#: one a run. N is derived from the docs (`fsla_devtools.rules.hook.parts_for`), never typed.
COMMAND = 'python3 "$HOME/.claude/hooks/repo_hooks.py"'


def entry(parts: int) -> dict:
    """The user's PreToolUse entry that runs the dispatcher `parts` times."""
    return {"matcher": "", "hooks": [{"type": "command", "command": f"{COMMAND} --part {i} --parts {parts}", "timeout": 10}
                                     for i in range(parts)]}


ROOTS = "repo_hooks_roots.json"


def wiring(settings: dict) -> list[str]:
    """The dispatcher's commands in a settings file's PreToolUse entries, in order."""
    return [hook.get("command", "") for group in settings.get("hooks", {}).get("PreToolUse", [])
            for hook in group.get("hooks", []) if "repo_hooks.py" in hook.get("command", "")]


def installed_parts(settings: dict) -> int:
    """The N the user's settings run the dispatcher in (0: not wired, or wired some other way)."""
    commands = wiring(settings)
    n = len(commands)
    return n if n and commands == [h["command"] for h in entry(n)["hooks"]] else 0


def state(checkout: Path, home: Path | None = None) -> tuple[bool, bool, bool]:
    """(the user's dispatcher is this one, the user's settings run it, a listed root holds `checkout`)."""
    home = home or Path.home() / ".claude"
    installed = home / "hooks" / "repo_hooks.py"
    try:
        settings = json.loads((home / "settings.json").read_text())
    except (OSError, ValueError):
        settings = {}
    wired = installed_parts(settings) > 0
    try:
        roots = [Path(r).resolve() for r in json.loads((home / ROOTS).read_text())]
    except (OSError, ValueError, TypeError):
        roots = []
    rooted = any(r == checkout or r in checkout.parents for r in roots)
    return installed.is_file() and installed.read_bytes() == SOURCE.read_bytes(), wired, rooted


def install(roots: list[str], parts: int, home: Path | None = None) -> None:
    """The dispatcher installed where it differs, its hook entry added where it is absent and the roots file rewritten from
    `roots` where it differs (the file is derived; the repository's dev config is the one place to edit), its entry run `parts`
    times (the slices the rules blocks need) in place of an earlier wiring, on a machine where Claude Code keeps a user
    configuration (`~/.claude`); every other user setting is kept, and a settings file that does not parse is refused, never
    rewritten."""
    home = home or Path.home() / ".claude"
    if not home.is_dir():
        print("action-hook dispatcher: no Claude Code configuration here, nothing to install")
        return
    path = home / "settings.json"
    try:
        settings = json.loads(path.read_text()) if path.is_file() else {}
    except ValueError as ex:
        raise SystemExit(f"{path} does not parse ({ex}); fix it, then rerun init") from ex
    current, _, _ = state(Path("/"), home)
    wired = installed_parts(settings) == parts
    if not current:
        (home / "hooks").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE, home / "hooks" / "repo_hooks.py")
        print(f"action-hook dispatcher: installed {home / 'hooks' / 'repo_hooks.py'}")
    if not wired:
        groups = settings.setdefault("hooks", {}).setdefault("PreToolUse", [])
        for group in groups:  # the earlier wiring (one run a call) goes: the entries below replace it
            group["hooks"] = [h for h in group.get("hooks", []) if "repo_hooks.py" not in h.get("command", "")]
        groups[:] = [g for g in groups if g.get("hooks")]
        groups.append(entry(parts))
        path.write_text(json.dumps(settings, indent=2) + "\n")
        print(f"action-hook dispatcher: wired into {path}")
    listed = home / ROOTS
    text = json.dumps(roots, indent=1) + "\n"
    if not listed.is_file() or listed.read_text() != text:
        listed.write_text(text)
        print(f"action-hook dispatcher: wrote {listed} from workspace.hook_roots ({len(roots)} roots)")
