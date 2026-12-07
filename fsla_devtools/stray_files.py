"""THE STRAY-FILE CHECK, every FSLA repository's gate (`bazel/defs.bzl`'s `stray_files_test`): every tracked file belongs
to a Bazel target or to a listed exemption, and a file that does neither is stray.

    python -m fsla_devtools.stray_files --exempt JSON      # JSON: {path pattern: why the file needs no target}

A file BELONGS TO A TARGET when the package that holds it (the nearest directory at or above it with a BUILD.bazel)
names it: a string literal of one of the build files (the package's BUILD.bazel, and every `.bzl` or BUILD.bazel of the
tree, whose macros state the globs a package's targets read) that is the file's package-relative path, its label
(`:name`, `//pkg:name`) or its path from the root, or a `glob` pattern (`*` within a directory, `**` across them) that
matches its package-relative path or its path from the root (a directory a literal names holds its files). A glob's
`exclude` is not read: a file a glob matches is named. A build file is its own target's. This reads the build files'
text, never a query: a file named in a string that is no target's input passes, and a file a rule reads by a path
assembled at analysis time is exempted with its reason.

An EXEMPTION is a path pattern (`*` within a directory, `**` across them) with its reason, the repository's declaration:
the root's configuration files, the licenses, the READMEs and docs, and the generated or recorded files the tree keeps by
design. An exemption without a reason, and one that matches no tracked file, is a finding of its own: the list holds
nothing stale. A PLACEHOLDER (a `.gitkeep` or `.keep`, whose only work is to hold an empty directory) is stray however a
glob names it. The check is hard: a stray file, a placeholder or a stale exemption exits 1, and no baseline holds any.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_COMMENT = re.compile(r"#[^\n]*")
_EXCLUDE = re.compile(r"exclude\s*=\s*\[[^\]]*\]")
_STRING = re.compile(r"\"((?:\\.|[^\"\\\n])*)\"|'((?:\\.|[^'\\\n])*)'")
PLACEHOLDERS = (".gitkeep", ".keep")


def pattern(glob: str) -> re.Pattern[str]:
    """`glob` as a regular expression: `*` within a directory, `**/` any directories, `**` anything."""
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif glob.startswith("**", i):
            out += ".*"
            i += 2
        elif glob[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(glob[i])
            i += 1
    return re.compile(out)


def is_build_file(path: str) -> bool:
    name = os.path.basename(path)
    return name in ("BUILD", "BUILD.bazel", "WORKSPACE", "MODULE.bazel") or name.endswith(".bzl")


def literals(text: str) -> list[str]:
    """The string literals of a build file's text, less its comments and each `exclude = [...]` (which names what a glob
    leaves out)."""
    kept = _EXCLUDE.sub("", _COMMENT.sub("", text))
    return [a or b for a, b in _STRING.findall(kept)]


def packages(files: list[str]) -> set[str]:
    return {os.path.dirname(f) for f in files if os.path.basename(f) in ("BUILD", "BUILD.bazel")}


def package_of(path: str, held: set[str]) -> str:
    d = os.path.dirname(path)
    while d and d not in held:
        d = os.path.dirname(d)
    return d


def _ancestors(path: str) -> list[str]:
    out, d = [], os.path.dirname(path)
    while d:
        out.append(d)
        d = os.path.dirname(d)
    return out


def strays(files: list[str], texts: dict[str, str], exempt: dict[str, str]) -> tuple[list[str], list[str]]:
    """`(the stray files, the exemption patterns that match no file)`."""
    held = packages(files)
    names = {lit for f in files if is_build_file(f) for lit in literals(texts.get(f, "")) if "*" not in lit}
    globs = [pattern(lit) for f in files if is_build_file(f) for lit in literals(texts.get(f, "")) if "*" in lit]
    exempt_rx = {glob: pattern(glob) for glob in exempt}
    used: set[str] = set()
    stray = []
    for f in sorted(files):
        if is_build_file(f):
            continue
        hit = [glob for glob, rx in exempt_rx.items() if rx.fullmatch(f)]
        used.update(hit)
        if hit:
            continue
        package = package_of(f, held)
        rel = f[len(package) + 1:] if package else f
        candidates = {f, rel, f":{rel}", f"//{package}:{rel}", f"//{f}"}
        parents = {d for d in (os.path.dirname(f), *_ancestors(f)) if "/" in d}
        if names & (candidates | parents) or any(rx.fullmatch(rel) or rx.fullmatch(f) for rx in globs):
            continue
        stray.append(f)
    unused = sorted(glob for glob in exempt if glob not in used)
    return stray, unused


def placeholders(files: list[str]) -> list[str]:
    """The tracked placeholder files (`PLACEHOLDERS`): a directory exists because it holds something."""
    return [f for f in sorted(files) if os.path.basename(f) in PLACEHOLDERS]


def tracked(root: Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True, text=True)
    return [f for f in out.stdout.split("\0") if f and (root / f).is_file()]


def check(root: Path, exempt: dict[str, str]) -> list[str]:
    """Every refusal of the repository at `root` under `exempt`, one line each."""
    files = tracked(root)
    texts = {f: (root / f).read_text(errors="replace") for f in files if is_build_file(f)}
    stray, unused = strays(files, texts, exempt)
    refusals = [f"{f}: a tracked file no Bazel target names and no exemption lists" for f in stray]
    refusals += [f"{f}: a placeholder file keeps an empty directory: a directory exists because it holds something"
                 for f in placeholders(files)]
    refusals += [f"exemption `{glob}`: matches no tracked file" for glob in unused]
    refusals += [f"exemption `{glob}`: names no reason" for glob, why in sorted(exempt.items()) if not why.strip()]
    return refusals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exempt", required=True, help="JSON: {path pattern: why the file needs no target}")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    exempt = json.loads(args.exempt)
    refusals = check(args.root, exempt)
    for refusal in refusals:
        print(f"STRAY FILES REFUSED: {refusal}")
    if not refusals:
        print(f"stray_files: {len(tracked(args.root))} tracked file(s), every one named by a target or an exemption")
    return 1 if refusals else 0


if __name__ == "__main__":
    sys.exit(main())
