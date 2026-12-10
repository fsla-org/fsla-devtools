"""THE DEVICE TAGS CHECK, every FSLA repository's (`repo_checks`' `device_tags`, run as `bazel run //:checks.device_tags`): a
target a pattern builds never reaches a device. A target that has a device-routed target among its dependencies (one
`target_compatible_with` a need set: a device test, a device session, a device instrument, a comparison's batch)
is `manual`, or a test tagged `gpu`, so a run that selects by tag and a plain `//...` start no rented box through it
(docs/guides/gate.md#the-tags).

    python -m fsla_devtools.device_tags --expression QUERY [--allow JSON] [--found FILE]

Run from the repository's root through `bazel run`, which holds no Bazel server: it asks `bazel query` for the QUERY the macro
passes (`device_tags_expression` over `//...`, bazel/private/macro/device_tags.bzl), or reads the labels of `--found FILE`
(a `genquery`'s output: the fixtures' tests). The query is on the unconfigured graph, so a platform that serves no device
hides no target from it, and an analysis of the graph is all that runs: no action, no device. It leaves out the hermetic
checks (they read their targets' definitions and run none) and what reaches a device only through a `genquery`'s scope (a
scope is no build dependency). An exception is an `--allow` entry with its reason, keyed by the target's label.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def found(expression: str) -> list[str]:
    """The labels `expression` finds in this checkout, by `bazel query`."""
    run = subprocess.run(["bazel", "query", "--noshow_progress", "--output=label", expression], capture_output=True, text=True)
    if run.returncode:
        raise SystemExit(f"DEVICE TAGS REFUSED: the query failed ({run.returncode}):\n{run.stderr[-2000:]}")
    return [line.strip() for line in run.stdout.splitlines() if line.startswith(("//", "@"))]


def findings(found: list[str], allow: dict[str, str]) -> list[str]:
    """What the check refuses: a target found and not allowed, a stale allowance, an allowance with no reason."""
    out = []
    for label in sorted(set(found) - set(allow)):
        out.append(f"DEVICE TAGS REFUSED: `{label}` is neither `manual` nor tagged `gpu` and has a device-routed target in "
                   "its dependencies, so a pattern or a tag filter builds it on a device: tag it `gpu` (a device test) or "
                   "`manual` "
                   f"(with its reason tag, a test), or allow `{label}` with why")
    for label in sorted(set(allow) - set(found)):
        out.append(f"DEVICE TAGS REFUSED: the allowlist names `{label}`, which the check does not find: drop it")
    for label, why in sorted(allow.items()):
        if not str(why).strip():
            out.append(f"DEVICE TAGS REFUSED: the allowlist's `{label}` gives no reason")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expression", help="the query of the targets refused")
    ap.add_argument("--found", help="a file of the labels the query found, one a line, in place of asking Bazel")
    ap.add_argument("--allow", default="{}", help="the targets the repository keeps: a JSON object, label -> why")
    args = ap.parse_args(argv)
    if args.found:
        labels = [line.strip() for line in Path(args.found).read_text().splitlines() if line.strip()]
    elif args.expression:
        labels = found(args.expression)
    else:
        ap.error("name the query (--expression) or its output (--found)")
    lines = findings(labels, json.loads(args.allow))
    for line in lines:
        print(line)
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
