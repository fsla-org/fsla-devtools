"""Plans and exact selections for a series of Bazel stores. Membership never enters an action or a sample key."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .store import _RUN, FORMAT, key, label_path

SCHEMA = "results-collection/v1"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _unique(pairs):
    data = {}
    for name, value in pairs:
        if name in data:
            raise ValueError(f"duplicate collection field {name!r}")
        data[name] = value
    return data


def read(path: Path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _run(value):
    if not isinstance(value, str) or not _RUN.fullmatch(value):
        raise ValueError(f"invalid sample run {value!r}")
    return value


def validate(plan):
    """A selector states its requested semantics, owner revisions and optional output schema."""
    if (not isinstance(plan, dict) or set(plan) != {"schema", "id", "items"} or plan["schema"] != SCHEMA
            or not isinstance(plan["id"], str) or not _NAME.fullmatch(plan["id"])
            or not isinstance(plan["items"], dict) or not plan["items"]):
        raise ValueError("expected a named, nonempty results-collection/v1")
    for name, item in plan["items"].items():
        required = {"label", "pins", "semantics"}
        if (not name or not isinstance(item, dict) or not required <= item.keys()
                or item.keys() - required - {"run", "key", "output", "failure"}
                or not isinstance(item["label"], str)):
            raise ValueError(f"{name}: invalid collection entry")
        label_path(item["label"])
        pins, match = item["pins"], item["semantics"]
        if (not isinstance(pins, dict) or not pins or any(not k or not isinstance(v, str)
                or not re.fullmatch("[a-f0-9]{40}", v) for k, v in pins.items())
                or not isinstance(match, dict) or not match or not isinstance(item.get("output", {}), dict)):
            raise ValueError(f"{name}: expected owner commit pins and a semantics selector")
        if "run" in item:
            _run(item["run"])
            if not isinstance(item.get("key"), str) or not re.fullmatch("[a-f0-9]{24}", item["key"]):
                raise ValueError(f"{name}: pin a run together with its semantics key")
        elif "key" in item:
            raise ValueError(f"{name}: missing run")
        if "failure" in item and ("run" in item or not isinstance(item["failure"], str) or not item["failure"].strip()):
            raise ValueError(f"{name}: expected an explicit build refusal without a sample")


def receipt_runs(receipts):
    """Only explicit receipt candidates. A cache hit and repeated receipt both name the same stored run."""
    result = {}
    for rows in receipts:
        if not isinstance(rows, list):
            raise ValueError("expected a .stored.json receipt array")
        for row in rows:
            if not isinstance(row, dict) or type(row.get("stored")) is not bool or not isinstance(row.get("label"), str):
                raise ValueError("malformed store receipt")
            label_path(row["label"])
            runs = row.get("matches", [row.get("run")])
            if not isinstance(runs, list) or not runs or ("matches" in row and row["stored"]):
                raise ValueError("invalid stored run references")
            result.setdefault(row["label"], set()).update(_run(r) for r in runs)
    return result


def _matches(value, selector):
    if isinstance(selector, dict):
        return isinstance(value, dict) and all(k in value and _matches(value[k], v) for k, v in selector.items())
    return type(value) is type(selector) and value == selector


def _candidate(root, item, run):
    """Check the store itself even on a cache hit. Never infer success from receipt text or the file name."""
    label = item["label"]
    base = root / label_path(label)
    path = base / (run + ".json")
    if not path.is_file():
        return "missing", None
    sample = read(path)
    sem = sample["semantics"]
    pins = sample["provenance"]["checkouts"]
    if (sample["format"] != FORMAT or sample["label"] != label or sample["run"] != run
            or sample["key"] != key(sem) or item.get("key", sample["key"]) != sample["key"]
            or not _matches(sem, item["semantics"]) or pins.keys() != item["pins"].keys()
            or any(v.get("diff_sha256") or v.get("git_sha") != item["pins"][k] for k, v in pins.items())):
        return "incompatible", None
    if "protocol" in sem and item["semantics"].get("protocol") != sem["protocol"]:
        return "incompatible", None
    if sample["ok"] is False:
        return "failed", sample["key"]
    output = Path(sample["output"])
    if sample["ok"] is not True or output.is_absolute() or ".." in output.parts or output.parent != Path(run):
        return "incompatible", None
    path = base / output
    if not path.is_file():
        return "missing", None
    if path.suffix == ".json":
        data = read(path)
        if ("output" in item and not _matches(data, item["output"])) or (
                "protocol" in sem and data.get("protocol") != sem["protocol"]):
            return "incompatible", None
        if isinstance(data, dict):
            members = data.get("members", data.get("rows"))
            if data.get("passed") is False or "refused" in data or (
                    "protocol" in sem and isinstance(members, list)
                    and any(m.get("status") != "ok" for m in members)):
                return "failed", sample["key"]
    elif "output" in item or "protocol" in sem:
        return "incompatible", None
    return "eligible", sample["key"]


def resolve(root: Path, plan: dict, receipts=()):
    """Return an updated manifest and its decisions. Pinned members ignore later runs, including newer successes."""
    validate(plan)
    candidates = receipt_runs(receipts)
    decisions, selected = {}, {}
    for name, item in plan["items"].items():
        label = item["label"]
        selected[name] = item
        if "failure" in item:
            decisions[name] = {"status": "failed", "reason": item["failure"]}
            continue
        runs = [item["run"]] if "run" in item else sorted(candidates.get(label, ()))
        outcomes = {}
        for run in runs:
            try:
                outcomes[run] = _candidate(root, item, run)
            except (AttributeError, KeyError, TypeError, ValueError):
                outcomes[run] = "incompatible", None
        matches = [r for r, (status, _) in outcomes.items() if status in {"eligible", "failed"}]
        if len(matches) == 1:
            run, = matches
            status, digest = outcomes[run]
            selected[name] = dict(item, run=run, key=digest)
        elif matches:
            status = "ambiguous"
        else:
            status = "incompatible" if any(s == "incompatible" for s, _ in outcomes.values()) else "missing"
        decisions[name] = {"status": status, "candidates": {r: s for r, (s, _) in outcomes.items()}}
    return dict(plan, items=selected), decisions


def selection(plan, decisions):
    """Use this projection for both scheduling missing targets and exporting exact pins."""
    pending = set()
    members = {}
    for name, item in plan["items"].items():
        status = decisions[name]["status"]
        if status == "missing" and "run" not in item:
            pending.add(item["label"])
        elif status in {"eligible", "failed"} and "run" in item:
            members[name] = {"label": item["label"], "run": item["run"], "status": status}
    return {"pending": sorted(pending), "members": members, "decisions": decisions}


def check_collections(root: Path):
    """Validate committed membership even when the plan has outstanding work."""
    problems = []
    for path in sorted((root.parent / "collections").glob("*.json")):
        try:
            plan = read(path)
            _, decisions = resolve(root, plan)
            if plan["id"] != path.stem:
                problems.append(f"{path.name}: collection ID differs from filename")
            for name, item in plan["items"].items():
                if "run" in item and decisions[name]["status"] not in {"eligible", "failed"}:
                    problems.append(f"{path.name}: {name}: {decisions[name]['status']}")
        except (TypeError, KeyError, ValueError) as exc:
            problems.append(f"{path.name}: {exc}")
    return problems
