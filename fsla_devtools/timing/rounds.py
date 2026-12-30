"""Combine fixed-round device actions on the same GPU into one independent timing record.

Each process remains a separate observation. Preserve action order, per-worker outcomes and
original sample coordinates. Reject conflicting identities before combining any results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..graph.epochs import MARKER
from ..results.store import run_id
from ..results.store_step import read, write_sample
from .session import INDEPENDENT, independent_stats
from .stopwatch import protocol

#: the session's output in a round's directory, which the session program writes
OUTPUT = "session.json"


class Disagree(RuntimeError):
    """Actions that are not one session's: nothing is assembled."""


class MixedBoxes(Disagree):
    """Actions from more than one box: a box was lost under the session. `key` is the session's affinity key; the front
    door re-runs the build with the session's actions keyed anew (`fsla_devtools.graph.epochs`)."""

    def __init__(self, message: str, key: str):
        super().__init__(message)
        self.key = key


def _identity(sample: dict) -> dict:
    """What an action must share with every other: its semantics but the machine's drivers, and its checkouts."""
    semantics = dict(sample["semantics"])
    semantics["machine"] = {"devices": [{k: d.get(k) for k in ("name", "compute_cap")}
                                        for d in semantics["machine"]["devices"]]}
    return {"label": sample["label"], "semantics": semantics, "checkouts": sample["provenance"]["checkouts"]}


def assemble(parts: list[Path], out: Path, *, run: str | None = None) -> dict:
    """The session of the `parts` (action directories, in round order) written into `out` as its `session.json` and its
    `sample.json`; the session's record."""
    if not parts:
        raise Disagree("no action to assemble")
    samples = [read(p) for p in parts]
    docs = [json.loads((p / OUTPUT).read_text()) for p in parts]
    at = 0
    for i, (p, s, d) in enumerate(zip(parts, samples, docs, strict=True)):
        if s.get("output") != OUTPUT or s.get("error") is not None:
            raise Disagree(f"action {i} ({p.name}) is no measured action: its sample holds {s.get('output')!r}")
        stray = {x["round"] for x in d["samples"]} - set(range(at, at + d["rounds"]))
        if d["rounds"] < 1 or d.get("first_round") != at or stray:
            raise Disagree(f"action {i} ({p.name}) times {d['rounds']} rounds from round {d.get('first_round')}, where the "
                           f"session's order has it from round {at}: the actions are given in the session's order")
        at += d["rounds"]
    first = docs[0]
    boxes = [d.get("box") for d in docs]
    if None not in boxes and len(set(boxes)) > 1:
        raise MixedBoxes("the actions are not one box's (every action of a session runs on one box, its affinity): "
                         + ", ".join(f"action {i} on {b}" for i, b in enumerate(boxes)), samples[0]["label"])
    if None in boxes:
        raise Disagree("the actions are not one box's (every action of a session runs on one box, its affinity): "
                       + ", ".join(f"action {i} on {b or 'no named box'}" for i, b in enumerate(boxes)))
    for i, (s, d) in enumerate(zip(samples, docs, strict=True)):
        sem = s["semantics"]
        if (sem.get("timer") != protocol() or d.get("instrument") != protocol()["instrument"]
                or sem.get("protocol") != INDEPENDENT or d.get("protocol") != INDEPENDENT
                or d["processes_per_member"] != sem["processes_per_member"]):
            raise Disagree(f"action {i} has an inconsistent timing protocol")
        if d["trace"] != first["trace"] or d["trace"] != sem["trace"]:
            raise Disagree(f"action {i} traces {d['trace']} where action 0 traces {first['trace']}")
        if _identity(s) != _identity(samples[0]):
            raise Disagree(f"action {i} is not of the session action 0 is: its label, semantics or checkouts differ")
        if [m["id"] for m in d["members"]] != [m["id"] for m in first["members"]] or \
                [(m["owner"], m["cell"]) for m in d["members"]] != [(m["owner"], m["cell"]) for m in first["members"]]:
            raise Disagree(f"action {i}'s members are not action 0's")
    n, processes = at, first["processes_per_member"]
    all_samples = [dict(s, process=i * processes + s["process"]) for i, d in enumerate(docs) for s in d["samples"]]
    total = processes * len(docs)
    members = []
    for k, base in enumerate(first["members"]):
        mine = [d["members"][k] for d in docs]
        failed = [(i, m) for i, m in enumerate(mine) if m.get("status") != "ok"]
        member = {key: base[key] for key in ("id", "owner", "cell", "executor")}
        member["workers"] = [dict(w, action=i, process=i * processes + w["process"])
                             for i, m in enumerate(mine) for w in m["workers"]]
        if not failed and any(m["built"] != base["built"] for m in mine):
            raise Disagree("workers realized different builds across actions")
        if failed:
            i, m = failed[0]
            member.update(status="failed", error=f"action {i}: {m.get('error')}")
        else:
            member.update(status="ok", built=base["built"], instrument=base["instrument"])
            if "loaded" in base:
                member["loaded"] = base["loaded"]
        leaks = [{"action": i, **m["leak"]} for i, m in enumerate(mine) if m.get("leak")]
        if leaks:
            member["leak"] = leaks[0]
        member["cell_s"] = sum(m.get("cell_s", 0.0) for m in mine)
        member["reset_s"] = sum(m.get("reset_s", 0.0) for m in mine)
        if not failed:
            ms = [s for s in all_samples if s["member"] == member["id"]]
            member["pooled"] = independent_stats(ms, total)
            times = [x["gpu_ms"] for x in ms]
            member.update(accepted_gpu_ms=sum(times), calls=len(times),
                          settled=all(w["settled"] for w in member["workers"]))
        member["throttled"] = sum(w["throttled"] for w in member["workers"])
        members.append(member)
    run = run or run_id()
    hosts = [s["provenance"].get("host") for s in samples]
    per_action = [{"action": i, "first_round": d["first_round"], "rounds": d["rounds"], "run": d["run"], "host": hosts[i],
                   "box": d["box"], "machine": d["machine"], "seed": d["seed"], "clock": d["clock"], "split": d["split"],
                   "exit": d["exit"]}
                  for i, d in enumerate(docs)]
    shares = first["split"].keys()
    session = {key: first[key] for key in ("session", "claim", "instrument", "reps", "warmup", "processes_per_member",
                                           "bundles")}
    session["sampling"] = samples[0]["semantics"]["sampling"]
    session["trace"] = first["trace"]
    session.update(processes_per_member=total, protocol=first["protocol"], run=run, rounds=n, box=boxes[0], exit="fixed",
                   clock={**first["clock"], "before": first["clock"]["before"], "after": docs[-1]["clock"]["after"]},
                   split={share: sum(d["split"].get(share, 0.0) for d in docs) for share in shares},
                   machine=first["machine"], members=members, samples=all_samples, per_action=per_action)
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT).write_text(json.dumps(session, sort_keys=True))
    semantics = {**samples[0]["semantics"], "rounds": n, "processes_per_member": total, "actions": len(docs)}
    provenance = {"host": "+".join(dict.fromkeys(h for h in hosts if h)), "hosts": hosts, "box": boxes[0], "run": run,
                  "checkouts": samples[0]["provenance"]["checkouts"]}
    statuses = [{k: m.get(k) for k in ("id", "owner", "cell", "status", "error")} for m in members]
    write_sample(out, label=samples[0]["label"], semantics=semantics, output=OUTPUT, run=run, timing=True,
                 provenance=provenance,
                 extra={"summary": {"members": statuses, "samples": len(all_samples), "split": session["split"],
                                    "actions": [{"action": r["action"], "run": r["run"], "host": r["host"]}
                                                for r in per_action]}})
    return session


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_devtools.timing.rounds")
    ap.add_argument("--action", metavar="DIR", required=True, type=Path,
                    help="the action's output: the session and its sample directory are written into DIR")
    ap.add_argument("actions", nargs="+", type=Path, help="the actions' sample directories, in round order")
    a = ap.parse_args(argv)
    try:
        session = assemble(a.actions, a.action)
    except Disagree as ex:
        print(f"SESSION NOT ASSEMBLED: {ex}", file=sys.stderr)
        if isinstance(ex, MixedBoxes):
            print(f"{MARKER} {ex.key}", file=sys.stderr)
        return 1
    for r in session["per_action"]:
        last = r["first_round"] + r["rounds"] - 1
        print(f"action {r['action']} (rounds {r['first_round']}..{last}): run {r['run']} on {r['host']}, "
              f"clock {r['clock']['before']} -> {r['clock']['after']} GHz")
    print(f"assembled {len(session['samples'])} samples of {session['rounds']} rounds: {session['session']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


__all__ = ["Disagree", "MixedBoxes", "OUTPUT", "assemble"]
