"""Isolated entry memory measurements. All allocator counters are process-local and per CUDA device."""
from __future__ import annotations

import gc
import traceback
from dataclasses import fields, is_dataclass

from . import stopwatch

PROTOCOL = "cuda_allocator_v3"


def _tensors(value):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _tensors(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _tensors(getattr(value, field.name))


def inventory(**categories) -> dict:
    """Snapshot of tensor storage without retaining the tensors or exposing their addresses.

    First category owns shared storage. Logical bytes count distinct tensor views within each category.
    The sharing table makes ownership explicit when one allocation serves several roles.
    """
    physical, logical, owners = {}, {}, {}
    for name, value in categories.items():
        physical[name] = logical[name] = 0
        seen = set()
        for tensor in _tensors(value):
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            logical[name] += tensor.nbytes
            backing = tensor.untyped_storage()
            key = (str(backing.device), backing.data_ptr())
            if key not in owners:
                owners[key] = (backing.nbytes(), [name])
                physical[name] += backing.nbytes()
            elif name not in owners[key][1]:
                owners[key][1].append(name)
    return {"physical_bytes": physical, "logical_bytes": logical, "total_bytes": sum(physical.values()),
            "shared": [{"bytes": size, "categories": names} for size, names in owners.values() if len(names) > 1]}


def _point(cuda):
    return {"allocated": cuda.memory_allocated(), "reserved": cuda.memory_reserved()}


def _begin(cuda, *, clear=False):
    cuda.synchronize()
    if clear:
        gc.collect()
        cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    return _point(cuda)


def _end(cuda, baseline):
    cuda.synchronize()
    peak = {"allocated": cuda.max_memory_allocated(), "reserved": cuda.max_memory_reserved()}
    return {"before": baseline, "peak": peak, "live": _point(cuda),
            "incremental": {k: v - baseline[k] for k, v in peak.items()}}


def _samples(cuda, launch, reset, calls, *, replay):
    rows = []
    for index in range(calls):
        # Eager measurement follows warmup. The first replay sees the reset immediately preceding capture.
        if reset and (index or not replay):
            reset()
        before = _begin(cuda, clear=True)
        result = launch()
        row = _end(cuda, before)
        if not replay:
            row["returned_storage_bytes"] = inventory(output=result)["total_bytes"]
        del result
        cuda.synchronize()
        row["after_release"] = _point(cuda)
        rows.append(row)
    return rows


def _graph(cuda, timed, calls, report):
    if timed.reset:
        timed.reset()
    report["graph_phase"] = "warmup"

    def prepared():
        report["graph_phase"] = "capture"
        report["before_capture"] = _begin(cuda, clear=True)

    # Capture and instantiate exactly as the timed entry does. Replay alone omits the stopwatch's
    # L2 eviction buffer, blocking kernel and timing reads.
    replay = stopwatch.Replay(timed.launch, timed.reset, before_capture=prepared)
    capture = _end(cuda, report["before_capture"])
    report["capture"] = capture
    report["capture_peak_bytes"] = capture["peak"]["allocated"]
    report["graph_resident_bytes"] = capture["live"]["allocated"] - capture["before"]["allocated"]
    report["graph_reserved_delta_bytes"] = capture["live"]["reserved"] - capture["before"]["reserved"]
    report["graph_phase"] = "replay"
    rows = _samples(cuda, replay.graph.replay, timed.reset, calls, replay=True)
    report["replay"] = rows
    report["replay_incremental_peak_bytes"] = max(r["incremental"]["allocated"] for r in rows)
    report["graph_phase"] = "release"
    del replay
    report["after_graph_release"] = _begin(cuda, clear=True)
    report["graph_status"] = "ok"
    del report["graph_phase"]


def measure(build, calls: int) -> dict:
    """One member in its own worker. Eager success remains available on a capture or replay refusal."""
    import torch

    if calls < 1:
        raise ValueError("memory measurement requires at least one call")
    torch.cuda.init()
    with stopwatch.configuration_stream():
        return _measure(torch, build, calls)


def _measure(torch, build, calls):
    cuda = torch.cuda
    report = {"protocol": PROTOCOL, "calls": calls, "allocator": cuda.get_allocator_backend(),
              "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": cuda.get_device_name()}
    phase = "setup"
    try:
        start = _begin(cuda, clear=True)
        report["allocated_before_build_bytes"] = start["allocated"]
        timed = build()
        report.update(built=timed.built, setup=_end(cuda, start))
        phase = "warmup"
        for i in range(stopwatch.WARMUP_FLOOR):
            if i and timed.reset:
                timed.reset()
            timed.launch()
        phase = "eager"
        rows = _samples(cuda, timed.launch, timed.reset, calls, replay=False)
        baseline = rows[0]["before"]["allocated"]
        after = rows[-1]["after_release"]["allocated"]
        report.update(eager=rows, baseline_allocated_bytes=baseline, allocated_after_bytes=after,
                      drift_bytes=after - baseline,
                      peak_allocated_bytes=max(r["peak"]["allocated"] for r in rows),
                      peak_reserved_bytes=max(r["peak"]["reserved"] for r in rows),
                      incremental_peak_bytes=max(r["incremental"]["allocated"] for r in rows),
                      outside_allocator_bytes=int(timed.outside_allocator()) if timed.outside_allocator else 0,
                      external_reported=timed.outside_allocator is not None)
        try:
            _graph(cuda, timed, calls, report)
        except Exception:  # noqa: BLE001 -- the device worker exits after this single member
            report.update(graph_status="failed", graph_error=traceback.format_exc()[-3000:])
        del timed
    except Exception:  # noqa: BLE001 -- domain failures are per member
        report.update(status="failed", failed_phase=phase, error=traceback.format_exc()[-3000:])
    else:
        report["status"] = "ok"
    try:
        finish = _begin(cuda, clear=True)
        report["after_teardown"] = finish
        report["residual_bytes"] = finish["allocated"] - report["allocated_before_build_bytes"]
    except Exception:  # noqa: BLE001 -- an unusable device cannot supply a teardown reading
        report["teardown_error"] = traceback.format_exc()[-3000:]
    return report
