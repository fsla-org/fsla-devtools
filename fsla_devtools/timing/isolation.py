"""THE MEMBERS OF A SESSION KEPT APART IN THE PROCESS THEY SHARE (docs/specs/measurement/timing.md#isolation; Blake,
2026-12-15): what an entry worker (`entry_worker.py`) reads around its members' calls, every read outside the stopwatch's
window. The session program (`session.py`) judges what they read.

- A POISONED CONTEXT (`unusable`): after a member's set-up, reset or call raised, a trivial device operation (a
  one-element tensor written and read back) is run where the process holds a device context; where it fails, the
  context is unusable -- an illegal address, a launch failure, an assert on the device, whatever the message -- and the
  session restarts the process. A fresh process is asked the same with its context made (`unusable(make=True)`).
- THE PROCESS-WIDE SETTINGS (`snapshot`, `changed`, `restore`): torch's backend flags, its default dtype and its float32
  matmul precision, read wherever torch is loaded; and where the process holds a device context, the current device and
  stream, the context's limits and cache preference (the driver's `cuCtxGetLimit`, `cuCtxGetCacheConfig`) and the current
  stream's access policy window (`cuStreamGetAttribute`) where the driver reads it back. A setting a reader cannot read
  is left out of the snapshot and so never compared.
- THE ALLOCATOR'S FOOTPRINT (`footprint`): the caching allocator's allocated and reserved bytes on the current device,
  where the process holds a device context; and the time the device ran past an eager call's stream (`late`, the
  stopwatch's drain), where it holds one.
- A MEMBER'S INPUTS (`Inputs`): every torch tensor reachable from its `launch` and its `reset` (their closures, bound
  objects, partials, containers and objects' attributes), each tensor's whole storage digested where it lives -- on the
  device for a device tensor, by a position-weighted sum of its 64-bit words in chunks, never copied to the host -- with
  the storages its own reset or call wrote (learned on its warm-up calls) left out of the check.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import sys
import types

# ---------------------------------------------------------------------------------------------------------------- the context


def unusable(make: bool = False) -> str | None:
    """Why the process's device context cannot be used, or None: a one-element tensor written and read back on the device
    where the process holds a context (`make`: made here, the check of a fresh process), and None where it holds none (a
    process with no device work has no context to poison)."""
    torch = sys.modules.get("torch")
    if make and torch is None:
        try:
            import torch
        except ImportError:
            return None
    if torch is None or not (torch.cuda.is_initialized() or (make and torch.cuda.is_available())):
        return None
    try:
        one = torch.ones(1, device="cuda")
        one.add_(1)
        torch.cuda.synchronize()
        if one.item() != 2.0:
            return "a trivial device operation read back the wrong value"
    except Exception as ex:  # noqa: BLE001 -- whatever the error, the context is unusable
        return f"{type(ex).__name__}: {ex}"[:1000]
    return None


# --------------------------------------------------------------------------------------------------------------- the settings

#: the driver's context limits (`CUlimit`) a snapshot reads
_LIMITS = {"stack_size": 0, "printf_fifo_size": 1, "malloc_heap_size": 2, "dev_runtime_sync_depth": 3,
           "dev_runtime_pending_launch_count": 4, "max_l2_fetch_granularity": 5, "persisting_l2_cache_size": 6}
#: `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, and the bytes of the attribute's value (`CUstreamAttrValue`, a union)
_WINDOW, _VALUE_BYTES = 1, 64
_driver: list = []


def _cuda():
    """The CUDA driver (`libcuda.so.1`), loaded once; None where it cannot be."""
    if not _driver:
        try:
            _driver.append(ctypes.CDLL("libcuda.so.1"))
        except OSError:
            _driver.append(None)
    return _driver[0]


def _limit(cuda, code: int):
    value = ctypes.c_size_t()
    if cuda.cuCtxGetLimit(ctypes.byref(value), code):
        raise OSError(f"cuCtxGetLimit({code})")
    return value.value


def _set_limit(cuda, code: int, value: int) -> None:
    if cuda.cuCtxSetLimit(code, ctypes.c_size_t(value)):
        raise OSError(f"cuCtxSetLimit({code})")


def _cache_config(cuda) -> int:
    value = ctypes.c_int()
    if cuda.cuCtxGetCacheConfig(ctypes.byref(value)):
        raise OSError("cuCtxGetCacheConfig")
    return value.value


def _set_cache_config(cuda, value: int) -> None:
    if cuda.cuCtxSetCacheConfig(value):
        raise OSError("cuCtxSetCacheConfig")


def _window(cuda, torch) -> bytes:
    value = ctypes.create_string_buffer(_VALUE_BYTES)
    if cuda.cuStreamGetAttribute(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), _WINDOW, value):
        raise OSError("cuStreamGetAttribute")
    return value.raw


def _set_window(cuda, torch, raw: bytes) -> None:
    value = ctypes.create_string_buffer(raw, _VALUE_BYTES)
    if cuda.cuStreamSetAttribute(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), _WINDOW, value):
        raise OSError("cuStreamSetAttribute")


def _attribute(owner, name: str):
    """A setting held as an attribute: its reader and its writer."""
    return (lambda: getattr(owner, name)), (lambda value: setattr(owner, name, value))


def _torch_settings(torch) -> list[tuple[str, object, object]]:
    b = torch.backends
    out = [("torch.backends.cuda.flash_sdp_enabled", b.cuda.flash_sdp_enabled, b.cuda.enable_flash_sdp),
           ("torch.backends.cuda.mem_efficient_sdp_enabled", b.cuda.mem_efficient_sdp_enabled,
            b.cuda.enable_mem_efficient_sdp),
           ("torch.backends.cuda.math_sdp_enabled", b.cuda.math_sdp_enabled, b.cuda.enable_math_sdp)]
    if hasattr(b.cuda, "cudnn_sdp_enabled"):
        out.append(("torch.backends.cuda.cudnn_sdp_enabled", b.cuda.cudnn_sdp_enabled, b.cuda.enable_cudnn_sdp))
    for owner, path, names in ((b.cuda.matmul, "torch.backends.cuda.matmul",
                                ("allow_tf32", "allow_fp16_reduced_precision_reduction",
                                 "allow_bf16_reduced_precision_reduction", "fp32_precision")),
                               (b.cudnn, "torch.backends.cudnn",
                                ("allow_tf32", "benchmark", "deterministic", "enabled", "fp32_precision")),
                               (b, "torch.backends", ("fp32_precision",))):
        out += [(f"{path}.{name}", *_attribute(owner, name)) for name in names if hasattr(owner, name)]
    out += [("torch.are_deterministic_algorithms_enabled",
             lambda: (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()),
             lambda value: torch.use_deterministic_algorithms(value[0], warn_only=value[1])),
            ("torch.get_default_dtype", torch.get_default_dtype, torch.set_default_dtype),
            ("torch.get_float32_matmul_precision", torch.get_float32_matmul_precision,
             torch.set_float32_matmul_precision)]
    return out


def _device_settings(torch) -> list[tuple[str, object, object]]:
    out = [("torch.cuda.current_device", torch.cuda.current_device, torch.cuda.set_device),
           ("torch.cuda.current_stream", torch.cuda.current_stream, torch.cuda.set_stream)]
    cuda = _cuda()
    if cuda is None:
        return out
    out += [(f"cuda limit {name}", functools.partial(_limit, cuda, code), functools.partial(_set_limit, cuda, code))
            for name, code in _LIMITS.items()]
    out += [("cuda cache config", functools.partial(_cache_config, cuda), functools.partial(_set_cache_config, cuda)),
            ("cuda access policy window of the current stream", functools.partial(_window, cuda, torch),
             functools.partial(_set_window, cuda, torch))]
    return out


_cached: dict[tuple[bool, bool], list] = {}


def settings() -> list[tuple[str, object, object]]:
    """Every process-wide setting a member can change that this process can read: (name, read, write)."""
    torch = sys.modules.get("torch")
    key = (torch is not None, torch is not None and torch.cuda.is_initialized())
    if key not in _cached:
        _cached[key] = ([] if torch is None else _torch_settings(torch)) + (_device_settings(torch) if key[1] else [])
    return _cached[key]


def snapshot() -> dict[str, object]:
    """Each readable setting's value; a reader that cannot read (an attribute the driver does not read back) is left out."""
    out = {}
    for name, read, _ in settings():
        #: unreadable here: never compared
        with contextlib.suppress(Exception):
            out[name] = read()
    return out


def changed(before: dict, after: dict) -> list[dict]:
    """The settings read both times whose value moved: each its name and both values, as text."""
    return [{"setting": name, "before": _text(before[name]), "after": _text(after[name])}
            for name in before if name in after and before[name] != after[name]]


def _text(value) -> str:
    return value.hex()[:32] + "..." if isinstance(value, bytes) else str(value)


def restore(before: dict, names: list[str]) -> list[str]:
    """The settings `names` written back to their values in `before`; returns those that could not be."""
    writers = {name: write for name, _, write in settings()}
    failed = []
    for name in names:
        try:
            writers[name](before[name])
        except Exception:  # noqa: BLE001 -- named, and the process restarted for it
            failed.append(name)
    return failed


# ----------------------------------------------------------------------------------------------------------- the footprint


def footprint() -> tuple[int, int] | None:
    """The caching allocator's allocated and reserved bytes on the current device; None where the process holds no
    device context."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    return torch.cuda.memory_allocated(), torch.cuda.memory_reserved()


def late() -> float | None:
    """WORK AFTER RETURN around an eager call (a set-up's warm-up call): the stopwatch's drain (`stopwatch.drained`), the
    seconds the device ran past the call's stream; None where the process holds no device context."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    from .stopwatch import drained

    return drained()


# --------------------------------------------------------------------------------------------------------------- the inputs

#: the walk's limits: how deep from a launch or a reset, and how many objects in all
_DEPTH, _OBJECTS = 8, 20000
#: the digest's words a chunk, and its weight's multiplier (each word i weighs i x `_K` + 1, the sum taken modulo 2^64)
CHUNK, _K = 1 << 22, 2654435761


def reachable(torch, *roots) -> list:
    """Every tensor reachable from `roots`: through functions' closures and defaults, bound methods, partials, lists,
    tuples, sets, dicts and objects' attributes -- never a module's or a class's, and never a function's globals."""
    found, seen, stack = [], set(), [(root, 0) for root in roots if root is not None]
    while stack and len(seen) < _OBJECTS:
        obj, depth = stack.pop()
        if id(obj) in seen or depth > _DEPTH:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            found.append(obj)
            continue
        if isinstance(obj, (str, bytes, int, float, complex, bool, type, types.ModuleType)) or obj is None:
            continue
        #: an object that cannot be walked (a proxy whose attributes raise) is left where it is
        with contextlib.suppress(Exception):
            stack.extend((child, depth + 1) for child in _children(obj))
    return found


def _children(obj) -> list:
    if isinstance(obj, types.FunctionType):
        return ([c.cell_contents for c in obj.__closure__ or () if _filled(c)] + list(obj.__defaults__ or ())
                + list((obj.__kwdefaults__ or {}).values()))
    if isinstance(obj, types.MethodType):
        return [obj.__func__, obj.__self__]
    if isinstance(obj, functools.partial):
        return [obj.func, *obj.args, *obj.keywords.values()]
    if isinstance(obj, dict):
        return list(obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return list(obj)
    attributes = getattr(obj, "__dict__", None)
    return list(attributes.values()) if isinstance(attributes, dict) else []


def _filled(cell) -> bool:
    try:
        cell.cell_contents  # noqa: B018 -- an empty cell raises
    except ValueError:
        return False
    return True


class Inputs:
    """A member's inputs in one process: the storages of every tensor reachable from its launch and its reset, their
    digests at its set-up (`baseline`), and those its own reset or call wrote on a learned call (`written`)."""

    def __init__(self, timed) -> None:
        torch = sys.modules.get("torch")
        self.storages: list = []
        self.names: list[str] = []
        self.written: set[int] = set()
        if torch is None:
            self.baseline: list[int] = []
            return
        keys = set()
        for tensor in reachable(torch, timed.launch, timed.reset):
            #: a tensor with no storage of its own to read (sparse, meta, a subclass that holds none) is no input to digest
            try:
                storage = tensor.untyped_storage()
                key = (storage.device.type, storage.device.index, storage.data_ptr())
                if not storage.nbytes() or key in keys or storage.device.type == "meta":
                    continue
                Inputs._digest(torch, [storage])
            except Exception:  # noqa: BLE001 -- left out of the check
                continue
            keys.add(key)
            self.storages.append(storage)
            self.names.append(f"{tuple(tensor.shape)} {str(tensor.dtype).removeprefix('torch.')} on {tensor.device}"
                              f" ({storage.nbytes()} bytes)")
        self.baseline = self.digests()

    def digests(self) -> list[int]:
        """Each storage's digest: the sum, modulo 2^64, of its words each weighed by its position, taken where it lives."""
        return Inputs._digest(sys.modules["torch"], self.storages) if self.storages else []

    @staticmethod
    def _digest(torch, storages: list) -> list[int]:
        #: each device's chunks' two sums, read back once a device: the only bytes that reach the host
        parts: dict = {}
        for i, storage in enumerate(storages):
            nbytes = storage.nbytes()
            dtype, width = (torch.int64, 8) if nbytes % 8 == 0 else (torch.uint8, 1)
            words = torch.empty(0, dtype=dtype, device=storage.device).set_(storage, 0, (nbytes // width,), (1,))
            weights = _weights(torch, storage.device)
            sums, at = parts.setdefault(str(storage.device), ([], []))
            for start in range(0, words.numel(), CHUNK):
                chunk = words[start:start + CHUNK].to(torch.int64)
                sums.append(torch.stack(((chunk * weights[:chunk.numel()]).sum(), chunk.sum())))
                at.append((i, start))
        out = [0] * len(storages)
        for sums, at in parts.values():
            for (i, start), (weighed, plain) in zip(at, torch.stack(sums).tolist(), strict=True):
                out[i] = (out[i] + weighed + start * _K * plain) % (1 << 64)
        return out

    def moved(self, before: list[int], after: list[int]) -> set[int]:
        return {i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b}

    def changed(self) -> list[str]:
        """The storages, by their tensor, its own reset and call never wrote, whose digest moved from the set-up's."""
        if not self.storages:
            return []
        return [self.names[i] for i in sorted(self.moved(self.baseline, self.digests()) - self.written)]


_weighing: dict = {}


def _weights(torch, device):
    key = (device.type, device.index)
    if key not in _weighing:
        _weighing[key] = torch.arange(CHUNK, dtype=torch.int64, device=device) * _K + 1
    return _weighing[key]


__all__ = ["CHUNK", "Inputs", "changed", "footprint", "reachable", "restore", "settings", "snapshot", "unusable"]
