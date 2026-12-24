"""Timing entries on the device for the timing session's device tests (`tests/device_session.py`): each times with the
real stopwatch (its call captured into a CUDA graph and replayed), its checks reading the real device. A member that
leaves its context unusable (a store to address 0, an illegal address, from its replay's `at`-th run on), one that leaves
work running on a stream of its own past its call (outside its capture), one that leaves a stream of its own the current
one, one whose reset leaks the allocator's memory, one whose input another writes, the one that writes it, one that does
none of these; one of two kernels, and one that synchronizes in its call."""
from __future__ import annotations

import ctypes
import os

import torch

from fsla_devtools.timing import Timed

#: a kernel of one thread that counts its runs in `count` and, from its `at`-th run on, stores to address 0: an illegal
#: address, which leaves the context unusable -- counted on the device, so a replay counts as an eager call does
_ILLEGAL_PTX = b"""
.version 7.0
.target sm_70
.address_size 64
.visible .entry fsla_test_illegal_store(.param .u64 count, .param .u32 at)
{
    .reg .pred %p;
    .reg .b32 %r<4>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [count];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u32 %r2, [at];
    atom.global.add.u32 %r1, [%rd2], 1;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p, %r1, %r2;
    @%p bra DONE;
    mov.u64 %rd1, 0;
    mov.u32 %r3, 1;
    st.global.u32 [%rd1], %r3;
DONE:
    ret;
}
"""
#: the inputs `vandal` writes into, by cell: each `victim`'s
_victims: dict = {}


def scales(cell, params) -> Timed:
    """A member that scales a tensor of its own in place, and does nothing else."""
    x = torch.ones(1 << 16, device="cuda")
    return Timed(launch=lambda: x.mul_(1.0), built={"pid": os.getpid()})


def faults(cell, params) -> Timed:
    """A member whose `at`-th run in a process (its eager warm-up calls and its replays counted alike) stores to address 0."""
    x, count = torch.ones(1 << 16, device="cuda"), torch.zeros(1, dtype=torch.int32, device="cuda")
    cuda = ctypes.CDLL("libcuda.so.1")
    torch.cuda.synchronize()
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuModuleLoadData(ctypes.byref(module), _ILLEGAL_PTX) == 0
    assert cuda.cuModuleGetFunction(ctypes.byref(function), module, b"fsla_test_illegal_store") == 0

    def launch():
        x.mul_(1.0)
        pointer, at = ctypes.c_uint64(count.data_ptr()), ctypes.c_uint32(params["at"])
        args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(pointer), ctypes.c_void_p),
                                     ctypes.cast(ctypes.byref(at), ctypes.c_void_p))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert cuda.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, stream, args, None) == 0

    return Timed(launch=launch, built={})


def lingers(cell, params) -> Timed:
    """A member whose call leaves a spin of about 20 ms on a stream of its own, never joined to the call's: eager, it runs
    past the call; captured, it runs at the capture and never in a replay."""
    side, x = torch.cuda.Stream(), torch.ones(1 << 16, device="cuda")

    def launch():
        x.mul_(1.0)
        with torch.cuda.stream(side):
            torch.cuda._sleep(30_000_000)

    return Timed(launch=launch, built={})


def moves_stream(cell, params) -> Timed:
    """A member whose call leaves a stream of its own the current one."""
    side, x = torch.cuda.Stream(), torch.ones(1 << 16, device="cuda")

    def launch():
        x.mul_(1.0)
        torch.cuda.set_stream(side)

    return Timed(launch=launch, built={})


def leaks(cell, params) -> Timed:
    """A member whose reset keeps 1 MiB more of the allocator's on each call (a replay allocates nothing)."""
    kept, x = [], torch.ones(1 << 16, device="cuda")

    def reset():
        kept.append(torch.empty(1 << 20, dtype=torch.uint8, device="cuda"))

    return Timed(launch=lambda: x.mul_(1.0), reset=reset, built={})


def victim(cell, params) -> Timed:
    """A member that reads its input and writes its own output; its input registered for `vandal`."""
    data, out = torch.arange(1 << 16, dtype=torch.float32, device="cuda"), torch.zeros(1, device="cuda")
    _victims[cell.name] = data
    return Timed(launch=lambda: torch.sum(data, dim=0, keepdim=True, out=out), built={})


def vandal(cell, params) -> Timed:
    """A member whose calls write into every victim's input set up before it (its eager warm-up calls and its replays)."""
    x, victims = torch.ones(1 << 16, device="cuda"), list(_victims.values())

    def launch():
        x.mul_(1.0)
        for data in victims:
            data[-1:].add_(1.0)

    return Timed(launch=launch, built={})


def two_kernels(cell, params) -> Timed:
    """A member whose call is two kernels, one after the other, each scaling 64 MiB in place."""
    x, y = torch.ones(1 << 24, device="cuda"), torch.ones(1 << 24, device="cuda")
    return Timed(launch=lambda: (x.mul_(1.0), y.mul_(1.0)), built={})


def syncs(cell, params) -> Timed:
    """A member whose call synchronizes the device between its two kernels."""
    x, y = torch.ones(1 << 16, device="cuda"), torch.ones(1 << 16, device="cuda")

    def launch():
        x.mul_(1.0)
        torch.cuda.synchronize()
        y.mul_(1.0)

    return Timed(launch=launch, built={})


def memory_sample(cell, params) -> Timed:
    """One MiB retained, a two MiB temporary and one MiB output. Reset alone needs eight MiB."""
    from fsla_devtools.timing.memory import inventory

    unit = 1 << 18
    x = torch.ones(unit, device="cuda")
    held = []

    def reset():
        torch.empty(8 * unit, device="cuda").zero_()
        x.fill_(1)

    def launch():
        scratch = torch.empty(2 * unit, device="cuda")
        scratch[:unit].copy_(x)
        output = scratch[:unit].clone()
        if params.get("retain"):
            held.append(output)
        return output

    return Timed(launch=launch, reset=reset, built={"pid": os.getpid(),
                 "inventory": inventory(inputs=x[:1], workspace=x.view(-1), parameters=())},
                 outside_allocator=lambda: 8192)
