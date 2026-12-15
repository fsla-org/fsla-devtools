"""Timing entries on the device for the members-kept-apart device tests (`tests/device_session.py`): each times with the
real stopwatch, its checks reading the real device. A member that leaves its context unusable (a store to address 0, an
illegal address), one that leaves work running on a stream of its own past its call, one that leaves a stream of its own
the current one, one that leaks the allocator's memory, one whose input another writes, the one that writes it, and one
that does none of these."""
from __future__ import annotations

import ctypes
import os

import torch

from fsla_devtools.timing import Timed

#: a kernel of one thread that stores to address 0: an illegal address, which leaves the context unusable
_ILLEGAL_PTX = b"""
.version 7.0
.target sm_70
.address_size 64
.visible .entry fsla_test_illegal_store()
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<2>;
    mov.u64 %rd1, 0;
    mov.u32 %r1, 1;
    st.global.u32 [%rd1], %r1;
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
    """A member whose `at`-th call in a process stores to address 0."""
    x = torch.ones(1 << 16, device="cuda")
    cuda = ctypes.CDLL("libcuda.so.1")
    torch.cuda.synchronize()
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuModuleLoadData(ctypes.byref(module), _ILLEGAL_PTX) == 0
    assert cuda.cuModuleGetFunction(ctypes.byref(function), module, b"fsla_test_illegal_store") == 0
    state = {"calls": 0}

    def launch():
        state["calls"] += 1
        x.mul_(1.0)
        if state["calls"] >= params["at"]:
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            cuda.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, stream, None, None)

    return Timed(launch=launch, built={})


def lingers(cell, params) -> Timed:
    """A member whose call leaves a spin of about 20 ms on a stream of its own, never joined to the call's."""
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
    """A member whose call keeps 1 MiB more of the allocator's on each call."""
    kept, x = [], torch.ones(1 << 16, device="cuda")

    def launch():
        x.mul_(1.0)
        kept.append(torch.empty(1 << 20, dtype=torch.uint8, device="cuda"))

    return Timed(launch=launch, built={})


def victim(cell, params) -> Timed:
    """A member that reads its input and writes its own output; its input registered for `vandal`."""
    data, out = torch.arange(1 << 16, dtype=torch.float32, device="cuda"), torch.zeros(1, device="cuda")
    _victims[cell.name] = data
    return Timed(launch=lambda: torch.sum(data, dim=0, keepdim=True, out=out), built={})


def vandal(cell, params) -> Timed:
    """A member whose `at`-th and later calls in a process write into every victim's input."""
    state, x = {"calls": 0}, torch.ones(1 << 16, device="cuda")

    def launch():
        state["calls"] += 1
        x.mul_(1.0)
        if state["calls"] >= params["at"]:
            for data in _victims.values():
                data[-1:].add_(1.0)

    return Timed(launch=launch, built={})
