"""THE BLOCKING KERNEL, as NVBench's cold timer uses it (`nvbench/blocking_kernel.cuh`; `measure_cold_launch_timer_core.cuh`):
a kernel of one thread queued on the call's stream before the timed window, which spins on a flag in host-mapped memory
until the host sets it, so the device cannot reach the window's first stamp, its start event, the replay or its end event
before the host has queued all of them: the host's submission time never falls inside the window.

The kernel is PTX, loaded through the CUDA driver as `sm_clock`'s is, launched on torch's current stream. Its flag is two
words of pinned host memory (the first the release, the second the kernel's timeout mark), read by the device through the
unified address space. A DEVICE TIMEOUT bounds the spin (`TIMEOUT_S` by the device's own nanosecond timer): where the host
never releases, the kernel releases the stream itself, marks the timeout, and the sample is rejected (`timed_out`).
Its name, `KERNEL`, lets the activity records drop it.

NO SYNCHRONIZING CALL RUNS WHILE THE STREAM IS BLOCKED: a synchronize between `block` and `release` waits on a kernel only
the host can release, until the timeout.
"""
from __future__ import annotations

import ctypes

#: the kernel's name, which the stopwatch drops from a call's kernels
KERNEL = "fsla_blocking_spin"
#: the device's bound on the spin, seconds (NVBench's `--timeout` default is 15 s of a whole benchmark; a timed call's queueing
#: is microseconds, so a spin this long means the host never came back)
TIMEOUT_S = 5.0

_PTX = b"""
.version 7.0
.target sm_70
.address_size 64
.visible .entry fsla_blocking_spin(.param .u64 flag, .param .u64 timeout_ns)
{
    .reg .pred %p<3>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<7>;
    ld.param.u64 %rd1, [flag];
    ld.param.u64 %rd2, [timeout_ns];
    mov.u64 %rd3, %globaltimer;
    add.u64 %rd4, %rd3, %rd2;
SPIN:
    ld.volatile.global.u32 %r1, [%rd1];
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra DONE;
    mov.u64 %rd5, %globaltimer;
    setp.lt.u64 %p2, %rd5, %rd4;
    @%p2 bra SPIN;
    mov.u32 %r2, 1;
    st.volatile.global.u32 [%rd1+4], %r2;
DONE:
    membar.sys;
    ret;
}
"""


class _Blocker:
    """The blocking kernel on the current context (torch's, made current by its first CUDA call)."""

    def __init__(self) -> None:
        import torch

        self.cuda = ctypes.CDLL("libcuda.so.1")
        torch.cuda.synchronize()
        module, self.function = ctypes.c_void_p(), ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(module), _PTX), "cuModuleLoadData")
        self._check(self.cuda.cuModuleGetFunction(ctypes.byref(self.function), module, KERNEL.encode()),
                    "cuModuleGetFunction")
        #: [release, timeout mark], pinned and mapped: the host and the device see one memory
        self.flag = torch.zeros(2, dtype=torch.int32).pin_memory()
        self.address = self.flag.data_ptr()

    def _check(self, status: int, what: str) -> None:
        if status:
            raise RuntimeError(f"the blocking kernel: {what} failed (CUresult {status})")

    def block(self) -> None:
        """The kernel queued on torch's current stream, its flag clear: the stream holds until `release` (or the timeout)."""
        import torch

        ctypes.c_int32.from_address(self.address).value = 0
        ctypes.c_int32.from_address(self.address + 4).value = 0
        flag = ctypes.c_uint64(self.address)
        timeout = ctypes.c_uint64(int(TIMEOUT_S * 1e9))
        args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(flag), ctypes.c_void_p),
                                     ctypes.cast(ctypes.byref(timeout), ctypes.c_void_p))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self.cuda.cuLaunchKernel(self.function, 1, 1, 1, 1, 1, 1, 0, stream, args, None), "cuLaunchKernel")

    def release(self) -> None:
        """The stream let go: the host sets the flag (a store to host memory, never a device call)."""
        ctypes.c_int32.from_address(self.address).value = 1

    def timed_out(self) -> bool:
        """Whether the device released the stream itself (read after the stream is synchronized)."""
        return bool(ctypes.c_int32.from_address(self.address + 4).value)


_blocker: _Blocker | None = None


def driver() -> _Blocker:
    """The process's blocking kernel, loaded once."""
    global _blocker
    if _blocker is None:
        _blocker = _Blocker()
    return _blocker
