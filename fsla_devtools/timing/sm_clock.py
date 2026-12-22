"""THE STAMPS OF A TIMED CALL (docs/specs/measurement/timing.md#the-stopwatch): a kernel of one block an SM, captured into the
call's graph before and after the call, whose block on SM 0 records the device's nanosecond timer (`%globaltimer`) and its
SM's cycle counter (`%clock64`). The call's time is the nanoseconds between the two stamps, and its SM clock (NVBench's
`gpu_frequency`) the cycles over those nanoseconds. A timing session discards a call whose clock fell under `THROTTLE` of the
card's default SM clock (`default_ghz`, the device's clock-rate attribute), as NVBench does (`--throttle-threshold 75`).

Each stamp is a NORMAL LAUNCH (`cuLaunchKernel`, no launch attribute): never a programmatic dependent launch, so the end
stamp starts only once the call's last kernel has finished whole, even where that kernel lets its dependents start early.
The kernel's PTX holds no `griddepcontrol`.

The kernel is PTX, loaded through the CUDA driver (`cuModuleLoadData`, the driver's own JIT: no compiler) into the current
context, its launch on torch's current stream. Its name, `KERNEL`, lets the activity records drop it.
"""
from __future__ import annotations

import ctypes

#: a call is throttled whose SM clock fell under this fraction of the card's default SM clock (NVBench's default, 75%)
THROTTLE = 0.75
#: the kernel's name, which the stopwatch drops from a call's kernels
KERNEL = "fsla_sm_clock_stamps"
#: CU_DEVICE_ATTRIBUTE_CLOCK_RATE (kHz) and CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
_CLOCK_RATE, _SMS = 13, 16

_PTX = b"""
.version 7.0
.target sm_70
.address_size 64
.visible .entry fsla_sm_clock_stamps(.param .u64 out)
{
    .reg .pred %p;
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    mov.u32 %r1, %smid;
    setp.ne.u32 %p, %r1, 0;
    @%p bra DONE;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, %globaltimer;
    mov.u64 %rd4, %clock64;
    st.global.u64 [%rd2], %rd3;
    st.global.u64 [%rd2+8], %rd4;
DONE:
    ret;
}
"""


class _Driver:
    """The driver's few calls the stamps need, on the current context (torch's, made current by its first CUDA call)."""

    def __init__(self) -> None:
        import torch

        self.cuda = ctypes.CDLL("libcuda.so.1")
        torch.cuda.synchronize()  # the runtime's context current on this thread
        module, self.function = ctypes.c_void_p(), ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(module), _PTX), "cuModuleLoadData")
        self._check(self.cuda.cuModuleGetFunction(ctypes.byref(self.function), module, KERNEL.encode()),
                    "cuModuleGetFunction")
        device = torch.cuda.current_device()
        self.sms = self._attribute(_SMS, device)
        self.default_ghz = self._attribute(_CLOCK_RATE, device) / 1e6
        #: two stamps (before, after), each (globaltimer ns, clock64 cycles)
        self.out = torch.zeros(4, dtype=torch.int64, device="cuda")

    def _check(self, status: int, what: str) -> None:
        if status:
            raise RuntimeError(f"the SM clock's stamps: {what} failed (CUresult {status})")

    def _attribute(self, attribute: int, device: int) -> int:
        value, handle = ctypes.c_int(), ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(handle), device), "cuDeviceGet")
        self._check(self.cuda.cuDeviceGetAttribute(ctypes.byref(value), attribute, handle), "cuDeviceGetAttribute")
        return value.value

    def stamp(self, slot: int) -> None:
        """The kernel launched on torch's current stream (a node of the graph under capture), a normal launch, its SM 0 block
        writing stamp `slot` (0 before, 1 after)."""
        import torch

        pointer = ctypes.c_uint64(self.out.data_ptr() + 16 * slot)
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(pointer), ctypes.c_void_p))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(self.cuda.cuLaunchKernel(self.function, self.sms, 1, 1, 1, 1, 1, 0, stream, args, None),
                    "cuLaunchKernel")

    def clear(self) -> None:
        """Both stamps zeroed, on the current stream, so a stamp a replay did not write reads as zero."""
        self.out.zero_()

    def read(self) -> tuple[int, int, int, int]:
        """The two stamps as (start ns, start cycles, end ns, end cycles), read once (the stream synchronized by the
        caller)."""
        start_ns, start_cycles, end_ns, end_cycles = (int(v) for v in self.out.tolist())
        return start_ns, start_cycles, end_ns, end_cycles

    def clock(self, stamps: tuple[int, int, int, int]) -> tuple[float, float]:
        """The call's SM clock between the two stamps of `stamps` (the pair its time comes from) and the card's
        default, GHz."""
        start_ns, start_cycles, end_ns, end_cycles = stamps
        return (end_cycles - start_cycles) / (end_ns - start_ns), self.default_ghz


_driver: _Driver | None = None


def driver() -> _Driver:
    """The process's stamps, loaded once."""
    global _driver
    if _driver is None:
        _driver = _Driver()
    return _driver


def throttled(ghz: float | None, default_ghz: float | None) -> bool:
    """Whether a call ran throttled: its SM clock under `THROTTLE` of the card's default (unknown is never throttled)."""
    return ghz is not None and bool(default_ghz) and ghz < THROTTLE * default_ghz
