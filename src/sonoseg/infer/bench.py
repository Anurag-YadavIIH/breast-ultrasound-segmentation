"""Timing and memory helpers for the inference benchmarks."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psutil


def time_calls(
    fn: Callable[[int], object],
    warmup: int,
    iterations: int,
    sync: Callable[[], None] | None = None,
) -> list[float]:
    """Milliseconds per call for `iterations` calls, after `warmup` untimed calls.

    fn receives the call index, so it can cycle through different real frames instead of
    timing the same cached input. sync (torch.cuda.synchronize on GPU) runs before each clock
    read: GPU work is queued asynchronously, and without it the timer would stop before the
    GPU has finished.
    """
    for i in range(warmup):
        fn(i)
    if sync:
        sync()
    times = []
    for i in range(iterations):
        start = time.perf_counter()
        fn(i)
        if sync:
            sync()
        times.append(1000.0 * (time.perf_counter() - start))
    return times


def summarise(times: list[float]) -> dict[str, float]:
    a = np.asarray(times)
    mean = float(a.mean())
    return {
        "ms_mean": mean,
        "ms_median": float(np.median(a)),
        "ms_p95": float(np.percentile(a, 95)),
        "fps_mean": 1000.0 / mean,
    }


def peak_process_mb() -> float:
    """Peak resident memory of this process so far, in MB (includes Python and libraries).

    Windows: the peak working set, per process. Linux: VmHWM from /proc/self/status, the
    high-water mark of this program's memory. Why not ru_maxrss on Linux: it survives exec, so
    a child process started by the benchmark would report its parent's larger peak (we hit
    exactly this: every engine showed the same number). macOS: ru_maxrss in bytes.
    """
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return float(info.peak_wset) / 2**20
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 2**10  # value is in kB
    # Why the platform check: the resource module does not exist on Windows. mypy reads
    # sys.platform checks, so it skips this part when type-checking on Windows.
    if sys.platform == "win32":
        raise RuntimeError("psutil did not report peak_wset on Windows")
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 2**20
