import pytest

pytest.importorskip("psutil")

from sonoseg.infer.bench import summarise, time_calls  # noqa: E402


def test_time_calls_counts_and_skips_warmup() -> None:
    seen: list[int] = []
    times = time_calls(seen.append, warmup=3, iterations=5)
    assert len(times) == 5 and len(seen) == 8  # warm-up calls happen but are not timed
    assert all(t >= 0 for t in times)


def test_summarise() -> None:
    s = summarise([10.0] * 19 + [30.0])
    assert s["ms_mean"] == pytest.approx(11.0)
    assert s["ms_median"] == 10.0
    assert s["ms_p95"] > 10.0
    assert s["fps_mean"] == pytest.approx(1000 / 11)


def test_peak_memory_is_positive_and_grows() -> None:
    # Why a fresh process: the function reports a high-water mark, and inside pytest earlier
    # tests (PyTorch, ONNX) may already have pushed the peak far above what this test allocates.
    import subprocess
    import sys

    code = (
        "from sonoseg.infer.bench import peak_process_mb\n"
        "before = peak_process_mb()\n"
        "block = bytearray(256 * 2**20)\n"
        "block[::4096] = b'x' * len(block[::4096])\n"
        "print(before, peak_process_mb())\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    before, after = map(float, out.stdout.split())
    assert before > 0 and after >= before + 200
