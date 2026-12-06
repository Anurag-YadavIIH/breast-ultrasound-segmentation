import pytest

pytest.importorskip("psutil")

from sonoseg.infer.bench import peak_process_mb, summarise, time_calls  # noqa: E402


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
    before = peak_process_mb()
    block = bytearray(64 * 2**20)  # 64 MB
    block[::4096] = b"x" * len(block[::4096])  # touch every page so it is really resident
    assert peak_process_mb() >= before + 50
