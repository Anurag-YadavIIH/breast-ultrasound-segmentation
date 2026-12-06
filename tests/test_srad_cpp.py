"""The C++ SRAD must give the same result as the NumPy SRAD (Phase 6)."""

import numpy as np
import pytest

from sonoseg.filters.srad import cpp_available, estimate_q0, srad, srad_float, srad_step

pytestmark = pytest.mark.skipif(not cpp_available(), reason="C++ extension not built")


def image(shape: tuple[int, int] = (120, 150), seed: int = 0) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    raw = cv2.GaussianBlur(rng.rayleigh(1.0, shape).astype(np.float32), (0, 0), 1.5)
    img = np.clip(raw / raw.mean() * 110, 0, 255).astype(np.uint8)
    img[: shape[0] // 6] = 0  # black band like the area outside the scan: q is inf/nan there
    img[:, shape[1] // 2 :] = np.clip(img[:, shape[1] // 2 :].astype(int) + 80, 0, 255)  # edge
    return np.asarray(img, dtype=np.uint8)


def test_full_filter_matches_numpy_exactly() -> None:
    img = image()
    a, b = srad_float(img, "numpy"), srad_float(img, "cpp")
    # Same float32 maths in the same order, and no fused multiply-add, so we expect identical
    # results; the tolerance only guards against a compiler that rounds differently.
    assert np.abs(a - b).max() <= 1e-6
    assert np.array_equal(srad(img), srad(img, backend="cpp"))


def test_single_step_matches() -> None:
    from sonoseg import _srad_cpp

    img = np.maximum(image((40, 50)).astype(np.float32) / 255, np.float32(1e-3))
    q0 = estimate_q0(img)
    assert (
        np.abs(srad_step(img, q0 * q0, 0.5) - _srad_cpp.srad_step(img, q0 * q0, 0.5)).max() <= 1e-6
    )


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (2, 2), (3, 64)])
def test_tiny_and_thin_images(shape: tuple[int, int]) -> None:
    # Edge replication must work when the image is only one or two pixels wide or tall.
    rng = np.random.default_rng(1)
    img = rng.integers(10, 250, shape, dtype=np.uint8)
    assert (
        np.abs(srad_float(img, "numpy", iterations=5) - srad_float(img, "cpp", iterations=5)).max()
        <= 1e-6
    )


def test_non_contiguous_input_is_handled() -> None:
    from sonoseg import _srad_cpp

    img = np.ascontiguousarray(image((60, 80)) / 255 + 0.01, dtype=np.float32)
    view = img.T  # a transposed view is not C-contiguous; pybind11 must copy it correctly
    out = _srad_cpp.srad_iterations(view, 0.2, 3, 0.5, 1 / 6)
    expected = _srad_cpp.srad_iterations(np.ascontiguousarray(view), 0.2, 3, 0.5, 1 / 6)
    assert np.array_equal(out, expected)


def test_input_array_is_not_modified() -> None:
    from sonoseg import _srad_cpp

    img = np.ascontiguousarray(image((30, 40)) / 255 + 0.01, dtype=np.float32)
    before = img.copy()
    _srad_cpp.srad_iterations(img, 0.2, 5, 0.5, 1 / 6)
    assert np.array_equal(img, before)


def test_rejects_wrong_dimensions() -> None:
    from sonoseg import _srad_cpp

    with pytest.raises(ValueError):
        _srad_cpp.srad_iterations(np.zeros((2, 3, 4), np.float32), 0.2, 1, 0.5, 1 / 6)


def test_unknown_backend() -> None:
    with pytest.raises(ValueError):
        srad(image(), backend="cuda")


def test_benchmark_script(busi_root, tmp_path) -> None:  # type: ignore[no-untyped-def]
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    py = sys.executable
    rep = tmp_path / "rep"
    for cmd in (
        [
            py,
            str(repo / "scripts/run_audit.py"),
            "--data-root",
            str(busi_root),
            "--out",
            str(rep),
            "--labels-dir",
            str(tmp_path),
        ],
        [py, str(repo / "scripts/make_study_set.py"), "--audit-dir", str(rep / "audit")],
        [
            py,
            str(repo / "scripts/benchmark_srad.py"),
            "--data-root",
            str(busi_root),
            "--study-set",
            str(rep / "audit/study_set.csv"),
            "--out",
            str(rep),
            "--n",
            "3",
            "--repeats",
            "1",
        ],
    ):
        res = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert res.returncode == 0, res.stderr[-2000:]
    report = (rep / "srad_cpp.md").read_text(encoding="utf-8")
    assert "uint8 output pixels that differ: 0 of" in report
    assert chr(0x2014) not in report
