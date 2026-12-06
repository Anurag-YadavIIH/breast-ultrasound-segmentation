"""End to end on synthetic BUSI: train and save a model, then the full Phase 5 benchmark."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    """Run a script; on failure, show its stderr instead of only the exit code."""
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert res.returncode == 0, f"{Path(cmd[1]).name} failed:\n{res.stderr[-3000:]}"


def test_train_export_and_benchmark(busi_root: Path, tmp_path: Path) -> None:
    for mod in ("torch", "monai", "onnxruntime", "onnxscript", "psutil"):
        pytest.importorskip(mod)
    rep = tmp_path / "rep"
    run(
        [
            PY,
            str(REPO / "scripts/run_audit.py"),
            "--data-root",
            str(busi_root),
            "--out",
            str(rep),
            "--labels-dir",
            str(tmp_path),
        ]
    )
    run([PY, str(REPO / "scripts/make_study_set.py"), "--audit-dir", str(rep / "audit")])
    weights = tmp_path / "model" / "raw_fold0_seed0.pt"
    run(
        [
            PY,
            str(REPO / "scripts/train_export_model.py"),
            "--data-root",
            str(busi_root),
            "--study-set",
            str(rep / "audit/study_set.csv"),
            "--epochs",
            "1",
            "--image-size",
            "32",
            "--out",
            str(weights),
        ]
    )
    meta = json.loads(weights.with_suffix(".json").read_text())
    assert meta["smoke_test"] is True and len(meta["weights_sha256"]) == 64

    cfg = (
        (REPO / "configs/inference.yaml")
        .read_text()
        .replace("path: outputs/model/raw_fold0_seed0.pt", f"path: {weights.as_posix()}")
        .replace("max_frames: 100", "max_frames: 3")
    )
    (tmp_path / "inf.yaml").write_text(cfg)
    run(
        [
            PY,
            str(REPO / "scripts/benchmark_inference.py"),
            "--data-root",
            str(busi_root),
            "--study-set",
            str(rep / "audit/study_set.csv"),
            "--config",
            str(tmp_path / "inf.yaml"),
            "--out",
            str(rep),
            "--iterations",
            "3",
        ]
    )
    with (rep / "inference/benchmarks.csv").open() as fh:
        engines = {r["engine"]: r for r in csv.DictReader(fh)}
    assert {"torch-cpu-fp32", "ort-cpu-fp32", "ort-cpu-int8"} <= set(engines)
    report = (rep / "inference.md").read_text()
    assert "(edge proxy)" in report and chr(0x2014) not in report
    assert (weights.parent / "model_int8.onnx").exists()
