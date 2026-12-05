"""End to end: audit, study set, tiny training run, resume, and analysis on planted results."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


@pytest.fixture(scope="module")
def audited(busi_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("rep")
    subprocess.run(
        [
            PY,
            str(REPO / "scripts/run_audit.py"),
            "--data-root",
            str(busi_root),
            "--out",
            str(out),
            "--labels-dir",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [PY, str(REPO / "scripts/make_study_set.py"), "--audit-dir", str(out / "audit")],
        check=True,
        capture_output=True,
    )
    return out


def test_training_smoke_and_resume(busi_root: Path, audited: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    cmd = [
        PY,
        str(REPO / "scripts/train_study.py"),
        "--data-root",
        str(busi_root),
        "--study-set",
        str(audited / "audit/study_set.csv"),
        "--out",
        str(tmp_path),
        "--epochs",
        "1",
        "--image-size",
        "32",
        "--arms",
        "raw",
        "srad",
        "--folds",
        "1",
        "--seeds",
        "0",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    run = tmp_path / "smoke/runs/srad/fold1_seed0"
    meta = json.loads((run / "run.json").read_text())
    assert meta["smoke_test"] is True and meta["config"]["train"]["epochs"] == 1
    with (run / "results.csv").open() as fh:
        assert len(list(csv.DictReader(fh))) == meta["n_test"]
    second = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert second.stdout.count("done earlier, skipped") == 2


def fake_runs(audited: Path, root: Path, seeds: list[int], effect: dict[str, float]) -> None:
    with (audited / "audit/study_set.csv").open() as fh:
        study = list(csv.DictReader(fh))
    rng = np.random.default_rng(0)
    base = {r["sample_id"]: rng.uniform(0.4, 0.9) for r in study}
    for arm, eff in effect.items():
        for seed in seeds:
            for fold in range(5):
                d = root / arm / f"fold{fold}_seed{seed}"
                d.mkdir(parents=True)
                rows = [r for r in study if int(r["fold"]) == fold]
                with (d / "results.csv").open("w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(
                        ["sample_id", "label", "dice", "iou", "hd95", "empty_pred", "any_fg"]
                    )
                    for r in rows:
                        les = r["label"] != "normal"
                        dv = base[r["sample_id"]] + eff + rng.normal(0, 0.002) if les else "nan"
                        w.writerow(
                            [r["sample_id"], r["label"], dv, dv, 5.0 if les else "nan", 0, int(les)]
                        )
                (d / "run.json").write_text(
                    json.dumps({"arm": arm, "fold": fold, "seed": seed, "smoke_test": False})
                )


def test_analysis_verdicts_on_planted_effects(audited: Path, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    fake_runs(audited, runs, [0, 1], {"raw": 0.0, "srad": 0.10, "bilateral": 0.0, "clahe": 0.0})
    subprocess.run(
        [
            PY,
            str(REPO / "scripts/analyze_study.py"),
            "--runs",
            str(runs),
            "--study-set",
            str(audited / "audit/study_set.csv"),
            "--images-csv",
            str(audited / "audit/images.csv"),
            "--out",
            str(tmp_path),
            "--n-boot",
            "2000",
        ],
        check=True,
        capture_output=True,
    )
    with (tmp_path / "study/tests.csv").open() as fh:
        v = {r["arm"]: r["verdict"] for r in csv.DictReader(fh)}
    assert v["srad"] == "changes Dice"
    assert v["bilateral"] == "no meaningful change"
    report = (tmp_path / "study.md").read_text()
    assert "Runs: 40" in report and chr(0x2014) not in report


def test_analysis_refuses_unequal_seeds(audited: Path, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    fake_runs(audited, runs, [0], {"raw": 0.0, "srad": 0.0, "bilateral": 0.0})
    fake_runs(audited, runs, [0, 1], {"clahe": 0.0})
    res = subprocess.run(
        [
            PY,
            str(REPO / "scripts/analyze_study.py"),
            "--runs",
            str(runs),
            "--study-set",
            str(audited / "audit/study_set.csv"),
            "--images-csv",
            str(audited / "audit/images.csv"),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0 and "different seeds" in res.stderr
