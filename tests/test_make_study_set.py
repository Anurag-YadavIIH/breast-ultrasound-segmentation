import csv
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_study_set_drops_cross_class_and_keeps_folds(busi_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    run = [sys.executable, str(REPO / "scripts" / "run_audit.py")]
    subprocess.run(
        [*run, "--data-root", str(busi_root), "--out", str(out), "--labels-dir", str(tmp_path)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "make_study_set.py"),
            "--audit-dir",
            str(out / "audit"),
        ],
        check=True,
        capture_output=True,
    )
    with (out / "audit" / "study_set.csv").open(encoding="utf-8") as fh:
        kept = {r["sample_id"]: r for r in csv.DictReader(fh)}
    with (out / "audit" / "folds.csv").open(encoding="utf-8") as fh:
        folds = {r["sample_id"]: r["fold"] for r in csv.DictReader(fh)}
    # benign_4 and malignant_2 are the planted cross-class pair: both go, nothing else does.
    assert "benign_4" not in kept and "malignant_2" not in kept
    assert len(kept) == 18
    assert all(kept[s]["fold"] == folds[s] for s in kept)
