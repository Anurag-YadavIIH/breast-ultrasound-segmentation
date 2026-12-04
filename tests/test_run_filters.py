"""End-to-end: audit, study set, then the filter comparison on synthetic BUSI."""

import csv
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_run_filters_end_to_end(busi_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    py = sys.executable
    subprocess.run(
        [
            py,
            str(REPO / "scripts/run_audit.py"),
            "--data-root",
            str(busi_root),
            "--out",
            str(out),
            "--labels-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [py, str(REPO / "scripts/make_study_set.py"), "--audit-dir", str(out / "audit")],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            py,
            str(REPO / "scripts/run_filters.py"),
            "--data-root",
            str(busi_root),
            "--out",
            str(out),
            "--study-set",
            str(out / "audit/study_set.csv"),
            "--workers",
            "2",
        ],
        check=True,
        capture_output=True,
    )
    report = (out / "filters.md").read_text(encoding="utf-8")
    assert "Selected arms:" in report
    assert chr(0x2014) not in report
    with (out / "filters/summary.csv").open(encoding="utf-8") as fh:
        names = {r["filter"] for r in csv.DictReader(fh)}
    assert {"none", "srad", "clahe", "srad+clahe"} <= names
    with (out / "filters/metrics.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 18 * len(names)  # 18 study images x every pipeline
    assert (out / "figures/filters_grid.png").exists()
    assert (out / "figures/filters_clahe_hist.png").exists()
