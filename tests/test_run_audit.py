"""End-to-end smoke test: the audit script runs on synthetic BUSI and writes every output."""

import csv
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_run_audit_end_to_end(busi_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "run_audit.py"),
            "--data-root",
            str(busi_root),
            "--out",
            str(out),
        ],
        check=True,
    )
    report = (out / "data_audit.md").read_text(encoding="utf-8")
    assert "| total | 20 |" in report
    assert chr(0x2014) not in report  # the no em dash rule applies to generated files too

    with (out / "audit" / "folds.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20
    by_id = {r["sample_id"]: r for r in rows}
    # Planted duplicates must share a fold.
    assert by_id["benign_1"]["fold"] == by_id["benign_2"]["fold"] == by_id["benign_3"]["fold"]
    assert by_id["benign_4"]["fold"] == by_id["malignant_2"]["fold"]

    digest = hashlib.sha256((out / "audit" / "folds.csv").read_bytes()).hexdigest()
    assert (out / "audit" / "folds.csv.sha256").read_text().startswith(digest)

    with (out / "audit" / "images.csv").open(encoding="utf-8") as fh:
        flags = {r["sample_id"]: r["flags"] for r in csv.DictReader(fh)}
    assert "multi_mask" in flags["benign_5"]
    assert "overlay_suspected" in flags["malignant_1"]
    assert "alignment_review" in flags["benign_6"]
    assert "cross_class_duplicate" in flags["malignant_2"]
    assert (out / "figures" / "audit_sizes_and_distances.png").exists()


def test_folds_are_identical_across_runs(busi_root: Path, tmp_path: Path) -> None:
    hashes = []
    for name in ("a", "b"):
        out = tmp_path / name
        subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts" / "run_audit.py"),
                "--data-root",
                str(busi_root),
                "--out",
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        hashes.append((out / "audit" / "folds.csv.sha256").read_text())
    assert hashes[0] == hashes[1]


def test_labels_are_read_and_scored(busi_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    labels = tmp_path / "labels"
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "run_audit.py"),
        "--data-root",
        str(busi_root),
        "--out",
        str(out),
        "--labels-dir",
        str(labels),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    report = (out / "data_audit.md").read_text(encoding="utf-8")
    assert "Not validated yet" in report and "Not reviewed yet" in report

    # Fill the templates as a reviewer would, then rerun.
    labels.mkdir()
    with (out / "audit" / "overlay_labels_template.csv").open(encoding="utf-8") as fh:
        ids = [r["sample_id"] for r in csv.DictReader(fh)]
    assert len(ids) == 20  # sample size is capped at the dataset size
    rows = ["sample_id,overlay,axilla,notes"]
    rows += [f"{sid},{'y' if sid == 'malignant_1' else 'n'},n," for sid in ids]
    (labels / "overlay_labels.csv").write_text("\n".join(rows), encoding="utf-8")
    (labels / "alignment_review.csv").write_text(
        "sample_id,misaligned,notes\nbenign_6,y,shifted right\n", encoding="utf-8"
    )
    subprocess.run(cmd, check=True, capture_output=True)
    report = (out / "data_audit.md").read_text(encoding="utf-8")
    assert "Images with a burned-in overlay: 1 of 20" in report
    assert "| new: coloured or glyph detector | 1 |" in report  # malignant_1 is a TP
    assert "judged misaligned: 1 (benign_6)" in report
