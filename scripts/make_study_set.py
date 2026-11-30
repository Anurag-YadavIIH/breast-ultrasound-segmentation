"""Apply the pre-registered exclusion rules and write the study image list.

Rule (docs/PREREGISTRATION.md, section 3): exclude every image flagged
`cross_class_duplicate` by the audit, because the same image carries two class labels and
nobody can know which one is right. Everything else is kept, including annotated images,
axilla views and possible needles.

Usage:
    python scripts/make_study_set.py

Reads reports/audit/images.csv and reports/audit/folds.csv; writes
reports/audit/study_set.csv and its .sha256. Folds are taken unchanged from folds.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXCLUDE_FLAGS = ("cross_class_duplicate",)


def build(images_csv: Path, folds_csv: Path) -> tuple[list[dict[str, str]], list[str]]:
    with images_csv.open(encoding="utf-8") as fh:
        flags = {r["sample_id"]: r["flags"].split(";") for r in csv.DictReader(fh)}
    with folds_csv.open(encoding="utf-8") as fh:
        folds = list(csv.DictReader(fh))
    kept, dropped = [], []
    for row in folds:
        if any(f in flags[row["sample_id"]] for f in EXCLUDE_FLAGS):
            dropped.append(row["sample_id"])
        else:
            kept.append(row)
    return kept, dropped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=REPO / "reports" / "audit")
    args = parser.parse_args(argv)
    kept, dropped = build(args.audit_dir / "images.csv", args.audit_dir / "folds.csv")
    out = args.audit_dir / "study_set.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(kept[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (args.audit_dir / "study_set.csv.sha256").write_text(f"{digest}  study_set.csv\n", "utf-8")
    by_label = Counter(r["label"] for r in kept)
    by_fold = Counter(r["fold"] for r in kept)
    print(f"Excluded {len(dropped)}: {', '.join(sorted(dropped))}")
    print(f"Kept {len(kept)}: " + ", ".join(f"{k} {v}" for k, v in sorted(by_label.items())))
    print("Per fold: " + ", ".join(f"{k}: {v}" for k, v in sorted(by_fold.items())))
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
