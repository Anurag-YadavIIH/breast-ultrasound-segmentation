"""Figure for the README: Phase 3 Dice differences vs raw, with 95 % CIs and the +/- 0.02 band.

    python scripts/plot_study.py

Reads reports/study/tests.csv (written by analyze_study.py); writes
reports/figures/study_dice_differences.png. Plots only the numbers in that file.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
INK = "#1f2933"  # one series, so one ink; no categorical colours needed
BAND = "#e4e7eb"
NAMES = {"srad": "SRAD", "bilateral": "Bilateral", "clahe": "CLAHE"}


def main() -> None:
    with (REPO / "reports/study/tests.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.axvspan(-0.02, 0.02, color=BAND, zorder=0)
    ax.axvline(0, color="#9aa5b1", lw=1, zorder=1)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        m, lo, hi = float(r["mean_diff"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.plot([lo, hi], [y, y], color=INK, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(m, y, "o", color=INK, ms=8, zorder=3)
        ax.text(0.031, y, f"{m:+.4f}  [{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{NAMES.get(r['arm'], r['arm'])} vs raw" for r in reversed(rows)])
    ax.set_xlim(-0.04, 0.07)
    ax.set_ylim(-0.6, len(rows) + 0.25)
    ax.set_xlabel("Mean per-image Dice difference (95 % cluster bootstrap CI)")
    ax.text(
        0,
        len(rows) + 0.15,
        "pre-registered 'no meaningful change' band (±0.02)",
        ha="center",
        va="top",
        fontsize=8,
        color="#52606d",
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        "Despeckling and CLAHE vs raw images: 631 lesion images, 60 U-Net runs",
        fontsize=10,
        loc="left",
    )
    fig.tight_layout()
    out = REPO / "reports/figures/study_dice_differences.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
