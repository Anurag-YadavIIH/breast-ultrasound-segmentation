"""Figures for reports/REPORT.md.

    python scripts/make_report_figures.py               # every figure
    python scripts/make_report_figures.py --csv-only    # only the figures built from CSVs

CSV figures read the committed results in reports/ and nothing else. The two image figures
(segmentation examples, filter comparison) also need BUSI in data/raw and the Phase 3 runs in
outputs/study/runs; without them they are skipped with a message. Every number printed on a
figure is read or computed from those files here, never typed in.

Writes reports/figures/report_*.png.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "figures"

# One palette for every report figure (validated reference palette, light mode).
INK = "#191919"  # titles, labels, values
INK2 = "#666666"  # secondary text, reference lines
GRID = "#e5e5e5"
BLUE = "#257de0"  # first series
ORANGE = "#f47230"  # second series
GREY = "#a0a0a0"  # de-emphasised marks

ENGINE_NAMES = {
    "torch-gpu-fp32": "PyTorch, GPU, fp32",
    "torch-gpu-fp16": "PyTorch, GPU, fp16",
    "torch-cpu-fp32": "PyTorch, CPU, fp32",
    "ort-cpu-fp32": "ONNX Runtime, CPU, fp32",
    "ort-cpu-int8": "ONNX Runtime, CPU, INT8",
}
FILTER_NAMES = {
    "none": "Raw",
    "median": "Median",
    "bilateral": "Bilateral",
    "anisotropic": "Anisotropic diffusion",
    "srad": "SRAD",
    "nlm": "Non-local means",
    "clahe": "CLAHE",
}
# The first image of the Phase 2 comparison grid (reports/figures/filters_grid.png), which
# was a seeded random draw; reused so the filter figure is not hand-picked.
FILTER_EXAMPLE = "benign_55"
# Segmentation examples: lesion images at these percentiles of seed-averaged raw-arm Dice.
PERCENTILES = (90, 50, 25, 10)


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "legend.frameon": False,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig: Any, name: str) -> None:
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path.relative_to(REPO)}")


# ---------------------------------------------------------------- figures from CSVs


def fig_leakage() -> None:
    rows = read_csv(REPO / "reports/audit/leakage.csv")
    n_images = len(read_csv(REPO / "reports/audit/images.csv"))
    naive = [int(r["leaky_images"]) for r in rows if r["split"] == "naive"]
    grouped = [int(r["leaky_images"]) for r in rows if r["split"] == "grouped"]
    mean = statistics.mean(naive)

    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.scatter(naive, [1] * len(naive), s=40, color=BLUE, zorder=3)
    ax.scatter(grouped, [0] * len(grouped), s=40, color=BLUE, zorder=3)
    ax.plot([mean, mean], [0.8, 1.2], color=INK, lw=2)
    ax.annotate(
        f"mean {mean:.1f} images ({100 * mean / n_images:.0f} % of {n_images})",
        (mean, 1.22),
        ha="center",
        va="bottom",
        fontsize=9,
    )
    ax.annotate("0", (grouped[0], 0.15), ha="center", va="bottom", fontsize=9)
    ax.set_yticks([0, 1], ["Grouped folds\n(used here)", "Random 5-fold split\n(10 seeds)"])
    ax.set_ylim(-0.5, 1.7)
    ax.set_xlim(-10, n_images * 0.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Images with a near-duplicate in their own training set")
    ax.set_title("Near-duplicate leakage: random split vs grouped folds", loc="left")
    save(fig, "report_leakage.png")


def fig_filter_tradeoff() -> None:
    rows = {r["filter"]: r for r in read_csv(REPO / "reports/filters/summary.csv")}
    cfg = yaml.safe_load((REPO / "configs/filters.yaml").read_text(encoding="utf-8"))
    edge_keep = float(cfg["selection"]["edge_keep"])
    selected = {"srad", "bilateral"}  # chosen by the rule; see reports/filters.md

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(edge_keep, color=INK2, lw=1, ls="--")
    ax.annotate(
        f"selection threshold: edge ratio {edge_keep}",
        (0.065, edge_keep + 0.003),
        fontsize=8,
        color=INK2,
        ha="right",
        va="bottom",
    )
    # (dx, dy, alignment) per label, so labels of nearby points do not overlap.
    offsets = {"none": (-8, -14, "right"), "nlm": (0, 9, "center"), "anisotropic": (8, -14, "left")}
    for name in FILTER_NAMES:
        r = rows[name]
        x, y = float(r["cnr_gain_mean"]), float(r["edge_ratio"])
        lo, hi = float(r["cnr_gain_ci_lo"]), float(r["cnr_gain_ci_hi"])
        color = BLUE if name in selected else GREY
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="o", ms=7, color=color, lw=1.2)
        dx, dy, ha = offsets.get(name, (6, 6, "left"))
        ax.annotate(
            FILTER_NAMES[name],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=9,
            fontweight="bold" if name in selected else "normal",
        )
    ax.set_xlabel("Change in lesion CNR vs raw (mean, 95 % CI)")
    ax.set_ylabel("Edge ratio (1.0 = border sharpness kept)")
    ax.set_title("Speckle filters: contrast gain vs border sharpness", loc="left")
    ax.text(
        1.0,
        -0.18,
        "Blue: the two filters chosen by the pre-registered rule.",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=INK2,
    )
    save(fig, "report_filter_tradeoff.png")


def fig_dice_paired() -> None:
    rows = read_csv(REPO / "reports/study/per_image.csv")
    tests = {r["arm"]: r for r in read_csv(REPO / "reports/study/tests.csv")}
    raw = np.array([float(r["dice_raw"]) for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharex=True, sharey=True)
    for ax, arm in zip(axes, ("srad", "bilateral", "clahe"), strict=True):
        other = np.array([float(r[f"dice_{arm}"]) for r in rows])
        ok = ~np.isnan(raw) & ~np.isnan(other)
        diff = float(np.mean(other[ok] - raw[ok]))
        # Cross-check: the mean must match the pre-registered analysis output.
        assert abs(diff - float(tests[arm]["mean_diff"])) < 1e-4, (arm, diff)
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
        ax.scatter(raw[ok], other[ok], s=7, color=BLUE, alpha=0.45, linewidths=0)
        change = f"{diff:+.4f}".replace("-", "\u2212")  # typographic minus sign
        ax.set_title(f"{FILTER_NAMES[arm]}: mean change {change}", fontsize=10)
        ax.set_xlabel("Dice, raw images")
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Dice, filtered images")
    fig.suptitle(
        f"Per-image Dice with and without filtering ({int(ok.sum())} lesion images)",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.text(
        0.98,
        -0.02,
        "Each dot is one image, Dice averaged over 3 seeds. Dots on the dashed line: no change.",
        ha="right",
        fontsize=8,
        color=INK2,
    )
    save(fig, "report_dice_paired.png")


def fig_latency() -> None:
    rows = read_csv(REPO / "reports/inference/benchmarks.csv")
    names = [ENGINE_NAMES[r["engine"]] for r in rows]
    mean = [float(r["ms_mean"]) for r in rows]
    p95 = [float(r["ms_p95"]) for r in rows]
    fps = [float(r["fps_mean"]) for r in rows]
    mem = [float(r["process_peak_mb"]) for r in rows]
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh(y, mean, height=0.55, color=BLUE)
    ax.scatter(p95, y, marker="|", s=250, color=INK, zorder=3, label="p95")
    for yi, m, p, f, mb in zip(y, mean, p95, fps, mem, strict=True):
        ax.annotate(
            f"{m:.1f} ms  ({f:.0f} FPS, {mb:.0f} MB)",
            (max(m, p), yi),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(y, names)
    ax.set_xlim(0, max(p95) * 1.75)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Milliseconds per frame (bar: mean; tick: 95th percentile)")
    ax.set_title("U-Net inference latency on a laptop (batch 1)", loc="left")
    ax.text(
        1.0,
        -0.28,
        "GPU: GTX 1050. CPU: 4-core Intel laptop CPU, an edge proxy. MB: process peak memory.",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=INK2,
    )
    save(fig, "report_latency.png")


def fig_srad_speed() -> None:
    rows = read_csv(REPO / "reports/srad_cpp/timings.csv")
    mp = np.array([float(r["megapixels"]) for r in rows])
    py = np.array([float(r["numpy_ms"]) for r in rows])
    cc = np.array([float(r["cpp_ms"]) for r in rows])
    speed = float(np.median(py / cc))
    differing = sum(int(r["uint8_pixels_differing"]) for r in rows)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.scatter(mp, py, s=22, color=ORANGE, label="NumPy")
    ax.scatter(mp, cc, s=22, color=BLUE, label="C++ (pybind11)")
    ax.set_xlabel("Image size (megapixels)")
    ax.set_ylabel("Milliseconds per image")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    ax.set_title(f"SRAD runtime per image: median {speed:.1f}x faster in C++", loc="left")
    ax.text(
        1.0,
        -0.2,
        f"{len(rows)} BUSI images, 50 iterations, single thread. "
        f"Output pixels that differ between versions: {differing}.",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=INK2,
    )
    save(fig, "report_srad_speed.png")


def fig_compounding() -> None:
    rows = read_csv(REPO / "reports/beamforming/metrics.csv")
    n = [int(r["n_angles"]) for r in rows]
    fwhm = [float(r["lateral_fwhm_mean_mm"]) for r in rows]
    psl = [float(r["lateral_psl_mean_db"]) for r in rows]
    c1 = [float(r["contrast_db_cyst0"]) for r in rows]
    c2 = [float(r["contrast_db_cyst1"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax = axes[0]
    ax.plot(n, fwhm, "-o", color=BLUE, lw=2, ms=6)
    ax.set_title("Lateral resolution (FWHM)", fontsize=10)
    ax.set_ylabel("mm (lower is better)")
    ax.set_ylim(0, None)
    ax = axes[1]
    ax.plot(n[1:], psl[1:], "-o", color=BLUE, lw=2, ms=6)
    ax.set_title("Peak side lobe", fontsize=10)
    ax.set_ylabel("dB (lower is better)")
    ax = axes[2]
    ax.plot(n, c1, "-o", color=BLUE, lw=2, ms=6, label="cyst at 20 mm")
    ax.plot(n, c2, "-o", color=ORANGE, lw=2, ms=6, label="cyst at 35 mm")
    ax.set_title("Cyst contrast", fontsize=10)
    ax.set_ylabel("dB (lower is better)")
    ax.legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.set_xlabel("Plane-wave angles compounded")
        ax.set_xticks(n)
    fig.suptitle(
        "Coherent plane-wave compounding (SIMULATED channel data)",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.text(
        0.98,
        -0.04,
        "Side lobe for 1 angle omitted: its edge-wave artefacts fall outside the measurement "
        "window (see reports/beamforming.md).",
        ha="right",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout()
    save(fig, "report_compounding.png")


# ---------------------------------------------------------------- figures from images


def fig_segmentation_examples(data_root: Path, runs: Path) -> None:
    from sonoseg.data.busi import discover, load_image, load_mask
    from sonoseg.metrics.segmentation import dice

    rows = [r for r in read_csv(REPO / "reports/study/per_image.csv") if r["dice_raw"]]
    folds = {r["sample_id"]: int(r["fold"]) for r in read_csv(REPO / "reports/audit/folds.csv")}
    values = np.array([float(r["dice_raw"]) for r in rows])
    picks = []
    for q in PERCENTILES:
        target = float(np.percentile(values, q))
        k = int(np.argmin(np.abs(values - target)))
        picks.append((q, rows[k]["sample_id"], rows[k]["label"]))
    samples = {s.sample_id: s for s in discover(data_root)}

    fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.6))
    for ax, (q, sid, label) in zip(axes, picks, strict=True):
        packed = np.load(runs / "raw" / f"fold{folds[sid]}_seed0" / "preds.npz")
        h, w = (int(v) for v in packed[f"{sid}__shape"])
        shape = (h, w)
        pred = np.unpackbits(packed[sid])[: h * w].reshape(shape).astype(bool)
        image = load_image(samples[sid])
        truth = load_mask(samples[sid], shape)
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.contour(truth.astype(float), levels=[0.5], colors=[BLUE], linewidths=1.6)
        if pred.any():
            ax.contour(pred.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.6)
        ax.set_title(f"{q}th percentile\n{label}, Dice {dice(pred, truth):.2f}", fontsize=10)
        ax.axis("off")
    handles = [
        Line2D([], [], color=BLUE, lw=2, label="Ground truth"),
        Line2D([], [], color=ORANGE, lw=2, label="U-Net prediction"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Segmentation examples, raw images (held-out fold, seed 0)",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "report_segmentation_examples.png")


def fig_filter_examples(data_root: Path) -> None:
    from sonoseg.data.busi import discover, load_image, load_mask
    from sonoseg.filters import get_filter

    cfg = yaml.safe_load((REPO / "configs/filters.yaml").read_text(encoding="utf-8"))
    sample = {s.sample_id: s for s in discover(data_root)}[FILTER_EXAMPLE]
    image = load_image(sample)
    mask = load_mask(sample, image.shape)
    ys, xs = np.nonzero(mask)
    m = 70  # crop margin in pixels around the lesion
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m, image.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m, image.shape[1])

    arms = ("none", "srad", "bilateral", "clahe")
    fig, axes = plt.subplots(1, len(arms), figsize=(3.2 * len(arms), 3.2))
    for ax, name in zip(axes, arms, strict=True):
        out = get_filter(name, cfg["filters"][name])(image)
        ax.imshow(out[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        ax.set_title(FILTER_NAMES[name], fontsize=10)
        ax.axis("off")
    fig.suptitle(
        f"The four study arms on one BUSI image ({FILTER_EXAMPLE}, cropped around the lesion)",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "report_filter_examples.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--runs", type=Path, default=REPO / "outputs" / "study" / "runs")
    ap.add_argument("--csv-only", action="store_true")
    args = ap.parse_args()
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_leakage()
    fig_filter_tradeoff()
    fig_dice_paired()
    fig_latency()
    fig_srad_speed()
    fig_compounding()
    if args.csv_only:
        return
    has_data = any(args.data_root.rglob("*.png")) if args.data_root.exists() else False
    if not has_data:
        print(f"Skipped image figures: no BUSI images under {args.data_root}")
        return
    fig_filter_examples(args.data_root)
    if (args.runs / "raw").exists():
        fig_segmentation_examples(args.data_root, args.runs)
    else:
        print(f"Skipped segmentation examples: no Phase 3 runs under {args.runs}")


if __name__ == "__main__":
    main()
