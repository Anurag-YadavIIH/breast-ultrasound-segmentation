"""Phase 2: apply every filter to the study images, measure image quality, select arms.

Usage:
    python scripts/run_filters.py --data-root data/raw
    python scripts/run_filters.py --data-root /kaggle/input --workers 4

Writes:
    reports/filters.md                  the report, including the pre-registered arm selection
    reports/filters/metrics.csv         one row per image per filter
    reports/filters/summary.csv         one row per filter
    reports/figures/filters_grid.png    the same images under every filter
    reports/figures/filters_clahe_hist.png  what CLAHE does to one image's histogram
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle

from sonoseg.data.busi import Sample, discover, load_image, load_mask
from sonoseg.filters import DESPECKLERS, chain, get_filter
from sonoseg.metrics.image_quality import (
    QualityConfig,
    background_patch,
    distances,
    measure,
    select_arms,
)

REPO = Path(__file__).resolve().parents[1]
METRICS = ("enl", "speckle_index", "cnr", "border_sharpness")


def quality_config(cfg: dict[str, Any]) -> QualityConfig:
    m = cfg["metrics"]
    return QualityConfig(
        patch=m["patch"],
        patch_stride=m["patch_stride"],
        patch_exclude_margin=m["patch_exclude_margin"],
        ring_inner=m["ring_inner"],
        ring_outer=m["ring_outer"],
        near_band=tuple(m["near_band"]),
        far_band=tuple(m["far_band"]),
        min_far_step=m["min_far_step"],
    )


def pipelines(cfg: dict[str, Any]) -> dict[str, Any]:
    """Every pipeline measured: each filter alone, plus CLAHE after each despeckler.

    Why CLAHE after every despeckler and not only the best: the best is only known after
    measuring, and CLAHE is cheap, so measuring all avoids a second pass over the images.
    """
    f = {name: get_filter(name, params) for name, params in cfg["filters"].items()}
    out: dict[str, Any] = dict(f)
    for name in DESPECKLERS:
        if name in f and "clahe" in f:
            out[f"{name}+clahe"] = chain(f[name], f["clahe"])
    return out


def process(job: tuple[Sample, dict[str, Any]]) -> list[dict[str, Any]]:
    """All pipelines and metrics for one image. Top-level so worker processes can run it."""
    sample, cfg = job
    q = quality_config(cfg)
    raw = load_image(sample)
    mask = load_mask(sample, raw.shape)
    corner = background_patch(raw, mask, q.patch, q.patch_stride, q.patch_exclude_margin)
    dist = distances(mask) if mask.any() else None  # once per image, reused by every filter
    rows = []
    for name, f in pipelines(cfg).items():
        start = time.perf_counter()
        out = f(raw)
        ms = 1000 * (time.perf_counter() - start)
        rows.append(
            {
                "sample_id": sample.sample_id,
                "label": sample.label,
                "filter": name,
                **measure(out, mask, corner, q, dist),
                "ms": ms,
                "patch_y": -1 if corner is None else corner[0],
                "patch_x": -1 if corner is None else corner[1],
            }
        )
    return rows


def cluster_bootstrap_ci(
    diffs: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float]:
    """95 % CI for a mean difference, resampling whole near-duplicate clusters.

    Why clusters: copies of one scan are not independent, so resampling images one by one
    would make the interval too narrow (same reasoning as PREREGISTRATION section 8).
    """
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=diffs, minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids)).astype(float)
    picks = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(
    rows: list[dict[str, Any]], clusters: dict[str, int], seed: int
) -> tuple[list[dict[str, Any]], dict[str, tuple[float, float]]]:
    by: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by[r["filter"]][r["sample_id"]] = r
    raw = by["none"]
    summary: list[dict[str, Any]] = []
    sel_stats: dict[str, tuple[float, float]] = {}
    for name, per in by.items():
        lesion = [s for s, r in per.items() if r["label"] != "normal"]
        row: dict[str, Any] = {"filter": name, "n_images": len(per), "n_lesion": len(lesion)}
        for m in METRICS:
            pool = lesion if m in ("cnr", "border_sharpness") else list(per)
            vals = np.array([per[s][m] for s in pool], dtype=float)
            vals = vals[np.isfinite(vals)]
            row[f"{m}_mean"] = float(vals.mean()) if vals.size else float("nan")
            row[f"{m}_median"] = float(np.median(vals)) if vals.size else float("nan")
            row[f"{m}_n"] = int(vals.size)
        # Paired CNR gain over raw, on lesion images where both are defined.
        paired = [s for s in lesion if np.isfinite(per[s]["cnr"]) and np.isfinite(raw[s]["cnr"])]
        d = np.array([per[s]["cnr"] - raw[s]["cnr"] for s in paired])
        cl = np.array([clusters[s] for s in paired])
        row["cnr_gain_mean"] = float(d.mean()) if d.size else float("nan")
        lo, hi = cluster_bootstrap_ci(d, cl, 2000, seed) if d.size else (np.nan, np.nan)
        row["cnr_gain_ci_lo"], row["cnr_gain_ci_hi"] = lo, hi
        # Edge ratio: mean border sharpness relative to raw, on the same images.
        both = [
            s
            for s in lesion
            if np.isfinite(per[s]["border_sharpness"]) and np.isfinite(raw[s]["border_sharpness"])
        ]
        num = np.mean([per[s]["border_sharpness"] for s in both]) if both else np.nan
        den = np.mean([raw[s]["border_sharpness"] for s in both]) if both else np.nan
        row["edge_ratio"] = float(num / den) if both and den > 0 else float("nan")
        row["ms_mean"] = float(np.mean([r["ms"] for r in per.values()]))
        summary.append(row)
        if name in DESPECKLERS:
            sel_stats[name] = (row["cnr_gain_mean"], row["edge_ratio"])
    order = ["none", *DESPECKLERS, "clahe", *[f"{d}+clahe" for d in DESPECKLERS]]
    summary.sort(key=lambda r: order.index(r["filter"]) if r["filter"] in order else 99)
    return summary, sel_stats


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


def figure_grid(
    samples: list[Sample],
    names: list[str],
    cfg: dict[str, Any],
    metrics: dict[tuple[str, str], dict[str, Any]],
    path: Path,
) -> None:
    pipes = pipelines(cfg)
    fig, axes = plt.subplots(
        len(samples), len(names), figsize=(2.3 * len(names), 2.5 * len(samples)), squeeze=False
    )
    for r, s in enumerate(samples):
        raw = load_image(s)
        mask = load_mask(s, raw.shape)
        border = mask.astype(np.uint8) - cv2.erode(mask.astype(np.uint8), np.ones((3, 3)))
        for c, name in enumerate(names):
            out = pipes[name](raw)
            rgb = np.stack([out] * 3, axis=-1)
            rgb[border.astype(bool)] = (255, 60, 60)
            m = metrics[(s.sample_id, name)]
            ax = axes[r][c]
            ax.imshow(rgb)
            if m["patch_y"] >= 0:
                p = cfg["metrics"]["patch"]
                ax.add_patch(
                    Rectangle((m["patch_x"], m["patch_y"]), p, p, fill=False, ec="cyan", lw=1)
                )
            ax.set_title(
                f"{name if r == 0 else ''}\n{s.sample_id if c == 0 else ''} "
                f"CNR {m['cnr']:.2f} ENL {m['enl']:.1f}",
                fontsize=7,
            )
            ax.axis("off")
    fig.suptitle("Red: lesion mask border. Cyan: background patch used for ENL.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_clahe_hist(sample: Sample, cfg: dict[str, Any], path: Path) -> None:
    raw = load_image(sample)
    out = get_filter("clahe", cfg["filters"]["clahe"])(raw)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for col, (img, title) in enumerate(((raw, "raw"), (out, "CLAHE"))):
        axes[0][col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0][col].set_title(f"{sample.sample_id}: {title}")
        axes[0][col].axis("off")
        axes[1][col].hist(img.ravel(), bins=64, range=(0, 255), color="grey")
        axes[1][col].set_xlabel("grey level")
        axes[1][col].set_ylabel("pixels")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "filters.yaml")
    parser.add_argument(
        "--study-set", type=Path, default=REPO / "reports" / "audit" / "study_set.csv"
    )
    parser.add_argument("--out", type=Path, default=REPO / "reports")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="first N images only (testing)")
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with args.study_set.open(encoding="utf-8") as fh:
        study = {r["sample_id"]: int(r["cluster"]) for r in csv.DictReader(fh)}
    samples = [s for s in discover(args.data_root) if s.sample_id in study]
    if args.limit:
        samples = samples[: args.limit]
    print(f"{len(samples)} study images, {len(pipelines(cfg))} pipelines")

    rows: list[dict[str, Any]] = []
    jobs = [(s, cfg) for s in samples]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            for k, part in enumerate(pool.map(process, jobs, chunksize=4), 1):
                rows.extend(part)
                if k % 50 == 0:
                    print(f"  {k}/{len(jobs)}", flush=True)
    else:
        for k, job in enumerate(jobs, 1):
            rows.extend(process(job))
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)

    out_dir, fig_dir = args.out / "filters", args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "metrics.csv", rows)
    summary, sel_stats = summarise(rows, study, cfg["grid"]["seed"])
    write_csv(out_dir / "summary.csv", summary)
    chosen, candidates = select_arms(
        sel_stats, cfg["selection"]["edge_keep"], cfg["selection"]["n_arms"]
    )

    # Figures: a seeded random draw of lesion images, so the examples are not cherry-picked.
    rng = np.random.default_rng(cfg["grid"]["seed"])
    lesion = [s for s in samples if s.label != "normal"]
    pick = [
        lesion[i]
        for i in sorted(
            rng.choice(len(lesion), min(cfg["grid"]["n_images"], len(lesion)), replace=False)
        )
    ]
    best = chosen[0] if chosen else None
    names = ["none", *DESPECKLERS, "clahe", *([f"{best}+clahe"] if best else [])]
    lookup = {(r["sample_id"], r["filter"]): r for r in rows}
    figure_grid(pick, names, cfg, lookup, fig_dir / "filters_grid.png")
    figure_clahe_hist(pick[0], cfg, fig_dir / "filters_clahe_hist.png")

    write_report(args, cfg, samples, summary, candidates, chosen)
    print(f"Selected arms: {chosen}")
    print(f"Wrote {args.out / 'filters.md'}")


def rank_key(c: Any) -> float:
    return -c.cnr_gain if np.isfinite(c.cnr_gain) else 9.0


def fmt(x: float, nd: int = 3) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"


def write_report(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    samples: list[Sample],
    summary: list[dict[str, Any]],
    candidates: list[Any],
    chosen: list[str],
) -> None:
    cfg_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()[:12]
    n_lesion = sum(s.label != "normal" for s in samples)
    lines = [
        "# Phase 2: speckle filtering and contrast enhancement",
        "",
        "Generated by `scripts/run_filters.py`. Do not edit by hand: rerun the script instead.",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} on Python "
        f"{platform.python_version()}",
        f"- Config: `{args.config.name}` (sha256 prefix `{cfg_hash}`); parameters were fixed "
        "before any metric was computed",
        f"- Images: {len(samples)} from `reports/audit/study_set.csv` ({n_lesion} with lesions)",
        "",
        "## Metrics",
        "",
        "- ENL (mean squared over variance) and speckle index (std over mean) in a 32 px",
        "  background patch, chosen once per image on the raw image and reused for every filter.",
        "  Higher ENL and lower speckle index mean less speckle. All images.",
        "- CNR: lesion vs a tissue ring 5 to 20 px outside the mask. Lesion images only.",
        "- Border sharpness: grey-level step 1 to 3 px either side of the mask border divided by",
        "  the step 8 to 15 px either side. Lower means a more blurred border. Lesion images only;",
        f"  skipped where the far step is under {cfg['metrics']['min_far_step']} grey levels.",
        "- CNR gain: paired mean of (filter CNR minus raw CNR), with a 95 % cluster bootstrap",
        "  CI (2,000 resamples of near-duplicate clusters).",
        "- Edge ratio: mean border sharpness divided by raw's, on the same images.",
        "",
        "These are proxies. Higher CNR does not guarantee better segmentation, which is what",
        "Phase 3 tests.",
        "",
        "## Results",
        "",
        "| pipeline | ENL (median) | speckle index (median) | CNR (mean) | CNR gain [95 % CI] "
        "| edge ratio | ms per image |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| {r['filter']} | {fmt(r['enl_median'], 1)} | {fmt(r['speckle_index_median'])} | "
            f"{fmt(r['cnr_mean'])} | {fmt(r['cnr_gain_mean'])} "
            f"[{fmt(r['cnr_gain_ci_lo'])}, {fmt(r['cnr_gain_ci_hi'])}] | "
            f"{fmt(r['edge_ratio'])} | {fmt(r['ms_mean'], 1)} |"
        )
    n_edge = next(r["border_sharpness_n"] for r in summary if r["filter"] == "none")
    lines += [
        "",
        f"Border sharpness was defined for {n_edge} of {n_lesion} lesion images on the raw image.",
        f"Timings: wall clock per image while {args.workers} worker process(es) ran in parallel"
        f" on {platform.system()} {platform.machine()}. Parallel workers compete for CPU and",
        "memory, so these show relative cost between filters only, not real speed. Phase 5 and",
        "Phase 6 measure speed properly.",
        "",
        "## Pre-registered arm selection (PREREGISTRATION section 4)",
        "",
        f"Rule: drop despecklers with edge ratio below {cfg['selection']['edge_keep']}, rank the",
        f"rest by CNR gain, take the top {cfg['selection']['n_arms']}.",
        "",
        "| despeckler | CNR gain | edge ratio | status |",
        "|---|---|---|---|",
        *[
            f"| {c.name} | {fmt(c.cnr_gain)} | {fmt(c.edge_ratio)} | {c.reason} |"
            for c in sorted(
                candidates, key=lambda c: -c.cnr_gain if np.isfinite(c.cnr_gain) else 9.0
            )
        ],
        "",
        f"**Selected arms: {', '.join(chosen) if chosen else 'none qualified'}.** These must be",
        "recorded in PREREGISTRATION section 10 before any Phase 3 training run.",
        "",
        "## Figures",
        "",
        "- `figures/filters_grid.png`: a seeded random draw of lesion images under every",
        "  pipeline, with CNR and ENL per panel.",
        "- `figures/filters_clahe_hist.png`: one image and its histogram before and after CLAHE.",
        "",
        "## Limitations",
        "",
        "- BUSI images are already log-compressed and post-processed by the scanner, so speckle",
        "  is no longer purely multiplicative; this weakens SRAD's theoretical advantage.",
        "- Filter parameters are common defaults, not tuned; tuned filters could rank differently.",
        "- The mask border is hand-drawn, so border sharpness also reflects annotation accuracy;",
        "  this affects every filter equally because the raw ratio is the reference.",
        "- ENL and speckle index after CLAHE mostly reflect the contrast stretch, not speckle.",
        "",
    ]
    (args.out / "filters.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
