"""Phase 1: audit BUSI and build grouped folds.

Usage:
    python scripts/run_audit.py --data-root data/raw
    python scripts/run_audit.py --data-root /kaggle/input/breast-ultrasound-images-dataset

Writes:
    reports/data_audit.md               the human-readable report
    reports/audit/images.csv            one row per image with every check
    reports/audit/near_duplicate_pairs.csv
    reports/audit/leakage.csv           naive vs grouped split leakage per seed
    reports/audit/folds.csv (+ .sha256) the grouped folds every later phase must use
    reports/figures/audit_*.png         check sheets for visual verification
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")  # Why: no display on Kaggle or CI
import matplotlib.pyplot as plt
import numpy as np
import yaml

from sonoseg.data import audit, splits
from sonoseg.data.busi import Sample, discover, read_png

REPO = Path(__file__).resolve().parents[1]


@dataclass
class Row:
    sample: Sample
    height: int
    width: int
    sha256: str
    n_masks: int
    mask_area_frac: float
    nonbinary_frac: float
    mask_shape_mismatch: bool
    color_frac: float
    bright_blobs: int
    align: audit.AlignmentScore
    flags: list[str]
    cluster: int = -1
    fold: int = -1


def analyse(sample: Sample, cfg: dict[str, Any]) -> tuple[Row, np.ndarray, np.ndarray]:
    color = read_png(sample.image_path, color=True)
    gray = read_png(sample.image_path)
    height, width = gray.shape
    mask = np.zeros(gray.shape, dtype=bool)
    nonbinary: list[float] = []
    mismatch = False
    for mask_path in sample.mask_paths:
        raw = read_png(mask_path)
        nonbinary.append(audit.mask_value_stats(raw))
        if raw.shape != gray.shape:
            # Why not resize silently: a size mismatch is an annotation fault worth reporting.
            mismatch = True
            continue
        mask |= raw > 127

    ov = cfg["overlay"]
    overlay = audit.overlay_score(color, ov["chroma_threshold"], ov["bright_threshold"])
    al = cfg["alignment"]
    align = audit.alignment_score(gray, mask, al["max_shift"], al["step"])

    flags: list[str] = []
    empty = not mask.any()
    if sample.label == "normal" and not empty:
        flags.append("normal_with_mask")
    if sample.label != "normal" and empty:
        flags.append("lesion_without_mask")
    if mismatch:
        flags.append("mask_shape_mismatch")
    if len(sample.mask_paths) > 1:
        flags.append("multi_mask")
    if (
        overlay.color_frac > ov["color_frac_flag"]
        or overlay.bright_blobs >= ov["bright_blobs_flag"]
    ):
        flags.append("overlay_suspected")
    shift = max(abs(align.best_dx), abs(align.best_dy))
    if align.gain >= al["gain_flag"] and shift >= al["min_shift_flag"]:
        flags.append("misalignment_suspected")

    row = Row(
        sample=sample,
        height=height,
        width=width,
        sha256=audit.pixel_sha256(gray),
        n_masks=len(sample.mask_paths),
        mask_area_frac=float(mask.mean()),
        nonbinary_frac=max(nonbinary, default=0.0),
        mask_shape_mismatch=mismatch,
        color_frac=overlay.color_frac,
        bright_blobs=overlay.bright_blobs,
        align=align,
        flags=flags,
    )
    return row, gray, mask


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def thumb(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """RGB thumbnail with the mask border in red, for check sheets."""
    rgb = np.stack([image] * 3, axis=-1).astype(np.uint8)
    if mask is not None and mask.any():
        m = mask.astype(np.uint8)
        border = (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)
        border = cv2.dilate(border.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rgb[border] = (255, 0, 0)
    return rgb


def pair_sheet(
    pairs: list[tuple[int, int, int]],
    rows: list[Row],
    images: list[np.ndarray],
    masks: list[np.ndarray],
    path: Path,
) -> None:
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(6, 2.6 * len(pairs)), squeeze=False)
    for r, (i, j, d) in enumerate(pairs):
        for c, k in enumerate((i, j)):
            ax = axes[r][c]
            ax.imshow(thumb(images[k], masks[k]))
            ax.set_title(f"{rows[k].sample.sample_id}  (d={d})", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def grid_sheet(
    idx: list[int],
    rows: list[Row],
    images: list[np.ndarray],
    masks: list[np.ndarray],
    path: Path,
    caption: Any,
) -> None:
    if not idx:
        return
    cols = 4
    n_rows = (len(idx) + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(3 * cols, 3 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, k in zip(axes.flat, idx, strict=False):
        ax.imshow(thumb(images[k], masks[k]))
        ax.set_title(caption(rows[k]), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "audit.yaml")
    parser.add_argument("--out", type=Path, default=REPO / "reports")
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out: Path = args.out
    audit_dir, fig_dir = out / "audit", out / "figures"
    audit_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    samples = discover(args.data_root)
    print(f"Found {len(samples)} images under {args.data_root}")
    rows: list[Row] = []
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    bits: list[np.ndarray] = []
    for n, sample in enumerate(samples, 1):
        row, gray, mask = analyse(sample, cfg)
        rows.append(row)
        images.append(gray)
        masks.append(mask)
        bits.append(audit.phash_bits(gray))
        if n % 100 == 0:
            print(f"  analysed {n}/{len(samples)}")

    # ---- duplicates and clusters
    dist = audit.hamming_matrix(np.stack(bits))
    pairs = audit.near_duplicate_pairs(dist, cfg["phash_threshold"])
    clusters = audit.cluster_pairs(len(rows), pairs)
    for row, cluster in zip(rows, clusters, strict=True):
        row.cluster = cluster
    sweep = {t: len(audit.near_duplicate_pairs(dist, t)) for t in cfg["threshold_sweep"]}

    pair_rows: list[list[Any]] = []
    cross_class: list[tuple[int, int, int]] = []
    mask_conflicts: list[tuple[int, int, int]] = []
    exact_pairs = 0
    for i, j, d in pairs:
        a, b = rows[i], rows[j]
        exact = a.sha256 == b.sha256
        exact_pairs += exact
        mask_b = (
            audit.resize_mask(masks[j], masks[i].shape)
            if masks[j].shape != masks[i].shape
            else masks[j]
        )
        md = audit.dice(masks[i], mask_b)
        if a.sample.label != b.sample.label:
            cross_class.append((i, j, d))
        if md < cfg["mask_dice_flag"]:
            mask_conflicts.append((i, j, d))
        pair_rows.append(
            [
                a.sample.sample_id,
                b.sample.sample_id,
                a.sample.label,
                b.sample.label,
                d,
                exact,
                f"{md:.3f}",
            ]
        )
    write_csv(
        audit_dir / "near_duplicate_pairs.csv",
        ["sample_a", "sample_b", "label_a", "label_b", "hamming", "exact_pixels", "mask_dice"],
        pair_rows,
    )
    for i, j, _ in cross_class:
        rows[i].flags.append("cross_class_duplicate")
        rows[j].flags.append("cross_class_duplicate")

    # ---- folds and leakage
    labels = [r.sample.label for r in rows]
    folds = splits.grouped_folds(labels, clusters, cfg["n_folds"], cfg["seed"])
    for row, fold in zip(rows, folds, strict=True):
        row.fold = int(fold)
    leak_rows: list[list[Any]] = []
    naive_split: list[int] = []
    naive_leaky: list[int] = []
    for seed in cfg["leakage_seeds"]:
        nf = splits.naive_folds(labels, cfg["n_folds"], seed)
        naive_split.append(splits.split_pairs(nf, pairs))
        naive_leaky.append(splits.leaky_test_images(nf, pairs))
        leak_rows.append(["naive", seed, naive_split[-1], naive_leaky[-1]])
    grouped_split = splits.split_pairs(folds, pairs)
    leak_rows.append(
        ["grouped", cfg["seed"], grouped_split, splits.leaky_test_images(folds, pairs)]
    )
    write_csv(
        audit_dir / "leakage.csv",
        ["split", "seed", "pairs_across_folds", "leaky_images"],
        leak_rows,
    )

    folds_path = audit_dir / "folds.csv"
    write_csv(
        folds_path,
        ["sample_id", "label", "cluster", "fold", "image_file"],
        [
            [r.sample.sample_id, r.sample.label, r.cluster, r.fold, r.sample.image_path.name]
            for r in rows
        ],
    )
    folds_hash = sha256_file(folds_path)
    (audit_dir / "folds.csv.sha256").write_text(f"{folds_hash}  folds.csv\n", encoding="utf-8")

    write_csv(
        audit_dir / "images.csv",
        [
            "sample_id",
            "label",
            "height",
            "width",
            "aspect",
            "sha256",
            "n_masks",
            "mask_area_frac",
            "mask_nonbinary_frac",
            "color_frac",
            "bright_blobs",
            "align_dx",
            "align_dy",
            "align_gain",
            "cluster",
            "fold",
            "flags",
        ],
        [
            [
                r.sample.sample_id,
                r.sample.label,
                r.height,
                r.width,
                f"{r.width / r.height:.3f}",
                r.sha256,
                r.n_masks,
                f"{r.mask_area_frac:.4f}",
                f"{r.nonbinary_frac:.4f}",
                f"{r.color_frac:.5f}",
                r.bright_blobs,
                r.align.best_dx,
                r.align.best_dy,
                f"{r.align.gain:.3f}",
                r.cluster,
                r.fold,
                ";".join(r.flags),
            ]
            for r in rows
        ],
    )

    # ---- figures
    cap = cfg["check_sheet_pairs"]
    # Why sort by distance descending: pairs just under the threshold are the doubtful ones,
    # so the sheet shows the borderline cases first instead of obvious exact copies.
    pair_sheet(
        sorted(pairs, key=lambda p: -p[2])[:cap],
        rows,
        images,
        masks,
        fig_dir / "audit_near_duplicates.png",
    )
    above = [
        (i, j, int(dist[i, j]))
        for i, j in zip(
            *np.nonzero(
                np.triu((dist > cfg["phash_threshold"]) & (dist <= cfg["phash_threshold"] + 4), k=1)
            ),
            strict=True,
        )
    ]
    pair_sheet(
        sorted(above, key=lambda p: p[2])[:12],
        rows,
        images,
        masks,
        fig_dir / "audit_just_above_threshold.png",
    )
    pair_sheet(cross_class[:cap], rows, images, masks, fig_dir / "audit_cross_class.png")
    pair_sheet(mask_conflicts[:cap], rows, images, masks, fig_dir / "audit_mask_conflicts.png")
    ov_idx = [k for k, r in enumerate(rows) if "overlay_suspected" in r.flags]
    grid_sheet(
        ov_idx[:24],
        rows,
        images,
        masks,
        fig_dir / "audit_overlays.png",
        lambda r: f"{r.sample.sample_id} col={r.color_frac:.4f} blobs={r.bright_blobs}",
    )
    al_idx = [k for k, r in enumerate(rows) if "misalignment_suspected" in r.flags]
    grid_sheet(
        al_idx[:24],
        rows,
        images,
        masks,
        fig_dir / "audit_alignment.png",
        lambda r: (
            f"{r.sample.sample_id} shift=({r.align.best_dx},{r.align.best_dy}) "
            f"gain={r.align.gain:.2f}"
        ),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for label in sorted(set(labels)):
        sel = [r for r in rows if r.sample.label == label]
        ax1.scatter([r.width for r in sel], [r.height for r in sel], s=8, label=label, alpha=0.6)
    ax1.set_xlabel("width (px)")
    ax1.set_ylabel("height (px)")
    ax1.legend()
    ax1.set_title("Image sizes")
    off_diag = dist[np.triu_indices(len(rows), k=1)]
    ax2.hist(off_diag, bins=np.arange(0, 41), color="grey")
    ax2.axvline(cfg["phash_threshold"] + 0.5, color="red", linestyle="--", label="threshold")
    ax2.set_xlabel("pHash Hamming distance between image pairs")
    ax2.set_ylabel("pairs")
    ax2.set_yscale("log")
    ax2.legend()
    ax2.set_title("All-pairs pHash distances")
    fig.tight_layout()
    fig.savefig(fig_dir / "audit_sizes_and_distances.png", dpi=100)
    plt.close(fig)

    # ---- report
    write_report(
        out / "data_audit.md",
        cfg,
        args,
        rows,
        pairs,
        exact_pairs,
        sweep,
        cross_class,
        mask_conflicts,
        naive_split,
        naive_leaky,
        grouped_split,
        folds_hash,
    )
    print(f"Wrote {out / 'data_audit.md'}")


def write_report(
    path: Path,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    rows: list[Row],
    pairs: list[tuple[int, int, int]],
    exact_pairs: int,
    sweep: dict[int, int],
    cross_class: list[tuple[int, int, int]],
    mask_conflicts: list[tuple[int, int, int]],
    naive_split: list[int],
    naive_leaky: list[int],
    grouped_split: int,
    folds_hash: str,
) -> None:
    n = len(rows)
    by_label = Counter(r.sample.label for r in rows)
    flag_counts: Counter[str] = Counter()
    flag_by_label: dict[str, Counter[str]] = {}
    for r in rows:
        for f in set(r.flags):
            flag_counts[f] += 1
            flag_by_label.setdefault(f, Counter())[r.sample.label] += 1
    clusters = Counter(r.cluster for r in rows)
    multi = [size for size in clusters.values() if size > 1]
    sizes = Counter((r.width, r.height) for r in rows)
    widths = np.array([r.width for r in rows])
    heights = np.array([r.height for r in rows])
    aspects = widths / heights
    fold_table = Counter((r.fold, r.sample.label) for r in rows)
    labels = sorted(by_label)
    cfg_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()[:12]

    def pct(k: int) -> str:
        return f"{k} ({100 * k / n:.1f} %)"

    lines = [
        "# BUSI data audit",
        "",
        "Generated by `scripts/run_audit.py`. Do not edit by hand: rerun the script instead.",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} on Python "
        f"{platform.python_version()}",
        f"- Config: `{args.config.name}` (sha256 prefix `{cfg_hash}`)",
        f"- Folds file: `reports/audit/folds.csv`, sha256 `{folds_hash}`",
        "",
        "Every check below is a heuristic that flags images for visual review. Counts are",
        '"flagged", not confirmed, until the matching check sheet in `reports/figures/` is',
        "reviewed by eye.",
        "",
        "## 1. Contents",
        "",
        "| class | images |",
        "|---|---|",
        *[f"| {lab} | {by_label[lab]} |" for lab in labels],
        f"| total | {n} |",
        "",
        f"Images with more than one mask file: {pct(flag_counts['multi_mask'])}. Their masks are",
        "merged with a logical OR by the loader.",
        "",
        "## 2. Duplicates and near-duplicates",
        "",
        f"Perceptual hash (64-bit pHash), pairs with Hamming distance <= {cfg['phash_threshold']}.",
        "",
        f"- Near-duplicate pairs: {len(pairs)}, of which pixel-identical: {exact_pairs}",
        f"- Images in a cluster of 2 or more: {pct(sum(multi))}, in {len(multi)} clusters "
        f"(largest: {max(multi, default=0)} images)",
        f"- Pairs whose two images carry different class labels: {len(cross_class)}",
        f"- Pairs whose masks agree with Dice < {cfg['mask_dice_flag']}: {len(mask_conflicts)}",
        "",
        "Sensitivity of the pair count to the threshold:",
        "",
        "| Hamming threshold | pairs |",
        "|---|---|",
        *[f"| {t} | {c} |" for t, c in sweep.items()],
        "",
        "Check sheets: `figures/audit_near_duplicates.png` (borderline pairs first),",
        "`figures/audit_just_above_threshold.png` (pairs we did not call duplicates, to look for",
        "misses), `figures/audit_cross_class.png`, `figures/audit_mask_conflicts.png`.",
        "",
        "## 3. Leakage of a naive split",
        "",
        f"A stratified {cfg['n_folds']}-fold split that ignores duplicates, over "
        f"{len(naive_split)} seeds:",
        "",
        f"- Duplicate pairs split across folds: mean {np.mean(naive_split):.1f}, "
        f"range {min(naive_split)} to {max(naive_split)} (of {len(pairs)} pairs)",
        f"- Images with a near-duplicate in their training set: mean {np.mean(naive_leaky):.1f}, "
        f"range {min(naive_leaky)} to {max(naive_leaky)}",
        "",
        f"Our grouped split (seed {cfg['seed']}): {grouped_split} pairs across folds.",
        "",
        "## 4. Image sizes",
        "",
        f"- Distinct sizes: {len(sizes)}. Most common: "
        + ", ".join(f"{w}x{h} ({c})" for (w, h), c in sizes.most_common(3)),
        f"- Width {widths.min()} to {widths.max()} px, "
        f"height {heights.min()} to {heights.max()} px",
        f"- Aspect ratio (w/h) {aspects.min():.2f} to {aspects.max():.2f}, "
        f"median {np.median(aspects):.2f}",
        "",
        "Figure: `figures/audit_sizes_and_distances.png`.",
        "",
        "## 5. Masks",
        "",
        "- Lesion images (benign or malignant) with an empty mask: "
        f"{flag_counts['lesion_without_mask']}",
        f"- Normal images with a non-empty mask: {flag_counts['normal_with_mask']}",
        f"- Images with a mask file of a different size from the image: "
        f"{flag_counts['mask_shape_mismatch']}",
        f"- Images whose mask files contain values other than 0 and 255: "
        f"{sum(1 for r in rows if r.nonbinary_frac > 0)}",
        f"- Misalignment suspected (a border shifted by >= {cfg['alignment']['min_shift_flag']} px "
        f"has >= {cfg['alignment']['gain_flag']}x the edge strength): "
        f"{flag_counts['misalignment_suspected']}. Check sheet: `figures/audit_alignment.png`.",
        "",
        "## 6. Burned-in overlays",
        "",
        "Flagged as possible overlays (coloured pixels or >= "
        f"{cfg['overlay']['bright_blobs_flag']} "
        f"small saturated blobs): {pct(flag_counts['overlay_suspected'])}",
        "",
        "| class | flagged |",
        "|---|---|",
        *[
            f"| {lab} | {flag_by_label.get('overlay_suspected', Counter())[lab]} |"
            for lab in labels
        ],
        "",
        "This heuristic misses grey or dim text, and can flag bright tissue specks. Check sheet:",
        "`figures/audit_overlays.png`.",
        "",
        "## 7. Grouped folds",
        "",
        "| fold | " + " | ".join(labels) + " | total |",
        "|---|" + "---|" * (len(labels) + 1),
        *[
            f"| {f} | "
            + " | ".join(str(fold_table[(f, lab)]) for lab in labels)
            + f" | {sum(fold_table[(f, lab)] for lab in labels)} |"
            for f in range(cfg["n_folds"])
        ],
        "",
        "## 8. Open decisions for the pre-registration",
        "",
        "- Whether to exclude or keep images flagged for overlays, cross-class labels or",
        "  mask conflicts. Decide and write it in `docs/PREREGISTRATION.md` before training.",
        "- A published letter (Pawlowska, Karwat and Zolek, PMC10293973) also reports axilla",
        "  images and biopsy needles in BUSI. This audit does not detect either; they need a",
        "  manual review.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
