"""Phase 3 analysis, exactly as PREREGISTRATION section 8 specifies.

Usage:
    python scripts/analyze_study.py --runs outputs/study/runs

Writes:
    reports/study.md                 the results, with the three pre-registered verdicts
    reports/study/per_image.csv      seed-averaged metrics per image per arm
    reports/study/arm_summary.csv    one row per arm
    reports/study/tests.csv          primary tests: mean difference, CI, p, Holm p, verdict
    reports/study/runs_manifest.csv  every run with its checksums, so results can be traced
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sonoseg.eval.stats import (
    cluster_bootstrap_ci,
    detectable_difference,
    holm,
    sign_flip_test,
    verdict,
)

REPO = Path(__file__).resolve().parents[1]
SEED = 20261130


def load_runs(
    runs: Path, arms: list[str]
) -> tuple[dict[tuple[str, int, int], list[dict[str, str]]], list[dict[str, Any]]]:
    results, manifest = {}, []
    for arm in arms:
        for run_json in sorted((runs / arm).glob("fold*_seed*/run.json")):
            meta = json.loads(run_json.read_text(encoding="utf-8"))
            with (run_json.parent / "results.csv").open(encoding="utf-8") as fh:
                results[(arm, meta["fold"], meta["seed"])] = list(csv.DictReader(fh))
            manifest.append(
                {
                    k: meta.get(k)
                    for k in (
                        "arm",
                        "fold",
                        "seed",
                        "n_train",
                        "n_test",
                        "train_seconds",
                        "device",
                        "git_commit",
                        "smoke_test",
                        "preds_sha256",
                        "results_sha256",
                    )
                }
            )
    return results, manifest


def fnum(x: str) -> float:
    return float(x) if x not in ("", "nan") else float("nan")


def fmt(x: float, nd: int = 3) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=REPO / "outputs" / "study" / "runs")
    ap.add_argument("--study-set", type=Path, default=REPO / "reports" / "audit" / "study_set.csv")
    ap.add_argument("--images-csv", type=Path, default=REPO / "reports" / "audit" / "images.csv")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    ap.add_argument("--arms", nargs="*", default=["raw", "srad", "bilateral", "clahe"])
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args(argv)

    with args.study_set.open(encoding="utf-8") as fh:
        study = {r["sample_id"]: r for r in csv.DictReader(fh)}
    with args.images_csv.open(encoding="utf-8") as fh:
        overlay = {r["sample_id"]: "overlay_suspected" in r["flags"] for r in csv.DictReader(fh)}
    results, manifest = load_runs(args.runs, args.arms)
    if any(m["smoke_test"] for m in manifest):
        raise SystemExit("Smoke-test runs found among study runs; refusing to analyse them.")

    # ---- completeness: every arm must have the same seeds, and each seed every study image once
    seeds_by_arm = {a: sorted({s for (aa, _, s) in results if aa == a}) for a in args.arms}
    seeds = seeds_by_arm[args.arms[0]]
    if any(v != seeds for v in seeds_by_arm.values()):
        raise SystemExit(f"Arms have different seeds: {seeds_by_arm}. Section 9: equal for all.")
    per: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    fp_by_seed: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for (arm, _fold, seed), rows in results.items():
        for r in rows:
            sid = r["sample_id"]
            for m in ("dice", "iou", "hd95", "empty_pred"):
                per[arm][sid][m].append(fnum(r[m]))
            if r["label"] == "normal":
                fp_by_seed[arm][seed].append(int(r["any_fg"]))
    for arm in args.arms:
        missing = [s for s in study if len(per[arm][s]["dice"]) != len(seeds)]
        if missing:
            raise SystemExit(
                f"{arm}: {len(missing)} images lack a result for every seed, e.g. {missing[:3]}"
            )

    lesion = [s for s, r in study.items() if r["label"] != "normal"]
    normal = [s for s, r in study.items() if r["label"] == "normal"]
    clusters = np.array([int(study[s]["cluster"]) for s in lesion])

    def mean_over_seeds(arm: str, sid: str, m: str) -> float:
        v = np.array(per[arm][sid][m])
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    dice = {a: np.array([mean_over_seeds(a, s, "dice") for s in lesion]) for a in args.arms}

    # ---- primary tests
    others = [a for a in args.arms if a != "raw"]
    tests = []
    for a in others:
        d = dice[a] - dice["raw"]
        tests.append(
            {
                "arm": a,
                "mean_diff": float(d.mean()),
                "ci": cluster_bootstrap_ci(d, clusters, args.n_boot, SEED),
                "p": sign_flip_test(d, clusters, args.n_boot, SEED),
                "mde": detectable_difference(d, clusters, 0.05 / len(others)),
            }
        )
    adj, _ = holm([t["p"] for t in tests])
    for t, pa in zip(tests, adj, strict=True):
        t["p_holm"] = pa
        t["verdict"] = verdict(pa, t["ci"])

    # ---- secondary metrics
    summary = []
    for a in args.arms:
        iou_v = np.array([mean_over_seeds(a, s, "iou") for s in lesion])
        hd = np.array([mean_over_seeds(a, s, "hd95") for s in lesion])
        empty_any = sum(1 for s in lesion if max(per[a][s]["empty_pred"]) > 0)
        fp = [float(np.mean(v)) for v in fp_by_seed[a].values()]
        ov = np.array([overlay.get(s, False) for s in lesion])
        summary.append(
            {
                "arm": a,
                "dice_mean": float(dice[a].mean()),
                "dice_median": float(np.median(dice[a])),
                "iou_mean": float(iou_v.mean()),
                "hd95_median": float(np.nanmedian(hd)),
                "hd95_n": int(np.isfinite(hd).sum()),
                "lesion_images_with_empty_pred": empty_any,
                "fp_rate_normal": float(np.mean(fp)) if fp else float("nan"),
                "dice_overlay_flagged": float(dice[a][ov].mean()) if ov.any() else float("nan"),
                "dice_not_flagged": float(dice[a][~ov].mean()) if (~ov).any() else float("nan"),
            }
        )

    # ---- files
    sd = args.out / "study"
    sd.mkdir(parents=True, exist_ok=True)
    with (sd / "per_image.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["sample_id", "label", "cluster", *[f"dice_{a}" for a in args.arms]])
        for k, s in enumerate(lesion):
            w.writerow(
                [
                    s,
                    study[s]["label"],
                    study[s]["cluster"],
                    *[f"{dice[a][k]:.6g}" for a in args.arms],
                ]
            )
    for name, rows in (("arm_summary.csv", summary), ("runs_manifest.csv", manifest)):
        with (sd / name).open("w", newline="", encoding="utf-8") as fh:
            w2 = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w2.writeheader()
            w2.writerows(rows)
    with (sd / "tests.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["arm", "mean_diff", "ci_lo", "ci_hi", "p", "p_holm", "verdict", "mde_80"])
        for t in tests:
            w.writerow(
                [
                    t["arm"],
                    f"{t['mean_diff']:.6g}",
                    f"{t['ci'][0]:.6g}",
                    f"{t['ci'][1]:.6g}",
                    f"{t['p']:.6g}",
                    f"{t['p_holm']:.6g}",
                    t["verdict"].label,
                    f"{t['mde']:.6g}",
                ]
            )

    n_clusters = len(np.unique(clusters))
    lines = [
        "# Phase 3: does despeckling or CLAHE change U-Net segmentation on BUSI?",
        "",
        "Generated by `scripts/analyze_study.py` from the run folders. Do not edit by hand.",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} on Python {platform.python_version()}",
        f"- Runs: {len(manifest)} ({len(args.arms)} arms x 5 folds x {len(seeds)} seeds: {seeds})",
        f"- Lesion images: {len(lesion)} in {n_clusters} near-duplicate clusters; normal images: {len(normal)}",
        "- Analysis plan: `docs/PREREGISTRATION.md` section 8. Primary metric: per-image Dice on",
        "  lesion images, averaged over seeds, compared with the raw arm on the same images.",
        "",
        "## Primary result",
        "",
        "| arm vs raw | mean Dice difference | 95 % cluster bootstrap CI | p (sign-flip) | Holm p | verdict |",
        "|---|---|---|---|---|---|",
        *[
            f"| {t['arm']} | {t['mean_diff']:+.4f} | [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] | "
            f"{t['p']:.4f} | {t['p_holm']:.4f} | {t['verdict'].label} |"
            for t in tests
        ],
        "",
        'Verdict rules (pre-registered): "changes Dice" if Holm p < 0.05; "no meaningful change"',
        'if the CI lies inside +/- 0.02; otherwise "inconclusive".',
        "",
        "## Secondary metrics (descriptive, no tests)",
        "",
        "| arm | Dice mean | Dice median | IoU mean | HD95 median (px) | lesion images with an empty prediction | normal images with any foreground | Dice, overlay flagged | Dice, not flagged |",
        "|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {r['arm']} | {fmt(r['dice_mean'])} | {fmt(r['dice_median'])} | {fmt(r['iou_mean'])} | "
            f"{fmt(r['hd95_median'], 1)} (n={r['hd95_n']}) | {r['lesion_images_with_empty_pred']} | "
            f"{fmt(r['fp_rate_normal'])} | {fmt(r['dice_overlay_flagged'])} | {fmt(r['dice_not_flagged'])} |"
            for r in summary
        ],
        "",
        'Empty predictions count as Dice 0 and have no HD95. "Normal images with any foreground"',
        "is averaged over seeds. The overlay split uses the Phase 1 detector (precision about 0.49),",
        "so it is a rough proxy.",
        "",
        "## Post-hoc: detectable difference",
        "",
        f"Approximate difference this study could detect with 80 % power at alpha = 0.05/{len(others)}",
        "(two-sided), from the spread of cluster-mean differences. Computed after the runs:",
        "",
        *[f"- {t['arm']}: {t['mde']:.4f} Dice" for t in tests],
        "",
    ]
    (args.out / "study.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[10:16]))


if __name__ == "__main__":
    main()
