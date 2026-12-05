"""Phase 3: run the pre-registered segmentation study (or a slice of it).

Usage:
    # 1. Build the 4 preprocessed arm caches (CPU only, once):
    python scripts/train_study.py --data-root /kaggle/input --prepare-only --workers 4
    # 2. Train. On Kaggle's 2 GPUs, run two shards at the same time:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_study.py --data-root /kaggle/input --shard 0/2
    CUDA_VISIBLE_DEVICES=1 python scripts/train_study.py --data-root /kaggle/input --shard 1/2

Runs are ordered seed first (all arms and folds of seed 0, then seed 1, then seed 2). Why: if
GPU time runs out, PREREGISTRATION section 9 drops seed 2 for every arm equally, and this order
means the finished runs are then already the complete seeds 0 and 1.
Finished runs (folder with run.json) are skipped, so the script can be restarted any time.

--epochs and --limit exist only for smoke tests. Any run made with them is written under
`smoke/` and marked as not part of the study.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from sonoseg.data.busi import discover
from sonoseg.train.data import build_arm
from sonoseg.train.loop import run_one

REPO = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "study.yaml")
    p.add_argument("--filters", type=Path, default=REPO / "configs" / "filters.yaml")
    p.add_argument("--study-set", type=Path, default=REPO / "reports" / "audit" / "study_set.csv")
    p.add_argument("--out", type=Path, default=REPO / "outputs" / "study")
    p.add_argument("--arms", nargs="*")
    p.add_argument("--folds", nargs="*", type=int)
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="processes for building caches")
    p.add_argument("--epochs", type=int, help="SMOKE TEST ONLY")
    p.add_argument("--limit", type=int, help="SMOKE TEST ONLY: first N study images")
    p.add_argument("--image-size", type=int, help="SMOKE TEST ONLY")
    args = p.parse_args(argv)

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fcfg: dict[str, Any] = yaml.safe_load(args.filters.read_text(encoding="utf-8"))
    smoke = any(v is not None for v in (args.epochs, args.limit, args.image_size))
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.image_size is not None:
        cfg["preprocess"]["image_size"] = args.image_size
    out = args.out / "smoke" if smoke else args.out

    with args.study_set.open(encoding="utf-8") as fh:
        folds = {r["sample_id"]: int(r["fold"]) for r in csv.DictReader(fh)}
    samples = [s for s in discover(args.data_root) if s.sample_id in folds]
    if args.limit:
        samples = samples[: args.limit]
    by_id = {s.sample_id: s for s in samples}
    study_sha = hashlib.sha256(args.study_set.read_bytes()).hexdigest()
    print(f"{len(samples)} study images; output {out}; smoke={smoke}", flush=True)

    arms = args.arms or cfg["arms"]
    size = cfg["preprocess"]["image_size"]
    data = {}
    for arm in arms:
        fname = cfg["arm_filters"][arm]
        t = time.perf_counter()
        data[arm] = build_arm(
            samples, folds, fname, fcfg["filters"][fname], size, out / "cache", args.workers
        )
        print(f"  arm {arm}: ready in {time.perf_counter() - t:.0f} s", flush=True)
    if args.prepare_only:
        return

    jobs = [
        (arm, fold, seed)
        for seed in (args.seeds if args.seeds is not None else cfg["seeds"])
        for arm in arms
        for fold in (args.folds if args.folds is not None else cfg["folds"])
    ]
    i, n = map(int, args.shard.split("/"))
    mine = jobs[i::n]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extra = {"git_commit": git_commit(), "study_set_sha256": study_sha, "smoke_test": smoke}
    print(f"shard {i}/{n}: {len(mine)} of {len(jobs)} runs on {device}", flush=True)
    for k, (arm, fold, seed) in enumerate(mine, 1):
        run_dir = out / "runs" / arm / f"fold{fold}_seed{seed}"
        if (run_dir / "run.json").exists():
            print(f"[{k}/{len(mine)}] {arm} fold {fold} seed {seed}: done earlier, skipped")
            continue
        meta = run_one(arm, fold, seed, data[arm], by_id, cfg, run_dir, device, extra)
        print(
            f"[{k}/{len(mine)}] {arm} fold {fold} seed {seed}: {meta['total_seconds']:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
