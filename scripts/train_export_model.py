"""Train the one model Phase 5 benchmarks, with the exact study settings, and save its weights.

    python scripts/train_export_model.py --data-root data/raw

The Phase 3 runs kept predictions but not weights, so this retrains the raw arm on folds 1 to 4
(seed 0) and evaluates on fold 0, like the study run raw/fold0_seed0. If that study run's
results are present under outputs/study, the per-image Dice of both are compared: a
reproducibility check. Small differences are expected across GPU models (mixed precision and
cuDNN kernels round differently); large ones would mean something changed.

Writes outputs/model/raw_fold0_seed0.pt (state dict), and next to it a .json with the
sha256 of the weights, settings and the fold-0 Dice, and the per-image results CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sonoseg.data.busi import discover
from sonoseg.train.data import build_arm
from sonoseg.train.loop import evaluate, predict, train_model

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "inference.yaml")
    ap.add_argument("--study-config", type=Path, default=REPO / "configs" / "study.yaml")
    ap.add_argument("--filters", type=Path, default=REPO / "configs" / "filters.yaml")
    ap.add_argument("--study-set", type=Path, default=REPO / "reports" / "audit" / "study_set.csv")
    ap.add_argument("--study-runs", type=Path, default=REPO / "outputs" / "study" / "runs")
    ap.add_argument("--epochs", type=int, help="SMOKE TEST ONLY")
    ap.add_argument("--image-size", type=int, help="SMOKE TEST ONLY")
    ap.add_argument("--out", type=Path, help="override model path (testing)")
    args = ap.parse_args(argv)

    icfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["model"]
    cfg: dict[str, Any] = yaml.safe_load(args.study_config.read_text(encoding="utf-8"))
    fcfg = yaml.safe_load(args.filters.read_text(encoding="utf-8"))
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.image_size:
        cfg["preprocess"]["image_size"] = args.image_size
    out = args.out or REPO / icfg["path"]

    with args.study_set.open(encoding="utf-8") as fh:
        folds = {r["sample_id"]: int(r["fold"]) for r in csv.DictReader(fh)}
    samples = [s for s in discover(args.data_root) if s.sample_id in folds]
    by_id = {s.sample_id: s for s in samples}
    fname = cfg["arm_filters"][icfg["arm"]]
    data = build_arm(
        samples,
        folds,
        fname,
        fcfg["filters"][fname],
        cfg["preprocess"]["image_size"],
        REPO / "outputs" / "cache",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx = np.flatnonzero(data.folds != icfg["fold"])
    test_idx = np.flatnonzero(data.folds == icfg["fold"])
    print(f"Training {icfg['arm']} fold {icfg['fold']} seed {icfg['seed']} on {device}", flush=True)
    t0 = time.perf_counter()
    model = train_model(data.images[train_idx], data.masks[train_idx], cfg, icfg["seed"], device)
    seconds = time.perf_counter() - t0
    probs = predict(model, data.images[test_idx], device)
    rows, _ = evaluate(probs, data, test_idx, by_id, cfg["predict"]["threshold"])

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), out)
    with out.with_suffix(".results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lesion = {r["sample_id"]: r["dice"] for r in rows if r["label"] != "normal"}
    meta: dict[str, Any] = {
        **icfg,
        "weights_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_seconds": round(seconds, 1),
        "dice_mean_fold0": float(np.mean(list(lesion.values()))),
        "smoke_test": bool(args.epochs or args.image_size),
        "config": cfg,
    }
    study_csv = (
        args.study_runs / icfg["arm"] / f"fold{icfg['fold']}_seed{icfg['seed']}" / "results.csv"
    )
    if study_csv.exists() and not meta["smoke_test"]:
        with study_csv.open(encoding="utf-8") as fh:
            ref = {
                r["sample_id"]: float(r["dice"])
                for r in csv.DictReader(fh)
                if r["label"] != "normal"
            }
        diffs = np.array([lesion[s] - ref[s] for s in ref])
        meta["reproducibility"] = {
            "study_dice_mean": float(np.mean(list(ref.values()))),
            "mean_abs_per_image_diff": float(np.abs(diffs).mean()),
            "max_abs_per_image_diff": float(np.abs(diffs).max()),
        }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
