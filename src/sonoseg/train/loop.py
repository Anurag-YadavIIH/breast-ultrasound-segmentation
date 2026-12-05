"""Train one (arm, fold, seed) run, predict its test fold, and save everything needed to audit it.

Each run writes, in its own folder:
    train_log.csv   loss and time per epoch
    results.csv     one row per test image: Dice, IoU, HD95, empty prediction, any foreground
    preds.npz       the binary predictions at original size (bit-packed), for later re-analysis
    run.json        settings, versions, timings and the sha256 of preds.npz; written last, so a
                    run folder without run.json is an unfinished run and is redone on resume
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from monai.losses.dice import DiceCELoss

from sonoseg.data.busi import Sample, load_mask
from sonoseg.metrics.segmentation import dice, hd95, iou
from sonoseg.models.unet import build_unet
from sonoseg.train.augment import augment
from sonoseg.train.data import ArmData
from sonoseg.train.preprocess import to_original


def set_seed(seed: int) -> None:
    """Seed every random source. cuDNN is set to deterministic so a rerun on the same GPU gives
    the same weights; mixed precision can still differ in the last bits across GPU models."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(
    images: np.ndarray,
    masks: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    log_path: Path | None = None,
) -> torch.nn.Module:
    """Train from scratch on the given images (uint8, N x S x S) and masks (bool)."""
    set_seed(seed)
    tc = cfg["train"]
    model = build_unet(cfg["model"]).to(device)
    # Why keep uint8 on the device and convert per batch: 4x less GPU memory than float32.
    x_all = torch.from_numpy(images).to(device)
    y_all = torch.from_numpy(masks.astype(np.uint8)).to(device)
    n = len(images)
    steps = (n + tc["batch_size"] - 1) // tc["batch_size"]
    loss_fn = DiceCELoss(sigmoid=True)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    # Cosine decay to 0 over all training steps (PREREGISTRATION section 6).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"] * steps, eta_min=0)
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)  # shuffling and augmentation draws

    rows = []
    for epoch in range(tc["epochs"]):
        model.train()
        start, total = time.perf_counter(), 0.0
        order = torch.randperm(n, generator=gen)
        for b in range(steps):
            idx = order[b * tc["batch_size"] : (b + 1) * tc["batch_size"]].to(device)
            xb = x_all[idx].unsqueeze(1).float() / 255.0
            yb = y_all[idx].unsqueeze(1).float()
            xb, yb = augment(xb, yb, gen, tc["flip_p"], tc["rotate_deg"], tuple(tc["scale"]))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach()) * len(idx)
        rows.append({"epoch": epoch + 1, "loss": total / n, "seconds": time.perf_counter() - start})
    if log_path is not None:
        with log_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["epoch", "loss", "seconds"], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    # The final model is the result: no early stopping, no checkpoint picked by test score.
    return model


@torch.no_grad()
def predict(
    model: torch.nn.Module, images: np.ndarray, device: torch.device, batch: int = 16
) -> np.ndarray:
    """Sigmoid probabilities, float32, N x S x S."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        xb = torch.from_numpy(images[i : i + batch]).to(device).unsqueeze(1).float() / 255.0
        out.append(torch.sigmoid(model(xb)).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def evaluate(
    probs: np.ndarray, data: ArmData, idx: np.ndarray, samples: dict[str, Sample], thr: float
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Metrics at original resolution against the original masks, plus packed predictions."""
    rows, packed = [], {}
    for p, i in zip(probs, idx, strict=True):
        sid = data.sample_ids[i]
        pred = to_original(p > thr, data.geoms[i])
        truth = load_mask(samples[sid], pred.shape)
        lesion = data.labels[i] != "normal"
        rows.append(
            {
                "sample_id": sid,
                "label": data.labels[i],
                "dice": dice(pred, truth) if lesion else float("nan"),
                "iou": iou(pred, truth) if lesion else float("nan"),
                "hd95": hd95(pred, truth) if lesion else float("nan"),
                "empty_pred": int(not pred.any()),
                "any_fg": int(pred.any()),
            }
        )
        packed[sid] = np.packbits(pred)
        packed[f"{sid}__shape"] = np.array(pred.shape)
    return rows, packed


def run_one(
    arm: str,
    fold: int,
    seed: int,
    data: ArmData,
    samples: dict[str, Sample],
    cfg: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    train_idx = np.flatnonzero(data.folds != fold)
    test_idx = np.flatnonzero(data.folds == fold)
    t0 = time.perf_counter()
    model = train_model(
        data.images[train_idx],
        data.masks[train_idx],
        cfg,
        seed,
        device,
        run_dir / "train_log.csv",
    )
    t_train = time.perf_counter() - t0
    probs = predict(model, data.images[test_idx], device)
    rows, packed = evaluate(probs, data, test_idx, samples, cfg["predict"]["threshold"])

    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    cast(Any, np.savez_compressed)(run_dir / "preds.npz", **packed)
    meta = {
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_seconds": round(t_train, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "preds_sha256": hashlib.sha256((run_dir / "preds.npz").read_bytes()).hexdigest(),
        "results_sha256": hashlib.sha256((run_dir / "results.csv").read_bytes()).hexdigest(),
        "config": cfg,
        **(extra or {}),
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta
