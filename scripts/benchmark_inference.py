"""Phase 5: export to ONNX, quantize to INT8, benchmark latency and memory, check Dice, stream.

    python scripts/benchmark_inference.py --data-root data/raw

Needs the weights from scripts/train_export_model.py. Writes:
    reports/inference.md                   the report
    reports/inference/benchmarks.csv       latency, FPS and peak memory per engine
    reports/inference/dice.csv             Dice per engine on the same fold-0 test images
    reports/inference/stream.csv           end-to-end per-stage timings on a frame sequence
    outputs/model/model_fp32.onnx, model_int8.onnx (git-ignored; sha256 in the report)

Each engine is timed in its own fresh process, so one engine's memory never counts towards
another's peak. Timings use batch size 1 and include moving the frame in and the probabilities
out, because a real application pays for both.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "outputs" / "inference"


# ----------------------------------------------------------------- single-engine timing (child)


def run_single(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Time one engine. Runs in a child process: imports only what that engine needs."""
    from sonoseg.infer.bench import peak_process_mb, summarise, time_calls

    frames = np.load(WORK / "frames.npy")
    n, b = len(frames), cfg["bench"]
    extra: dict[str, Any] = {}
    if name.startswith("ort"):
        from sonoseg.infer.onnx_tools import cpu_session

        onnx_dir = (REPO / cfg["model"]["path"]).parent
        sess = cpu_session(onnx_dir / f"model_{name.split('-')[-1]}.onnx", b["ort_threads"])

        def call(i: int) -> object:
            x = (frames[i % n].astype(np.float32) / 255.0)[None, None]
            logits = sess.run(None, {"image": x})[0]
            return 1.0 / (1.0 + np.exp(-logits))

        times = time_calls(call, b["warmup"], b["iterations"])
    else:
        import torch

        from sonoseg.models.unet import build_unet

        study = yaml.safe_load((REPO / "configs" / "study.yaml").read_text(encoding="utf-8"))
        model = build_unet(study["model"])
        model.load_state_dict(torch.load(REPO / cfg["model"]["path"], map_location="cpu"))
        dev = torch.device("cuda" if "gpu" in name else "cpu")
        half = name.endswith("fp16")
        model = model.to(dev).eval()
        if half:
            model = model.half()
        dtype = torch.float16 if half else torch.float32
        sync = torch.cuda.synchronize if dev.type == "cuda" else None
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        @torch.no_grad()
        def call(i: int) -> object:
            x = torch.from_numpy(frames[i % n]).to(dev).to(dtype).div(255.0)[None, None]
            return torch.sigmoid(model(x)).float().cpu().numpy()

        times = time_calls(call, b["warmup"], b["iterations"], sync)
        if dev.type == "cuda":
            extra["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
            extra["device_name"] = torch.cuda.get_device_name(0)
    return {"engine": name, **summarise(times), "process_peak_mb": peak_process_mb(), **extra}


# ----------------------------------------------------------------- orchestration (parent)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "inference.yaml")
    ap.add_argument("--study-set", type=Path, default=REPO / "reports" / "audit" / "study_set.csv")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--iterations", type=int, help="override timed iterations (testing)")
    args = ap.parse_args(argv)
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.iterations:
        cfg["bench"]["iterations"] = args.iterations
        cfg["bench"]["warmup"] = min(cfg["bench"]["warmup"], args.iterations)
    if args.single:
        print(json.dumps(run_single(args.single, cfg)))
        return

    import onnxruntime as ort
    import psutil
    import torch

    from sonoseg.data.busi import discover, load_image
    from sonoseg.filters import get_filter
    from sonoseg.infer.onnx_tools import cpu_session, export_onnx, ort_predict, quantize_int8
    from sonoseg.models.unet import build_unet
    from sonoseg.train.data import build_arm
    from sonoseg.train.loop import evaluate, predict
    from sonoseg.train.preprocess import to_network, to_original

    mcfg = cfg["model"]
    study = yaml.safe_load((REPO / "configs" / "study.yaml").read_text(encoding="utf-8"))
    fcfg = yaml.safe_load((REPO / "configs" / "filters.yaml").read_text(encoding="utf-8"))
    weights = REPO / mcfg["path"]
    meta = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    size = meta["config"]["preprocess"]["image_size"]
    thr = study["predict"]["threshold"]

    with args.study_set.open(encoding="utf-8") as fh:
        folds = {r["sample_id"]: int(r["fold"]) for r in csv.DictReader(fh)}
    samples = [s for s in discover(args.data_root) if s.sample_id in folds]
    by_id = {s.sample_id: s for s in samples}
    fname = study["arm_filters"][mcfg["arm"]]
    data = build_arm(
        samples, folds, fname, fcfg["filters"][fname], size, REPO / "outputs" / "cache"
    )
    test_idx = np.flatnonzero(data.folds == mcfg["fold"])
    train_idx = np.flatnonzero(data.folds != mcfg["fold"])
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / "frames.npy", data.images[test_idx])

    # ---- export and quantize
    model = build_unet(meta["config"]["model"])
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    mdir = weights.parent
    fp32, int8 = mdir / "model_fp32.onnx", mdir / "model_int8.onnx"
    export_onnx(model, fp32, size)
    rng = np.random.default_rng(cfg["quantize"]["seed"])
    calib_idx = rng.choice(
        train_idx, size=min(cfg["quantize"]["calibration_images"], len(train_idx)), replace=False
    )
    quantize_int8(fp32, int8, data.images[calib_idx])
    sess32, sess8 = cpu_session(fp32), cpu_session(int8)
    check = data.images[test_idx[:4]]
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.from_numpy(check).float()[:, None] / 255)).numpy()[:, 0]
    export_diff = float(np.abs(ort_predict(sess32, check) - ref).max())

    # ---- Dice per engine on the same test images
    has_cuda = torch.cuda.is_available()
    probs: dict[str, np.ndarray] = {
        "torch-cpu-fp32": predict(model, data.images[test_idx], torch.device("cpu")),
        "ort-cpu-fp32": ort_predict(sess32, data.images[test_idx]),
        "ort-cpu-int8": ort_predict(sess8, data.images[test_idx]),
    }
    if has_cuda:
        g = build_unet(meta["config"]["model"])
        g.load_state_dict(model.state_dict())
        g = g.cuda().half().eval()
        with torch.no_grad():
            # One frame at a time, like the latency benchmark, in half precision.
            probs["torch-gpu-fp16"] = np.stack(
                [
                    torch.sigmoid(
                        g(torch.from_numpy(data.images[i]).cuda().half()[None, None] / 255)
                    )
                    .float()
                    .cpu()
                    .numpy()[0, 0]
                    for i in test_idx
                ]
            )
    base_rows, _ = evaluate(probs["torch-cpu-fp32"], data, test_idx, by_id, thr)
    base = {r["sample_id"]: r["dice"] for r in base_rows if r["label"] != "normal"}
    dice_rows = []
    for name, p in probs.items():
        rows, _ = evaluate(p, data, test_idx, by_id, thr)
        les = {r["sample_id"]: r["dice"] for r in rows if r["label"] != "normal"}
        diff = np.array([les[s] - base[s] for s in base])
        flips = float(np.mean((p > thr) != (probs["torch-cpu-fp32"] > thr)))
        dice_rows.append(
            {
                "engine": name,
                "dice_mean": float(np.mean(list(les.values()))),
                "dice_diff_vs_torch_fp32": float(diff.mean()),
                "max_abs_image_diff": float(np.abs(diff).max()),
                "pixels_flipped_pct": 100 * flips,
                "normal_any_fg": float(
                    np.mean([r["any_fg"] for r in rows if r["label"] == "normal"])
                ),
            }
        )

    # ---- latency: each engine in its own process
    engines = ["torch-cpu-fp32", "ort-cpu-fp32", "ort-cpu-int8"]
    if has_cuda:
        engines = ["torch-gpu-fp32", "torch-gpu-fp16", *engines]
    bench_rows = []
    for e in engines:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single",
            e,
            "--config",
            str(args.config),
        ]
        if args.iterations:
            cmd += ["--iterations", str(args.iterations)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"Benchmark of {e} failed:\n{res.stderr[-2000:]}")
        bench_rows.append(json.loads(res.stdout.strip().splitlines()[-1]))
        print(f"  {e}: {bench_rows[-1]['ms_mean']:.2f} ms", flush=True)

    # ---- streaming: full pipeline on original-size frames held in memory
    test_ids = [data.sample_ids[i] for i in test_idx][: cfg["stream"]["max_frames"]]
    raw_frames = [load_image(by_id[s]) for s in test_ids]
    stream_engines = {"ort-cpu-fp32": sess32, "ort-cpu-int8": sess8}
    gpu_model = None
    if has_cuda:
        gpu_model = build_unet(meta["config"]["model"])
        gpu_model.load_state_dict(model.state_dict())
        gpu_model = gpu_model.cuda().eval()
    stream_rows = []
    for filt in cfg["stream"]["filters"]:
        f = get_filter(filt, fcfg["filters"][filt])
        for eng in [*stream_engines, *(["torch-gpu-fp32"] if has_cuda else [])]:
            stages: dict[str, list[float]] = {
                k: [] for k in ("filter", "preprocess", "model", "postprocess", "total")
            }
            for frame in raw_frames:
                t0 = time.perf_counter()
                filtered = f(frame)
                t1 = time.perf_counter()
                net, _, geom = to_network(filtered, np.zeros(frame.shape, bool), size)
                t2 = time.perf_counter()
                if eng in stream_engines:
                    prob = ort_predict(stream_engines[eng], net[None])[0]
                else:
                    with torch.no_grad():
                        assert gpu_model is not None
                        x = torch.from_numpy(net).cuda().float()[None, None] / 255
                        prob = torch.sigmoid(gpu_model(x)).cpu().numpy()[0, 0]
                t3 = time.perf_counter()
                to_original(prob > thr, geom)
                t4 = time.perf_counter()
                for k, (a, b) in zip(
                    stages, ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t0, t4)), strict=True
                ):
                    stages[k].append(1000 * (b - a))
            tot = np.array(stages["total"])
            stream_rows.append(
                {
                    "filter": filt,
                    "engine": eng,
                    "frames": len(raw_frames),
                    **{f"{k}_ms": float(np.mean(v)) for k, v in stages.items()},
                    "total_p95_ms": float(np.percentile(tot, 95)),
                    "fps": 1000.0 / float(tot.mean()),
                }
            )

    env = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cores": f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical",
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": torch.cuda.get_device_name(0) if has_cuda else "none available to PyTorch",
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "python": platform.python_version(),
    }
    sizes = {p.name: round(os.path.getsize(p) / 1e6, 2) for p in (fp32, int8)}
    rd = args.out / "inference"
    write_csv(rd / "benchmarks.csv", bench_rows)
    write_csv(rd / "dice.csv", dice_rows)
    write_csv(rd / "stream.csv", stream_rows)
    report(
        args.out / "inference.md",
        cfg,
        meta,
        env,
        sizes,
        export_diff,
        bench_rows,
        dice_rows,
        stream_rows,
        {fp32.name: sha(fp32), int8.name: sha(int8)},
        len(test_idx),
    )
    print(f"Wrote {args.out / 'inference.md'}")


def report(
    path: Path,
    cfg: dict[str, Any],
    meta: dict[str, Any],
    env: dict[str, Any],
    sizes: dict[str, float],
    export_diff: float,
    bench: list[dict[str, Any]],
    dice: list[dict[str, Any]],
    stream: list[dict[str, Any]],
    hashes: dict[str, str],
    n_test: int,
) -> None:
    def label(e: str) -> str:
        return f"{e} (edge proxy)" if "cpu" in e else e

    repro = meta.get("reproducibility")
    lines = [
        "# Phase 5: real-time inference and optimisation",
        "",
        "Generated by `scripts/benchmark_inference.py`. Do not edit by hand: rerun the script.",
        "",
        f"- Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "- Machine: " + ", ".join(f"{k} {v}" for k, v in env.items()),
        f"- Model: {meta['arm']} arm, trained on folds other than {meta['fold']}, seed "
        f"{meta['seed']}, study settings; weights sha256 `{meta['weights_sha256'][:16]}...`",
        "- ONNX files: "
        + ", ".join(f"{k} {v} MB" for k, v in sizes.items())
        + f". Max |probability| difference ONNX fp32 vs PyTorch on 4 frames: {export_diff:.1e}",
        "- sha256: " + ", ".join(f"{k} `{v[:16]}...`" for k, v in hashes.items()),
    ]
    if repro:
        lines.append(
            f"- Reproducibility vs study run {meta['arm']}/fold{meta['fold']}_seed{meta['seed']}: "
            f"mean Dice {meta['dice_mean_fold0']:.4f} vs {repro['study_dice_mean']:.4f}; "
            f"mean per-image difference {repro['mean_abs_per_image_diff']:.4f}"
        )
    lines += [
        "",
        'CPU results are labelled "edge proxy": a laptop CPU stands in for an edge device; no',
        "real edge device was tested.",
        "",
        "## Latency (model only, batch 1, includes moving data in and out)",
        "",
        f"{cfg['bench']['warmup']} warm-up runs discarded, then {cfg['bench']['iterations']} "
        "timed runs cycling through real test frames. Each engine ran in its own process.",
        "",
        "| engine | mean ms | median ms | p95 ms | FPS (mean) | GPU peak MB | process peak MB |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| {label(r['engine'])} | {r['ms_mean']:.2f} | {r['ms_median']:.2f} | "
            f"{r['ms_p95']:.2f} | {r['fps_mean']:.1f} | "
            f"{r.get('gpu_peak_mb', float('nan')):.0f} | {r['process_peak_mb']:.0f} |"
            for r in bench
        ],
        "",
        "GPU peak MB is PyTorch's peak allocated GPU memory. Process peak MB is the whole",
        "process's peak resident memory, including Python and the libraries.",
        "",
        f"## Accuracy after conversion (same {n_test} fold-{meta['fold']} test images)",
        "",
        "| engine | lesion Dice mean | difference vs PyTorch fp32 | largest per-image change "
        "| pixels flipped | normal images with any foreground |",
        "|---|---|---|---|---|---|",
        *[
            f"| {label(r['engine'])} | {r['dice_mean']:.4f} | {r['dice_diff_vs_torch_fp32']:+.4f} | "
            f"{r['max_abs_image_diff']:.4f} | {r['pixels_flipped_pct']:.3f} % | "
            f"{r['normal_any_fg']:.3f} |"
            for r in dice
        ],
        "",
        "## End-to-end streaming (per-stage mean ms)",
        "",
        f"Up to {cfg['stream']['max_frames']} fold-{meta['fold']} test images, already in memory,",
        "processed one after another as if they were frames. They are separate still images, not",
        "a real cine loop, so this measures processing speed only.",
        "",
        "| filter | engine | filter | preprocess | model | postprocess | total | total p95 | FPS |",
        "|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {r['filter']} | {label(r['engine'])} | {r['filter_ms']:.1f} | "
            f"{r['preprocess_ms']:.1f} | {r['model_ms']:.1f} | {r['postprocess_ms']:.1f} | "
            f"{r['total_ms']:.1f} | {r['total_p95_ms']:.1f} | {r['fps']:.1f} |"
            for r in stream
        ],
        "",
        "## Limitations",
        "",
        "- One machine, one model. Numbers vary with CPU load, power settings and drivers.",
        "- INT8 uses static QDQ quantization; InstanceNormalization stays in float32, so the",
        "  speed-up is limited by conversions around it.",
        "- Python overhead is included in every engine's timing; a C++ application would be faster.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
