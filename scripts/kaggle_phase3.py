"""Run the whole Phase 3 study on a Kaggle GPU notebook, then analyse and zip the results.

    python scripts/kaggle_phase3.py --data-root /kaggle/input

Steps:
1. Build the 4 arm caches on the CPU (train_study.py --prepare-only).
2. Start one training process per visible GPU (Kaggle "GPU T4 x2" gives 2), each taking every
   n-th run, and wait for all of them. Each writes its own log, shard<i>.log.
3. Run analyze_study.py if every run finished.
4. Zip runs (without the caches), logs and the study reports into /kaggle/working/phase3.zip.

Restart-safe: finished runs are skipped, so rerunning after a failure continues where it stopped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="/kaggle/input")
    ap.add_argument("--zip", type=Path, default=Path("/kaggle/working/phase3.zip"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    py = sys.executable
    train = [py, str(REPO / "scripts/train_study.py"), "--data-root", args.data_root]

    subprocess.run([*train, "--prepare-only", "--workers", str(args.workers)], check=True)

    n_gpu = max(torch.cuda.device_count(), 1)
    print(f"Training on {n_gpu} GPU(s)", flush=True)
    procs = []
    for i in range(n_gpu):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}
        log = (REPO / f"shard{i}.log").open("w")
        procs.append(
            (
                subprocess.Popen(
                    [*train, "--shard", f"{i}/{n_gpu}"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ),
                log,
            )
        )
    codes = []
    for proc, log in procs:
        codes.append(proc.wait())
        log.close()
    for i in range(n_gpu):
        print(f"--- shard{i}.log (last lines)")
        print("\n".join((REPO / f"shard{i}.log").read_text().splitlines()[-5:]))

    analysed = False
    if all(c == 0 for c in codes):
        res = subprocess.run([py, str(REPO / "scripts/analyze_study.py")])
        analysed = res.returncode == 0

    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((REPO / "outputs/study/runs").rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(REPO))
        for f in [
            *(REPO / "reports/study").glob("*"),
            REPO / "reports/study.md",
            *REPO.glob("shard*.log"),
        ]:
            if f.is_file():
                z.write(f, f.relative_to(REPO))
    print(f"Wrote {args.zip}; shard exit codes {codes}; analysed: {analysed}")
    if not analysed:
        sys.exit(1)


if __name__ == "__main__":
    main()
