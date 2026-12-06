# Reproducing every result

Every number in `README.md`, `reports/REPORT.md` and `docs/RESUME_FACTS.md` comes from one of
the scripts below. Each script reads its parameters from `configs/` and writes a Markdown
report plus CSVs to `reports/`. Reports start with "Do not edit by hand"; to change a number,
change the code or config and rerun.

## 1. Environment

Used for this project: Windows 10 laptop (4-core Intel CPU, 7.8 GB RAM, NVIDIA GTX 1050),
Anaconda, Python 3.11, PowerShell. Phase 3 ran on a Kaggle notebook with Tesla T4 GPUs.
CI runs on Ubuntu with Python 3.11.

```powershell
conda create -n sonoseg python=3.11 -y
conda activate sonoseg
# For GPU timing in Phase 5, install the CUDA build of PyTorch first, for example:
# python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[dev,train,infer]"
ruff check .
mypy
pytest -q
```

`pip install -e .` also compiles the C++ SRAD extension, so a C++ compiler is required:
Visual Studio Build Tools with "Desktop development with C++" on Windows, GCC on Linux.

Extras: `dev` (pytest, mypy, ruff), `train` (PyTorch, MONAI), `infer` (ONNX, ONNX Runtime,
psutil). The audit and filters need only the base install.

## 2. Data

Download BUSI from Kaggle, `aryashah2k/breast-ultrasound-images-dataset`, and extract it into
`data/raw/`. The loader searches below `--data-root` for the `benign`, `malignant` and
`normal` folders, so the exact nesting does not matter. Nothing from `data/raw/` is committed.

## 3. Phase 1: data audit

```powershell
python scripts/run_audit.py --data-root data/raw
python scripts/make_study_set.py
```

Config: `configs/audit.yaml` (fold seed 20261130, pHash threshold 10, 10 leakage seeds).
Outputs: `reports/data_audit.md`, `reports/audit/*.csv`, `reports/figures/audit_*.png`.
`make_study_set.py` applies the pre-registered exclusion rule and writes
`reports/audit/study_set.csv` (762 images). Both `folds.csv` and `study_set.csv` have a
`.sha256` file; later phases check them.

The manual labels in `data/labels/` are read by `run_audit.py` to compute detector precision
and recall. They are currently an AI first pass (see `docs/LIMITATIONS.md`). To review them,
look at `reports/figures/label_sample_*.png` and `reports/figures/audit_alignment_p*.png`,
correct the CSVs, set `labeller` to your name, and rerun the audit.

## 4. Phase 2: filters and image quality

```powershell
python scripts/run_filters.py --data-root data/raw --workers 4
```

Config: `configs/filters.yaml`. Outputs: `reports/filters.md`, `reports/filters/*.csv`,
`reports/figures/filters_*.png`. It also prints the two despeckling arms chosen by the
pre-registered rule. SRAD and non-local means take most of the time; `--limit 10` runs a
quick check on the first 10 images.

## 5. Phase 3: pre-registered segmentation study

Plan: `docs/PREREGISTRATION.md`. Config: `configs/study.yaml`. 60 runs (4 arms, 5 folds,
3 seeds).

On Kaggle: new notebook, accelerator "GPU T4 x2", Internet on, BUSI dataset attached. One cell:

```python
!git clone https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation.git
%cd breast-ultrasound-segmentation
!pip install -q -e ".[train]"
!python scripts/kaggle_phase3.py --data-root /kaggle/input
```

Use "Save Version" (run in the background) rather than an interactive session, which can
time out. The script skips finished runs, so a rerun continues where it stopped. It writes
`/kaggle/working/phase3.zip`, with paths relative to the repository root.

Locally, unzip `phase3.zip` at the repository root (runs land in `outputs/study/runs/`,
which git ignores), then:

```powershell
python scripts/analyze_study.py
python scripts/plot_study.py
```

Outputs: `reports/study.md`, `reports/study/*.csv` (including `runs_manifest.csv` with the
code commit and checksums of every run) and `reports/figures/study_dice_differences.png`.

CPU smoke test (minutes, not meaningful results):

```powershell
python scripts/train_study.py --data-root data/raw --epochs 1 --image-size 64 --folds 0 --seeds 0
```

## 6. Phase 5: inference

```powershell
python scripts/train_export_model.py --data-root data/raw
python scripts/benchmark_inference.py --data-root data/raw
```

Config: `configs/inference.yaml`. The first script retrains the raw arm on folds 1 to 4 with
seed 0 and saves `outputs/model/raw_fold0_seed0.pt` (its sha256 is printed in the report).
The second exports ONNX fp32 and INT8 (calibrated on training images only), times each
engine in its own process, checks Dice after conversion, and runs the streaming test.
Outputs: `reports/inference.md`, `reports/inference/*.csv`. Close other programs while
timing; numbers vary with load, power settings and drivers.

## 7. Phase 6: SRAD in C++

```powershell
pytest -q tests/test_srad_cpp.py
python scripts/benchmark_srad.py --data-root data/raw
```

Outputs: `reports/srad_cpp.md`, `reports/srad_cpp/timings.csv`. After editing `cpp/`, rerun
`python -m pip install -e .` to rebuild.

## 8. Phase 7: beamforming (simulated)

```powershell
python scripts/run_beamforming.py
```

Config: `configs/beamform.yaml` (simulation seed 7). Needs no dataset. Outputs:
`reports/beamforming.md`, `reports/beamforming/metrics.csv`,
`reports/figures/beamform_*.png`. Results were identical on the Windows laptop and on Linux.

## 9. Report figures

```powershell
python scripts/plot_study.py
python scripts/make_report_figures.py
```

`plot_study.py` draws the Phase 3 confidence-interval figure. `make_report_figures.py` draws
the other `reports/figures/report_*.png` figures used in `reports/REPORT.md`, from the CSVs
in `reports/`. Two of them (filter examples, segmentation examples) also need BUSI in
`data/raw/` and the Phase 3 runs in `outputs/study/runs/`; with `--csv-only`, or when those
are missing, they are skipped.

## 10. Seeds and determinism

- Folds: seed 20261130 (`configs/audit.yaml`).
- Training: seeds 0, 1, 2 (`configs/study.yaml`). GPU training is not bit-for-bit
  deterministic; a retrain of one run (Phase 5) gave mean Dice 0.6575 against 0.6671, a
  difference smaller than the spread between seeds.
- Statistics: bootstrap and permutation seed 20261130, 10,000 resamples each.
- Filters, C++ SRAD and the beamformer are deterministic.
