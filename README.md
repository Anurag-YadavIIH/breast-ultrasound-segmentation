# SonoSeg: Breast Ultrasound Lesion Segmentation

Speckle-aware breast ultrasound segmentation study on BUSI. Work in progress: no results yet.

## Setup (Windows, Anaconda, Python 3.11)

```powershell
conda create -n sonoseg python=3.11 -y
conda activate sonoseg
python -m pip install -e ".[dev]"
ruff check .
mypy
pytest -q
```

Start each session with `conda activate sonoseg`. Without Anaconda, a plain venv works too:
`python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1`.

## Data

BUSI: Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. Data in
Brief. 2020;28:104863. doi:10.1016/j.dib.2019.104863. Kaggle copy used:
`aryashah2k/breast-ultrasound-images-dataset`, licence listed there as CC0: Public Domain.
Extract it into `data/raw/`. Raw images are not committed; check sheets in `reports/figures/`
show downscaled BUSI images.

## Phase 1: data audit

Locally:

```powershell
python scripts/run_audit.py --data-root data/raw
```

On Kaggle (add the BUSI dataset as notebook input, and turn on Internet in settings):

```python
!git clone https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation.git
%cd breast-ultrasound-segmentation
!pip install -q -e .
!python scripts/run_audit.py --data-root /kaggle/input
```

The loader searches under `--data-root` for the `benign`, `malignant` and `normal` folders, so
the exact Kaggle path does not matter. Then download `reports/` from the notebook output and
commit it. Outputs:

- `reports/data_audit.md`: the report
- `reports/audit/folds.csv` and its `.sha256`: the grouped folds every later phase uses
- `reports/audit/images.csv`, `near_duplicate_pairs.csv`, `leakage.csv`
- `reports/figures/audit_*.png`: check sheets to review by eye
- `reports/figures/label_sample_*.png` and `reports/audit/*_template.csv`: hand-labelling sheets

### Hand labels

1. Copy `reports/audit/overlay_labels_template.csv` to `data/labels/overlay_labels.csv`.
   Looking at `reports/figures/label_sample_*.png`, fill `overlay` (y if any burned-in text,
   caliper, marker or box) and `axilla` (y if labelled or clearly an axilla view) with y or n.
2. Copy `reports/audit/alignment_review_template.csv` to `data/labels/alignment_review.csv`.
   Looking at `reports/figures/audit_alignment_p*.png`, fill `misaligned` with y or n.
3. Commit, push, rerun the audit. The report then shows precision and recall for the
   overlay detectors and the reviewed misalignment count.

## Phase 2: speckle filters and contrast enhancement

```powershell
python scripts/run_filters.py --data-root data/raw --workers 4
```

Applies every filter in `configs/filters.yaml` (median, bilateral, anisotropic diffusion, SRAD,
non-local means, CLAHE, and CLAHE after each despeckler) to the study images, measures ENL,
speckle index, CNR and border sharpness, and applies the pre-registered rule that picks the
two despeckling arms for Phase 3. Outputs: `reports/filters.md`, `reports/filters/*.csv`,
`reports/figures/filters_*.png`.

## Phase 3: pre-registered segmentation study

Plan: `docs/PREREGISTRATION.md`. Arms: raw, SRAD, bilateral, CLAHE. 5 grouped folds x 3 seeds
= 60 MONAI U-Net runs. Settings: `configs/study.yaml`.

On Kaggle (GPU T4 x2, Internet on, BUSI attached), one cell:

```python
!git clone https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation.git
%cd breast-ultrasound-segmentation
!pip install -q -e ".[train]"
!python scripts/kaggle_phase3.py --data-root /kaggle/input
```

Outputs: `/kaggle/working/phase3.zip` with every run's results, predictions (bit-packed) and
checksums, plus `reports/study.md`. Locally, a smoke test on CPU:

```powershell
python scripts/train_study.py --data-root data/raw --epochs 1 --image-size 64 --folds 0 --seeds 0
```

## Phase 5: real-time inference

Settings: `configs/inference.yaml`. Needs `pip install -e ".[train,infer]"`.

```powershell
python scripts/train_export_model.py --data-root data/raw   # retrain raw fold 0 seed 0, save weights
python scripts/benchmark_inference.py --data-root data/raw  # ONNX, INT8, latency, Dice, streaming
```

Outputs: `reports/inference.md` and `reports/inference/*.csv`. CPU results are labelled
"edge proxy": no real edge device was tested.

## Phase 6: SRAD in C++

`cpp/srad.cpp` (C++17) with a pybind11 binding (`cpp/bindings.cpp`), built by CMake through
scikit-build-core, so `pip install -e .` compiles it (needs a C++ compiler: MSVC Build Tools
on Windows, GCC on Linux). Use it with `srad(image, backend="cpp")`.

```powershell
pytest -q tests/test_srad_cpp.py                 # C++ and NumPy outputs must match
python scripts/benchmark_srad.py --data-root data/raw
```

Output: `reports/srad_cpp.md` and `reports/srad_cpp/timings.csv`.

## Phase 7: plane-wave beamforming (simulated data)

PICMUS could not be downloaded, so `src/sonoseg/beamform/simulate.py` simulates plane-wave
channel data (point scatterers, Gaussian-modulated pulse; no attenuation, directivity or noise).
Delay-and-sum with Hann receive apodization and coherent compounding is in
`src/sonoseg/beamform/das.py`. Settings: `configs/beamform.yaml`.

```powershell
python scripts/run_beamforming.py
```

Output: `reports/beamforming.md` (every table labelled as simulated),
`reports/beamforming/metrics.csv`, `reports/figures/beamform_*.png`.
