# SonoSeg: Breast Ultrasound Lesion Segmentation

A pre-registered study of whether classical speckle filtering improves U-Net segmentation of breast lesions in ultrasound images, with a dataset audit, real-time inference benchmarks, a C++ implementation of the SRAD filter and a plane-wave beamformer.

> **Note:** research code. Not intended for clinical use.

**[Read the project report (web page)](https://anurag-yadaviih.github.io/breast-ultrasound-segmentation/)** · [Reproduce the results](docs/REPRODUCING.md) · [Limitations](docs/LIMITATIONS.md)

![U-Net segmentation examples on held-out BUSI images: ground truth in blue, prediction in orange](reports/figures/report_segmentation_examples.png)

<sub>Ground truth (blue) and U-Net prediction (orange) on held-out images, chosen automatically at the 90th, 50th, 25th and 10th percentiles of Dice rather than hand-picked.</sub>

## Overview

Ultrasound images contain speckle, a granular interference pattern that classical filters such as SRAD (speckle reducing anisotropic diffusion) are designed to suppress. This project asks whether that preprocessing still helps when a neural network performs the segmentation.

The study uses the public BUSI dataset (780 images). The analysis plan, including exclusion rules, metrics, statistics and the rule for selecting filters, was committed to the repository before any model was trained ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)).

**Main finding:** neither despeckling (SRAD, bilateral filter) nor contrast enhancement (CLAHE) changed segmentation accuracy meaningfully. Across 60 training runs, every 95 % confidence interval for the change in Dice lies inside the pre-registered equivalence band of ±0.02.

![Mean change in Dice for each filter versus raw images, with 95 % confidence intervals inside the ±0.02 band](reports/figures/study_dice_differences.png)

## Key results

| Area | Result | Source |
|---|---|---|
| Dataset audit | 335 of 780 images (42.9 %) have near-duplicates. A random 5-fold split would place about 37 % of images in a test fold with a near-copy in training; the grouped folds used here have none. 18 images with conflicting class labels were excluded. | [`reports/data_audit.md`](reports/data_audit.md) |
| Image quality | SRAD raised ENL from 34.1 to 129.7 and mean lesion CNR from 1.065 to 1.125, retaining 92 % of border sharpness. CLAHE reduced CNR. | [`reports/filters.md`](reports/filters.md) |
| Segmentation | Mean Dice on raw images 0.716 (median 0.857). Change vs raw: SRAD +0.0055 [−0.0004, +0.0121], bilateral +0.0031 [−0.0034, +0.0098], CLAHE −0.0027 [−0.0131, +0.0075]. Holm-adjusted p = 0.24, 0.73, 0.73. | [`reports/study.md`](reports/study.md) |
| Inference | GTX 1050: 6.44 ms per frame (155 FPS). CPU: ONNX Runtime 12.41 ms and 90 MB vs PyTorch 23.28 ms and 662 MB. INT8: 3.5× smaller model, no speed-up, −0.004 Dice. | [`reports/inference.md`](reports/inference.md) |
| C++ SRAD | Median 146.6 ms vs 905.5 ms per image (6.0× faster), bit-identical output on 12,965,369 pixels. | [`reports/srad_cpp.md`](reports/srad_cpp.md) |
| Beamforming (simulated) | Coherent compounding of 21 plane waves narrowed lateral resolution from 1.10 to 0.57 mm and improved anechoic cyst contrast by 8 to 11 dB. | [`reports/beamforming.md`](reports/beamforming.md) |

Brackets show 95 % confidence intervals. The full write-up is in [`reports/REPORT.md`](reports/REPORT.md).

## Visual summary

<table>
  <tr>
    <td width="50%"><img src="reports/figures/report_filter_examples.png" alt="The four study arms on one ultrasound image"><br><sub><b>Preprocessing arms.</b> Raw, SRAD, bilateral and CLAHE on one BUSI image.</sub></td>
    <td width="50%"><img src="reports/figures/report_leakage.png" alt="Near-duplicate leakage in random splits versus grouped folds"><br><sub><b>Data leakage.</b> Random splits put about 37 % of images in test with a near-copy in training; grouped folds put none.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="reports/figures/report_latency.png" alt="Inference latency per engine"><br><sub><b>Inference speed.</b> Latency, throughput and memory per engine on a laptop.</sub></td>
    <td width="50%"><img src="reports/figures/report_compounding.png" alt="Plane-wave compounding metrics on simulated data"><br><sub><b>Beamforming (simulated).</b> Resolution, side lobes and cyst contrast against the number of compounded angles.</sub></td>
  </tr>
</table>

More figures, with full captions, are in the [project report](reports/REPORT.md).

## Methods

- **Data audit:** perceptual hashing (pHash) to find near-duplicates, union-find clustering, StratifiedGroupKFold so each cluster stays in one fold, and leakage measured on repeated random splits.
- **Filters:** median, bilateral, Perona-Malik anisotropic diffusion, SRAD, non-local means and CLAHE, compared on ENL, speckle index, CNR and border sharpness. Parameters were fixed before measuring.
- **Segmentation study:** MONAI 2-D U-Net, Dice plus cross-entropy loss, 60 epochs; 4 arms × 5 grouped folds × 3 seeds on Kaggle T4 GPUs. Paired per-image Dice differences, cluster bootstrap confidence intervals, cluster sign-flip permutation tests and Holm correction.
- **Inference:** ONNX export, ONNX Runtime, static INT8 quantization calibrated on training images only; mean and p95 latency, peak memory and accuracy after conversion.
- **C++:** SRAD in C++17 with pybind11 bindings, built with CMake through scikit-build-core; the GIL is released during filtering.
- **Beamforming:** pulse-echo simulator, plane-wave delay-and-sum with Hann apodization and coherent compounding; FWHM, peak side-lobe level, CNR and contrast.

## Installation

Requirements: Python 3.11 and a C++ compiler (Visual Studio Build Tools with "Desktop development with C++" on Windows, GCC on Linux). Tested on Windows 10 with Anaconda and on Ubuntu in CI.

```bash
conda create -n sonoseg python=3.11 -y
conda activate sonoseg
python -m pip install -e ".[dev,train,infer]"
pytest -q
```

Installing the package compiles the C++ extension. The optional extras are `dev` (pytest, mypy, ruff), `train` (PyTorch, MONAI) and `infer` (ONNX, ONNX Runtime).

## Usage

Download BUSI from Kaggle ([aryashah2k/breast-ultrasound-images-dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)) and extract it into `data/raw/`.

```bash
python scripts/run_audit.py --data-root data/raw                 # Phase 1: dataset audit
python scripts/run_filters.py --data-root data/raw --workers 4   # Phase 2: filters
python scripts/train_export_model.py --data-root data/raw        # Phase 5: train and export model
python scripts/benchmark_inference.py --data-root data/raw       # Phase 5: inference benchmarks
python scripts/benchmark_srad.py --data-root data/raw            # Phase 6: C++ vs NumPy SRAD
python scripts/run_beamforming.py                                # Phase 7: beamforming
```

The 60-run study (Phase 3) runs on a Kaggle GPU notebook with `scripts/kaggle_phase3.py`. Full instructions for every phase: [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Reproducibility

- Every reported number is generated by a script in `scripts/` from a configuration file in `configs/` and written to `reports/`.
- The pre-registration was committed (`f7750bd`) before any training. All 60 study runs come from one commit (`2292b79`); per-run checksums are in [`reports/study/runs_manifest.csv`](reports/study/runs_manifest.csv).
- Folds and the study set are versioned with SHA-256 checksums. Seeds are fixed in the configuration files.
- 125 pytest tests, strict mypy and ruff run in GitHub Actions on every push, including the C++ build.

## Repository structure

```
configs/            parameters for each phase (YAML)
cpp/                C++17 SRAD, pybind11 binding, CMake build
docs/               pre-registration, reproduction guide, limitations, model card, technical notes
reports/            generated reports, CSV results and figures
scripts/            one entry point per phase
src/sonoseg/
  data/             BUSI loader, audit checks, grouped folds
  filters/          speckle filters and CLAHE
  metrics/          image-quality and segmentation metrics
  train/, models/   preprocessing, augmentation, U-Net, training loop
  eval/             study statistics
  infer/            ONNX export, quantization, benchmarking
  beamform/         simulator, delay-and-sum, beamforming metrics
tests/              pytest suite
```

## Documentation

| Document | Contents |
|---|---|
| [`reports/REPORT.md`](reports/REPORT.md) | Full report: question, audit, methods, results, limitations, next steps |
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | Analysis plan committed before training |
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | Step-by-step reproduction of every result |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Known limitations |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Model details, evaluation and intended use |
| [`docs/notes/`](docs/notes/) | Technical notes for each phase |

## Limitations

- One public dataset without patient IDs; near-duplicate clusters stand in for patients.
- BUSI images are log-compressed and post-processed by the scanner, which weakens the physical assumptions behind SRAD.
- Filter parameters are standard defaults, not tuned.
- The overlay and alignment labels in `data/labels/` are under review; the audit figures that depend on them are provisional. The segmentation study does not depend on them.
- Beamforming results use simulated channel data only.
- Timings come from one laptop; the CPU stands in for an edge device.
- The optional robustness study (Phase 4) is not included.

Details: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Data and references

- Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 2020;28:104863. [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863). Kaggle copy listed as CC0: Public Domain. Images are not included in this repository.
- Pawłowska A, Karwat P, Żołek N. Letter to the Editor re: "Dataset of breast ultrasound images". [PMC10293973](https://pmc.ncbi.nlm.nih.gov/articles/PMC10293973/).
- Yu Y, Acton ST. Speckle reducing anisotropic diffusion. *IEEE Transactions on Image Processing* 2002;11(11):1260-1270.

## License

The code is released under the [MIT License](LICENSE). The BUSI dataset is not included and is subject to its own terms.

## Author

**Anurag Yadav**: [GitHub](https://github.com/Anurag-YadavIIH) · [LinkedIn](https://www.linkedin.com/in/anurag-yadav-ai)
