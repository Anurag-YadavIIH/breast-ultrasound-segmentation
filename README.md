# SonoSeg: Breast Ultrasound Lesion Segmentation

A pre-registered study of whether classical speckle filtering helps a U-Net segment breast lesions in ultrasound images, with a data audit, real-time inference benchmarks, a C++ filter and a plane-wave beamformer.

> Research code. Not for clinical use.

## At a glance

- **What:** an end-to-end ultrasound imaging pipeline on the public BUSI dataset (780 images): data audit, speckle filters, U-Net segmentation, ONNX inference, a C++ SRAD filter, delay-and-sum beamforming.
- **Question:** does despeckling (SRAD, bilateral) or contrast enhancement (CLAHE) before a U-Net change lesion segmentation accuracy?
- **Result:** no. Across 60 training runs, no filter moved mean Dice by more than 0.006, and all three 95 % confidence intervals lie inside the pre-registered "no meaningful change" band of ±0.02 Dice.
- **How:** the analysis plan was committed to git before any training; folds keep near-duplicate images together (a naive split would put 37 % of images in a test fold while a near-copy sits in training); paired, cluster-resampled statistics with Holm correction.
- **Built with:** Python, PyTorch, MONAI, ONNX Runtime, OpenCV, SimpleITK, scikit-image, C++17, pybind11, CMake, pytest, GitHub Actions.

![Mean Dice difference of each filter versus raw images, with 95 % confidence intervals, all inside the ±0.02 band](reports/figures/study_dice_differences.png)

*Each dot is the mean change in Dice when a filter is applied before the U-Net, over 631 lesion images. The bars are 95 % confidence intervals. All sit inside the grey band the study defined in advance as "no meaningful change". Source: [`reports/study.md`](reports/study.md).*

## In plain words

Ultrasound images look grainy. The grain is called speckle: it comes from many tiny echoes interfering with each other, not from the tissue's real structure. Engineers have designed filters to remove it for decades. I asked whether those filters still help when a neural network does the segmentation. I trained the same network 60 times with and without three filters and measured how well it outlined each lesion. The filters did make the images smoother, but the network segmented lesions just as well without them. Along the way I found that 43 % of the dataset's images have near-copies, which a normal random split ignores.

## What I found

**1. The dataset has many near-duplicates and some label conflicts.** 335 of 780 BUSI images (42.9 %) have at least one near-copy, in 149 groups. A normal random 5-fold split puts on average 182.5 of 226 duplicate pairs across training and test, so about 287 images (37 %) would be tested while a near-copy sits in the training set. My grouped folds have zero such pairs. Ten duplicate pairs carry different class labels; I excluded those 18 images before training, leaving 762. [`reports/data_audit.md`](reports/data_audit.md)

**2. Filters improve image-quality measures, modestly.** SRAD raised the speckle measure ENL (higher means smoother) from 34.1 to 129.7 and lesion contrast-to-noise ratio from 1.065 to 1.125 on average, while keeping 92 % of the border sharpness. A rule fixed before measuring picked SRAD and bilateral as the two filters to test. CLAHE lowered contrast-to-noise ratio, because it amplifies speckle along with everything else. [`reports/filters.md`](reports/filters.md)

**3. Those gains did not change segmentation.** Mean lesion Dice on raw images was 0.716 (median 0.857). Differences versus raw: SRAD +0.0055, bilateral +0.0031, CLAHE −0.0027, with Holm-adjusted p of 0.24, 0.73 and 0.73. The study could detect differences of about 0.010 to 0.017 Dice, so any real effect is smaller than the ±0.02 that would matter. [`reports/study.md`](reports/study.md)

**4. The model runs in real time; INT8 did not help.** On my laptop's GTX 1050 the U-Net takes 6.4 ms per frame (155 FPS). On the CPU, ONNX Runtime takes 12.4 ms against 23.3 ms for PyTorch and uses 90 MB of memory instead of 662 MB. INT8 quantization made the model file 3.5× smaller but not faster, and cost 0.004 Dice. Half precision was slower on this GPU, which has no fast fp16 units. [`reports/inference.md`](reports/inference.md)

**5. SRAD in C++ is 6× faster and gives identical output.** My C++17 SRAD, called from Python through pybind11, matches the NumPy version on all 12,965,369 test pixels and takes a median 147 ms instead of 906 ms per image. That is still too slow for 30 FPS at full resolution, and the study shows the filter is not needed for segmentation anyway. [`reports/srad_cpp.md`](reports/srad_cpp.md)

**6. Plane-wave compounding halves lateral width (simulated data).** On channel data from my own pulse-echo simulator, coherent compounding of 21 steered plane waves narrowed point targets from 1.10 mm to 0.57 mm and darkened anechoic cysts by 8 to 11 dB. Five angles gave an even narrower main lobe (0.50 mm) but side lobes about 8 dB higher. [`reports/beamforming.md`](reports/beamforming.md)

## Why you can trust it

The analysis plan (exclusion rule, metrics, statistics and the rule for choosing filters) is in [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) and was committed (`f7750bd`) before any network was trained. All 60 runs come from one code commit (`2292b79`), with checksums in [`reports/study/runs_manifest.csv`](reports/study/runs_manifest.csv). Every number in this README is produced by a script in [`scripts/`](scripts/) and written to [`reports/`](reports/); [`docs/REPRODUCING.md`](docs/REPRODUCING.md) gives the exact commands. 125 pytest tests cover data loading, the audit, filters, metrics, statistics, training, export, the C++ extension and the beamformer; mypy runs in strict mode; GitHub Actions installs the package (which compiles the C++ extension) and runs ruff, mypy and pytest on Linux for every push.

## Worth a closer look

- **A bug found by the type checker.** `cv2.resize(mask, size, cv2.INTER_NEAREST)` passes the interpolation flag into the output-buffer slot, so masks would have been resized with linear interpolation instead of nearest-neighbour. mypy flagged it; a regression test now guards it. ([`src/sonoseg/data/audit.py`](src/sonoseg/data/audit.py))
- **A noise estimate that was 20× off.** scikit-image's `estimate_sigma` assumes independent pixel noise. Speckle grains span several pixels, so non-local means did almost nothing until I replaced it with a median-based estimate, before measuring anything on BUSI. ([`docs/notes/phase2_speckle_filters.md`](docs/notes/phase2_speckle_filters.md))
- **Benchmarks that misled.** Child processes on Linux inherit the parent's peak-memory counter, so every engine first showed the same memory, and importing PyTorch in an ONNX helper inflated ONNX Runtime's figure. Both fixed. ([`docs/notes/phase5_inference.md`](docs/notes/phase5_inference.md))
- **Getting C++ to vectorise.** The first C++ version was correct but only about 2× faster; edge checks inside the pixel loop blocked SIMD. Moving them out gave 6× with bit-identical output. ([`docs/notes/phase6_cpp.md`](docs/notes/phase6_cpp.md))
- **Checking the simulator against theory.** Background speckle first had mean/std 1.6 instead of the 1.91 expected for fully developed speckle, because there were too few scatterers per resolution cell. I raised the density before comparing anything. ([`docs/notes/phase7_beamforming.md`](docs/notes/phase7_beamforming.md))

## Quick start

Run on Windows 10 with Anaconda and Python 3.11. The C++ extension needs a compiler: Visual Studio Build Tools ("Desktop development with C++") on Windows, GCC on Linux.

```powershell
conda create -n sonoseg python=3.11 -y
conda activate sonoseg
python -m pip install -e ".[dev,train,infer]"
pytest -q
```

Download BUSI from Kaggle ([aryashah2k/breast-ultrasound-images-dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)) and extract it into `data/raw/`. Then, for example:

```powershell
python scripts/run_audit.py --data-root data/raw
python scripts/run_filters.py --data-root data/raw --workers 4
python scripts/run_beamforming.py
```

The 60-run study runs on a Kaggle GPU notebook with `scripts/kaggle_phase3.py`. All steps: [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Repository map

| Path | What it holds |
|---|---|
| `src/sonoseg/data/` | BUSI loader, audit checks, grouped folds |
| `src/sonoseg/filters/` | median, bilateral, anisotropic diffusion, SRAD, non-local means, CLAHE |
| `src/sonoseg/metrics/` | image-quality metrics (ENL, CNR, border sharpness) and Dice, IoU, HD95 |
| `src/sonoseg/train/`, `models/`, `eval/` | preprocessing, augmentation, U-Net training, study statistics |
| `src/sonoseg/infer/` | ONNX export, INT8 quantization, timing helpers |
| `src/sonoseg/beamform/` | pulse-echo simulator, delay-and-sum, compounding metrics |
| `cpp/` | C++17 SRAD, pybind11 binding, CMake build |
| `scripts/` | one script per phase; each writes its report |
| `configs/` | every parameter, one YAML file per phase |
| `reports/` | generated results, figures and CSVs; [`REPORT.md`](reports/REPORT.md) summarises them |
| `docs/` | pre-registration, reproducing, limitations, model card, interview notes, phase notes |

## Status and limitations

All planned phases are done except the optional robustness study (simulated stronger speckle). The main limitations, in full in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md):

- One public dataset with no patient IDs; near-duplicate clusters stand in for patients.
- BUSI images are already log-compressed and post-processed by the scanner, which weakens the physical assumptions behind SRAD.
- Filter parameters are common defaults, not tuned.
- The overlay, axilla and alignment labels in [`data/labels/`](data/labels/) are a first pass by an AI assistant and have not yet been reviewed by me. The audit numbers that depend on them (overlay rate, detector precision and recall, alignment review) are provisional. No training decision used them.
- Beamforming results come from simulated data (no attenuation, directivity or noise); the PICMUS challenge data could not be downloaded.
- Speed numbers come from one laptop. The CPU stands in for an edge device; no edge device was tested.

## How this was built

I designed the study and made the decisions at each step (exclusion rules, the pre-registration, the filter-selection rule, what to report), ran every experiment on my laptop and on Kaggle, and reviewed the results. Much of the code and documentation was written with an AI coding assistant (Claude) under my direction.

## Data, credits and licence

- **BUSI:** Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 2020;28:104863. [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863). Kaggle copy used: aryashah2k/breast-ultrasound-images-dataset, listed there as CC0: Public Domain. Images are not committed; check sheets in `reports/figures/` show downscaled BUSI images.
- **BUSI data-quality letter:** Pawłowska A, Karwat P, Żołek N. Letter to the Editor re: "Dataset of breast ultrasound images". [PMC10293973](https://pmc.ncbi.nlm.nih.gov/articles/PMC10293973/). It motivated the audit; all audit numbers here come from my own scripts.
- **SRAD:** Yu Y, Acton ST. Speckle reducing anisotropic diffusion. *IEEE Transactions on Image Processing* 2002;11(11):1260-1270.
- **Libraries:** PyTorch, MONAI, ONNX Runtime, OpenCV, SimpleITK, scikit-image, scikit-learn, SciPy, matplotlib, pybind11, scikit-build-core.
- **Licence:** no licence file yet, so all rights are reserved until one is added.

## Contact

Anurag Yadav: [GitHub](https://github.com/Anurag-YadavIIH) · [LinkedIn](https://www.linkedin.com/in/anurag-yadav-ai)
