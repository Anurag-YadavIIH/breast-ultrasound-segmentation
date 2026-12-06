# Resume facts

Each fact below is backed by a file in this repository that a script generated. Use the
wording as a starting point; do not round the numbers further or drop the qualifiers.
None of these facts depends on the unreviewed audit labels in `data/labels/`.

1. **Data leakage audit.** Audited the BUSI breast ultrasound dataset (780 images) and found
   that 42.9 % of images have near-duplicates; a standard random 5-fold split would place
   about 37 % of images in a test fold with a near-copy in training. Built grouped folds with
   zero cross-fold duplicates and excluded 18 images with conflicting class labels.
   Source: `reports/data_audit.md` (sections on near-duplicates, leakage and grouped folds),
   `scripts/run_audit.py`.

2. **Pre-registered negative result.** Designed and pre-registered a 60-run U-Net study
   (PyTorch, MONAI) testing whether SRAD, bilateral or CLAHE preprocessing changes breast
   lesion segmentation; all three effects fell within ±0.02 Dice (95 % cluster-bootstrap CIs,
   Holm-corrected permutation tests), with a detectable difference of about 0.01 Dice.
   Source: `reports/study.md`, `docs/PREREGISTRATION.md` (commit `f7750bd`),
   `scripts/analyze_study.py`.

3. **Real-time CPU inference.** Exported the U-Net to ONNX and cut CPU latency from 23.3 ms
   to 12.4 ms per frame (80 FPS) and process memory from 662 MB to 90 MB with ONNX Runtime,
   with identical Dice; measured that INT8 quantization shrank the model 3.5× but gave no
   speed-up and cost 0.004 Dice. Laptop CPU as an edge proxy.
   Source: `reports/inference.md`, `scripts/benchmark_inference.py`.

4. **C++ acceleration.** Rewrote the SRAD despeckling filter in C++17 with pybind11 bindings
   and a CMake (scikit-build-core) build; 6.0× faster median runtime than the NumPy version
   with bit-identical output on 12.97 million test pixels.
   Source: `reports/srad_cpp.md`, `scripts/benchmark_srad.py`, `cpp/`, `tests/test_srad_cpp.py`.

5. **Plane-wave beamforming (simulated).** Implemented a pulse-echo simulator and plane-wave
   delay-and-sum beamformer with coherent compounding; on simulated data, 21-angle
   compounding narrowed lateral resolution from 1.10 to 0.57 mm and improved anechoic cyst
   contrast by 8 to 11 dB. Always say "simulated".
   Source: `reports/beamforming.md`, `scripts/run_beamforming.py`.

6. **Engineering practice.** 125 automated tests (pytest), strict type checking (mypy), ruff
   and GitHub Actions CI that compiles the C++ extension; every reported number regenerated
   by a script from versioned configs.
   Source: `tests/`, `.github/workflows/ci.yml`, `pyproject.toml`, `docs/REPRODUCING.md`.

## Words to avoid

Do not use the certification or hype words listed in `CLAUDE.md`, and do not claim the work
improves segmentation: the main finding is that the filters did not.
