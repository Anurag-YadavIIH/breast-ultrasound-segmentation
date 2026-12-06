# CLAUDE.md: instructions for Claude Code on this repo

Current status (2026-12-06): Phases 1, 2 and 3 done (Phase 1 labels still claude-first-pass).
Phase 3 ran on Kaggle (60 runs, Tesla T4, code commit 2292b79); all runs verified (checksums,
coverage, config). Result: all three arms "no meaningful change" vs raw (reports/study.md).
Run folders are in outputs/ (git-ignored); reports/study/runs_manifest.csv holds their checksums.
Any further analysis is post-hoc and must be labelled so. Phase 5 code written
(scripts/train_export_model.py, scripts/benchmark_inference.py, src/sonoseg/infer/), tested on
synthetic data only; next: run on the laptop (GTX 1050 + CPU).
Teaching notes: docs/notes/. Every script takes `--data-root`.

Environment: Windows laptop, PowerShell, VS Code, venv in `.venv` (see README for setup). Use
`pathlib` for all paths and keep file names case-correct, since CI runs on Linux. BUSI file names
contain spaces and parentheses, e.g. `benign (1)_mask_1.png`, so quote them. `cv2.imread` can fail on
non-ASCII Windows paths: decode through `np.fromfile` plus `cv2.imdecode`.

Commits and pull requests: never add Co-Authored-By trailers, "Generated with" lines or any
other AI attribution. Commit messages contain only the message itself.
Never commit anything from `data/raw/`. Do not read `~/.kaggle/kaggle.json` or print its contents.
Before each commit, run `ruff check .`, `mypy` and `pytest -q`.

Known issue to check, not assume: a published letter (PMC10293973) raises quality problems in BUSI.
Read it, then measure these problems ourselves. Report only numbers produced by our own scripts.

The full project brief follows and is binding.

---

# Project: SonoSeg, speckle-aware breast ultrasound segmentation

## Who I am and why this project exists
I'm Anurag Yadav, M.Tech in Ophthalmic Engineering from IIT Hyderabad. My portfolio has retinal
imaging projects: OcuVal (OCT fluid segmentation across scanner brands, pre-registered, IEC 62304
docs, 682 tests), RetinaPrep (fundus data-leakage audit) and a DR grading model. I'm applying for an
AI Medical Imaging Engineer role at an ultrasound research lab (Medical Ultrasound Research Lab,
IIT Hyderabad). The job wants ultrasound physics, speckle filtering, contrast enhancement,
beamforming, SimpleITK/scikit-image, C++ and real-time, low-latency inference. I have none of these
on my record yet. This project closes those gaps with real, verifiable work.

I have about 6 days. I must be able to explain every line in an interview, so work as a coach, not
a ghostwriter:
- Before each phase, explain the concept in plain words (the physics or the method) in 10 lines or less.
- Explain why you chose each design and what the alternative was.
- At the end of each phase, give me 3 interview questions on that phase and check my answers.
- If I ask you to just write something, still leave a short "why" comment at each decision point.

## Hard rules
1. Honesty first. Never invent a number. Every figure in README/REPORT must come from a script in
   the repo that I can rerun. If a result is null or negative, report it plainly. Never write
   "validated", "proven", "production-grade", "clinical-grade" or "state of the art".
2. No em dashes anywhere (code comments, docs, commit messages). Use commas, colons or "to".
3. Pre-register before training: write `docs/PREREGISTRATION.md` (hypotheses, primary metric,
   statistical test, seeds, folds, what counts as a win) and commit it BEFORE any training run.
   Any analysis added later is labelled post-hoc.
4. Tests for everything that touches data or metrics (pytest). Type hints with mypy clean, ruff
   lint. GitHub Actions CI runs the tests and builds the C++ extension.
5. Reproducible: fixed seeds, a config file per experiment, `REPRODUCING.md` with exact commands,
   and saved predictions with checksums.
6. My hardware: local GTX 1050 (4 GB VRAM), plus free Kaggle/Colab T4. Keep defaults small:
   256x256 inputs, batch size 8, mixed precision where supported.

## Data
Primary: BUSI (Breast Ultrasound Images, Al-Dhabyani et al., Data in Brief 2020). 780 PNG images
from about 600 women, classes normal / benign / malignant, with lesion masks (some images have more
than one mask file, e.g. `_mask_1`). Normal images have empty masks. Download from Kaggle; verify
the licence and cite the paper in the README. If you can't download it from your environment, tell
me and I'll download it myself and put it in `data/raw/`.

Stretch (beamforming): PICMUS plane-wave challenge data (IEEE IUS 2016, HDF5, from the CREATIS
website). If it can't be downloaded, build a small NumPy pulse-echo simulator (point scatterers +
an anechoic cyst, linear array, Gaussian-modulated pulse) and say clearly in the report that the
data is simulated.

## Phase 1: data audit (reuse my RetinaPrep mindset)
- Loader that merges multiple masks per image, with tests.
- Audit BUSI for: exact and near-duplicate images (perceptual hash + a visual check sheet),
  burned-in overlays (text, calipers, markers), image-size and aspect-ratio variation, empty masks,
  and mask-image misalignment.
- BUSI has no patient IDs, so build grouped splits: cluster near-duplicates and keep each cluster in
  one fold. Measure how many duplicate pairs a naive random split would leak across train/test.
- Output: `reports/data_audit.md` with counts and example figures.
- Teach me: how B-mode images are formed (pulse-echo, time-of-flight, envelope, log compression),
  and why speckle exists (coherent interference of sub-resolution scatterers, multiplicative,
  roughly Rayleigh-distributed envelope). Also connect it to OCT speckle, since both are coherent
  imaging.

## Phase 2: speckle filtering and contrast enhancement
Implement and compare (one module per filter, all sharing one interface):
- none (raw), median (OpenCV), bilateral (OpenCV), anisotropic diffusion (SimpleITK
  CurvatureAnisotropicDiffusion or GradientAnisotropicDiffusion), SRAD (speckle-reducing
  anisotropic diffusion, Yu and Acton 2002, written by us in NumPy), non-local means
  (scikit-image), and CLAHE contrast enhancement (scikit-image or OpenCV), alone and after the best
  despeckler.
- Image-quality metrics using the masks: speckle index / ENL in a homogeneous background patch,
  CNR between lesion and background, and an edge preservation measure at the lesion border.
- Figure grid: same images under every filter, with metrics in the captions.
- Teach me: why speckle is multiplicative and what that means for filter design, why SRAD suits
  ultrasound, and what CLAHE does to the histogram.

## Phase 3: pre-registered segmentation study
Question: does classical despeckling or contrast enhancement before a U-Net change lesion
segmentation Dice on BUSI, or does the network learn to ignore speckle anyway?
- Model: MONAI U-Net (2-D), Dice + BCE loss, same augmentations for every arm.
- Arms: raw vs best 2 despeckling filters from Phase 2 vs CLAHE (choose arms in the
  pre-registration from Phase 2 metrics only, before any training).
- 5-fold grouped CV x 3 seeds. Primary metric: per-image Dice on lesion images. Secondary: IoU,
  HD95, false-positive rate on normal images.
- Statistics: paired per-image differences vs raw, bootstrap 95% CIs, Holm correction.
  State the smallest difference the study can detect.
- Commit `docs/PREREGISTRATION.md` first, then run.
- Teach me: why paired comparisons, why grouped folds, what Holm correction protects against.

## Phase 4: robustness to acoustic noise (post-hoc unless pre-registered)
- Simulate stronger speckle (multiplicative Rayleigh noise at 3 levels) and gain/contrast shifts on
  the test folds; measure Dice drop for raw-trained vs filter-trained models.
- Train one arm with speckle augmentation and compare.
- Teach me: common ultrasound artefacts (shadowing, posterior enhancement, reverberation) and which
  of them this simulation does and does not represent.

## Phase 5: real-time inference and optimisation
- Export the best model to ONNX; benchmark ms/frame and FPS (mean, p95) for PyTorch fp32 GPU,
  PyTorch fp16 GPU, ONNX Runtime fp32 CPU and ONNX Runtime INT8 dynamic or static quantization CPU,
  with peak memory. Report Dice before vs after quantization on the same test images.
- Label CPU results as "CPU (edge proxy)". We have no real edge device, so don't claim one.
- A small streaming demo that runs the full pipeline (filter + model) on a sequence of frames and
  reports throughput.

## Phase 6: C++ (closes my C++ gap)
- Implement SRAD (and, if time allows, delay-and-sum from Phase 7) in modern C++17, exposed to
  Python with pybind11, built with CMake through scikit-build-core so `pip install -e .` works.
- Tests check that the C++ and NumPy outputs match within tolerance. Benchmark the speed-up.
- Teach me the C++ as you go: memory layout, passing NumPy arrays without copies, RAII, why the
  speed-up is what it is. Keep the code simple enough for me to explain.

## Phase 7 (stretch): beamforming
- Delay-and-sum beamforming on PICMUS plane-wave data (or the simulator): time-of-flight delays,
  apodization, envelope detection via Hilbert transform, log compression, dynamic range.
- Compare 1 angle vs coherent compounding over multiple angles: lateral resolution (FWHM on point
  targets) and CNR on the cyst.
- Teach me each step, since this is the core of an ultrasound lab's work.

## Repo layout
```
sonoseg/
  src/sonoseg/   data/ filters/ metrics/ models/ train/ eval/ infer/ beamform/
  cpp/           srad.cpp, das.cpp, bindings.cpp, CMakeLists.txt
  configs/       one YAML per experiment
  tests/
  docs/          PREREGISTRATION.md, REPRODUCING.md, MODEL_CARD.md, LIMITATIONS.md
  reports/       data_audit.md, filters.md, REPORT.md, figures/
  .github/workflows/ci.yml
  pyproject.toml, Dockerfile, README.md
```
Stack: Python 3.11, PyTorch, MONAI, SimpleITK, scikit-image, OpenCV, NumPy/SciPy, h5py,
onnx/onnxruntime, pybind11 + scikit-build-core, pytest, mypy, ruff.

## Priority if time runs short
Must: Phases 1, 2, 3, 5. Should: Phase 6 (C++), Phase 7 (beamforming). Could: Phase 4, Docker, demo
UI. Tell me at the end of each day where we stand against this list.

## Final outputs
1. `reports/REPORT.md`: question, data audit, methods, results with CIs, what didn't work,
   limitations, next steps.
2. README written for three readers (recruiter in 30 seconds, engineer, reviewer), plain language,
   every number linked to the script that produced it.
3. `docs/RESUME_FACTS.md`: 4 to 6 verified facts I can put on my resume (numbers copied from the
   outputs, with the file each came from).
4. A list of 10 interview questions on ultrasound physics, speckle, this study and the C++ part,
   with short model answers.

Start with Phase 1: set up the repo and environment, then explain B-mode image formation and
speckle before writing the audit code.