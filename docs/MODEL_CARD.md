# Model card: SonoSeg U-Net (raw arm, fold 0, seed 0)

Research code. Not for clinical use, diagnosis or any decision about a patient.

## Model

- **What it does:** predicts a binary lesion mask for a single 2-D breast ultrasound B-mode
  image.
- **Architecture:** MONAI 2-D U-Net, 1 input channel (grayscale), 1 output channel (sigmoid),
  channels 16, 32, 64, 128, 256, strides 2, 2, 2, 2, 2 residual units per level. Settings in
  `configs/study.yaml`; built by `src/sonoseg/models/unet.py`.
- **Input:** a grayscale image of any size, scaled to [0, 1], padded to square with zeros and
  resized to 256 × 256 (`src/sonoseg/train/preprocess.py`). No speckle filter (the "raw" arm).
- **Output:** probability per pixel; threshold 0.5; resized back and cropped to the original
  image size.
- **Files (not committed):** `outputs/model/raw_fold0_seed0.pt` (PyTorch weights, sha256
  starting `86b5b83f`), `model_fp32.onnx` (6.75 MB) and `model_int8.onnx` (1.94 MB), with
  checksums in `reports/inference.md`. Recreate them with `scripts/train_export_model.py` and
  `scripts/benchmark_inference.py`.

## Training

- **Data:** BUSI study set (762 images after the pre-registered exclusion rule), folds 1 to 4
  of the grouped split (607 images, normal images included with empty masks). Fold 0 (155
  images) is held out.
- **Recipe:** Dice plus binary cross-entropy loss, Adam at 1e-3 with cosine decay, 60 epochs,
  batch 8, mixed precision, horizontal flip and small affine augmentation, last checkpoint.
  Identical to the Phase 3 study recipe.

## Evaluation (fold 0, 155 images)

Source: `reports/inference.md`.

| engine | lesion Dice mean | normal images with any foreground |
|---|---|---|
| PyTorch fp32 | 0.6575 | 0.769 |
| ONNX Runtime fp32 | 0.6575 | 0.769 |
| ONNX Runtime INT8 | 0.6536 | 0.808 |

For the whole-dataset picture use the Phase 3 study (`reports/study.md`): over 5 folds and
3 seeds, raw-arm lesion Dice has mean 0.716 and median 0.857, and 28 of 631 lesion images
get an empty prediction. Fold 0 is harder than average for this model.

## Speed (one laptop)

PyTorch on a GTX 1050: 6.44 ms per frame. ONNX Runtime on the CPU: 12.41 ms (fp32), 13.34 ms
(INT8). The CPU stands in for an edge device; no edge device was tested.

## Intended use

Learning and research: studying preprocessing effects, inference optimisation and
benchmarking on public data.

## Out of scope

- Any clinical use, including second reading or triage.
- Deciding whether an image contains a lesion: about 77 % of normal fold-0 images get some
  predicted foreground.
- Images from other scanners, other body parts, Doppler or elastography modes, or video
  without separate testing.

## Known limitations

- Trained and tested on one public dataset without patient IDs; near-duplicate clusters
  stand in for patients.
- Some BUSI images contain burned-in annotations (calipers, text), which the model may use
  as cues.
- The INT8 model changed one image's Dice by 0.374; check worst cases, not only the mean,
  before using it.
- Full list: `docs/LIMITATIONS.md`.

## Data and licence

BUSI: Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Data in Brief 2020;28:104863,
doi:10.1016/j.dib.2019.104863. Kaggle copy listed as CC0: Public Domain. The code is released
under the MIT License (`LICENSE`).
