# Pre-registration: does classical despeckling change U-Net segmentation on BUSI?

Status: registered 2026-11-30, before any segmentation model was trained.
Author: Anurag Yadav. This file is committed to git before any Phase 3 training run; its commit
hash is the registration timestamp. Any change after that is listed in section 10 with a date
and reason, and any analysis not listed here is reported as post-hoc.

One part is decided by a fixed rule instead of by name: which two despeckling filters become
study arms (section 4). The rule is set here, the Phase 2 metrics then choose the filters, and
the chosen names are recorded in section 10 before training starts.

## 1. Question

Does classical speckle filtering or contrast enhancement applied before a U-Net change lesion
segmentation accuracy on BUSI, or does the network learn to cope with speckle anyway?

## 2. Hypotheses

For each filter arm A, compared with the raw arm, on the same images:

- H0(A): the mean per-image Dice difference (A minus raw) on lesion images is 0.
- H1(A): it is not 0 (two-sided).

There are three arms compared with raw (section 4), so three tests.

## 3. Data

- BUSI (Al-Dhabyani et al., Data in Brief 2020), Kaggle copy
  `aryashah2k/breast-ultrasound-images-dataset`, 780 images.
- Exclusion rule: drop every image flagged `cross_class_duplicate` by the Phase 1 audit, because
  the same image appears under two class labels. Applied by `scripts/make_study_set.py`.
  Result: 18 images excluded (two images belong to two such pairs each), 762 kept
  (benign 427, malignant 204, normal 131).
- Kept on purpose: images with burned-in annotations (about a third, see
  `reports/data_audit.md` section 6), axilla views and possible needles. Reason: the overlay
  detector has precision of about 0.49 on the labelled sample, so excluding by it would remove
  many clean images, and axilla views and needles cannot yet be found reliably.
- Study list: `reports/audit/study_set.csv`,
  sha256 `7af21f294572cf372a2c727dbbfa98a9e63b12c4b2afae5ddef4f610ed6eab3b`.

## 4. Arms

All arms use the same images, folds, seeds, model, augmentation and training schedule. Only
the preprocessing applied to each image before training and testing differs.

1. raw: no filtering.
2. despeckle-1 and 3. despeckle-2: the two filters chosen by this rule from Phase 2.
4. clahe: CLAHE contrast enhancement on the raw image.

Selection rule for the two despeckling arms (candidates: median, bilateral, anisotropic
diffusion, SRAD, non-local means; parameters fixed in `configs/filters.yaml` before Phase 2
metrics are computed):

1. Drop any filter whose mean edge-preservation score at the lesion border is below 90 % of
   the raw image's score. Reason: a filter that blurs the border it should help segment is not
   a sensible candidate.
2. Rank the rest by mean CNR gain (filtered CNR minus raw CNR) over lesion images.
3. Take the top two. A tie on CNR gain is broken by higher edge preservation.

Phase 2 metrics use the lesion masks of every image. This is a data-dependent choice of
preprocessing, but it cannot pass label information into the network weights. It is listed as
a limitation.

## 5. Splits and seeds

- Folds: the 5 grouped folds in `reports/audit/folds.csv`
  (sha256 `62f7cda3084c8bbbbdd60895e36f6620c922e1e57eae295380cc7b10aedce97a`), restricted to the
  study list. Near-duplicate clusters never cross folds.
- Seeds: 0, 1, 2. Each (arm, fold, seed) is one training run: 4 x 5 x 3 = 60 runs.
- Every image is in the test fold exactly once per seed.

## 6. Model and training (identical for every arm)

- Preprocessing order: filter at native resolution, then pad to square with zeros (keeps the
  aspect ratio, which ranges from 0.57 to 2.05), then resize to 256 x 256. Masks get the same
  padding and nearest-neighbour resizing.
- Model: MONAI 2-D U-Net, 1 input channel, 1 output channel, channels (16, 32, 64, 128, 256),
  strides (2, 2, 2, 2), 2 residual units.
- Loss: Dice + binary cross-entropy (MONAI DiceCELoss, sigmoid).
- Optimiser: Adam, learning rate 1e-3, cosine decay to 0 over 60 epochs, batch size 8, mixed
  precision.
- Augmentation: random horizontal flip (p = 0.5), random affine (rotation within 10 degrees,
  scale 0.9 to 1.1). No intensity augmentation, so it cannot interact with the filters.
- Training set: all study images outside the test fold, including normal images with empty
  masks.
- Checkpoint: the model after the last epoch. No early stopping and no test-fold peeking.
- Prediction: sigmoid > 0.5, resized back to the original image size and cropped to remove the
  padding, then compared with the original-size mask.

## 7. Outcomes

Primary: per-image Dice on lesion images (benign and malignant, 631 images). An empty
prediction on a lesion image scores 0. For each image and arm, Dice is averaged over the three
seeds, giving one value per image per arm.

Secondary (reported for every arm, no hypothesis tests):

- IoU on lesion images.
- HD95 in pixels at original resolution on lesion images; images with an empty prediction are
  counted and reported separately, not given a number.
- False-positive rate on normal images: fraction of normal images with any predicted
  foreground pixel.
- Primary metric split by Phase 1 overlay flag (flagged vs not flagged). Descriptive only;
  the flag is a noisy proxy for annotations (precision about 0.49).

## 8. Statistics

- Paired design: for each arm, the per-image difference d = Dice(arm) minus Dice(raw).
- Unit of resampling: the near-duplicate cluster, not the image, because images in one cluster
  are not independent.
- Estimate: mean of d, with a 95 % cluster bootstrap confidence interval (10,000 resamples,
  seed 20261130, percentile method).
- Test: two-sided cluster-level sign-flip permutation test on mean d (10,000 permutations,
  same seed).
- Multiple comparisons: Holm correction across the three arms, family-wise alpha 0.05.
- Smallest effect of interest: 0.02 Dice.

How results will be described:

- "Changes Dice": Holm-adjusted p < 0.05.
- "No meaningful change": the 95 % CI lies entirely within -0.02 to +0.02.
- "Inconclusive": anything else.
- Detectable difference: from the observed standard deviation of cluster-mean differences,
  the report states the difference this study had 80 % power to detect at the strictest Holm
  level. This is computed after the runs and labelled as such.

## 9. Compute plan and fallback

60 runs on Kaggle T4. If the GPU quota cannot cover all 60, seeds are reduced to 0 and 1 for
every arm equally, decided and recorded in section 10 before any results are looked at.
Nothing is dropped for one arm only.

## 10. Amendments and deviations

| date | change | reason | before or after seeing Phase 3 results |
|---|---|---|---|
| 2026-12-05 | Despeckling arms fixed by the section 4 rule: despeckle-1 = srad, despeckle-2 = bilateral. All five candidates passed the edge test (edge ratio 0.922 to 0.999); ranked by CNR gain: srad 0.059, bilateral 0.046, median 0.043, anisotropic 0.015, nlm 0.004 (`reports/filters.md`, config `configs/filters.yaml` committed in the commit "Phase 2: filters, image-quality metrics; parameters fixed before measuring", before any metric was computed). Phase 3 arms: raw, srad, bilateral, clahe. | Applying the pre-registered rule, no judgement involved | Before: no segmentation model trained |
