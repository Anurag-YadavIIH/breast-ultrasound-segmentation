# Speckle Filtering Before Deep Learning Segmentation of Breast Ultrasound: A Pre-Registered Study

**Author:** Anurag Yadav
**Date:** December 2026
**Repository:** [github.com/Anurag-YadavIIH/breast-ultrasound-segmentation](https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation)

> Research code. Not intended for clinical use.

---

## Abstract

Speckle is the granular interference pattern that degrades ultrasound images, and filters that suppress it have been studied for decades. This project tests whether such preprocessing still improves lesion segmentation when a convolutional neural network does the segmentation. On the public BUSI breast ultrasound dataset, a dataset audit first showed that 42.9 % of images have near-duplicates, which would leak into the test set under a random split; grouped folds were used instead. Six filters were compared on image-quality measures, and a rule fixed in advance selected SRAD and the bilateral filter for the main study, alongside contrast enhancement (CLAHE). A MONAI U-Net was trained 60 times (4 preprocessing arms, 5 grouped folds, 3 seeds) under a pre-registered analysis plan. No arm changed mean lesion Dice meaningfully: the differences from raw images were +0.0055 (SRAD), +0.0031 (bilateral) and −0.0027 (CLAHE), with all 95 % confidence intervals inside the pre-registered ±0.02 equivalence band. The project also measured real-time inference (6.4 ms per frame on a laptop GPU; 12.4 ms with ONNX Runtime on the CPU), implemented SRAD in C++ (6.0× faster, bit-identical output) and implemented plane-wave beamforming with coherent compounding on simulated channel data.

---

## 1. Introduction

Ultrasound is widely used in breast imaging, and automatic lesion segmentation can support lesion measurement and reporting. Ultrasound images contain speckle: each resolution cell holds many sub-wavelength scatterers whose echoes add with random phases, producing a multiplicative, granular texture. Classical despeckling filters, such as speckle reducing anisotropic diffusion (SRAD) [3], were designed to remove this texture while preserving edges.

Convolutional networks learn their own filters from data, so it is not obvious that classical preprocessing still helps. This project asks:

> Does despeckling (SRAD, bilateral filter) or contrast enhancement (CLAHE) applied before a U-Net change breast lesion segmentation accuracy on BUSI?

To answer this without bias, the analysis plan was written and committed before any network was trained ([`docs/PREREGISTRATION.md`](../docs/PREREGISTRATION.md), commit `f7750bd`). The project also covers the engineering around such a model: inference speed, a C++ implementation of the filter, and the beamforming step that forms ultrasound images.

## 2. Data

**Dataset.** BUSI [1] contains 780 B-mode breast ultrasound images (437 benign, 210 malignant, 133 normal) with lesion masks, in 639 different image sizes and without patient identifiers. The Kaggle copy (listed as CC0) was used.

**Audit.** A published letter reported quality problems in BUSI [2], so the dataset was audited before any modelling (`scripts/run_audit.py`, [`data_audit.md`](data_audit.md)):

- **Near-duplicates.** Perceptual hashing (pHash, Hamming distance ≤ 10) found 226 near-duplicate pairs, one pixel-identical. Linked into clusters with union-find, 335 images (42.9 %) fall into 149 clusters; the largest holds 7 images. The threshold was raised from 6 to 10 after inspecting borderline pairs, a choice made before the study was pre-registered.
- **Leakage.** Over 10 random 5-fold splits, a mean of 182.5 of the 226 pairs were split across training and test, so a mean of 286.5 images (37 %) had a near-copy in their own training set (Figure 1). Grouped folds (StratifiedGroupKFold over the clusters) remove this completely.
- **Label conflicts.** 10 near-duplicate pairs carry different class labels. Under the pre-registered exclusion rule, their 18 images were removed, leaving **762 study images** (427 benign, 204 malignant, 131 normal).
- **Burned-in annotations.** Some images contain calipers, text or markers. An automatic detector flags 62.1 % of images. Its precision and recall were estimated on a labelled sample of 59 images; those labels are pending manual review, so the figures in the audit report are provisional. No study decision depends on them.

![Figure 1](figures/report_leakage.png)

*Figure 1. Images that have a near-duplicate in their own training set, for 10 random 5-fold splits and for the grouped folds used in this project.*

## 3. Methods

### 3.1 Speckle filters and image quality

Six filters were implemented: median, bilateral, Perona-Malik anisotropic diffusion, SRAD, non-local means and CLAHE. Their parameters are standard defaults from each method's documentation, fixed in [`configs/filters.yaml`](https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation/blob/main/configs/filters.yaml) and committed before any metric was computed. Each filter was evaluated on all 762 study images with:

- **ENL** (equivalent number of looks): mean² / variance in a homogeneous background patch; higher means smoother.
- **CNR** (contrast-to-noise ratio): lesion versus a surrounding tissue ring.
- **Edge ratio**: border sharpness after filtering relative to before (1.0 means unchanged).

The pre-registered selection rule dropped despeckling filters with an edge ratio below 0.9, ranked the rest by CNR gain and took the top two.

### 3.2 Segmentation study

| Item | Setting |
|---|---|
| Arms | Raw, SRAD, bilateral, CLAHE |
| Model | MONAI 2-D U-Net, channels 16 to 256, 2 residual units per level |
| Loss and optimiser | Dice + binary cross-entropy; Adam, learning rate 1e-3, cosine decay |
| Training | 60 epochs, batch 8, mixed precision, last checkpoint (no early stopping) |
| Preprocessing | Filter at native resolution, pad to square, resize to 256 × 256 |
| Augmentation | Horizontal flip and small affine transforms only (no intensity changes, so no interaction with the filters) |
| Evaluation | Predictions resized back to original size; Dice per lesion image |
| Design | 4 arms × 5 grouped folds × 3 seeds = 60 runs, Kaggle Tesla T4, code commit `2292b79` |

### 3.3 Statistical analysis

For each of the 631 lesion images, Dice was averaged over the three seeds and the paired difference from the raw arm was computed. Because near-duplicates are not independent, the 495 near-duplicate clusters were the resampling unit. Confidence intervals come from a cluster bootstrap (10,000 resamples) and p-values from a cluster sign-flip permutation test, with Holm correction across the three comparisons. The smallest effect of interest was set in advance at 0.02 Dice, with three possible verdicts: "changes Dice" (Holm p < 0.05), "no meaningful change" (95 % CI entirely within ±0.02) or "inconclusive".

### 3.4 Inference benchmarking

The raw-arm model for fold 0 was retrained with the study recipe, exported to ONNX, and quantized to INT8 with static QDQ quantization calibrated on training images only. Each engine was timed in its own process (20 warm-up runs, then 300 timed runs on real test frames) on a Windows 10 laptop with a 4-core Intel CPU and an NVIDIA GTX 1050. The laptop CPU serves as a proxy for an edge device.

### 3.5 C++ implementation of SRAD

SRAD was reimplemented in C++17 and exposed to Python with pybind11, built through CMake and scikit-build-core. Both versions use float32 and the same operation order, and fused multiply-add is disabled in the build so that outputs can be compared bit for bit. The binding releases Python's global interpreter lock during filtering.

### 3.6 Plane-wave beamforming

The PICMUS challenge data could not be downloaded, so a pulse-echo simulator was written: point scatterers, a 5 MHz Gaussian-modulated pulse and a 128-element linear probe, without attenuation, element directivity or noise. Images were formed with delay-and-sum, Hann receive apodization (F-number 1.75) and coherent compounding of up to 21 plane waves steered within ±16°.

## 4. Results

### 4.1 Image quality

Figure 2 shows the effect of each study arm on one image. SRAD smooths speckle most strongly, the bilateral filter more gently, and CLAHE increases local contrast, including the contrast of the speckle itself.

![Figure 2](figures/report_filter_examples.png)

*Figure 2. The four study arms on one BUSI image, cropped around the lesion. The image is the first of the seeded random draw used in the Phase 2 report.*

| Filter | ENL (median) | CNR (mean) | CNR gain vs raw [95 % CI] | Edge ratio |
|---|---|---|---|---|
| Raw | 34.1 | 1.065 | 0 | 1.000 |
| Median | 72.1 | 1.108 | 0.043 [0.038, 0.047] | 0.960 |
| Bilateral | 116.2 | 1.112 | 0.046 [0.043, 0.050] | 0.942 |
| Anisotropic diffusion | 78.8 | 1.080 | 0.015 [0.014, 0.016] | 0.989 |
| SRAD | 129.7 | 1.125 | 0.059 [0.055, 0.064] | 0.922 |
| Non-local means | 67.1 | 1.069 | 0.004 [0.003, 0.004] | 0.999 |
| CLAHE | 14.2 | 1.030 | −0.035 [−0.049, −0.023] | 1.082 |

All despeckling filters passed the edge test, and SRAD and the bilateral filter had the largest CNR gains, so the rule selected them (Figure 3). CLAHE reduced CNR. Source: [`filters.md`](filters.md).

![Figure 3](figures/report_filter_tradeoff.png)

*Figure 3. Each filter's mean CNR gain (with 95 % CI) against how much border sharpness it keeps.*

### 4.2 Segmentation accuracy

On raw images the U-Net reached a mean lesion Dice of 0.716 (median 0.857). The pre-registered comparison found no meaningful effect of any arm:

| Arm vs raw | Mean Dice difference | 95 % CI | Holm-adjusted p | Verdict |
|---|---|---|---|---|
| SRAD | +0.0055 | [−0.0004, +0.0121] | 0.238 | No meaningful change |
| Bilateral | +0.0031 | [−0.0034, +0.0098] | 0.726 | No meaningful change |
| CLAHE | −0.0027 | [−0.0131, +0.0075] | 0.726 | No meaningful change |

![Figure 4](figures/study_dice_differences.png)

*Figure 4. Mean Dice difference from raw images with 95 % confidence intervals. The grey band is the pre-registered ±0.02 equivalence region.*

The study was sensitive enough to detect small effects: the difference detectable with 80 % power at the strictest Holm level was 0.0095 (SRAD), 0.0112 (bilateral) and 0.0166 (CLAHE) Dice, computed after the runs. Per image, most points lie close to the line of no change (Figure 5); the scatter for CLAHE is wider, consistent with its wider confidence interval.

![Figure 5](figures/report_dice_paired.png)

*Figure 5. Per-image Dice with and without each filter, averaged over seeds. Points on the dashed line are unchanged.*

The gap between mean and median Dice comes from a minority of images where the model largely misses the lesion: 28 lesion images received an empty prediction in the raw arm (29 SRAD, 19 bilateral, 21 CLAHE). Figure 6 shows predictions at fixed percentiles of the Dice distribution, selected by rule rather than by hand. The 10th-percentile case carries the burned-in text "RT AXILLA", an axilla view of the kind the audit flagged. In addition, about 80 to 82 % of normal images received some predicted foreground in every arm, so the model segments lesions but cannot be used on its own to decide whether a lesion is present. Source: [`study.md`](study.md).

![Figure 6](figures/report_segmentation_examples.png)

*Figure 6. Ground truth (blue) and U-Net prediction (orange) on held-out images at the 90th, 50th, 25th and 10th percentiles of raw-arm Dice. Dice values shown are for seed 0.*

### 4.3 Inference speed

| Engine | Mean latency | p95 latency | Throughput | Peak process memory |
|---|---|---|---|---|
| PyTorch, GPU, fp32 | 6.44 ms | 9.27 ms | 155 FPS | 897 MB |
| PyTorch, GPU, fp16 | 9.16 ms | 10.23 ms | 109 FPS | 968 MB |
| PyTorch, CPU, fp32 | 23.28 ms | 27.27 ms | 43 FPS | 662 MB |
| ONNX Runtime, CPU, fp32 | 12.41 ms | 14.94 ms | 81 FPS | 90 MB |
| ONNX Runtime, CPU, INT8 | 13.34 ms | 15.83 ms | 75 FPS | 94 MB |

![Figure 7](figures/report_latency.png)

*Figure 7. Inference latency per frame at batch size 1.*

ONNX Runtime halved CPU latency relative to PyTorch and used about one seventh of the memory, with identical Dice on the 155 fold-0 test images. INT8 quantization reduced the model file from 6.75 to 1.94 MB but did not reduce latency, lowered mean Dice by 0.0040 and changed one image's Dice by 0.374. Half precision was slower than fp32 on the GTX 1050, which lacks fast fp16 arithmetic. End to end, without a filter, the pipeline ran at 68 FPS on the CPU and 108 FPS on the GPU; adding the NumPy SRAD filter reduced this to about 1.1 FPS. Source: [`inference.md`](inference.md).

### 4.4 C++ acceleration

On a seeded sample of 40 images at native resolution, the C++ SRAD took a median of 146.6 ms per image against 905.5 ms for NumPy, a median speed-up of 6.0× (range 2.8× to 7.7×). Not one of the 12,965,369 output pixels differed between the two versions (Figure 8). The speed-up comes from making 2 memory passes per iteration instead of about 20 and from a branch-free inner loop that the compiler can vectorise. Source: [`srad_cpp.md`](srad_cpp.md).

![Figure 8](figures/report_srad_speed.png)

*Figure 8. SRAD runtime per image for the NumPy and C++ implementations.*

### 4.5 Plane-wave beamforming (simulated data)

Coherent compounding sharpened point targets and darkened anechoic cysts (Figure 9). With 21 angles, the mean lateral width (FWHM) of the point targets fell from 1.097 to 0.569 mm, and cyst contrast improved from −17.2 to −24.8 dB and from −28.5 to −39.6 dB. Five angles gave the narrowest main lobe (0.500 mm) but the highest side lobes (−29.4 dB against −37.0 dB with 21 angles), so resolution and clutter must be weighed together (Figure 10). Cyst CNR changed little (1.41 to 1.53 and 1.74 to 1.71) because CNR for an anechoic cyst is capped by the speckle mean/std ratio of about 1.9. Axial resolution stayed at about 0.23 mm. Source: [`beamforming.md`](beamforming.md).

![Figure 9](figures/beamform_bmode.png)

*Figure 9. Simulated B-mode images (60 dB dynamic range) with 1 and 21 plane-wave angles: point targets (top) and anechoic cysts in speckle (bottom).*

![Figure 10](figures/report_compounding.png)

*Figure 10. Lateral resolution, peak side lobe and cyst contrast against the number of compounded angles, on simulated data.*

## 5. Discussion

The main result is a well-powered null result. The filters did what they were designed to do: SRAD nearly quadrupled ENL and raised CNR. Yet none of the arms changed segmentation by more than 0.006 Dice. A likely explanation is that the U-Net's early convolution layers learn whatever smoothing the task requires, so a fixed classical filter adds little information. In addition, BUSI images are already log-compressed and post-processed by the scanner, which weakens the multiplicative speckle model on which SRAD is based. In practical terms, for this kind of model and data, despeckling is a computational cost (about 0.9 s per image in NumPy) without a measurable accuracy benefit.

The audit result matters beyond this study. Because 37 % of images would have a near-copy in training under a random split, results reported on BUSI with random splits are likely to be optimistic. Grouped folds and cluster-level statistics address this directly.

On the engineering side, ONNX Runtime gave the largest practical gain for CPU deployment, while INT8 quantization did not pay off on this hardware and model. The C++ work shows that a filter can be made several times faster while remaining bit-identical, which keeps a reimplementation verifiable.

## 6. Limitations

- One dataset from one source, without patient identifiers; near-duplicate clusters stand in for patients, and some leakage between visually different images of one patient may remain.
- Scanner-processed images rather than raw RF or envelope data.
- One architecture and training recipe; untuned filter parameters.
- Audit labels for overlays and mask alignment are pending manual review.
- Inference timings from a single laptop; no dedicated edge device was tested.
- Beamforming results come from an idealised simulation, not measured channel data.

A complete list is in [`docs/LIMITATIONS.md`](../docs/LIMITATIONS.md).

## 7. Conclusion

On BUSI, with grouped folds and a pre-registered analysis, neither SRAD, bilateral filtering nor CLAHE changed U-Net lesion segmentation by a meaningful amount, even though they improved classical image-quality measures. The supporting work shows that near-duplicate leakage in BUSI is substantial, that the model runs in real time on a laptop CPU with ONNX Runtime, that SRAD can be accelerated 6× in C++ without changing its output, and that coherent plane-wave compounding behaves as expected in simulation.

## 8. Future work

1. Complete the manual review of the audit labels and update the provisional audit figures.
2. Test robustness: add simulated speckle of increasing strength to see whether filtering helps when speckle is heavier than in BUSI.
3. Evaluate on a second dataset without retraining, to test whether filtering improves robustness to a change of scanner.
4. Repeat the beamforming experiments on measured channel data (PICMUS).
5. Add an image-level lesion presence step to reduce false foreground on normal images.

## References

1. Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 2020;28:104863. doi:10.1016/j.dib.2019.104863.
2. Pawłowska A, Karwat P, Żołek N. Letter to the Editor re: "Dataset of breast ultrasound images". PMC10293973.
3. Yu Y, Acton ST. Speckle reducing anisotropic diffusion. *IEEE Transactions on Image Processing* 2002;11(11):1260-1270.

## Appendix: reproducibility

Every number in this report is produced by a script in [`scripts/`](https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation/tree/main/scripts) from a configuration file in [`configs/`](https://github.com/Anurag-YadavIIH/breast-ultrasound-segmentation/tree/main/configs), and is copied from the phase reports in this folder. Figures are produced by `scripts/make_report_figures.py` (Figures 1 to 3, 5 to 8 and 10) and `scripts/plot_study.py` (Figure 4); Figure 9 comes from `scripts/run_beamforming.py`. Step-by-step instructions: [`docs/REPRODUCING.md`](../docs/REPRODUCING.md).
