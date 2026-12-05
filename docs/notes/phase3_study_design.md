# Phase 3 notes: study design

1. Paired comparisons: each arm is scored on the same images, and we average per-image
   differences, which cancels image difficulty (a faint lesion is hard under every filter).
2. Grouped folds: near-duplicates share a fold, so no test image has a copy in training.
3. Cluster resampling: images in one duplicate cluster are not independent, so the bootstrap
   and the permutation test resample whole clusters.
4. Seeds: training is random; averaging each image over 3 seeds reduces run-to-run noise.
5. Holm: 3 tests at 5 % each give up to about 14 % chance of at least one false positive.
   Holm keeps it at 5 %: smallest p vs 0.05/3, next vs 0.05/2, last vs 0.05/1, stop at the
   first failure. Never worse than Bonferroni.
6. "No meaningful change" needs the CI inside +/- 0.02, not just p > 0.05.
7. No early stopping: picking an epoch by test score leaks test information.

## Design choices

| Choice | Why | Alternative |
|---|---|---|
| pad to square, then resize | aspect ratios 0.57 to 2.05; stretching distorts shapes per image | stretch; crop |
| filter at native resolution | the filter sees real speckle grain sizes | filter after resizing (grains shrink) |
| arm caches built once | SRAD is slow; 15 runs share each arm | filter on the fly per epoch |
| augmentation in PyTorch on the GPU, CPU generator | fast, repeatable on any device, short | MONAI transforms with CPU workers |
| runs ordered seed first | if quota runs out, seeds 0 and 1 are complete for every arm (section 9) | arm first: one arm could miss runs |
| run.json written last | a folder without it is unfinished and is redone on resume | flag files; databases |
| predictions saved bit-packed with sha256 | anyone can recompute metrics and check nothing changed | metrics only |
| own Dice, IoU, HD95 in NumPy/SciPy | each line explainable and tested against hand values | MONAI metrics |
| sign-flip permutation test | no normality assumption; respects clusters | paired t-test; Wilcoxon (ignores clusters) |
