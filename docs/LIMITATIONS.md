# Limitations

What this project does not show, and why. Read this before quoting any result.

## Data

- **One dataset.** All segmentation results come from BUSI (Kaggle copy, 780 images,
  collected at one hospital according to the dataset paper). No external test set was used, so
  nothing here shows how the model or the filters behave on another scanner or population.
- **No patient IDs.** BUSI does not say which images come from the same patient.
  Near-duplicate clusters (pHash distance at most 10) stand in for patients in the folds and
  the statistics. Different images of one patient that do not look alike can still fall in
  different folds, so some leakage may remain.
- **Post-hoc threshold.** The pHash threshold was raised from 6 to 10 after looking at the
  pairs it produced. It was fixed before the study was pre-registered, but it is a choice
  made on the data.
- **Scanner-processed images.** BUSI images are log-compressed, filtered and possibly
  speckle-reduced by the scanner. SRAD assumes the multiplicative speckle model of the
  envelope signal, which holds only approximately after this processing. Results may differ
  on raw RF or envelope data.
- **Annotation quality.** Masks were drawn by the dataset authors and include burned-in
  annotations in some images. Mask quality was not re-checked beyond the alignment review.

## Labels made by an AI assistant

The overlay, axilla and alignment labels in `data/labels/` (60 and 85 rows) were filled in by
an AI assistant as a first pass (`labeller = claude-first-pass`) and have not been reviewed by
the author. These numbers are therefore provisional:

- the overlay rate in the sample (19 of 59) and its confidence interval,
- the overlay detectors' precision and recall,
- the alignment review (84 of 85 reviewed, 0 misaligned).

The exclusion rule, the folds, the filter choice and the Phase 3 result do not depend on these
labels. The Phase 3 secondary table splits Dice by the overlay detector's flag, whose
precision is uncertain, so that split is only a rough proxy.

## Study design

- **One model, one recipe.** A single MONAI U-Net with fixed settings, 60 epochs, the last
  checkpoint. A different architecture, longer training or intensity augmentation could
  interact with filtering differently.
- **Untuned filters.** Filter parameters are common defaults fixed before measuring, not
  tuned per filter. A tuned filter might do better; it might also overfit.
- **Image-quality proxies.** ENL, CNR and the edge ratio are computed on masks and rings
  around them; they are proxies and do not measure diagnostic value.
- **False positives on normal images.** About 80 % of normal images get some predicted
  foreground in every arm. The model is a segmenter, not a detector, and should not be read
  as deciding whether a lesion is present.
- **Statistical scope.** The conclusion is "no change larger than ±0.02 Dice on BUSI with
  this setup". It does not rule out smaller effects or effects on other metrics.

## Inference

- One laptop (GTX 1050, 4-core Intel CPU, Windows 10). Timings change with load, power
  plan and drivers.
- The CPU stands in for an edge device; no edge device (for example a Jetson or an ARM
  board) was tested.
- Python overhead is included in all timings.
- The streaming test uses separate still images in memory, not a real cine loop.
- INT8 was tested with one method (static QDQ); other quantization schemes or runtimes
  could behave differently.

## C++ SRAD

- Benchmarked on one CPU with MSVC, single-threaded, on 40 images. Linux/GCC results were
  checked for identical output in CI but not timed for this report.
- At about 147 ms per image it is still far from 30 FPS at full resolution.

## Beamforming

- **Simulated data only.** PICMUS could not be downloaded, so all channel data comes from
  the project's own simulator: point scatterers, a Gaussian-modulated pulse, no
  attenuation, element directivity, transducer response, noise or multiple scattering.
- The results show how delay-and-sum and compounding behave in this idealised setting, not
  real scanner performance.
- Simulated background speckle has mean/std of 1.63 to 1.81, below the 1.91 of fully
  developed speckle, so cyst CNR values are slightly off their theoretical ceiling.

## Not done

- Phase 4 (robustness to simulated stronger speckle) was optional and is not done.
- No licence file has been added yet.
