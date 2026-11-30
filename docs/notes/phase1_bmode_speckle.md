# Phase 1 notes: B-mode image formation and speckle

1. The probe sends a short sound pulse (a few MHz). Wherever acoustic impedance changes, part
   of the pulse echoes back.
2. Arrival time gives depth: depth = c * t / 2, with c = 1540 m/s assumed for soft tissue. The
   2 is there because the sound goes in and comes back.
3. The raw RF echo oscillates at the carrier frequency. Envelope detection (magnitude of the
   analytic signal from a Hilbert transform) keeps only echo strength.
4. Echo strengths span 60 dB or more, so log compression maps them to 0 to 255. Each scan line
   becomes one image column.
5. Speckle: many scatterers smaller than one resolution cell send echoes with random phases into
   the same cell, and these add coherently (interference).
6. With many scatterers and none dominant, the envelope is Rayleigh distributed ("fully developed
   speckle"), with mean/std of about 1.91.
7. Speckle is multiplicative: fluctuation scales with local brightness. Log compression makes it
   roughly additive. BUSI PNGs are already log-compressed and post-processed by the scanner, so
   their statistics will not be cleanly Rayleigh.
8. Speckle is deterministic: the same probe position gives the same pattern. Its grain size is set
   by the resolution cell, not by tissue structure.
9. OCT shows the same effect with light: sub-resolution retinal scatterers interfere. "B-scan" is
   an ultrasound term that OCT borrowed.
10. Light is too fast to time directly, so OCT gets depth from low-coherence interferometry.

## Audit design choices

| Choice | Why | Alternative considered |
|---|---|---|
| pHash, Hamming <= 6 of 64 bits | robust to rescaling and contrast change | aHash/dHash: faster, less robust; CNN embeddings: heavier, harder to explain |
| union-find clusters | A~B and B~C must share a fold | pairwise only: lets C leak through B |
| StratifiedGroupKFold | keeps clusters whole and classes balanced | GroupKFold: ignores class balance |
| pixel SHA-256 | identical content despite different PNG bytes | file hash: misses re-encoded copies |
| OR-merge of masks | task is lesion vs background | instance labels: only needed for per-lesion metrics |
| edge-shift alignment test | lesions are dark, so "mask on dark pixels" says nothing | manual review only: slow, not reproducible |
| colour + small-bright-blob overlay check | B-mode is grey; text glyphs are small and saturated | OCR: heavy dependency with its own errors |
