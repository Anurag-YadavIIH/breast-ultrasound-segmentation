# Phase 5 notes: real-time inference

1. Latency = time per frame; throughput = frames per second. 30 FPS needs < 33 ms per frame.
2. Report p95 as well as the mean: a scanner cannot drop the occasional slow frame.
3. ONNX = framework-neutral graph plus weights; ONNX Runtime runs it without PyTorch, in
   Python or C++.
4. fp16 halves memory and bandwidth; it is fast only on GPUs with fast half-precision units
   (tensor cores). Pascal cards such as the GTX 1050 have none, so little gain is expected.
5. INT8: x ~ scale * (q - zero_point), 256 levels. Static quantization fixes scales from
   calibration images (training images only); per-channel weights keep accuracy.
6. Measure accuracy after conversion on the same test images; do not assume it is unchanged.
7. InstanceNormalization cannot be quantized by ONNX Runtime, so it stays float with
   Quantize/Dequantize conversions around it, which limits the speed-up.
8. Warm-up runs are discarded; on GPU, synchronize before reading the clock because GPU work
   is asynchronous.
9. Laptop CPU results are an edge proxy, not an edge device.

## Design choices

| Choice | Why | Alternative |
|---|---|---|
| retrain raw fold 0 seed 0 with weights saved | study runs kept predictions, not weights; raw needs no filter | export a study run (not possible) |
| torch.export-based ONNX exporter | PyTorch's current default; TorchScript exporter deprecated | legacy exporter |
| static QDQ INT8, per-channel, 64 training images | conv nets need activation scales; per-channel loses less accuracy | dynamic quantization (suits Linear-heavy models) |
| each engine timed in its own process | one engine's memory must not count in another's peak | one process for all |
| lazy torch import in ONNX helpers | importing torch added about 0.5 GB to ONNX Runtime's measured memory | top-level imports |
| VmHWM on Linux, peak_wset on Windows | ru_maxrss survives exec, so children reported the parent's peak | ru_maxrss everywhere |
| timings include data in and out | a real application pays for both | model call only |
