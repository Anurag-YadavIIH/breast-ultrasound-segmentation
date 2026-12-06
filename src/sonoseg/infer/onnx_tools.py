"""Export the U-Net to ONNX, quantize it to INT8, and open ONNX Runtime sessions.

Why ONNX: it is the format devices and C++ applications load, through ONNX Runtime, without
PyTorch. Why the torch.export-based exporter (dynamo=True): it is PyTorch's current default; the
older TorchScript exporter is deprecated.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

if TYPE_CHECKING:
    import torch

# Why torch and the quantization tools are imported inside the functions that use them: the
# latency benchmark opens ONNX Runtime sessions in fresh processes, and importing PyTorch there
# would add about 0.5 GB to the memory we report for ONNX Runtime.


def export_onnx(model: torch.nn.Module, path: Path, size: int) -> None:
    """Export with a variable batch dimension, so the same file serves 1 frame or a batch."""
    import torch

    model = model.eval().cpu()
    example = (torch.zeros(1, 1, size, size),)
    batch = torch.export.Dim("batch", min=1, max=64)
    # Why silence stdout: the exporter prints progress lines with emoji. On Windows, when
    # output goes to a pipe (tests, subprocesses), Python encodes it as cp1252, which has no
    # emoji, and the print raises UnicodeEncodeError. The progress text is not needed.
    with contextlib.redirect_stdout(io.StringIO()):
        program = torch.onnx.export(
            model,
            example,
            input_names=["image"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: batch}},
            dynamo=True,
            verbose=False,
        )
    if program is None:
        raise RuntimeError("torch.onnx.export returned no program")
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path))


def quantize_int8(fp32_path: Path, int8_path: Path, calib: npt.NDArray[np.uint8]) -> None:
    """Static INT8 quantization in QDQ format, weights per output channel.

    Static: each activation's scale and zero point are fixed from the calibration images
    (min/max of the values seen). Per-channel weights: each convolution filter gets its own
    scale, which loses much less accuracy than one scale per layer. QDQ format inserts
    Quantize/Dequantize pairs around supported ops (Conv, ConvTranspose); unsupported ones
    such as InstanceNormalization stay in float32.
    quant_pre_process first runs shape inference and graph simplification, which the
    quantizer needs to place the QDQ pairs correctly.
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Calibration(CalibrationDataReader):  # type: ignore[misc]
        """Feeds calibration images one at a time, as float32 [0, 1], shape (1, 1, S, S)."""

        def __init__(self, images: npt.NDArray[np.uint8]) -> None:
            self._it = iter(images)

        def get_next(self) -> dict[str, npt.NDArray[np.float32]] | None:
            img = next(self._it, None)
            if img is None:
                return None
            return {"image": (img.astype(np.float32) / 255.0)[None, None]}

    pre = int8_path.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre))
    quantize_static(
        str(pre),
        str(int8_path),
        Calibration(calib),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    pre.unlink(missing_ok=True)


def cpu_session(path: Path, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # 0 lets ONNX Runtime pick (physical cores)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def ort_predict(sess: ort.InferenceSession, images: npt.NDArray[np.uint8]) -> np.ndarray:
    """Sigmoid probabilities for uint8 images (N, S, S), one frame at a time."""
    out = []
    for img in images:
        logits = sess.run(None, {"image": (img.astype(np.float32) / 255.0)[None, None]})[0]
        out.append(1.0 / (1.0 + np.exp(-logits[0, 0])))
    return np.stack(out).astype(np.float32)
