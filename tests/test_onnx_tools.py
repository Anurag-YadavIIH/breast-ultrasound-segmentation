from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from sonoseg.infer.onnx_tools import cpu_session, export_onnx, ort_predict, quantize_int8  # noqa: E402
from sonoseg.models.unet import build_unet  # noqa: E402

CFG = yaml.safe_load(open("configs/study.yaml", encoding="utf-8"))


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[object, Path, Path, np.ndarray]:
    torch.manual_seed(0)
    model = build_unet(CFG["model"]).eval()
    d = tmp_path_factory.mktemp("onnx")
    fp32, int8 = d / "m32.onnx", d / "m8.onnx"
    export_onnx(model, fp32, 64)
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (6, 64, 64), dtype=np.uint8)
    quantize_int8(fp32, int8, images[:4])
    return model, fp32, int8, images


def test_onnx_matches_pytorch(exported: tuple[object, Path, Path, np.ndarray]) -> None:
    model, fp32, _, images = exported
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.from_numpy(images).float()[:, None] / 255))  # type: ignore[operator]
    out = ort_predict(cpu_session(fp32), images)
    assert np.abs(out - ref.numpy()[:, 0]).max() < 1e-4


def test_int8_is_smaller_and_close(exported: tuple[object, Path, Path, np.ndarray]) -> None:
    _, fp32, int8, images = exported
    assert int8.stat().st_size < 0.5 * fp32.stat().st_size
    a = ort_predict(cpu_session(fp32), images)
    b = ort_predict(cpu_session(int8), images)
    assert b.shape == a.shape and np.abs(a - b).mean() < 0.05


def test_variable_batch(exported: tuple[object, Path, Path, np.ndarray]) -> None:
    _, fp32, _, images = exported
    sess = cpu_session(fp32)
    x = (images[:3].astype(np.float32) / 255)[:, None]
    assert sess.run(None, {"image": x})[0].shape == (3, 1, 64, 64)
