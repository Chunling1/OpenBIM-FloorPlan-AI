"""Device policy and optional on-device smoke tests."""
import os

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import predict
import server
from benchmark_cases import cases
from predict import Predictor, select_runtime


@pytest.fixture
def available(tmp_path, monkeypatch):
    for name in ("D.onnx", "D.safetensors"):
        (tmp_path / name).touch()
    monkeypatch.setenv("OPENBIM_MODELS", str(tmp_path))
    monkeypatch.setattr(predict, "cuda_name", lambda: "Test GPU")
    monkeypatch.setattr(predict, "torch_ready", lambda: True)
    return tmp_path


def test_auto_prefers_cuda_then_cpu(available, monkeypatch):
    assert select_runtime("D")[:2] == ("torch", "cuda")
    assert select_runtime("D", device="cpu")[:2] == ("onnx", "cpu")
    assert select_runtime("D", "onnx")[:2] == ("onnx", "cpu")
    monkeypatch.setattr(predict, "cuda_name", lambda: None)
    assert select_runtime("D")[:2] == ("onnx", "cpu")
    assert select_runtime("D", "torch")[:2] == ("torch", "cpu")
    with pytest.raises(ValueError, match="CUDA unavailable"):
        select_runtime("D", device="cuda")
    with pytest.raises(ValueError, match="CUDA unavailable"):
        select_runtime("D", precision="fp16")


def test_cpu_only_installation(available, monkeypatch):
    monkeypatch.setattr(predict, "torch_ready", lambda: False)
    assert select_runtime("D")[:2] == ("onnx", "cpu")


def test_legacy_pt_without_onnx(available, monkeypatch):
    legacy = available / predict.MODELS["M2-DA"]["legacy"]
    legacy.touch()
    assert select_runtime("M2-DA") == ("torch", "cuda", legacy)
    monkeypatch.setattr(predict, "cuda_name", lambda: None)
    assert select_runtime("M2-DA") == ("torch", "cpu", legacy)


def test_cuda_needs_weights_and_auto_can_use_onnx(available):
    (available / "D.safetensors").unlink()
    assert select_runtime("D")[:2] == ("onnx", "cpu")
    with pytest.raises(FileNotFoundError, match="D.safetensors"):
        select_runtime("D", device="cuda")


def test_invalid_settings_and_hash(available):
    with pytest.raises(ValueError, match="Checksum mismatch"):
        Predictor("D")
    for backend, device, precision in [("torch", "cpu", "fp16"), ("onnx", "cuda", "fp32"),
                                       ("onnx", "auto", "fp16"), ("auto", "cpu", "int8")]:
        with pytest.raises(ValueError):
            select_runtime("D", backend, available, device, precision)


def test_health_reports_model_specific_capabilities(available):
    with TestClient(server.app) as client:
        details = client.get("/api/health").json()
    assert details["preferred"]["D"]["device"] == "cuda"
    assert details["device"] == "UNAVAILABLE"
    assert "E" not in details["preferred"]


@pytest.mark.parametrize("endpoint,field", [("/api/predict", "file"),
                                             ("/energy/ai_recognize", "raster_file")])
def test_both_forms_reject_cpu_fp16(endpoint, field, available):
    image = cv2.imencode(".png", np.zeros((12, 30, 3), np.uint8))[1].tobytes()
    with TestClient(server.app) as client:
        response = client.post(endpoint, files={field: ("test.png", image, "image/png")},
                               data=dict(model="D", device="cpu", precision="fp16"))
    assert response.status_code == 400 and "FP16" in response.json()["error"]


def test_auto_retries_once_on_cuda_oom(monkeypatch):
    torch = pytest.importorskip("torch")
    net = object.__new__(Predictor)
    net.allow_cpu, net.device = True, "cuda"
    visits = []

    def run(*args):
        visits.append(net.device)
        if net.device == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated")
        return "ok"

    monkeypatch.setattr(net, "_predict", run)
    monkeypatch.setattr(net, "_switch_to_cpu", lambda: setattr(net, "device", "cpu"))
    assert net.predict(None) == "ok"
    assert visits == ["cuda", "cpu"]
    net.allow_cpu, net.device = False, "cuda"
    with pytest.raises(torch.cuda.OutOfMemoryError):
        net.predict(None)


@pytest.mark.skipif(os.getenv("OPENBIM_CUDA") != "1", reason="Set OPENBIM_CUDA=1 for CUDA integration")
@pytest.mark.parametrize("model", ["M2-DA", "D", "E"])
def test_actual_gpu_inputs_outputs_and_precision(model):
    image = cv2.resize(next(cases())[2], (1100, 640))
    masks = []
    for precision in ("fp32", "fp16"):
        net = Predictor(model, precision=precision)
        assert net.device == "cuda"
        seen = []

        def record(module, inputs, logits):
            seen.append((inputs[0].device.type, logits.device.type, str(logits.dtype)))

        hook = net.net.register_forward_hook(record)
        result = net.predict(image, slide=True)
        hook.remove()
        assert result["info"]["device"] == "cuda"
        assert result["info"]["precision"] == precision
        assert len(seen) == 3 and all(row[:2] == ("cuda", "cuda") for row in seen)
        assert all(row[2] == ("torch.float16" if precision == "fp16" else "torch.float32")
                   for row in seen)
        masks.append(result["mask"])
    assert np.mean(masks[0] != masks[1]) < .01
