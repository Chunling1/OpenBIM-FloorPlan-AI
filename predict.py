"""OpenBIM v1.5. A single BGR input contract for ONNX Runtime and PyTorch."""
import argparse
import hashlib
import json
import os
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np
from deploy.floorplan_onnx import FloorplanSegmenterONNX

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
MODELS = CONFIG["models"]


def model_path(model, backend, folder=None):
    if model not in MODELS or backend not in ("torch", "onnx"):
        raise ValueError("Unknown model or backend")
    spec = MODELS[model]
    folder = Path(folder or os.environ.get("OPENBIM_MODELS") or ROOT / "models")
    path = folder / spec[backend]
    if not path.exists() and backend == "torch" and "legacy" in spec:
        legacy = folder / spec["legacy"]
        if legacy.is_file():
            return legacy
    return path


def cuda_name():
    """An ONNX-only installation must work without importing torch."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError, OSError, AssertionError):
        pass
    return None


def torch_ready():
    return all(find_spec(m) is not None for m in
               ("torch", "segmentation_models_pytorch", "safetensors", "timm"))


def select_runtime(model, backend="auto", folder=None, device="auto", precision="fp32"):
    if model not in MODELS or backend not in ("auto", "onnx", "torch"):
        raise ValueError("Unknown model or backend")
    if device not in ("auto", "cpu", "cuda") or precision not in ("fp32", "fp16"):
        raise ValueError("Unknown device or precision")
    if precision == "fp16":
        if device == "cpu":
            raise ValueError("FP16 requires CUDA")
        device = "cuda"
    if backend == "onnx" and device == "cuda":
        raise ValueError("CUDA requires PyTorch in this build")
    pt = model_path(model, "torch", folder)
    onnx = model_path(model, "onnx", folder)
    if backend != "onnx" and device != "cpu" and pt.is_file():
        if torch_ready() and cuda_name():
            return "torch", "cuda", pt
    if device == "cuda":
        if not pt.is_file():
            raise FileNotFoundError(f"Missing {pt.name} for CUDA")
        raise ValueError("CUDA unavailable. Check the GPU driver and PyTorch installation.")
    if backend == "onnx" or (backend == "auto" and onnx.is_file()
                             and find_spec("onnxruntime") is not None):
        return "onnx", "cpu", onnx
    if backend == "auto" and not pt.is_file():
        if onnx.is_file():
            raise ImportError("Install onnxruntime to load ONNX weights")
        raise FileNotFoundError(f"Missing {onnx.name} or {pt.name} in model directory")
    return "torch", "cpu", pt


def starts(n, tile, step):
    if not 0 < step <= tile:
        raise ValueError("Expected 0 < stride <= tile")
    last = max(0, n - tile)
    return sorted(set(range(0, last + 1, step)) | {last})


def blend(rgb, infer, settings):
    """Restore every tile before fusion. Include a final right/bottom-aligned tile."""
    full = infer(rgb)
    h, w = rgb.shape[:2]
    tile, step = settings["tile"], settings["stride"]
    if max(h, w) <= tile:
        return full
    local = np.zeros_like(full)
    mass = np.zeros((h, w, 1), np.float32)
    for y in starts(h, tile, step):
        for x in starts(w, tile, step):
            region = np.s_[y:y+tile, x:x+tile]
            patch = rgb[region]
            a, b = (np.linspace(-1, 1, n, dtype=np.float32) for n in patch.shape[:2])
            weight = np.exp(-settings["gaussian"] * (a[:, None]**2 + b**2))[..., None]
            local[region] += infer(patch) * weight
            mass[region] += weight
    ratio = settings["local_weight"]
    return (1 - ratio) * full + ratio * local / mass


class Predictor(FloorplanSegmenterONNX):
    """Reuse the v1.0 CAD cleanup and overlay in both backends."""
    def __init__(self, model=CONFIG["default"], backend="auto", folder=None,
                 device="auto", threads=4, precision="fp32"):
        self.allow_cpu = device == "auto" and precision == "fp32"
        self.request = (model, backend, folder, threads)
        backend, device, path = select_runtime(model, backend, folder, device, precision)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in model directory")
        if threads < 1:
            raise ValueError("Use positive threads")
        self.model_id, self.backend, self.device = model, backend, device
        self.precision = precision
        self.fallback = None
        self.spec = MODELS[model]
        self.img_size = self.spec["size"]
        self.mean = np.array(CONFIG["mean"], np.float32)
        self.std = np.array(CONFIG["std"], np.float32)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = self.spec.get("sha256", {}).get(path.name)
        if expected and self.sha256 != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")
        if backend == "onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
        else:
            import torch
            from model_arch import load_net
            torch.set_num_threads(threads)
            self.net = load_net(self.spec, path)
            try:
                self.net.to(device)
            except torch.cuda.OutOfMemoryError:
                if not self.allow_cpu or device != "cuda":
                    raise
                self._switch_to_cpu()

    def _switch_to_cpu(self):
        model, backend, folder, threads = self.request
        del self.net
        self.__init__(model, backend, folder, device="cpu", threads=threads)
        self.fallback = "CUDA out of memory"

    def _forward(self, rgb):
        h, w = rgb.shape[:2]
        s = self.img_size
        resized = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_LINEAR)
        x = (resized.astype(np.float32) / 255 - self.mean) / self.std
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        if self.backend == "onnx":
            out = self.session.run(None, {self.input_name: x})[0]
        else:
            import torch
            with torch.inference_mode(), torch.autocast(
                device_type=self.device, dtype=torch.float16, enabled=self.precision == "fp16"
            ):
                out = self.net(torch.from_numpy(x).to(self.device)).float().cpu().numpy()
        channels = 6 if self.spec["thresholds"] else 4
        if out.shape != (1, channels, s, s) or not np.isfinite(out).all():
            raise ValueError("Invalid logits")
        main = out[0, :4]
        exp = np.exp(main - main.max(axis=0))
        prob = exp / exp.sum(axis=0)
        if channels > 4:
            aux = 1 / (1 + np.exp(-np.clip(out[0, 4:], -80, 80)))
            prob = np.concatenate([prob, aux])
        return cv2.resize(prob.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR)

    def predict(self, image, preprocessing="auto", slide=False):
        if self.device == "cuda" and self.allow_cpu:
            import torch
            try:
                return self._predict(image, preprocessing, slide)
            except torch.cuda.OutOfMemoryError:
                pass
            self._switch_to_cpu()
        return self._predict(image, preprocessing, slide)

    def _predict(self, image, preprocessing, slide):
        if isinstance(image, (Path, str)):
            image = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR")
        if preprocessing not in ("auto", "cad", "none"):
            raise ValueError("Unknown preprocessing")
        cad = preprocessing == "cad" or (
            preprocessing == "auto" and self.spec["preprocessing"] == "auto-cad"
            and cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean() < 127.5)
        if cad:
            cleaned, annotation = self.remove_annotations(image)
            rgb = self.preprocess_dark_cad(cleaned)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        use_tiles = bool(slide and max(rgb.shape[:2]) > CONFIG["sliding"]["tile"])
        p = blend(rgb, self._forward, CONFIG["sliding"]) if use_tiles else self._forward(rgb)
        mask = p[..., :4].argmax(axis=-1).astype(np.uint8)
        if cad:
            mask = self.postprocess_mask(mask, p[..., :4].transpose(2, 0, 1),
                                         image.shape, annotation, source_bgr=image)
        aux = {}
        if self.spec["thresholds"]:
            for i, name in enumerate(CONFIG["auxiliary"]):
                aux[name] = p[..., 4+i] >= self.spec["thresholds"][i]
            if self.spec["passage_background_only"]:
                aux["passage"] &= mask == 0
        return dict(mask=mask, auxiliary=aux, overlay=self._make_overlay(image, mask),
                    probabilities=p, info=dict(model=self.model_id, backend=self.backend,
                    device=self.device, precision=self.precision, fallback=self.fallback,
                    sha256=self.sha256, preprocessing="cad" if cad else "rgb",
                    tiled=use_tiles, image_size=[image.shape[1], image.shape[0]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", choices=MODELS, default=CONFIG["default"])
    ap.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto")
    ap.add_argument("--models", type=Path)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--slide", action="store_true")
    ap.add_argument("--preprocessing", choices=["auto", "cad", "none"], default="auto")
    ap.add_argument("--out", type=Path, default=Path("output"))
    ap.add_argument("--scale", type=float, help="Metres per original pixel. Enables IFC export.")
    ap.add_argument("--door-state", type=Path, help="JSON opening ID to door, passage or unknown")
    args = ap.parse_args()
    door_state = None
    if args.door_state:
        if args.scale is None:
            ap.error("--door-state requires --scale")
        states = json.loads(args.door_state.read_text(encoding="utf8"))
        door_state = {int(k): v for k, v in states.items()}
    if args.scale is not None and not (np.isfinite(args.scale) and args.scale > 0):
        ap.error("--scale must be finite and positive")
    if args.out.is_dir() and any(args.out.iterdir()):
        ap.error("Choose an empty --out directory to avoid mixing runs")
    try:
        net = Predictor(args.model, args.backend, args.models, args.device, precision=args.precision)
        result = net.predict(args.image, args.preprocessing, args.slide)
    except (ValueError, FileNotFoundError, ImportError, RuntimeError) as error:
        ap.error(str(error))
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    mask, aux = result["mask"], result["auxiliary"]
    np.save(dest / "mask.npy", mask, allow_pickle=False)
    for name, img in [("overlay", result["overlay"]), ("mask", mask)] + [
            (n, a.astype(np.uint8) * 255) for n, a in aux.items()]:
        cv2.imencode(".png", img)[1].tofile(dest / (name + ".png"))
    info = result["info"]
    info["auxiliary_pixels"] = {name: int(a.sum()) for name, a in aux.items()}
    if args.scale is not None:
        from mask_to_ifc import mask_to_ifc, extract_openings
        info["scale_m_per_px"] = args.scale
        info["door_candidates"] = extract_openings(mask, 3, [])
        geometry = mask_to_ifc(mask, dest / "model.ifc", scale=args.scale, door_state=door_state)
        geometry["output"] = "model.ifc"
        info["geometry"] = geometry
    report = json.dumps(info, indent=2)
    (dest / "result.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
