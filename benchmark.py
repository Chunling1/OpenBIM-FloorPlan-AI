"""Run one fresh process per model/backend. Results are pooled, never mean of image IoUs."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
import cv2
import numpy as np
import psutil

from benchmark_cases import cases, MODES, SEED
from predict import CONFIG, MODELS, Predictor


def divide(num, den):
    return float(num / den) if den else None


def summarize(rows):
    cm = np.sum([r["confusion"] for r in rows], axis=0)
    tp = cm.diagonal()
    denom = cm.sum(0) + cm.sum(1) - tp
    values = [divide(n, d) for n, d in zip(tp, denom)]
    valid = [x for x in values[1:] if x is not None]
    out = dict(count=len(rows), iou=dict(zip(CONFIG["classes"], values)),
               macro_iou=divide(sum(valid), len(valid)),
               passage_as_door=divide(sum(r["false_door"] for r in rows),
                                      sum(r["passage_pixels"] for r in rows)))
    if rows[0]["aux"]:
        for name in CONFIG["auxiliary"]:
            hit, pred, truth = np.sum([r["aux"][name] for r in rows], axis=0)
            out[name + "_f1"] = divide(2*hit, pred+truth)
    latencies = [r["ms"] for r in rows]
    out["p50_ms"], out["p95_ms"] = np.percentile(latencies, [50, 95]).tolist()
    return out


def single(args):
    cv2.setNumThreads(1)
    model, backend, device, precision = args.single
    net = Predictor(model, backend, args.models, device=device,
                    threads=args.threads, precision=precision)
    gpu = device == "cuda"
    if gpu:
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    first = next(cases())[2]
    for _ in range(2):
        net.predict(first)
    rows, masks = [], []
    for name, digest, image, gt, high, passage, _ in cases():
        if gpu:
            torch.cuda.synchronize()
        t = time.perf_counter()
        result = net.predict(image)
        if gpu:
            torch.cuda.synchronize()
        dt = 1000*(time.perf_counter()-t)
        mask = result["mask"]
        cm = np.bincount((4*gt+mask).ravel(), minlength=16).reshape(4, 4)
        aux, packed = {}, mask.copy()
        for k, (label, truth) in enumerate(zip(CONFIG["auxiliary"], (high, passage))):
            if label in result["auxiliary"]:
                a = result["auxiliary"][label]
                packed |= a.astype(np.uint8) << (4+k)
                aux[label] = [int((truth & a).sum()), int(a.sum()), int(truth.sum())]
        masks.append(packed)
        rows.append(dict(case=name, sha256=digest, ms=dt, confusion=cm.tolist(), aux=aux,
                         false_door=int(((mask == 3) & (passage > 0)).sum()),
                         passage_pixels=int(passage.sum())))
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", None)
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    report = dict(model=model, backend=backend, weights_sha256=net.sha256, seed=SEED,
                  device=net.device, precision=net.precision,
                  gpu=torch.cuda.get_device_name(0) if gpu else None,
                  cuda=torch.version.cuda if gpu else None,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 1048576 if gpu else None,
                  version=CONFIG["version"], peak_process_mib=peak/1048576,
                  cpu=platform.processor(), os=platform.system(), python=platform.python_version(),
                  versions=dict(numpy=np.__version__, opencv=cv2.__version__,
                                backend=version("onnxruntime" if backend == "onnx" else "torch")),
                  threads=args.threads, opencv_threads=1, warmups=2, slide=False,
                  size=[512, 448], preprocessing="auto", overall=summarize(rows),
                  by_mode={m: summarize([r for r in rows if r["case"].endswith("-"+m)])
                           for m in MODES}, rows=rows)
    suffix = "cuda-" + precision if gpu else backend
    stem = args.out / (model + "-" + suffix)
    np.save(stem.with_suffix(".npy"), np.stack(masks), allow_pickle=False)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(model, suffix, report["overall"], flush=True)


def compare(folder, model, other="onnx", reference="torch"):
    def read(backend):
        stem = folder / (model + "-" + backend)
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf8"))
        return [r["sha256"] for r in meta["rows"]], np.load(stem.with_suffix(".npy"))
    a, x = read(reference)
    b, y = read(other)
    if a != b or x.shape != y.shape:
        raise ValueError("Cannot compare different cases")
    diff = x ^ y
    return dict(pixels=x.size, changed_class=int(((diff & 3) != 0).sum()),
                changed_high_window=int(((diff & 16) != 0).sum()),
                changed_passage=int(((diff & 32) != 0).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--out", type=Path, default=Path("benchmark-output"))
    ap.add_argument("--backend", choices=("both", "onnx", "torch"))
    ap.add_argument("--matrix", action="store_true", help="CPU ONNX, CPU torch, CUDA FP32 and FP16")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--single", nargs=4, help=argparse.SUPPRESS)
    ap.add_argument("--examples", action="store_true", help="Generate examples only")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.examples:
        for name, _, image, labels, high, passage, _ in cases():
            cv2.imencode(".png", image)[1].tofile(args.out / (name + ".png"))
            np.savez(args.out / (name + ".npz"), mask=labels, high_window=high, passage=passage)
        return
    if args.single:
        return single(args)
    if args.matrix:
        if args.backend or args.device != "cpu" or args.precision != "fp32":
            ap.error("--matrix already specifies backend, device and precision")
        runs = [("onnx", "cpu", "fp32"), ("torch", "cpu", "fp32"),
                ("torch", "cuda", "fp32"), ("torch", "cuda", "fp16")]
    elif args.device == "cuda":
        if args.backend not in (None, "torch"):
            ap.error("CUDA requires torch")
        runs = [("torch", "cuda", args.precision)]
    else:
        if args.precision != "fp32":
            ap.error("Use --device cuda for FP16")
        backends = ["torch", "onnx"] if args.backend == "both" else [args.backend or "onnx"]
        runs = [(b, "cpu", "fp32") for b in backends]
    pairs = {}
    for model in ([args.model] if args.model else MODELS):
        for run in runs:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--single", model, *run],
                           check=True)
        if args.matrix or args.backend == "both":
            pairs[model] = compare(args.out, model)
        if args.matrix:
            pairs[model]["cpu_vs_cuda"] = compare(args.out, model, "cuda-fp32")
            pairs[model]["cuda_fp32_vs_fp16"] = compare(args.out, model, "cuda-fp16", "cuda-fp32")
    if pairs:
        (args.out / "parity.json").write_text(json.dumps(pairs, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
