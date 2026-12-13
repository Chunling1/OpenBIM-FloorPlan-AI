"""Synthetic diagnostics on the saved v1.5 predictions, separate from timed inference."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from benchmark_cases import cases, PLANS

SCALE = .02
TOLERANCES = (.15, .30, .45)


def regions(mask):
    labels, count = ndi.label(mask == 0)
    outside = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    exterior = np.isin(labels, outside[outside != 0])
    areas = np.bincount(labels.ravel(), minlength=count+1)
    inside = (areas >= 500)
    inside[0] = False
    inside[outside] = False
    return [labels == k for k in np.flatnonzero(inside)], exterior, inside[labels]


def ratio(a, b):
    return float(a / b) if b else None


def door_widths(pred, spans):
    labels, _ = ndi.label(pred == 3)
    sizes = np.bincount(labels.ravel())
    boxes = ndi.find_objects(labels)
    hits = []
    for x, y, w, h in spans:
        ids, counts = np.unique(labels[y:y+h, x:x+w], return_counts=True)
        for k, overlap in zip(ids, counts):
            if k and sizes[k] >= 20 and overlap / (sizes[k] + w*h - overlap) > .5:
                length = max(s.stop-s.start for s in boxes[k-1])
                hits.append(abs(length-max(w, h))*SCALE)
    return hits


def diagnose(masks):
    distances, widths, queries, inside_hits, inside_total = [], [], 0, 0, 0
    missing_axes = 0
    ext = np.zeros((len(TOLERANCES), 3), dtype=np.int64)
    unresolved = total = 0
    for index, (entry, packed) in enumerate(zip(cases(), masks, strict=True)):
        _, _, _, gt, _, _, spans = entry
        pred = packed & 3
        ref_rooms, _, _ = regions(gt)
        rooms, outside, inside = regions(pred)
        for room in ref_rooms:
            inside_hits += any((r & room).sum() >= .8*(r | room).sum() for r in rooms)
        inside_total += len(ref_rooms)
        widths.extend(door_widths(pred, spans))
        queries += len(spans)
        ref = np.argwhere(skeletonize(gt == 1))
        y, x = ref.T
        w, h, _, _, t = PLANS[index//6]
        boundary = ((abs(x-255.5) >= w/2-t) | (abs(y-223.5) >= h/2-t))
        axes = np.argwhere(skeletonize(pred == 1))
        ext[:, 0] += int(boundary.sum())
        if not len(axes):
            missing_axes += len(ref)
            continue
        dist, mapped = cKDTree(axes).query(ref)
        distances.extend(dist*SCALE)
        # Only an evaluation proxy. Require evidence of an enclosed region and exterior
        # on opposite sides of an axis within 0.30 m. Junctions can remain unresolved.
        cy, cx = axes.T
        radius = round(.30/SCALE)
        flags = np.zeros(len(axes), np.uint8)
        for dy, dx in ((1,0),(0,1)):
            a = (np.clip(cy-dy*radius, 0, 447), np.clip(cx-dx*radius, 0, 511))
            b = (np.clip(cy+dy*radius, 0, 447), np.clip(cx+dx*radius, 0, 511))
            flags[(outside[a] & inside[b]) | (outside[b] & inside[a])] |= 1
            flags[inside[a] & inside[b]] |= 2
        total += len(flags)
        unresolved += int(((flags == 0) | (flags == 3)).sum())
        for k, tol in enumerate(TOLERANCES):
            aligned = boundary & (dist*SCALE <= tol)
            ext[k, 1] += int(aligned.sum())
            ext[k, 2] += int((aligned & (flags[mapped] == 1)).sum())
    return dict(scale=SCALE, axis_mae_m=float(np.mean(distances)) if distances else None,
                missing_axis_ref_pixels=missing_axes,
                door_mae_m=float(np.mean(widths)) if widths else None,
                matched_doors=len(widths), reference_doors=queries,
                complete_room_ratio=ratio(inside_hits, inside_total),
                complete_rooms=inside_hits, reference_rooms=inside_total,
                unresolved_axis_ratio=ratio(unresolved, total),
                exterior={str(t): dict(hit_over_all=ratio(hit, ref), hit_over_aligned=ratio(hit, aligned),
                          ref=int(ref), aligned=int(aligned), hits=int(hit))
                          for t, (ref, aligned, hit) in zip(TOLERANCES, ext)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = {}
    hashes = [c[1] for c in cases()]
    for path in sorted(args.folder.glob("*-*.npy")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if [r["sha256"] for r in meta["rows"]] != hashes:
            raise ValueError("Case hash mismatch")
        result[path.stem] = diagnose(np.load(path, allow_pickle=False))
    if not result:
        parser.error("Run benchmark.py first")
    (args.folder/"geometry.json").write_text(json.dumps(result, indent=2), encoding="utf8")
