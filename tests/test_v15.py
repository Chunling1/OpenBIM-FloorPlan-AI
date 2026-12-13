"""Physical regression checks using generated masks only."""
import os

import cv2
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.validate
import numpy as np
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box, Point
from shapely.ops import unary_union

from benchmark import summarize
from benchmark_cases import cases
from energy_calc import calculate_building_energy
from ifc_to_energyplus import run_full_pipeline
from mask_to_ifc import mask_to_ifc, extract_rooms, extract_wall_segments
from predict import Predictor, blend, starts
import server


def ring(pad=0):
    return np.pad(np.pad(np.zeros((100, 140), np.uint8), 10, constant_values=1), pad)


def solids(path, entity):
    file = ifcopenshell.open(str(path))
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(file, logger)
    assert not logger.statements
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    for item in file.by_type(entity):
        shape = ifcopenshell.geom.create_shape(settings, item)
        verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
        yield item, verts.min(axis=0), verts.max(axis=0)


def test_g01_ring_real_ifc(tmp_path):
    path = tmp_path / "ring.ifc"
    mask_to_ifc(ring(), path)
    walls = [box(*a[:2], *b[:2]) for _, a, b in solids(path, "IfcWall")]
    assert len(walls) == 4
    union = unary_union(walls)
    assert sum(w.area for w in walls) == pytest.approx(0.52)
    assert union.area == pytest.approx(0.52)
    assert not union.covers(Point(.8, .6))
    net = box(0, 0, 1.6, 1.2).difference(union.buffer(1e-8))
    assert net.bounds == pytest.approx((.1, .1, 1.5, 1.1), abs=1e-6)
    assert net.area == pytest.approx(1.4)


def test_rectangles_cover_junctions_without_overlap():
    a = ring(3)
    a[12:86, 45:49] = 1
    a[69:74, 3:163] = 1
    count = np.zeros_like(a)
    for w in extract_wall_segments(a):
        x, y, u, v = w["bbox"]
        count[y:v+1, x:u+1] += 1
    np.testing.assert_array_equal(count, a)


@pytest.mark.parametrize("pad", [0, 1, 90])
def test_g02_exterior_is_border_connected(pad):
    assert [r["area_px"] for r in extract_rooms(ring(pad))] == [14000]
    mask = np.zeros((200, 200), np.uint8)
    mask[:, 90:110] = 1
    assert extract_rooms(mask) == []


@pytest.mark.parametrize("scale", [.01, .005])
@pytest.mark.parametrize("vertical", [False, True])
def test_g03_width_web_and_ifc(scale, vertical, tmp_path, monkeypatch):
    n = round(.9/scale)
    t = round(.06/scale)
    mask = np.zeros((260, 260), np.uint8)
    mask[50:50+t, 10:10+n] = 2
    mask[90:90+t, 10:10+n] = 3
    if vertical:
        mask = mask.T.copy()
    image = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    monkeypatch.setattr(server, "recognize", lambda *args: {
        "mask": mask, "overlay": image, "info": {}, "auxiliary": {}})
    with TestClient(server.app) as client:
        response = client.post("/energy/ai_recognize", files={
            "raster_file": ("test.png", cv2.imencode(".png", image)[1].tobytes(), "image/png")})
        lengths = response.json()["pixel_lengths"]
    path = tmp_path / "openings.ifc"
    mask_to_ifc(mask, path, scale=scale)
    for kind in ("Window", "Door"):
        obj, lo, hi = next(solids(path, "Ifc"+kind))
        assert obj.OverallWidth == pytest.approx(.9)
        assert hi[int(vertical)] - lo[int(vertical)] == pytest.approx(.9)
        assert hi[int(not vertical)] - lo[int(not vertical)] == pytest.approx(.06)
        assert lo[2] == pytest.approx(.9 if kind == "Window" else 0)
        assert lengths[kind.lower()+"_px"] * scale == pytest.approx(.9)
        assert server.compute_geometry(mask, scale)[kind.lower()+"s"][0]["width"] == pytest.approx(.9)


def test_g04_explicit_passage_and_unknown(tmp_path):
    a = np.zeros((120, 320), np.uint8)
    for i in range(3):
        a[20:26, i*100:i*100+90] = 3
    path = tmp_path / "doors.ifc"
    result = mask_to_ifc(a, path, door_state={1: "door", 2: "passage"})
    assert result["passage_ids"] == [2] and result["pending_door_ids"] == [3]
    assert [obj.Name for obj, _, _ in solids(path, "IfcDoor")] == ["Door_1"]
    with pytest.raises(ValueError):
        mask_to_ifc(a, path, door_state={8: "door"})


def test_idf_smoke(tmp_path):
    info = run_full_pipeline(ring(), tmp_path)
    assert info["idf"]["n_zones"] == 1
    text = (tmp_path / "model.idf").read_text()
    assert "Zone," in text and text.count("BuildingSurface:Detailed,") == 6


def test_energy_explicit_zero():
    a = calculate_building_energy({"window_length_m": 0}, {})
    assert a["geometry_used"]["window_area_m2"] == 0


def test_window_edges_and_non_square_restore():
    image = np.random.default_rng(1).uniform(size=(61, 133, 3)).astype(np.float32)
    assert starts(133, 48, 31) == [0, 31, 62, 85]
    restored = blend(image, lambda x: x.copy(),
                     dict(tile=48, stride=31, gaussian=2, local_weight=.65))
    np.testing.assert_allclose(restored, image, atol=3e-7)


def test_benchmark_cases_and_background_exclusion():
    generated = [(name, digest) for name, digest, *_ in cases()]
    assert len(set(generated)) == 60 and len({d for _, d in generated}) == 60
    assert generated == [(name, digest) for name, digest, *_ in cases()]
    result = summarize([dict(confusion=[[100,0,0,0],[1,1,0,0],[0,0,0,0],[0,0,0,0]],
                             ms=2, aux={}, false_door=0, passage_pixels=0)])
    assert result["iou"]["window"] is None
    assert result["macro_iou"] == .5


def test_bad_inputs():
    with pytest.raises(ValueError):
        Predictor("../bad")
    with pytest.raises(ValueError):
        mask_to_ifc("mask.npy")


@pytest.mark.parametrize("model", ["M2-DA", "D", "E"])
def test_paired_sliding_on_real_models(model):
    if os.getenv("OPENBIM_PAIRED") != "1":
        pytest.skip("Set OPENBIM_PAIRED=1 with both weight formats")
    image = cv2.resize(next(cases())[2], (1100, 640))
    a, b = [Predictor(model, backend, device="cpu").predict(image, slide=True) for backend in ("torch","onnx")]
    assert a["mask"].shape == image.shape[:2]
    assert a["info"]["tiled"] and b["info"]["tiled"]
    assert float(np.mean(a["mask"] != b["mask"])) < .001
    assert np.max(np.abs(a["probabilities"] - b["probabilities"])) < .002
    for k in a["auxiliary"]:
        assert np.mean(a["auxiliary"][k] != b["auxiliary"][k]) < .001
    if model != "M2-DA":
        assert set(a["auxiliary"]) == {"passage", "high_window"}
        assert not np.any(a["auxiliary"]["passage"] & (a["mask"] != 0))
