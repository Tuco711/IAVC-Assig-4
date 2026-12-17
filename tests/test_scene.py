import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
import scene  # noqa: E402


def test_homography_maps_current_frame_back_to_reference():
    # full-HD, asymmetric shift: catches both an inverted H and a missing downscale factor
    rng = np.random.default_rng(0)
    ref = cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8), (9, 9), 0)
    cur = cv2.warpAffine(ref, np.float32([[1, 0, 12], [0, 1, -7]]), (1920, 1080))
    H = scene.homography_to_ref(scene.features(ref), scene.features(cur))
    assert H is not None
    assert scene.to_ref(H, [(900, 500)])[0] == pytest.approx((888, 507), abs=2)


@pytest.mark.parametrize("point, gate", [
    ((690, 450), "L"), ((690, 650), "L"),    # west entry, west exit
    ((800, 300), "T"), ((1060, 330), "T"),   # north exit, north entry
    ((1222, 520), "R"), ((1195, 722), "R"),  # east exit, east entry
    ((1048, 842), "B"), ((868, 828), "B"),   # south exit, south entry
])
def test_gate_sectors_of_video_002(point, gate):
    cfg = json.loads((ROOT / "configs/video_002.json").read_text())
    assert scene.gate_at(cfg, point) == gate


GATED = [p for p in sorted((ROOT / "configs").glob("*.json")) if "gates" in json.loads(p.read_text())]


@pytest.mark.parametrize("path", GATED, ids=lambda p: p.stem)
def test_sectors_partition_the_circle(path):
    cfg = json.loads(path.read_text())
    cx, cy = cfg["center"]
    for a in np.radians(np.arange(0, 360, 0.5)):
        assert scene.gate_at(cfg, (cx + 260 * np.cos(a), cy + 260 * np.sin(a))) is not None


def test_insert_vertex_goes_into_the_nearest_edge():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    scene.insert_vertex(square, 11, 5)
    assert square == [[0, 0], [10, 0], [11, 5], [10, 10], [0, 10]]


def test_detection_matching_and_ap():
    import evaluate_det as ev
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    pred = np.array([[0, 0, 10, 10, .9], [0, 0, 10, 10, .8], [21, 21, 31, 31, .7]])  # hit, duplicate, hit
    tp = ev.match(pred, gt)
    assert tp.tolist() == [True, False, True]
    assert ev.average_precision(pred[:, 4], tp, len(gt)) == pytest.approx(0.5 + 0.5 * 2 / 3)


@pytest.mark.parametrize("path", GATED, ids=lambda p: p.stem)
def test_zones_of_different_gates_do_not_overlap(path):
    # gates are assigned by polygon membership, so a point must belong to at most one gate
    cfg = json.loads(path.read_text())
    masks = {}
    for name, g in cfg["gates"].items():
        m = np.zeros((2200, 4000), np.uint8)
        cv2.fillPoly(m, [np.array(g[k], np.int32) for k in ("queue",)], 1)
        cv2.fillPoly(m, [np.array(g[k], np.int32) for k in ("exit",)], 1)
        masks[name] = m
    names = list(masks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = int((masks[a] & masks[b]).sum())
            smaller = min(masks[a].sum(), masks[b].sum())
            assert shared < 0.02 * smaller, f"{a} and {b} share {shared} px"


def test_stale_detection_cache_is_rejected(tmp_path):
    import detect
    p = tmp_path / "d.npz"
    cfg = {"detector": "obb", "imgsz": 768}
    detect.save(p, np.array([0.0]), [np.zeros((1, 7), np.float32)], detect.settings(cfg))
    assert len(detect.load(p, detect.settings(cfg))[0]) == 1
    with pytest.raises(ValueError, match="stale cache"):
        detect.load(p, detect.settings({**cfg, "imgsz": 1280}))


def test_merge_keeps_one_box_per_vehicle():
    import detect
    colour = np.array([[100, 100, 40, 20, 0, .07, 10], [300, 300, 40, 20, 0, .9, 10]], np.float32)
    gray = np.array([[101, 100, 40, 20, 0, .65, 10], [301, 300, 40, 20, 0, .5, 10],
                     [500, 500, 40, 20, 0, .6, 10]], np.float32)
    out = detect.merge(colour, gray)
    assert sorted(out[:, 5].round(2).tolist()) == pytest.approx([.6, .65, .9])


def test_fragmentation_counts_broken_identities():
    import pandas as pd
    import evaluate_track as et

    def path(tid, xs, t_start):
        return [{"frame": k, "t": t_start + k / 10, "id": tid, "cx": x, "cy": 500} for k, x in enumerate(xs)]

    rows = (path(1, range(20, 1910, 90), 10)      # crosses the image: clean
            + path(2, range(20, 900, 90), 10)     # dies in the middle
            + path(3, range(900, 1910, 90), 11)   # born in the middle
            + path(4, range(900, 960, 30), 11))   # too short: ignored
    r = et.fragmentation(pd.DataFrame(rows), t0=0, t1=100)
    assert (r["tracks"], r["born_inside"], r["died_inside"]) == (3, 1, 1)


def test_clear_mot_counts_an_identity_switch_and_skips_ignored_regions():
    import motmetrics as mm
    import pandas as pd
    import evaluate_track as et

    cols = ["frame", "id", "x", "y", "w", "h"]
    gt = pd.DataFrame([[f, 1, 10 * f, 0, 50, 30] for f in range(1, 7)], columns=cols)
    pred = gt.assign(id=[7, 7, 7, 8, 8, 8])
    pred = pd.concat([pred, pd.DataFrame([[1, 9, 500, 500, 20, 20]], columns=cols)])
    ignored = pd.DataFrame([[1, -1, 480, 480, 100, 100]], columns=cols)
    s = mm.metrics.create().compute(et.clear_mot(gt, ignored, pred), metrics=["num_switches", "num_false_positives"])
    assert int(s.num_switches.iloc[0]) == 1 and int(s.num_false_positives.iloc[0]) == 0


def test_dedup_is_class_agnostic():
    import track
    d = np.array([[100, 100, 80, 30, .3, .9, 9], [102, 101, 78, 30, .3, .5, 10],
                  [100, 160, 80, 30, .3, .8, 10]], np.float32)
    assert track.dedup(d, 0.5)[:, 5].round(1).tolist() == pytest.approx([.9, .8])
