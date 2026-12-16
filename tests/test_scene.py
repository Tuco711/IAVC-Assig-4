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


def test_sectors_partition_the_circle():
    cfg = json.loads((ROOT / "configs/video_002.json").read_text())
    cx, cy = cfg["center"]
    for a in np.radians(np.arange(0, 360, 0.5)):
        assert scene.gate_at(cfg, (cx + 260 * np.cos(a), cy + 260 * np.sin(a))) is not None


def test_insert_vertex_goes_into_the_nearest_edge():
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    scene.insert_vertex(square, 11, 5)
    assert square == [[0, 0], [10, 0], [11, 5], [10, 10], [0, 10]]
