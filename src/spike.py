"""Phase 0 spike: detect once, track from the cache. Seed for detect.py / track.py.

usage: python src/spike.py detect videos/video_002.mp4 cache/spike.npz
       python src/spike.py track  cache/spike.npz
"""
import sys
from pathlib import Path

import cv2
import numpy as np

START_S, N_FRAMES = 60, 150
WEIGHTS = Path.home() / ".cache/miniproj/weights/yolo11s-obb.pt"


def detect(video, out):
    from ultralytics import YOLO

    model = YOLO(WEIGHTS)
    vehicles = [i for i, name in model.names.items() if "vehicle" in name]
    cap = cv2.VideoCapture(video)
    while cap.get(cv2.CAP_PROP_POS_MSEC) < START_S * 1000:
        if not cap.grab():
            sys.exit(f"{video} is shorter than {START_S} s")
    arrays = {"fps": np.float64(cap.get(cv2.CAP_PROP_FPS))}
    for k in range(N_FRAMES):
        ok, frame = cap.read()
        if not ok:
            sys.exit(f"decoding stopped at frame {k}")
        o = model.predict(frame, imgsz=1280, conf=0.05, classes=vehicles,
                          device="mps", verbose=False)[0].obb
        # keep the oriented box (cx, cy, w, h, rad); the axis-aligned hull is derivable
        arrays[f"f{k}"] = np.column_stack(
            [o.xywhr.cpu().numpy(), o.conf.cpu().numpy(), o.cls.cpu().numpy()]).astype(np.float32)
        arrays["shape"] = np.array(frame.shape[:2])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)


def to_xyxy(d):
    cx, cy, w, h, r = d[:, :5].T
    c, s = np.abs(np.cos(r)), np.abs(np.sin(r))
    hw, hh = (w * c + h * s) / 2, (w * s + h * c) / 2
    return np.column_stack([cx - hw, cy - hh, cx + hw, cy + hh, d[:, 5], np.zeros(len(d))])


def track(path):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    z = np.load(path)
    args = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    args.track_buffer = round(float(z["fps"]))  # in raw frames here: keep lost tracks ~1 s
    tracker = BYTETracker(args)
    lengths = {}
    for k in range(N_FRAMES):
        for row in tracker.update(Boxes(to_xyxy(z[f"f{k}"]), tuple(z["shape"]))):
            lengths[int(row[4])] = lengths.get(int(row[4]), 0) + 1
    assert lengths, "no tracks produced from the cache"
    print(f"{len(lengths)} ids, median length {np.median(list(lengths.values())):.0f} frames, "
          f"{sum(v >= 135 for v in lengths.values())} ids alive >= 135/{N_FRAMES} frames")


if __name__ == "__main__":
    {"detect": detect, "track": track}[sys.argv[1]](*sys.argv[2:])
