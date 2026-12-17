"""Vehicle detection with an on-disk cache: the detector runs once per video, everything
downstream (tracking, gates, analytics) reads the cache.

usage: python src/detect.py videos/video_002.mp4 configs/video_002.json [obb|coco]

Model and input size default to "detector" and "imgsz" of the scene config (calibrated in Phase 2).

Detections are rows [cx, cy, w, h, angle_rad, conf, cls] in raw-frame pixels (angle = 0 for
axis-aligned models). A single class "vehicle" is used downstream; cls keeps the model's id.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WEIGHTS_DIR = Path.home() / ".cache/miniproj/weights"
# model key -> (weights, ids of the classes that count as "vehicle")
MODELS = {
    "obb": ("yolo11s-obb.pt", [9, 10]),  # DOTA: large vehicle, small vehicle
    "coco": ("yolo11s.pt", [2, 5, 7]),   # COCO: car, bus, truck
}
CONF = 0.05  # low on purpose: ByteTrack's second association step needs low-score boxes
# Test-time augmentation for the aerial model: it scores some colours very low (turquoise cars at
# conf 0.07, 0.65 in grayscale), so confident detections from a grayscale pass are merged in.
# None disables it for a model. Threshold chosen on the Phase 2 test frames.
GRAY_CONF = {"obb": 0.4, "coco": None}


def load_model(key):
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return YOLO(WEIGHTS_DIR / MODELS[key][0])


def predict(model, key, frame, imgsz):
    d = _predict_once(model, key, frame, imgsz, CONF)
    if GRAY_CONF[key] is None:
        return d
    gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return merge(d, _predict_once(model, key, gray, imgsz, GRAY_CONF[key]))


def merge(a, b, thr=0.5):
    """Union of two passes over the same frame. Boxes of the two passes that overlap are the same
    vehicle: only the more confident one is kept (each pass has already had its own NMS)."""
    if not len(a) or not len(b):
        return np.concatenate([a, b])
    x, y = to_xyxy(a)[:, :4], to_xyxy(b)[:, :4]
    lt, rb = np.maximum(x[:, None, :2], y[None, :, :2]), np.minimum(x[:, None, 2:], y[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda v: (v[:, 2:] - v[:, :2]).prod(1)
    dup = inter / (area(x)[:, None] + area(y)[None] - inter) > thr
    both = np.concatenate([a, b])
    alive = np.ones(len(both), bool)
    for i in np.argsort(-both[:, 5]):
        if alive[i]:
            alive[len(a) + np.where(dup[i])[0] if i < len(a) else np.where(dup[:, i - len(a)])[0]] = False
    return both[alive]


def _predict_once(model, key, frame, imgsz, conf):
    r = model.predict(frame, imgsz=imgsz, conf=conf, classes=MODELS[key][1],
                      device="mps", verbose=False)[0]
    b = r.obb if r.obb is not None else r.boxes
    if r.obb is not None:
        geom = b.xywhr.cpu().numpy()
    else:
        geom = np.column_stack([b.xywh.cpu().numpy(), np.zeros(len(b))])
    return np.column_stack([geom, b.conf.cpu().numpy(), b.cls.cpu().numpy()]).astype(np.float32)


def to_xyxy(d):
    """Axis-aligned [x1, y1, x2, y2, conf, cls] of (oriented) detection rows."""
    cx, cy, w, h, r = d[:, :5].T
    c, s = np.abs(np.cos(r)), np.abs(np.sin(r))
    hw, hh = (w * c + h * s) / 2, (w * s + h * c) / 2
    return np.column_stack([cx - hw, cy - hh, cx + hw, cy + hh, d[:, 5], d[:, 6]])


def run(video, cfg, key=None, t0=None, t1=None):
    """Returns (timestamps in s, list with the detections of each frame) for frames in [t0, t1]."""
    key = key or cfg.get("detector", "obb")
    t0 = cfg["start_s"] if t0 is None else t0
    t1 = cfg["end_s"] if t1 is None else t1
    model = load_model(key)
    cap = cv2.VideoCapture(str(video))
    ts, dets = [], []
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t < t0:
            continue
        if t > t1:
            break
        ok, frame = cap.retrieve()
        if not ok:
            break
        ts.append(t)
        dets.append(predict(model, key, frame, cfg.get("imgsz", 1280)))
        if len(ts) % 1000 == 0:
            print(f"  {len(ts)} frames, t = {t:.0f} s", file=sys.stderr, flush=True)
    return np.array(ts), dets


def cache_path(video, key):
    return Path.home() / ".cache/miniproj" / Path(video).stem / f"dets_{key}.npz"


def settings(cfg, key=None):
    """What a cache was produced with; a cache is only valid for the same settings."""
    key = key or cfg.get("detector", "obb")
    return f"{key} {MODELS[key][0]} imgsz={cfg.get('imgsz', 1280)} conf={CONF} gray={GRAY_CONF[key]}"


def save(path, ts, dets, made_with):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, settings=made_with, t=ts, counts=np.array([len(d) for d in dets]),
                        boxes=np.concatenate(dets) if dets else np.zeros((0, 7), np.float32))


def load(path, expected):
    z = np.load(path)
    if str(z["settings"]) != expected:
        raise ValueError(f"stale cache {path}: made with [{z['settings']}], config says [{expected}]. "
                         "Run detect.py again.")
    return z["t"], np.split(z["boxes"], np.cumsum(z["counts"])[:-1])


if __name__ == "__main__":
    video, cfg_path, *rest = sys.argv[1:]
    cfg = json.loads(Path(cfg_path).read_text())
    key = rest[0] if rest else cfg.get("detector", "obb")
    ts, dets = run(video, cfg, key)
    out = cache_path(video, key)
    save(out, ts, dets, settings(cfg, key))
    print(f"{len(ts)} frames, {sum(map(len, dets))} detections -> {out}")
