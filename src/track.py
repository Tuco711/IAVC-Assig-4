"""Phase 3: multi-object tracking over cached detections.

usage: python src/track.py videos/video_002.mp4 configs/video_002.json
       python src/track.py videos/video_002.mp4 configs/video_002.json 130 160 out/clip.mp4   # + video of 130-160 s

Reads the detection cache written by detect.py and writes tracks.csv next to it, with columns
frame, t, id, cx, cy, w, h, angle, score. cx, cy are in reference-frame pixels (same coordinates
as the zones in the scene config).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import detect  # noqa: E402
import scene  # noqa: E402

DEFAULTS = {
    "tracker": "bytetrack",     # or "botsort", "botsort-reid"
    "rotated": True,            # match on rotated (probabilistic) IoU instead of axis-aligned IoU
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.10,
    "new_track_thresh": 0.25,
    "buffer_s": 2.0,            # how long a lost track is kept, in seconds
    "match_thresh": 0.9,
    "fuse_score": False,
    "dedup_iou": 0.5,           # class-agnostic rotated NMS: DOTA's per-class NMS can box one vehicle twice
    "min_len_s": 0.0,           # drop tracks shorter than this from the output
}


def dedup(d, iou):
    """Class-agnostic NMS on rotated boxes."""
    if len(d) < 2 or iou is None:
        return d
    boxes = [((float(x), float(y)), (float(w), float(h)), float(np.degrees(a))) for x, y, w, h, a in d[:, :5]]
    keep = cv2.dnn.NMSBoxesRotated(boxes, d[:, 5].astype(float).tolist(), 0.0, iou)
    return d[np.sort(np.asarray(keep).ravel())]


def make_tracker(p, fps):
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    bot = p["tracker"].startswith("botsort")
    args = YAML.load(check_yaml("botsort.yaml" if bot else "bytetrack.yaml"))
    for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh", "fuse_score"):
        args[k] = p[k]
    args["track_buffer"] = round(p["buffer_s"] * fps)  # ultralytics counts raw frames
    if p["tracker"] == "botsort-reid":
        args.update(with_reid=True, model=str(detect.WEIGHTS_DIR / "yolo11n-cls.pt"), device="mps")
    return (BOTSORT if bot else BYTETracker)(IterableSimpleNamespace(**args))


def is_clutter(d, ref, ignore):
    """Detections of known static objects (street cabinets, posts): small box centred on the object."""
    out = np.zeros(len(d), bool)
    for z in ignore or []:
        out |= (np.hypot(*(ref - z["at"]).T) < z["r"]) & (d[:, 2:4].max(1) < z["max_side"])
    return out


def run(ts, dets, fps, params=None, stab=None, roi=None, frames=None, ignore=None):
    """Track `dets` (raw-frame detections, one array per timestamp in `ts`).

    stab: scene.Stabilizer or None. roi: polygon in reference pixels or None.
    frames: iterable of (t, image), required by BoT-SORT only.
    ByteTrack works directly in reference coordinates, which removes camera motion;
    BoT-SORT works on raw coordinates with its own motion compensation.
    """
    from ultralytics.engine.results import OBB, Boxes

    p = {**DEFAULTS, **(params or {})}
    tracker = make_tracker(p, fps)
    native = p["tracker"] != "bytetrack"
    roi = None if roi is None else np.asarray(roi, np.float32)
    frames = iter(frames) if native else None
    rows = []
    for k, (t, d) in enumerate(zip(ts, dets)):
        d = dedup(d, p["dedup_iou"])
        H = np.eye(3) if stab is None else stab.at(t)
        ref = scene.to_ref(H, d[:, :2]) if len(d) else np.zeros((0, 2))
        if roi is not None and len(d):
            keep = np.array([cv2.pointPolygonTest(roi, (float(x), float(y)), False) > 0 for x, y in ref], bool)
            d, ref = d[keep], ref[keep]
        if ignore and len(d):
            keep = ~is_clutter(d, ref, ignore)
            d, ref = d[keep], ref[keep]
        g = d.copy()
        if not native:
            g[:, :2] = ref
        res = OBB(g, (1, 1)) if p["rotated"] else Boxes(detect.to_xyxy(g), (1, 1))
        img = next(frames)[1] if native else None
        for r in tracker.update(res, img):
            if p["rotated"]:
                cx, cy, w, h, angle, tid, score = r[:7]
            else:
                cx, cy, w, h, angle = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2, r[2] - r[0], r[3] - r[1], 0.0
                tid, score = r[4], r[5]
            if native:
                cx, cy = scene.to_ref(H, [(cx, cy)])[0]
            rows.append((k, t, int(tid), cx, cy, w, h, angle, score))
    df = pd.DataFrame(rows, columns=["frame", "t", "id", "cx", "cy", "w", "h", "angle", "score"])
    n = df.groupby("id")["frame"].transform("size")
    return df[n >= p["min_len_s"] * fps].reset_index(drop=True)


def video_fps(video):
    return cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)


def frames_between(video, ts):
    cap = cv2.VideoCapture(str(video))
    i = 0
    while i < len(ts) and cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t >= ts[i] - 1e-6:
            yield t, cap.retrieve()[1]
            i += 1


def render(video, df, stab, t0, t1, out, trail_s=3.0, decorate=None):
    """Video of [t0, t1] with a box, ID and trajectory history per tracked vehicle.
    decorate(frame, t, H_ref_to_frame), if given, draws extra layers on each full-resolution frame."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer = None
    by_t = {round(t, 3): g for t, g in df[(df.t >= t0) & (df.t <= t1)].groupby("t")}
    hist = df[(df.t >= t0 - trail_s) & (df.t <= t1)].sort_values("t")
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t < t0:
            continue
        if t > t1:
            break
        img = cap.retrieve()[1]
        s = 1280 / max(img.shape[:2])
        back = np.linalg.inv(stab.at(t))
        g = by_t.get(round(t, 3))
        for r in ([] if g is None else g.itertuples()):
            rng = np.random.default_rng(r.id)
            color = tuple(int(c) for c in rng.integers(60, 256, 3))
            past = hist[(hist.id == r.id) & (hist.t <= t) & (hist.t > t - trail_s)]
            pts = scene.to_ref(back, past[["cx", "cy"]].to_numpy()).astype(np.int32)
            cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
            cx, cy = pts[-1]
            box = cv2.boxPoints(((float(cx), float(cy)), (float(r.w), float(r.h)), float(np.degrees(r.angle))))
            cv2.polylines(img, [box.astype(np.int32)], True, color, 2, cv2.LINE_AA)
            for thick, c in ((5, (0, 0, 0)), (2, color)):
                cv2.putText(img, str(r.id), (cx - 14, cy - 38), 0, 0.8, c, thick, cv2.LINE_AA)
        if decorate:
            decorate(img, t, back)
        img = cv2.resize(img, (round(img.shape[1] * s) // 2 * 2, round(img.shape[0] * s) // 2 * 2))
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), fps, img.shape[1::-1])
        writer.write(img)
    if writer is None:
        sys.exit(f"no frames between {t0} and {t1} s")
    writer.release()
    print(f"-> {out}")


if __name__ == "__main__":
    video, cfg_path = sys.argv[1:3]
    cfg = json.loads(Path(cfg_path).read_text())
    cache = detect.cache_path(video, cfg.get("detector", "obb"))
    ts, dets = detect.load(cache, detect.settings(cfg))
    params = {**DEFAULTS, **cfg.get("tracking", {})}
    native = params["tracker"] != "bytetrack"
    df = run(ts, dets, video_fps(video), params, scene.Stabilizer(video), cfg.get("roi"),
             frames_between(video, ts) if native else None, cfg.get("ignore"))
    out = cache.parent / "tracks.csv"
    df.to_csv(out, index=False, float_format="%.2f")
    print(f"{df['id'].nunique()} tracks over {len(ts)} frames -> {out}")
    if len(sys.argv) == 6:
        render(video, df, scene.Stabilizer(video), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
