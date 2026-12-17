"""Phase 2: detection evaluation against reviewed ground truth (data/det_gt.json).

usage: python src/evaluate_det.py prelabel         # sample frames, propose boxes (both models)
       python src/evaluate_det.py sheets OUTDIR    # contact sheets with numbered boxes
       python src/evaluate_det.py review           # OpenCV tool: fix the boxes by hand
       python src/evaluate_det.py eval             # precision / recall / AP@0.5 per model and scene

Only vehicles whose centre falls inside the scene ROI count, for GT and for predictions.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import detect  # noqa: E402
import scene  # noqa: E402

ROOT = Path(__file__).parents[1]
GT_PATH = ROOT / "data/det_gt.json"
# Test frames (seconds). None falls inside a Phase 6 held-out window (002: 531-711, 003: 575-665).
SAMPLES = {
    "video_002": [45, 100, 147, 210, 285, 355, 420, 477, 492, 522],
    "video_003": [40, 130, 215, 320, 430, 540],
    "video_006": [100, 300, 500, 700, 900, 1100],
    "video_013": [8, 23, 38, 53],
    "video_009": [3, 9],
    "video_007": [6, 20, 46],
}


def config(video):
    return json.loads((ROOT / f"configs/{video}.json").read_text())


def video_path(video):
    return ROOT / f"videos/{video}.mp4"


def frames():
    """[(video, t, frame, roi polygon in raw-frame pixels)] for all sample frames."""
    out = []
    for video, times in SAMPLES.items():
        cfg = config(video)
        ref = next(scene.frames_at(video_path(video), [cfg["ref_t"]]))[1]
        rf = scene.features(ref)
        for t, (_, frame) in zip(times, scene.frames_at(video_path(video), times)):
            H = scene.homography_to_ref(rf, scene.features(frame))
            back = np.eye(3) if H is None else np.linalg.inv(H)
            out.append((video, t, frame, scene.to_ref(back, cfg["roi"]).astype(np.float32)))
    return out


def in_roi(boxes, roi):
    return np.array([cv2.pointPolygonTest(roi, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), False) > 0
                     for b in boxes], bool)


def iou(a, b):
    """Pairwise IoU of xyxy arrays (n,4) x (m,4)."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(pred, gt, thr=0.5):
    """pred (n,5) sorted by descending score -> boolean TP per prediction (greedy)."""
    tp, free = np.zeros(len(pred), bool), np.ones(len(gt), bool)
    if len(pred) and len(gt):
        ov = iou(pred[:, :4], gt)
        for i in range(len(pred)):
            cand = np.where(free, ov[i], -1)
            j = int(cand.argmax())
            if cand[j] >= thr:
                tp[i], free[j] = True, False
    return tp


def average_precision(scores, tp, n_gt):
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp, float)[order]
    rec = np.cumsum(tp) / max(n_gt, 1)
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))


def prelabel():
    if GT_PATH.exists():
        sys.exit(f"{GT_PATH} already exists; refusing to overwrite reviewed boxes")
    models = {k: detect.load_model(k) for k in detect.MODELS}
    gt = []
    for video, t, frame, roi in frames():
        cand = np.concatenate([detect.to_xyxy(detect.predict(m, k, frame, 1280))
                               for k, m in models.items()])
        cand = cand[(cand[:, 4] >= 0.15) & in_roi(cand, roi)]
        cand = cand[np.argsort(-cand[:, 4])]
        keep = []
        for b in cand:  # union of both models, duplicates removed
            if not keep or iou(b[None, :4], np.array(keep)[:, :4]).max() < 0.4:
                keep.append(b)
        gt.append({"video": video, "t": t, "boxes": [[int(v) for v in b[:4]] for b in keep]})
        print(video, t, len(keep))
    GT_PATH.parent.mkdir(exist_ok=True)
    GT_PATH.write_text(json.dumps(gt, indent=1))


def sheets(outdir):
    gt = json.loads(GT_PATH.read_text())
    tiles = []
    for idx, (item, (video, t, frame, roi)) in enumerate(zip(gt, frames())):
        cv2.polylines(frame, [roi.astype(np.int32)], True, (0, 255, 255), 2)
        s = frame.shape[1] / 960 if frame.shape[1] > frame.shape[0] else frame.shape[0] / 960
        for n, (x1, y1, x2, y2) in enumerate(item["boxes"]):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), max(2, round(1.5 * s)))
            cv2.putText(frame, str(n), (x1, y1 - 4), 0, 0.6 * s, (255, 0, 255), max(2, round(1.6 * s)))
        small = cv2.resize(frame, None, fx=1 / s, fy=1 / s)
        canvas = np.full((590 if frame.shape[1] > frame.shape[0] else 990, small.shape[1], 3), 40, np.uint8)
        canvas[30:30 + small.shape[0]] = small
        cv2.putText(canvas, f"#{idx}  {video}  t={t}  scale 1/{s:g}", (6, 22), 0, 0.7, (255, 255, 255), 2)
        tiles.append((frame.shape[1] > frame.shape[0], canvas))
    wide = [c for w, c in tiles if w]
    tall = [c for w, c in tiles if not w]
    out = Path(outdir)
    for i in range(0, len(wide), 4):
        group = wide[i:i + 4] + [np.full_like(wide[0], 40)] * (4 - len(wide[i:i + 4]))
        img = np.vstack([np.hstack(group[:2]), np.hstack(group[2:])])
        cv2.imwrite(str(out / f"sheet_wide_{i // 4}.png"), img)
    if tall:
        cv2.imwrite(str(out / "sheet_tall.png"), np.hstack(tall))


def review():
    gt = json.loads(GT_PATH.read_text())
    data = frames()
    state = {"i": 0, "start": None, "cur": None}
    win = "ground truth review"

    def mouse(event, x, y, *_):
        boxes = gt[state["i"]]["boxes"]
        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = state["cur"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["start"]:
            state["cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["start"]:
            (a, b), state["start"] = state["start"], None
            if abs(x - a) > 8 and abs(y - b) > 8:
                boxes.append([min(a, x), min(b, y), max(a, x), max(b, y)])
        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = [k for k, (x1, y1, x2, y2) in enumerate(boxes) if x1 <= x <= x2 and y1 <= y <= y2]
            if hit:
                boxes.pop(min(hit, key=lambda k: (boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1])))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1440, 860)
    cv2.setMouseCallback(win, mouse)
    status = ""
    while True:
        video, t, frame, roi = data[state["i"]]
        img = frame.copy()
        cv2.polylines(img, [roi.astype(np.int32)], True, (0, 255, 255), 2)
        for x1, y1, x2, y2 in gt[state["i"]]["boxes"]:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if state["start"]:
            cv2.rectangle(img, state["start"], state["cur"], (0, 255, 0), 2)
        txt = (f"{state['i'] + 1}/{len(data)} {video} t={t}   drag = add   right click = delete   "
               f"n/p frame   s save   q quit   {status}")
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, 28), 0, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k in (ord("n"), ord("p")):
            state["i"] = (state["i"] + (1 if k == ord("n") else -1)) % len(data)
            status = ""
        elif k == ord("s"):
            GT_PATH.write_text(json.dumps(gt, indent=1))
            status = "saved"
    cv2.destroyAllWindows()


def evaluate(conf=0.25):
    gt = json.loads(GT_PATH.read_text())
    data = frames()
    models = {k: detect.load_model(k) for k in detect.MODELS}
    gray = dict(detect.GRAY_CONF)
    for run_name in [*detect.MODELS, "selected"]:
        stats = {}
        # baselines are single-pass; only "selected" uses the grayscale augmentation
        detect.GRAY_CONF.update(gray if run_name == "selected" else dict.fromkeys(gray))
        for item, (video, t, frame, roi) in zip(gt, data):
            key, imgsz = run_name, 1280  # baselines: each model at the same default size
            if run_name == "selected":  # model and size calibrated per scene (configs/)
                key, imgsz = config(video)["detector"], config(video)["imgsz"]
            p = detect.to_xyxy(detect.predict(models[key], key, frame, imgsz))[:, :5]
            p = p[in_roi(p, roi)]
            p = p[np.argsort(-p[:, 4])]
            g = np.array(item["boxes"], float).reshape(-1, 4)
            g = g[in_roi(g, roi)]
            s = stats.setdefault(video, {"scores": [], "tp": [], "gt": 0})
            s["scores"] += list(p[:, 4])
            s["tp"] += list(match(p, g))
            s["gt"] += len(g)
        print(f"\n{run_name}  (precision and recall at conf >= {conf}, IoU 0.5)")
        print(f"  {'scene':10s} {'GT':>4s} {'precision':>9s} {'recall':>7s} {'AP@0.5':>7s}")
        for video, s in stats.items():
            sc, tp = np.array(s["scores"]), np.array(s["tp"], bool)
            on = sc >= conf
            prec = tp[on].mean() if on.any() else float("nan")
            print(f"  {video:10s} {s['gt']:4d} {prec:9.3f} {tp[on].sum() / max(s['gt'], 1):7.3f} "
                  f"{average_precision(sc, tp, s['gt']):7.3f}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["help"]
    commands = {"prelabel": prelabel, "sheets": sheets, "review": review, "eval": evaluate}
    if cmd not in commands:
        sys.exit(__doc__)
    commands[cmd](*args)
