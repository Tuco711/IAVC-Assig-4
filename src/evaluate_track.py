"""Phase 3: tracking evaluation.

usage: python src/evaluate_track.py ablate [002 120 240]   # fragmentation + jumps on a window of a video
       python src/evaluate_track.py static 002             # candidates for "ignore" zones (static objects)
       python src/evaluate_track.py visdrone <dataset dir> # CLEAR-MOT + IDF1 on VisDrone-MOT val

`ablate` needs the detection cache of video_002 and no annotation: in a fixed top-down view a
vehicle can only appear or disappear where the road leaves the image, so every track that starts
or ends away from the image border is a broken identity (or a false track).

`visdrone` expects the official layout: <dir>/sequences/<seq>/*.jpg and <dir>/annotations/<seq>.txt
with rows frame,id,left,top,width,height,score,category,truncation,occlusion.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import detect  # noqa: E402
import scene  # noqa: E402
import track  # noqa: E402

ROOT = Path(__file__).parents[1]
BORDER = 110  # px: closer than this to the image border, appearing or disappearing is legitimate


def fragmentation(df, t0, t1, shape=(1080, 1920), min_frames=5, edge_s=0.5):
    """Counts over tracks with at least `min_frames` boxes. Tracks cut by the start or the end of
    the time window are not blamed for that end."""
    h, w = shape
    g = df.sort_values("frame").groupby("id")
    s = g.agg(n=("frame", "size"), t0=("t", "first"), t1=("t", "last"),
              x0=("cx", "first"), y0=("cy", "first"), x1=("cx", "last"), y1=("cy", "last"))
    s = s[s.n >= min_frames]

    def inside(x, y):
        return (x > BORDER) & (x < w - BORDER) & (y > BORDER) & (y < h - BORDER)

    born = inside(s.x0, s.y0) & (s.t0 > t0 + edge_s)
    died = inside(s.x1, s.y1) & (s.t1 < t1 - edge_s)
    return {"tracks": len(s), "born_inside": int(born.sum()), "died_inside": int(died.sum()),
            "clean_%": round(100 * float((~born & ~died).mean()), 1) if len(s) else 0.0}


ULTRA = {"rotated": False, "buffer_s": 1.0, "match_thresh": 0.8, "fuse_score": True}
BASE = {**ULTRA, "buffer_s": 2.0, "match_thresh": 0.9}
def jumps(df, k=3, ratio=0.6):
    """Tracks that move more than `ratio` of their own length within k frames: the signature of an
    ID jumping to a neighbouring vehicle (at 30 fps this is far faster than traffic moves)."""
    bad = 0
    for _, g in df.sort_values("frame").groupby("id"):
        if len(g) <= k:
            continue
        f, x, y = g.frame.to_numpy(), g.cx.to_numpy(), g.cy.to_numpy()
        size = np.maximum(g.w, g.h).to_numpy()[k:]
        step = np.hypot(x[k:] - x[:-k], y[k:] - y[:-k])
        bad += bool(((f[k:] - f[:-k] == k) & (step > ratio * size)).any())
    return bad


def static(vid):
    """Detections that persist at the same place over the whole video with a constant size."""
    video = ROOT / f"videos/video_{vid}.mp4"
    cfg = json.loads((ROOT / f"configs/video_{vid}.json").read_text())
    ts, dets = detect.load(detect.cache_path(video, cfg["detector"]), detect.settings(cfg))
    stab, roi = scene.Stabilizer(video), np.array(cfg["roi"], np.float32)
    cells, sampled = {}, len(ts[::5])
    for t, d in zip(ts[::5], dets[::5]):
        if not len(d):
            continue
        for (x, y), b in zip(scene.to_ref(stab.at(t), d[:, :2]), d):
            if b[5] < 0.1 or cv2.pointPolygonTest(roi, (float(x), float(y)), False) < 0:
                continue
            cells.setdefault((int(x // 12), int(y // 12)), []).append(b[2:4])
    # a static object is detected in a large share of the frames with an almost constant box size;
    # a busy lane also fires often, but with a different vehicle (and size) each time
    found = [(len(v) / sampled, i, j, np.array(v)) for (i, j), v in cells.items()]
    found = sorted((f for f in found if f[0] >= 0.10 and f[3].std(0).max() <= 6), key=lambda f: -f[0])
    print(f"video_{vid}: " + ("static candidates" if found else "no static candidates"))
    for share, i, j, wh in found:
        print(f"  around ({i * 12 + 6},{j * 12 + 6})  in {100 * share:5.1f}% of frames  "
              f"size {np.median(wh[:, 0]):.0f}x{np.median(wh[:, 1]):.0f} +- {wh.std(0).max():.0f}")



VARIANTS = [
    ("ByteTrack, ultralytics defaults", {**ULTRA, "dedup_iou": None}),
    ("+ class-agnostic NMS", ULTRA),
    ("+ buffer 2 s, match 0.9", BASE),
    ("+ rotated IoU", {**BASE, "rotated": True}),
    ("+ no score fusion  (selected)", {}),
    ("  selected, buffer 4 s", {"buffer_s": 4.0}),
    ("  selected, no stabilisation", {"_raw": True}),
    ("BoT-SORT (GMC)", {**BASE, "tracker": "botsort"}),
    ("BoT-SORT + ReID", {**BASE, "tracker": "botsort-reid"}),
]


def ablate(vid="002", t0=120.0, t1=240.0):
    t0, t1 = float(t0), float(t1)
    video = ROOT / f"videos/video_{vid}.mp4"
    cfg = json.loads((ROOT / f"configs/video_{vid}.json").read_text())
    assert t1 <= cfg["heldout_s"][0], "do not tune on the held-out window"
    ts, dets = detect.load(detect.cache_path(video, cfg["detector"]), detect.settings(cfg))
    sel = (ts >= t0) & (ts <= t1)
    ts, dets = ts[sel], [d for d, k in zip(dets, sel) if k]
    stab, fps = scene.Stabilizer(video), track.video_fps(video)
    print(f"video_{vid}, {t0:.0f}-{t1:.0f} s, {len(ts)} frames")
    print(f"{'variant':42s} {'tracks':>6s} {'born in':>7s} {'died in':>7s} {'clean %':>7s} {'gaps>1s':>6s} {'jumps':>5s} {'time s':>6s}")
    for name, params in VARIANTS:
        params = dict(params)
        raw = params.pop("_raw", False)
        native = params.get("tracker", "bytetrack") != "bytetrack"
        start = time.time()
        df = track.run(ts, dets, fps, params, None if raw else stab, cfg["roi"],
                       track.frames_between(video, ts) if native else None, cfg.get("ignore"))
        r = fragmentation(df, t0, t1)
        gaps = int((df.groupby("id")["t"].diff() > 1.0).sum())
        print(f"{name:42s} {r['tracks']:6d} {r['born_inside']:7d} {r['died_inside']:7d} "
              f"{r['clean_%']:7.1f} {gaps:6d} {jumps(df):5d} {time.time() - start:6.0f}", flush=True)


VEHICLES = [4, 5, 6, 9]  # VisDrone categories: car, van, truck, bus


def read_visdrone(path):
    a = pd.read_csv(path, header=None, usecols=range(10),
                    names=["frame", "id", "x", "y", "w", "h", "score", "cat", "trunc", "occ"])
    return a[a.cat.isin(VEHICLES) & (a.score != 0)], a[a.cat == 0]


def clear_mot(gt, ignored, pred):
    """motmetrics accumulator for one sequence. gt/pred: frame,id,x,y,w,h (top-left boxes).
    Predictions centred in an ignored region are dropped."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=False)
    for f in sorted(set(gt.frame) | set(pred.frame)):
        g, p, ig = gt[gt.frame == f], pred[pred.frame == f], ignored[ignored.frame == f]
        for r in ig.itertuples():
            cx, cy = p.x + p.w / 2, p.y + p.h / 2
            p = p[~((cx > r.x) & (cx < r.x + r.w) & (cy > r.y) & (cy < r.y + r.h))]
        a, b = g[["x", "y", "w", "h"]].to_numpy(float), p[["x", "y", "w", "h"]].to_numpy(float)
        lt = np.maximum(a[:, None, :2], b[None, :, :2])
        rb = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
        inter = np.clip(rb - lt, 0, None).prod(2)
        iou = inter / np.maximum(a[:, None, 2:].prod(2) + b[None, :, 2:].prod(2) - inter, 1e-9)
        acc.update(g.id.tolist(), p.id.tolist(), np.where(iou >= 0.5, 1 - iou, np.nan), frameid=f)
    return acc


def visdrone(root):
    import motmetrics as mm

    root = Path(root)
    seqs = sorted(p.stem for p in (root / "annotations").glob("*.txt"))
    if not seqs:
        sys.exit(f"no annotations/*.txt under {root}")
    # oblique footage: the COCO model is the appropriate detector here; all trackers get the same boxes
    model = detect.load_model("coco")
    trackers = {"ByteTrack": {}, "BoT-SORT": {"tracker": "botsort"}, "BoT-SORT + ReID": {"tracker": "botsort-reid"}}
    accs = {k: [] for k in trackers}
    for seq in seqs:
        imgs = sorted((root / "sequences" / seq).glob("*.jpg"))
        dets = [detect.predict(model, "coco", cv2.imread(str(p)), 1280) for p in imgs]
        ts = np.arange(1, len(imgs) + 1)
        gt, ignored = read_visdrone(root / "annotations" / f"{seq}.txt")
        for name, params in trackers.items():
            df = track.run(ts, dets, 30, params, None, None, ((t, cv2.imread(str(p))) for t, p in zip(ts, imgs)))
            pred = pd.DataFrame({"frame": df.t.astype(int), "id": df.id, "x": df.cx - df.w / 2,
                                 "y": df.cy - df.h / 2, "w": df.w, "h": df.h})
            accs[name].append(clear_mot(gt, ignored, pred))
        print(f"{seq}: {len(imgs)} frames done", flush=True)
    mh = mm.metrics.create()
    cols = ["mota", "motp", "idf1", "num_false_positives", "num_misses", "num_switches",
            "num_fragmentations", "mostly_tracked", "mostly_lost"]
    for name, a in accs.items():
        s = mh.compute_many(a, names=seqs, metrics=cols, generate_overall=True)
        print(f"\n== {name}\n{s.to_string()}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["help"]
    if cmd == "ablate":
        ablate(*args)
    elif cmd == "static" and args:
        static(args[0])
    elif cmd == "visdrone" and args:
        visdrone(args[0])
    else:
        sys.exit(__doc__)
