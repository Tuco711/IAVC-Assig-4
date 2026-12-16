"""Phase 0 video audit: decoded size, timing and camera drift w.r.t. the first usable
frame (start_s: skips black frames and title cards).

usage: python src/audit.py videos/*.mp4 videos/*.mkv > report/video_audit.csv
       python src/audit.py --selfcheck
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

MIN_BRIGHTNESS = 20  # title cards measure ~6, the night video ~37
# footage behind a title overlay: brightness alone can't tell, checked by eye
TITLE_UNTIL_S = {"video_002.mp4": 8.0, "video_003.mp4": 8.0}
WORK_W = 960  # drift is estimated on a downscaled grey frame, reported in original px
orb = cv2.ORB_create(4000)


def features(frame):
    s = min(1.0, WORK_W / frame.shape[1])
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s)
    kp, des = orb.detectAndCompute(g, None)
    return kp, des, s, g.shape


def drift_px(ref, cur):
    """Max displacement (original px) of a grid over the central 80% of the frame.
    None if no reliable homography (dark frame, scene cut...)."""
    (kp0, d0, s, (h, w)), (kp1, d1, _, _) = ref, cur
    if d0 is None or d1 is None:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(m) < 30:
        return None
    a = np.float32([kp0[x.queryIdx].pt for x in m])
    b = np.float32([kp1[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 25:
        return None
    grid = np.float32([(x, y) for x in np.linspace(.1 * w, .9 * w, 5)
                       for y in np.linspace(.1 * h, .9 * h, 5)])
    moved = cv2.perspectiveTransform(grid[None], H)[0]
    worst = float(np.linalg.norm(moved - grid, axis=1).max())
    if worst > 0.25 * max(h, w):  # degenerate fit (e.g. fade to the end card)
        return None
    return worst / s


def audit(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    header_s = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps else 0
    step = max(1.0, header_s / 30)  # ~30 drift samples per video
    n, t, ts, ref, next_t, drifts, failed, size = 0, 0.0, [], None, 0.0, [], 0, ""
    start, t_min = "", TITLE_UNTIL_S.get(path.name, 0.0)
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ts.append(t)
        n += 1
        if t >= next_t:
            ok, frame = cap.retrieve()
            if ok and ref is None:
                if t < t_min or frame.mean() < MIN_BRIGHTNESS:
                    next_t = t + 0.5
                    continue
                ref, size = features(frame), f"{frame.shape[1]}x{frame.shape[0]}"
                start = round(t, 2)
            elif ok and frame.mean() >= MIN_BRIGHTNESS:  # skip end cards
                d = drift_px(ref, features(frame))
                if d is None:
                    failed += 1
                else:
                    drifts.append(d)
            next_t = t + step
    cap.release()
    dt = np.diff(ts) * 1000 if n > 1 else np.zeros(1)
    return {
        "video": path.name, "size": size, "frames": n, "start_s": start,
        "duration_s": round(t, 2), "header_s": round(header_s, 2),
        "fps": round((n - 1) / (t - ts[0]), 3) if n > 1 and t > ts[0] else 0,
        "dt_p01_ms": round(float(np.percentile(dt, 1)), 1),
        "dt_p99_ms": round(float(np.percentile(dt, 99)), 1),
        "non_monotonic": int((dt <= 0).sum()),
        "drift_median_px": round(float(np.median(drifts)), 1) if drifts else "",
        "drift_max_px": round(max(drifts), 1) if drifts else "",
        "drift_failed": f"{failed}/{failed + len(drifts)}",
    }


def selfcheck():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (720, 960, 3), dtype=np.uint8), (5, 5), 0)
    for dx in (0, 12):
        moved = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, 0]]), (960, 720))
        d = drift_px(features(img), features(moved))
        assert d is not None and abs(d - dx) < 1.5, (dx, d)
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selfcheck"]:
        selfcheck()
    else:
        out = None
        for p in map(Path, sys.argv[1:]):
            print(f"auditing {p.name}", file=sys.stderr, flush=True)
            row = audit(p)
            if out is None:
                out = csv.DictWriter(sys.stdout, row.keys())
                out.writeheader()
            out.writerow(row)
            sys.stdout.flush()
