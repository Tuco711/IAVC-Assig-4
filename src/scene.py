"""Phase 1: scene configuration and camera stabilisation.

All zones in configs/<video>.json are in pixels of the reference frame (the frame at ref_t).

usage: python src/scene.py stabilize videos/video_002.mp4 configs/video_002.json
       python src/scene.py validate  videos/video_002.mp4 configs/video_002.json
       python src/scene.py overlay   videos/video_002.mp4 configs/video_002.json out.png 10 360 700
       python src/scene.py edit      videos/video_002.mp4 configs/video_002.json
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

EVERY = 5  # estimate one homography every N frames; drone drift is slow
WORK_W = 960  # features are extracted on a downscaled grey frame
# SIFT, not the ORB used for the Phase 0 audit: on video_002 ORB is off by up to ~35 px once
# the sun comes out (long shadows), SIFT stays within ~1 px.
sift = cv2.SIFT_create(6000)


def features(frame):
    s = min(1.0, WORK_W / frame.shape[1])
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s)
    kp, des = sift.detectAndCompute(g, None)
    return kp, des, s, g.shape


def homography_to_ref(ref, cur):
    """3x3 matrix mapping full-resolution pixels of `cur` to pixels of `ref`, or None.
    `ref` and `cur` are outputs of features()."""
    (kp0, d0, s, (h, w)), (kp1, d1, _, _) = ref, cur
    if d0 is None or d1 is None or min(len(d0), len(d1)) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d0, k=2)
    m = [a for a, b in pairs if a.distance < 0.75 * b.distance]  # Lowe's ratio test
    if len(m) < 30:
        return None
    src = np.float32([kp1[x.queryIdx].pt for x in m]) / s
    dst = np.float32([kp0[x.trainIdx].pt for x in m]) / s
    H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0)
    if H is None or inl.sum() < 60:
        return None
    grid = np.float32([(x, y) for x in (.1 * w / s, .9 * w / s) for y in (.1 * h / s, .9 * h / s)])
    if np.abs(to_ref(H, grid) - grid).max() > 0.25 * max(h, w) / s:  # degenerate fit
        return None
    return H


def to_ref(H, points):
    pts = np.asarray(points, np.float64).reshape(1, -1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64))[0]


def cache_path(video):
    return Path.home() / ".cache/miniproj" / Path(video).stem / "homography.npz"


def stabilize(video, cfg):
    """Homography frame -> reference every EVERY frames. Matches directly against the
    reference; only when that fails, chains through the last frame that worked."""
    cap = cv2.VideoCapture(str(video))
    ref, last, ts, Hs, chained, held, n = None, None, [], [], 0, 0, -1
    pending = []  # frames between start_s and ref_t, solved once the reference is known
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t < cfg["start_s"]:
            continue
        if t > cfg["end_s"]:
            break
        n += 1
        is_ref = ref is None and t >= cfg["ref_t"]
        if n % EVERY and not is_ref:
            continue
        f = features(cap.retrieve()[1])
        if ref is None:
            if not is_ref:
                pending.append((t, f))
                continue
            ref, last = f, (f, np.eye(3))
            for pt, pf in pending:
                H = homography_to_ref(ref, pf)
                ts.append(pt)
                Hs.append(np.eye(3) if H is None else H)
                held += H is None
            ts.append(t)
            Hs.append(np.eye(3))
            continue
        H = homography_to_ref(ref, f)
        if H is None:
            step = homography_to_ref(last[0], f)
            if step is None:
                H, held = last[1], held + 1
            else:
                H, chained = last[1] @ step, chained + 1
        else:
            last = (f, H)
        ts.append(t)
        Hs.append(H)
    if ref is None:
        sys.exit(f"no frame at ref_t={cfg['ref_t']} in {video}")
    out = cache_path(video)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t=np.array(ts), H=np.array(Hs))
    print(f"{len(ts)} homographies: {len(ts) - chained - held} direct, {chained} chained, "
          f"{held} held (no estimate) -> {out}")


class Stabilizer:
    def __init__(self, video):
        z = np.load(cache_path(video))
        self.t, self.H = z["t"], z["H"]

    def at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        return self.H[i if self.t[i] - t < t - self.t[i - 1] else i - 1]


def gate_at(cfg, point):
    """Name of the gate whose angular sector contains `point` (reference pixels).
    Angles in degrees, image convention: 0 = right, 90 = down (so clockwise on screen)."""
    cx, cy = cfg["center"]
    a = math.degrees(math.atan2(point[1] - cy, point[0] - cx)) % 360
    # sectors are contiguous, so the start angles alone decide (no gaps from float rounding)
    starts = sorted((g["sector_deg"][0], name) for name, g in cfg["gates"].items())
    return next((name for lo, name in reversed(starts) if lo <= a), starts[-1][1])


PALETTE = [(80, 80, 255), (40, 200, 255), (255, 140, 40), (230, 70, 230),
           (80, 220, 80), (220, 220, 40), (150, 90, 255), (40, 140, 255)]  # BGR, one per gate


def draw(frame, cfg, H_to_ref=None):
    """Draw the zones on a raw frame (zones are projected back with the inverse homography)."""
    back = np.eye(3) if H_to_ref is None else np.linalg.inv(H_to_ref)

    def px(pts):
        return np.round(to_ref(back, pts)).astype(np.int32)

    fill = frame.copy()
    for i, g in enumerate(cfg.get("gates", {}).values()):
        color = PALETTE[i % len(PALETTE)]
        cv2.fillPoly(fill, [px(g["queue"])], color)
        cv2.fillPoly(fill, [px(g["exit"])], tuple(int(c * .45) for c in color))
    img = cv2.addWeighted(fill, .38, frame, .62, 0)
    cv2.polylines(img, [px(cfg["roi"])], True, (0, 255, 255), 2)
    if "gates" not in cfg:  # ROI-only scene (detection evaluation)
        return img
    cv2.polylines(img, [px(cfg["ring"])], True, (255, 255, 255), 2)
    cx, cy = cfg["center"]
    ring_r = np.linalg.norm(np.array(cfg["ring"]) - cfg["center"], axis=1).mean()
    for name, g in cfg["gates"].items():
        cv2.polylines(img, [px(g["yield"])], False, (0, 255, 0), 4)
        a = math.radians(g["sector_deg"][0])
        ray = px([(cx + r * math.cos(a), cy + r * math.sin(a)) for r in (.6 * ring_r, 1.25 * ring_r)])
        cv2.line(img, tuple(ray[0]), tuple(ray[1]), (255, 255, 255), 1, cv2.LINE_AA)
        for key, label in (("queue", f"{name} in"), ("exit", f"{name} out")):
            p = px(g[key]).mean(0).astype(int) - (38, -8)
            cv2.putText(img, label, tuple(p), 0, .75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, label, tuple(p), 0, .75, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def track_paths(video, cfg, t0, t1):
    """{track id: [points in reference pixels]} from the detector + ByteTrack on [t0, t1]."""
    import detect
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    ts, dets = detect.run(video, cfg, t0=t0, t1=t1)
    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
    stab, paths = Stabilizer(video), {}
    for t, d in zip(ts, dets):
        for r in tracker.update(Boxes(detect.to_xyxy(d), (1, 1))):
            p = to_ref(stab.at(t), [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)])[0]
            paths.setdefault(int(r[4]), []).append(p)
    return paths


def validate(video, cfg):
    """Checks a gate config against reality: alignment over the whole video, in/out direction
    of every zone and sense of circulation on real tracks. Exits non-zero on a contradiction."""
    def grad(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

    stab = Stabilizer(video)
    times = np.linspace(cfg["start_s"] + 0.5, cfg["end_s"] - 0.5, 15)
    ref_frame = next(frames_at(video, [cfg["ref_t"]]))[1]
    h, w = ref_frame.shape[:2]
    off_road = np.full((h, w), 255, np.uint8)  # landmarks: corners outside the ROI
    cv2.fillPoly(off_road, [np.array(cfg["roi"], np.int32)], 0)
    off_road[:60], off_road[-60:], off_road[:, :60], off_road[:, -60:] = 0, 0, 0, 0
    marks = cv2.goodFeaturesToTrack(cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY), 12, 0.01,
                                    w // 10, mask=off_road)
    marks = [] if marks is None else marks[:, 0].astype(int)
    ref, errs = grad(ref_frame), []
    for t, frame in frames_at(video, list(times)):
        g = grad(cv2.warpPerspective(frame, stab.at(t), (w, h)))
        e = []
        for x, y in marks:
            win = g[y - 50:y + 51, x - 50:x + 51]
            r = cv2.matchTemplate(win, ref[y - 20:y + 21, x - 20:x + 21], cv2.TM_CCOEFF_NORMED)
            _, v, _, loc = cv2.minMaxLoc(r)
            if v > 0.3:
                e.append(math.hypot(loc[0] - 30, loc[1] - 30))
        if len(e) >= 3:
            errs.append(np.median(e))
    if errs:
        print(f"alignment: median {np.median(errs):.1f} px, max {max(errs):.1f} px "
              f"({len(errs)}/{len(times)} frames, {len(marks)} landmarks)")
    else:
        print("alignment: not measurable (no reliable landmarks)")

    t0, t1 = cfg.get("check_s", [cfg["start_s"], min(cfg["end_s"], cfg["start_s"] + 30)])
    paths = track_paths(video, cfg, t0, t1)
    center, ok = np.array(cfg["center"]), True
    min_move = 0.1 * np.linalg.norm(np.array(cfg["ring"]) - center, axis=1).mean()

    def inside(poly, pts):
        poly = np.array(poly, np.float32)
        return [p for p in pts if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) > 0]

    for name, g in cfg["gates"].items():
        for key, sign in (("queue", -1), ("exit", 1)):
            right = wrong = 0
            for pts in paths.values():
                ins = inside(g[key], pts)
                if len(ins) < 10:
                    continue
                d = np.linalg.norm(ins[-1] - center) - np.linalg.norm(ins[0] - center)
                if abs(d) < min_move:
                    continue
                right += d * sign > 0
                wrong += d * sign < 0
            bad = wrong > right
            ok &= not bad
            print(f"{name:3s} {key:5s}: {right:2d} tracks as labelled, {wrong:2d} opposite"
                  + ("   <-- LOOKS SWAPPED" if bad else "   (no evidence)" if right == 0 else ""))
    cw = ccw = 0
    for pts in paths.values():
        ins = inside(cfg["ring"], pts)
        if len(ins) < 10:
            continue
        a = np.unwrap([math.atan2(p[1] - center[1], p[0] - center[0]) for p in ins])
        turn = math.degrees(a[-1] - a[0])
        cw += turn > 20
        ccw += turn < -20
    agree = {"cw": cw, "ccw": ccw}[cfg["circulation"]]
    total = cw + ccw
    print(f"circulation {cfg['circulation']}: {agree}/{total} ring tracks agree")
    if total and agree / total < 0.9:
        ok = False
    sys.exit(0 if ok else "validation found contradictions")


def frames_at(video, times):
    cap = cv2.VideoCapture(str(video))
    todo = sorted(times)
    while todo and cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t >= todo[0]:
            todo.pop(0)
            yield t, cap.retrieve()[1]


def overlay(video, cfg, out, times):
    stab = Stabilizer(video)
    tiles = []
    for t, frame in frames_at(video, times):
        img = draw(frame, cfg, stab.at(t))
        h, w = img.shape[:2]
        if len(times) > 1:
            img = cv2.resize(img, (960, round(960 * h / w)))
        cv2.putText(img, f"t = {t:.0f} s", (12, img.shape[0] - 14), 0, .9, (0, 255, 255), 2)
        tiles.append(img)
    cv2.imwrite(out, np.vstack(tiles))


def editable(cfg):
    """(label, list-of-points) for every shape the editor can change. Lists are live."""
    shapes = [("roi", cfg["roi"])] + ([("ring", cfg["ring"])] if "ring" in cfg else [])
    for name, g in cfg.get("gates", {}).items():
        shapes += [(f"{name} {k}", g[k]) for k in ("queue", "exit", "yield")]
    return shapes


def nearest_vertex(points, x, y):
    return int(np.argmin([(a - x) ** 2 + (b - y) ** 2 for a, b in points]))


def insert_vertex(points, x, y):
    """Insert (x, y) into the closest segment of the closed polygon."""
    p, q = np.array(points, float), np.roll(np.array(points, float), -1, 0)
    d = q - p
    u = np.clip(((np.array([x, y]) - p) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    i = int(np.argmin(np.linalg.norm(p + u[:, None] * d - [x, y], axis=1)))
    points.insert(i + 1, [x, y])


def edit(video, cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    frame = next(frames_at(video, [cfg["ref_t"]]))[1]
    state = {"shape": 0, "drag": None, "mouse": (0, 0)}
    win = "zones"

    def mouse(event, x, y, *_):
        state["mouse"] = (x, y)
        pts = editable(cfg)[state["shape"]][1]
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag"] = nearest_vertex(pts, x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drag"] = None
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"] is not None:
            pts[state["drag"]] = [x, y]

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1440, round(1440 * frame.shape[0] / frame.shape[1]))
    cv2.setMouseCallback(win, mouse)
    status = ""
    while True:
        label, pts = editable(cfg)[state["shape"]]
        img = draw(frame, cfg)
        for x, y in pts:
            cv2.circle(img, (int(x), int(y)), 8, (0, 255, 255), 2)
        help_ = f"[{label}]  n/p shape   drag vertex   a add   d delete   s save   q quit   {status}"
        cv2.rectangle(img, (0, img.shape[0] - 38), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(img, help_, (12, img.shape[0] - 12), 0, .75, (0, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k in (ord("n"), ord("p")):
            state["shape"] = (state["shape"] + (1 if k == ord("n") else -1)) % len(editable(cfg))
            status = ""
        elif k == ord("a"):
            insert_vertex(pts, *state["mouse"])
            status = ""
        elif k == ord("d") and len(pts) > (2 if label.endswith("yield") else 3):
            pts.pop(nearest_vertex(pts, *state["mouse"]))
            status = ""
        elif k == ord("s"):
            Path(cfg_path).write_text(json.dumps(cfg, indent=1))
            status = "saved"
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cmd, video, cfg_path, *rest = sys.argv[1:]
    if cmd == "edit":
        edit(video, cfg_path)
    else:
        cfg = json.loads(Path(cfg_path).read_text())
        if cmd == "stabilize":
            stabilize(video, cfg)
        elif cmd == "validate":
            validate(video, cfg)
        elif cmd == "overlay":
            overlay(video, cfg, rest[0], [float(x) for x in rest[1:]])
        else:
            sys.exit(__doc__)
