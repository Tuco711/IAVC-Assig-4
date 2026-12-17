#!/usr/bin/env python3
"""Run the whole system on one video: detection, tracking, traffic analytics and a demo video.

usage: python run.py videos/video_002.mp4                  # demo of the first 30 s
       python run.py videos/video_002.mp4 --clip 120 180   # demo of 120-180 s
       python run.py videos/video_002.mp4 --no-video       # analytics only

The scene config defaults to configs/<video name>.json. Stabilisation and detections are cached in
~/.cache/miniproj/, so only the first run on a video is slow. Results go to out/.
Scenes without gates in their config get detection and tracking only.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

import analytics  # noqa: E402
import detect  # noqa: E402
import scene  # noqa: E402
import track  # noqa: E402
import viz  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--clip", type=float, nargs=2, metavar=("T0", "T1"), help="seconds shown in the demo video")
    ap.add_argument("--no-video", action="store_true", help="skip the demo video")
    args = ap.parse_args()

    video = args.video
    cfg_path = args.config or ROOT / "configs" / f"{video.stem}.json"
    if not video.exists():
        sys.exit(f"video not found: {video}")
    if not cfg_path.exists():
        sys.exit(f"scene config not found: {cfg_path}\nCreate one first (see the files in configs/).")
    cfg = json.loads(cfg_path.read_text())
    out = ROOT / "out" / video.stem
    out.mkdir(parents=True, exist_ok=True)

    print("[1/4] camera stabilisation", flush=True)
    if scene.cache_path(video).exists():
        print("      cached")
    else:
        scene.stabilize(video, cfg)
    stab = scene.Stabilizer(video)

    print("[2/4] vehicle detection", flush=True)
    key = cfg.get("detector", "obb")
    cache = detect.cache_path(video, key)
    try:
        ts, dets = detect.load(cache, detect.settings(cfg))
        print("      cached")
    except (FileNotFoundError, ValueError):
        ts, dets = detect.run(video, cfg)
        detect.save(cache, ts, dets, detect.settings(cfg))

    print("[3/4] tracking", flush=True)
    params = {**track.DEFAULTS, **cfg.get("tracking", {})}
    frames = track.frames_between(video, ts) if params["tracker"] != "bytetrack" else None
    tracks = track.run(ts, dets, track.video_fps(video), params, stab, cfg.get("roi"), frames, cfg.get("ignore"))
    tracks.to_csv(cache.parent / "tracks.csv", index=False, float_format="%.2f")
    print(f"      {tracks['id'].nunique()} tracks over {len(ts)} frames")

    print("[4/4] traffic analytics", flush=True)
    decorate = None
    if "gates" in cfg:
        cap = cv2.VideoCapture(str(video))
        shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        journeys, events = analytics.analyse(tracks, cfg, shape)
        journeys.to_csv(out / "journeys.csv", index=False, float_format="%.2f")
        events.to_csv(out / "events.csv", index=False, float_format="%.2f")
        od = analytics.od_matrix(journeys, cfg)
        od.to_csv(out / "od_matrix.csv")
        analytics.draw_od(video, cfg, od, out / "od_matrix.png")
        (out / "stats.json").write_text(json.dumps(analytics.stats(journeys, events, cfg), indent=1))
        print(analytics.summary(journeys, events, cfg))
        decorate = viz.decorator(cfg, journeys, events)
    else:
        print("      this scene has no gates: detection and tracking only")

    if not args.no_video:
        t0, t1 = args.clip or (cfg["start_s"], min(cfg["start_s"] + 30, cfg["end_s"]))
        demo = ROOT / "out" / f"demo_{video.stem}.mp4"
        print(f"rendering demo video, {t0:.0f}-{t1:.0f} s", flush=True)
        track.render(video, tracks, stab, t0, t1, demo, decorate=decorate)


if __name__ == "__main__":
    main()
