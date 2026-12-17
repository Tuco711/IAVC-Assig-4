"""Phase 6: annotate ground-truth vehicle journeys by hand.

usage: python src/annotate.py 002              # the held-out window from the config
       python src/annotate.py 002 540 600      # or any window, in seconds

Follow ONE vehicle at a time and mark its events, then press Enter to save it:
  space  play / pause          a d  one frame back / forward      z x  one second back / forward
  q      it joins the entry lane
  s      it stops              g    it starts moving again (repeat s/g for stop-and-go)
  i + 1..4   it enters the ring, at gate number 1..4 (numbers are shown on screen)
  o + 1..4   it leaves the ring, at gate number 1..4
  Enter  save this vehicle     c    clear the current vehicle     u  delete the last saved one
  Esc    quit (saved vehicles are kept in data/gt/video_<id>.csv)
Only the events you mark are evaluated: for counts alone, i and o are enough.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
COLUMNS = ["entry_gate", "exit_gate", "t_queue_in", "t_ring_in", "t_ring_out", "wait_s"]


class Vehicle:
    def __init__(self):
        self.row = dict.fromkeys(COLUMNS)
        self.stop_at = None

    def mark(self, key, t, gate=None):
        if key == "q":
            self.row["t_queue_in"] = round(t, 2)
        elif key == "s":
            self.stop_at = t
            self.row["wait_s"] = self.row["wait_s"] or 0.0
        elif key == "g" and self.stop_at is not None:
            self.row["wait_s"] = round(self.row["wait_s"] + max(t - self.stop_at, 0), 2)
            self.stop_at = None
        elif key == "i":
            self.row["t_ring_in"], self.row["entry_gate"] = round(t, 2), gate
        elif key == "o":
            self.row["t_ring_out"], self.row["exit_gate"] = round(t, 2), gate

    def describe(self):
        parts = [f"{k}={v}" for k, v in self.row.items() if v is not None]
        if self.stop_at is not None:
            parts.append(f"stopped since {self.stop_at:.1f}")
        return "  ".join(parts) or "(nothing marked yet)"


def load_frames(video, t0, t1, width=1440):
    cap = cv2.VideoCapture(str(video))
    ts, jpgs = [], []
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t < t0:
            continue
        if t > t1:
            break
        f = cap.retrieve()[1]
        f = cv2.resize(f, (width, round(f.shape[0] * width / f.shape[1])))
        ts.append(t)
        jpgs.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])[1])
        if len(ts) % 300 == 0:
            print(f"loading... {t - t0:.0f} / {t1 - t0:.0f} s", flush=True)
    return ts, jpgs


def main(vid, t0=None, t1=None):
    cfg = json.loads((ROOT / f"configs/video_{vid}.json").read_text())
    if t0 is None:
        t0, t1 = cfg["heldout_s"]
    gates = list(cfg["gates"])
    path = ROOT / f"data/gt/video_{vid}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(path).to_dict("records") if path.exists() else []
    ts, jpgs = load_frames(ROOT / f"videos/video_{vid}.mp4", float(t0), float(t1))
    if not ts:
        sys.exit("no frames in that window")

    def write():
        pd.DataFrame(saved, columns=COLUMNS).to_csv(path, index=False)

    k, playing, pending, v = 0, False, None, Vehicle()
    win = f"annotate video_{vid}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        img = cv2.imdecode(jpgs[k], cv2.IMREAD_COLOR)
        legend = "   ".join(f"{n + 1}={g}" for n, g in enumerate(gates))
        lines = [f"t = {ts[k]:7.2f} s   gates: {legend}   saved: {len(saved)}",
                 f"vehicle: {v.describe()}",
                 f"gate number for '{pending}'?" if pending else
                 "space play  a/d frame  z/x second  q queue  s stop  g go  i/o+number  Enter save  c clear  u undo  Esc quit"]
        cv2.rectangle(img, (0, 0), (img.shape[1], 96), (0, 0, 0), -1)
        for n, text in enumerate(lines):
            cv2.putText(img, text, (10, 27 + 30 * n), 0, 0.62, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, img)
        key = cv2.waitKey(25 if playing else 50) & 0xFF
        if playing:
            k = min(k + 1, len(ts) - 1)
        if key == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 255:
            continue
        ch = chr(key)
        if pending:
            if ch.isdigit() and 1 <= int(ch) <= len(gates):
                v.mark(pending, ts[k], gates[int(ch) - 1])
            pending = None
        elif ch == " ":
            playing = not playing
        elif ch in "ad":
            k = int(np.clip(k + (1 if ch == "d" else -1), 0, len(ts) - 1))
        elif ch in "zx":
            k = int(np.clip(np.searchsorted(ts, ts[k] + (1 if ch == "x" else -1)), 0, len(ts) - 1))
        elif ch in "io":
            playing, pending = False, ch
        elif ch in "qsg":
            v.mark(ch, ts[k])
        elif ch == "c":
            v = Vehicle()
        elif ch == "u" and saved:
            saved.pop()
            write()
        elif key in (10, 13) and any(x is not None for x in v.row.values()):
            saved.append(v.row)
            write()
            v = Vehicle()
    cv2.destroyAllWindows()
    print(f"{len(saved)} vehicles in {path}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4):
        sys.exit(__doc__)
    main(*sys.argv[1:])
