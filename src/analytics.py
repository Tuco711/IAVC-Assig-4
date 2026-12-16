"""Phase 4: gate events and vehicle journeys.

usage: python src/analytics.py videos/video_002.mp4 configs/video_002.json

Reads tracks.csv (written by track.py) and writes to out/<video>/:
  events.csv    one row per gate crossing: entry (queue -> ring) or exit (ring -> exit lane).
                Per-gate counts come from here, so a broken track does not change them.
  journeys.csv  one row per track: status, entry/exit gate, times. OD pairs and travel times
                come from the `complete` rows.

Status of a track:
  complete   queue -> ring -> exit lane
  bypass     queue -> exit lane without entering the ring (slip lane); no travel time
  no_entry   seen in the ring or leaving, but never seen entering
  no_exit    seen queueing or entering, but never seen leaving
  parked     never moved more than its own length
  ambiguous  more than one entry or exit under the same ID
Tracks that touch no zone are not reported.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import detect  # noqa: E402
import track  # noqa: E402

ROOT = Path(__file__).parents[1]
MIN_RUN_S = 0.25    # a zone must be occupied this long to count (hysteresis)
EXIT_BRUSH_S = 1.0  # a shorter stay in an exit lane followed by the ring again is an outer-lane brush
BORDER_PX = 110


def zone_at(cfg, x, y):
    """('ring', None), ('queue', gate), ('exit', gate) or None, for a point in reference pixels."""
    def inside(poly):
        return cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(x), float(y)), False) >= 0

    if inside(cfg["ring"]):
        return ("ring", None)
    for name, g in cfg["gates"].items():
        for kind in ("queue", "exit"):
            if inside(g[kind]):
                return (kind, name)
    return None


def zone_runs(t, zones):
    """Confirmed visits [(zone, t_start, t_end)]; t_start is the first frame of the visit."""
    runs = []
    for ti, z in zip(t, zones):
        if z is None:
            continue
        if runs and runs[-1][0] == z:
            runs[-1][2] = ti
        else:
            runs.append([z, ti, ti])
    runs = [r for r in runs if r[2] - r[1] >= MIN_RUN_S]
    kept = []
    for i, r in enumerate(runs):
        brush = (r[0][0] == "exit" and r[2] - r[1] < EXIT_BRUSH_S
                 and i + 1 < len(runs) and runs[i + 1][0][0] == "ring")
        if brush:
            continue
        if kept and kept[-1][0] == r[0]:
            kept[-1][2] = r[2]
        else:
            kept.append(list(r))
    return kept


def analyse_track(g, cfg, shape):
    """(journey dict or None, list of events) for the rows of one track, sorted by time."""
    t, x, y = g.t.to_numpy(), g.cx.to_numpy(), g.cy.to_numpy()
    runs = zone_runs(t, [zone_at(cfg, a, b) for a, b in zip(x, y)])
    if not runs:
        return None, []
    j = {"id": int(g.id.iloc[0]), "status": None, "entry_gate": None, "exit_gate": None,
         "t_first": t[0], "t_last": t[-1], "t_queue_in": np.nan, "queue_from_border": False,
         "t_ring_in": np.nan, "t_ring_out": np.nan, "travel_s": np.nan}
    length = float(np.median(np.maximum(g.w, g.h)))
    if np.hypot(x - x[0], y - y[0]).max() < length:
        return {**j, "status": "parked"}, []

    events, bypass = [], False
    for prev, cur in zip(runs, runs[1:]):
        (a, ga), (b, gb) = prev[0], cur[0]
        if a == "queue" and b in ("ring", "exit"):
            events.append({"id": j["id"], "kind": "entry", "gate": ga, "t": cur[1]})
            bypass |= b == "exit"
        if a in ("ring", "queue") and b == "exit":
            events.append({"id": j["id"], "kind": "exit", "gate": gb, "t": cur[1]})
    entries = [e for e in events if e["kind"] == "entry"]
    exits = [e for e in events if e["kind"] == "exit"]

    queue = next((r for r in runs if r[0][0] == "queue"), None)
    if queue:
        j["entry_gate"], j["t_queue_in"] = queue[0][1], queue[1]
        h, w = shape
        j["queue_from_border"] = bool(min(x[0], y[0], w - x[0], h - y[0]) < BORDER_PX)
    if entries:
        j["entry_gate"] = entries[0]["gate"]
    if exits:
        j["exit_gate"] = exits[-1]["gate"]
    ring = next((r for r in runs if r[0][0] == "ring"), None)
    if ring and entries:
        j["t_ring_in"] = ring[1]
    if ring and exits:
        j["t_ring_out"] = exits[-1]["t"]

    if len(entries) > 1 or len(exits) > 1:
        j["status"] = "ambiguous"
    elif entries and exits:
        j["status"] = "bypass" if bypass else "complete"
        if not bypass:
            j["travel_s"] = j["t_ring_out"] - j["t_ring_in"]
    elif queue:
        j["status"] = "no_exit"
    else:
        j["status"] = "no_entry"
    return j, events


def analyse(tracks, cfg, shape):
    journeys, events = [], []
    for _, g in tracks.sort_values("t").groupby("id"):
        j, e = analyse_track(g, cfg, shape)
        if j:
            journeys.append(j)
            events += e
    jcols = ["id", "status", "entry_gate", "exit_gate", "t_first", "t_last", "t_queue_in",
             "queue_from_border", "t_ring_in", "t_ring_out", "travel_s"]
    return pd.DataFrame(journeys, columns=jcols), pd.DataFrame(events, columns=["id", "kind", "gate", "t"])


def summary(journeys, events, cfg):
    gates = list(cfg["gates"])
    counts = events.groupby(["gate", "kind"]).size().unstack(fill_value=0).reindex(
        index=gates, columns=["entry", "exit"], fill_value=0)
    status = journeys.status.value_counts()
    done = journeys[journeys.status.isin(["complete", "bypass"])]
    od = pd.crosstab(done.entry_gate, done.exit_gate).reindex(index=gates, columns=gates, fill_value=0)
    moving = len(journeys) - int(status.get("parked", 0))
    lines = [f"tracks touching a zone: {len(journeys)}   " + "   ".join(f"{k} {v}" for k, v in status.items()),
             f"complete or bypass: {100 * len(done) / max(moving, 1):.1f}% of moving tracks",
             "", "gate crossings", counts.to_string(), "", "OD matrix (rows: entry, columns: exit)", od.to_string()]
    tt = journeys.travel_s.dropna()
    if len(tt):
        lines += ["", f"travel time in the ring: median {tt.median():.1f} s, mean {tt.mean():.1f} s, n = {len(tt)}"]
    return "\n".join(lines)


if __name__ == "__main__":
    video, cfg_path = sys.argv[1:3]
    cfg = json.loads(Path(cfg_path).read_text())
    if "gates" not in cfg:
        sys.exit(f"{cfg_path} has no gates: journeys are only defined for scenes with gates")
    tracks = pd.read_csv(detect.cache_path(video, cfg.get("detector", "obb")).parent / "tracks.csv")
    cap = cv2.VideoCapture(video)
    shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    journeys, events = analyse(tracks, cfg, shape)
    out = ROOT / "out" / Path(video).stem
    out.mkdir(parents=True, exist_ok=True)
    journeys.to_csv(out / "journeys.csv", index=False, float_format="%.2f")
    events.to_csv(out / "events.csv", index=False, float_format="%.2f")
    print(summary(journeys, events, cfg))
    print(f"\n-> {out}/journeys.csv, {out}/events.csv")
