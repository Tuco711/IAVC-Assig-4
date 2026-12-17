"""Phases 4 and 5: gate events, vehicle journeys and traffic statistics.

usage: python src/analytics.py videos/video_002.mp4 configs/video_002.json

Reads tracks.csv (written by track.py) and writes to out/<video>/:
  events.csv    one row per gate crossing: entry (queue -> ring) or exit (ring -> exit lane).
                Per-gate counts come from here, so a broken track does not change them.
  journeys.csv  one row per track: status, entry/exit gate, times, waiting time. OD pairs and
                travel times come from the `complete` rows.
  od_matrix.csv, od_matrix.png   origin-destination counts, as a table and drawn on the scene
  stats.json    per-gate counts and waiting times

Waiting time: time during which the vehicle moves slower than STOP_SPEED (in vehicle lengths per
second, so it does not depend on altitude) between joining the queue lane and entering the ring.
`wait_kind` says whether it can be averaged:
  observed   seen arriving at the image border, moving, then entering the ring
  truncated  already stopped when it appeared at the border: the wait is a lower bound
  excluded   the track was born in the middle of the queue lane (broken ID or start of video)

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
import scene  # noqa: E402

ROOT = Path(__file__).parents[1]
MIN_RUN_S = 0.25    # a zone must be occupied this long to count (hysteresis)
EXIT_BRUSH_S = 1.0  # a shorter stay in an exit lane followed by the ring again is an outer-lane brush
BORDER_PX = 110
STOP_SPEED = 0.3    # vehicle lengths per second; about 5 km/h for a 4.5 m car
SPEED_WINDOW_S = 0.5
NO_STOP_S = 1.0     # a wait shorter than this counts as "did not have to stop"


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


def speed(t, x, y, length):
    """Speed in vehicle lengths per second, over a centred window (box centres jitter)."""
    lo = np.searchsorted(t, t - SPEED_WINDOW_S / 2)
    hi = np.minimum(np.searchsorted(t, t + SPEED_WINDOW_S / 2), len(t) - 1)
    dt = np.maximum(t[hi] - t[lo], 1e-6)
    return np.hypot(x[hi] - x[lo], y[hi] - y[lo]) / dt / length


def waiting(t, x, y, length, t_queue_in, t_ring_in, from_border, stop_speed):
    """(seconds spent stopped before entering the ring, wait_kind)."""
    stopped = speed(t, x, y, length) < stop_speed
    sel = (t >= t_queue_in) & (t < t_ring_in)
    dt = np.diff(t, append=t[-1])
    wait = float(dt[sel & stopped].sum())
    if not from_border:
        return wait, "excluded"
    return wait, "truncated" if stopped[t < t[0] + SPEED_WINDOW_S].mean() > 0.5 else "observed"


def analyse_track(g, cfg, shape, stop_speed):
    """(journey dict or None, list of events) for the rows of one track, sorted by time."""
    t, x, y = g.t.to_numpy(), g.cx.to_numpy(), g.cy.to_numpy()
    runs = zone_runs(t, [zone_at(cfg, a, b) for a, b in zip(x, y)])
    if not runs:
        return None, []
    j = {"id": int(g.id.iloc[0]), "status": None, "entry_gate": None, "exit_gate": None,
         "t_first": t[0], "t_last": t[-1], "t_queue_in": np.nan, "queue_from_border": False,
         "t_ring_in": np.nan, "t_ring_out": np.nan, "travel_s": np.nan, "wait_s": np.nan, "wait_kind": None}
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

    single = len(entries) == 1 and len(exits) <= 1 and not bypass
    if single and not np.isnan(j["t_ring_in"]) and not np.isnan(j["t_queue_in"]):
        j["wait_s"], j["wait_kind"] = waiting(t, x, y, length, j["t_queue_in"], j["t_ring_in"],
                                              j["queue_from_border"], stop_speed)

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


def analyse(tracks, cfg, shape, stop_speed=STOP_SPEED):
    journeys, events = [], []
    for _, g in tracks.sort_values("t").groupby("id"):
        j, e = analyse_track(g, cfg, shape, stop_speed)
        if j:
            journeys.append(j)
            events += e
    jcols = ["id", "status", "entry_gate", "exit_gate", "t_first", "t_last", "t_queue_in",
             "queue_from_border", "t_ring_in", "t_ring_out", "travel_s", "wait_s", "wait_kind"]
    return pd.DataFrame(journeys, columns=jcols), pd.DataFrame(events, columns=["id", "kind", "gate", "t"])


def od_matrix(journeys, cfg):
    gates = list(cfg["gates"])
    done = journeys[journeys.status.isin(["complete", "bypass"])]
    return pd.crosstab(done.entry_gate, done.exit_gate).reindex(index=gates, columns=gates, fill_value=0)


def stats(journeys, events, cfg):
    """Per-gate counts and waiting times, ready for stats.json."""
    out = {}
    for g in cfg["gates"]:
        e = events[events.gate == g]
        w = journeys[(journeys.entry_gate == g) & journeys.wait_kind.notna()]
        obs = w[w.wait_kind == "observed"].wait_s
        both = w[w.wait_kind != "excluded"].wait_s

        def r(v):
            return None if pd.isna(v) else round(float(v), 2)

        out[g] = {"entries": int((e.kind == "entry").sum()), "exits": int((e.kind == "exit").sum()),
                  "wait": {"n": len(obs), "mean_s": r(obs.mean()), "median_s": r(obs.median()),
                           "p90_s": r(obs.quantile(.9)), "max_s": r(obs.max()),
                           "no_stop_pct": r(100 * (obs < NO_STOP_S).mean()) if len(obs) else None,
                           "n_truncated": int((w.wait_kind == "truncated").sum()),
                           "mean_with_truncated_s": r(both.mean())}}
    return out


def draw_od(video, cfg, od, out):
    """OD matrix drawn on the central island of the reference frame, as in the assignment figure."""
    img = next(scene.frames_at(video, [cfg["ref_t"]]))[1]
    gates, n = list(od.index), len(od) + 1
    ring_r = np.linalg.norm(np.array(cfg["ring"]) - cfg["center"], axis=1).mean()
    cell = int(1.05 * ring_r / n)
    x0, y0 = (int(c - n * cell / 2) for c in cfg["center"])
    over = img.copy()
    cv2.rectangle(over, (x0 - 8, y0 - 8), (x0 + n * cell + 8, y0 + n * cell + 8), (0, 0, 0), -1)
    img = cv2.addWeighted(over, 0.72, img, 0.28, 0)

    def text(s, col, row, color):
        scale = cell / 75 * (0.75 if len(s) > 2 else 1)
        (tw, th), _ = cv2.getTextSize(s, 0, scale, 2)
        org = (x0 + col * cell + (cell - tw) // 2, y0 + row * cell + (cell + th) // 2)
        cv2.putText(img, s, org, 0, scale, color, 2, cv2.LINE_AA)

    green = (90, 230, 120)
    for i, g in enumerate(gates):
        text(g, i + 1, 0, (255, 255, 255))
        text(g, 0, i + 1, (255, 255, 255))
        for k, h in enumerate(gates):
            p = (x0 + (k + 1) * cell, y0 + (i + 1) * cell)
            cv2.rectangle(img, p, (p[0] + cell, p[1] + cell), green, 2)
            text(str(od.loc[g, h]), k + 1, i + 1, green)
    for name, g in cfg["gates"].items():
        c = np.mean(g["queue"] + g["exit"], axis=0).astype(int)
        cv2.putText(img, name, tuple(c), 0, 2, (0, 0, 0), 9, cv2.LINE_AA)
        cv2.putText(img, name, tuple(c), 0, 2, (0, 255, 255), 4, cv2.LINE_AA)
    cv2.imwrite(str(out), img)


def summary(journeys, events, cfg):
    gates = list(cfg["gates"])
    counts = events.groupby(["gate", "kind"]).size().unstack(fill_value=0).reindex(
        index=gates, columns=["entry", "exit"], fill_value=0)
    status = journeys.status.value_counts()
    done = journeys[journeys.status.isin(["complete", "bypass"])]
    od = od_matrix(journeys, cfg)
    moving = len(journeys) - int(status.get("parked", 0))
    lines = [f"tracks touching a zone: {len(journeys)}   " + "   ".join(f"{k} {v}" for k, v in status.items()),
             f"complete or bypass: {100 * len(done) / max(moving, 1):.1f}% of moving tracks",
             "", "gate crossings", counts.to_string(), "", "OD matrix (rows: entry, columns: exit)", od.to_string()]
    tt = journeys.travel_s.dropna()
    if len(tt):
        lines += ["", f"travel time in the ring: median {tt.median():.1f} s, mean {tt.mean():.1f} s, n = {len(tt)}"]
    lines += ["", "waiting time to enter (s)"]
    table = pd.DataFrame({g: v["wait"] for g, v in stats(journeys, events, cfg).items()}).T
    lines.append(table.to_string())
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
    od = od_matrix(journeys, cfg)
    od.to_csv(out / "od_matrix.csv")
    draw_od(video, cfg, od, out / "od_matrix.png")
    (out / "stats.json").write_text(json.dumps(stats(journeys, events, cfg), indent=1))
    events.to_csv(out / "events.csv", index=False, float_format="%.2f")
    print(summary(journeys, events, cfg))
    print(f"\n-> {out}/")
