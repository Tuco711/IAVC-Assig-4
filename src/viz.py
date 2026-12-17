"""Demo overlay: zones, live counts, waiting times and OD matrix.

Everything shown at time t is computed only from what has happened up to t.
"""
import cv2
import numpy as np
import pandas as pd

import scene


def snapshot(journeys, events, gates, t):
    """(per-gate {gate: (entries, exits, mean wait or None)}, OD matrix) as known at time t."""
    past = events[events.t <= t]
    n = past.groupby(["gate", "kind"]).size()
    seen = journeys[(journeys.wait_kind == "observed") & (journeys.t_ring_in <= t)]
    wait = seen.groupby("entry_gate").wait_s.mean()
    per_gate = {g: (int(n.get((g, "entry"), 0)), int(n.get((g, "exit"), 0)), wait.get(g)) for g in gates}

    exit_t = events[events.kind == "exit"].groupby("id").t.max()
    done = journeys[journeys.status.isin(["complete", "bypass"]) & (journeys.id.map(exit_t) <= t)]
    od = pd.crosstab(done.entry_gate, done.exit_gate).reindex(index=gates, columns=gates, fill_value=0)
    return per_gate, od


def _text(img, s, org, scale, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _darken(img, x0, y0, x1, y1, alpha=0.7):
    roi = img[max(y0, 0):y1, max(x0, 0):x1]
    roi[:] = (roi * (1 - alpha)).astype(np.uint8)


def decorator(cfg, journeys, events):
    """A function (frame, t, H_ref_to_frame) that draws the analytics on the frame in place."""
    gates = list(cfg["gates"])
    ring_r = np.linalg.norm(np.array(cfg["ring"]) - cfg["center"], axis=1).mean()
    green = (90, 230, 120)

    def draw(img, t, back):
        def px(points):
            return np.round(scene.to_ref(back, points)).astype(np.int32)

        u = img.shape[1] / 1920  # text and line sizes were chosen on a full-HD frame
        cv2.polylines(img, [px(cfg["ring"])], True, (255, 255, 255), 1, cv2.LINE_AA)
        for name, g in cfg["gates"].items():
            cv2.polylines(img, [px(g["yield"])], False, (0, 255, 0), 3, cv2.LINE_AA)
            x, y = px(g["queue"] + g["exit"]).mean(0).astype(int)
            _text(img, name, (x, y), 1.6 * u, (0, 0, 0), 8)
            _text(img, name, (x, y), 1.6 * u, (0, 255, 255), 3)

        per_gate, od = snapshot(journeys, events, gates, t)

        # per-gate table, top left
        row, width = int(46 * u), int(560 * u)
        _darken(img, 16, 16, 16 + width, 16 + row * (len(gates) + 2) + 12)
        cols = [34, 150, 270, 390]
        _text(img, f"t = {int(t // 60):02d}:{t % 60:04.1f}", (34, 16 + int(row * .8)), 0.95 * u, (0, 255, 255))
        for c, head in zip(cols, ["gate", "in", "out", "avg wait"]):
            _text(img, head, (int(c * u) + 16, 16 + int(row * 1.8)), 0.75 * u, (170, 170, 170))
        for k, g in enumerate(gates):
            n_in, n_out, wait = per_gate[g]
            y = 16 + int(row * (2.8 + k))
            cells = [g, str(n_in), str(n_out), "-" if wait is None else f"{wait:.1f} s"]
            for c, s in zip(cols, cells):
                _text(img, s, (int(c * u) + 16, y), 0.9 * u, green if c != cols[0] else (255, 255, 255))

        # OD matrix on the central island
        n = len(gates) + 1
        cell = int(1.05 * ring_r / n)
        cx, cy = px([cfg["center"]])[0]
        x0, y0 = cx - n * cell // 2, cy - n * cell // 2
        _darken(img, x0 - 8, y0 - 8, x0 + n * cell + 8, y0 + n * cell + 8, 0.72)

        def put(s, col, r, color):
            scale = cell / 75 * (0.75 if len(s) > 2 else 1)
            (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            _text(img, s, (x0 + col * cell + (cell - tw) // 2, y0 + r * cell + (cell + th) // 2), scale, color)

        for i, g in enumerate(gates):
            put(g, i + 1, 0, (255, 255, 255))
            put(g, 0, i + 1, (255, 255, 255))
            for k, h in enumerate(gates):
                p = (x0 + (k + 1) * cell, y0 + (i + 1) * cell)
                cv2.rectangle(img, p, (p[0] + cell, p[1] + cell), green, 2)
                put(str(od.loc[g, h]), k + 1, i + 1, green)

    return draw
