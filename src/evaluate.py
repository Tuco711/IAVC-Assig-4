"""Phase 6: compare the system with ground truth on a time window.

usage: python src/evaluate.py 002                         # vehicles annotated with annotate.py
       python src/evaluate.py 002 625 675                 # same, on another window (seconds)
       python src/evaluate.py 002 --counts data/gt/x.json # per-gate crossing counts only

Run analytics.py for the video first. Vehicle ground truth is data/gt/video_<id>.csv with columns
entry_gate, exit_gate, t_queue_in, t_ring_in, t_ring_out, wait_s (empty cells = not annotated).
The window is the video's `heldout_s` from its config, or `window_s` in a counts file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).parents[1]
TOL_S = 1.5  # a system entry and an annotated entry closer than this can be the same vehicle


def count_table(truth, events, window, gates):
    """Per-gate entry/exit counts. truth: {"entry": {gate: n}, "exit": {gate: n}}."""
    ev = events[events.t.between(*window)]
    rows = []
    for kind in ("entry", "exit"):
        for g in gates:
            sys_n = int(((ev.kind == kind) & (ev.gate == g)).sum())
            gt_n = int(truth.get(kind, {}).get(g, 0))
            rows.append({"kind": kind, "gate": g, "truth": gt_n, "system": sys_n, "error": sys_n - gt_n})
    return pd.DataFrame(rows)


def match_vehicles(gt, sys_j, tol=TOL_S):
    """One-to-one pairs (gt row index, system row index) by closest ring-entry time."""
    g, s = gt[gt.t_ring_in.notna()], sys_j[sys_j.t_ring_in.notna()]
    if g.empty or s.empty:
        return []
    dt = np.abs(g.t_ring_in.to_numpy()[:, None] - s.t_ring_in.to_numpy()[None])
    same_gate = g.entry_gate.to_numpy()[:, None] == s.entry_gate.to_numpy()[None]
    cost = np.where(dt <= tol, dt + np.where(same_gate, 0, tol), 1e6)
    r, c = linear_sum_assignment(cost)
    return [(g.index[a], s.index[b]) for a, b in zip(r, c) if cost[a, b] < 1e6]


def vehicle_metrics(gt, sys_j, window):
    s = sys_j[sys_j.t_ring_in.between(*window)]
    g = gt[gt.t_ring_in.between(*window)]
    pairs = match_vehicles(g, s)
    gm, sm = gt.loc[[a for a, _ in pairs]].reset_index(), sys_j.loc[[b for _, b in pairs]].reset_index()
    out = {"annotated entries": len(g), "system entries": len(s), "matched": len(pairs),
           "entry recall": len(pairs) / max(len(g), 1), "entry precision": len(pairs) / max(len(s), 1)}
    if len(pairs):
        out["entry gate accuracy"] = float((gm.entry_gate == sm.entry_gate).mean())
        ex = gm.exit_gate.notna() & sm.exit_gate.notna()
        out["exit gate accuracy"] = float((gm.exit_gate[ex] == sm.exit_gate[ex]).mean()) if ex.any() else None
        out["complete journeys"] = float(sm.status.eq("complete").mean())
        travel = (sm.travel_s - (gm.t_ring_out - gm.t_ring_in)).dropna().abs()
        out["travel time MAE (s)"], out["travel time n"] = (float(travel.mean()) if len(travel) else None), len(travel)
        obs = sm.wait_kind.eq("observed") & gm.wait_s.notna()
        wait = (sm.wait_s[obs] - gm.wait_s[obs]).abs()
        out["waiting time MAE (s)"], out["waiting time n"] = (float(wait.mean()) if len(wait) else None), len(wait)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    vid = sys.argv[1]
    cfg = json.loads((ROOT / f"configs/video_{vid}.json").read_text())
    out = ROOT / f"out/video_{vid}"
    if not (out / "events.csv").exists():
        sys.exit(f"{out}/events.csv not found: run analytics.py for this video first")
    events, journeys = pd.read_csv(out / "events.csv"), pd.read_csv(out / "journeys.csv")
    if "--counts" in sys.argv:
        truth = json.loads(Path(sys.argv[sys.argv.index("--counts") + 1]).read_text())
        table = count_table(truth, events, truth["window_s"], list(cfg["gates"]))
        print(f"video_{vid}, {truth['window_s'][0]}-{truth['window_s'][1]} s   ({truth.get('source', '')})")
        print(table.to_string(index=False))
        t = table.truth.sum()
        print(f"\ncrossings: truth {t}, system {table.system.sum()}, "
              f"sum of per-gate absolute errors {table.error.abs().sum()} ({100 * table.error.abs().sum() / max(t, 1):.1f}%)")
    else:
        path = ROOT / f"data/gt/video_{vid}.csv"
        if not path.exists():
            sys.exit(f"{path} not found: annotate first with  python src/annotate.py {vid}")
        window = [float(a) for a in sys.argv[2:4]] if len(sys.argv) == 4 else cfg["heldout_s"]
        print(f"video_{vid}, {window[0]}-{window[1]} s")
        for k, v in vehicle_metrics(pd.read_csv(path), journeys, window).items():
            print(f"  {k:22s} {v:.3f}" if isinstance(v, float) else f"  {k:22s} {v}")
