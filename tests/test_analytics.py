"""Synthetic trajectories with known answers for the gate / journey logic."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import analytics as an  # noqa: E402


def rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


# 1000x1000 scene: ring in the middle, a west and an east gate
CFG = {"ring": rect(300, 300, 700, 700), "gates": {
    "W": {"queue": rect(0, 420, 299, 495), "exit": rect(0, 505, 299, 580)},
    "E": {"queue": rect(701, 505, 1000, 580), "exit": rect(701, 420, 1000, 495)}}}


def run(*tracks):
    """Each track is a list of waypoints; 30 frames (1 s) are spent between consecutive waypoints."""
    rows = []
    for tid, points in enumerate(tracks, 1):
        k = 0
        for a, b in zip(points, points[1:]):
            for u in np.linspace(0, 1, 30, endpoint=False):
                rows.append((tid, k / 30, a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), 55, 25))
                k += 1
    df = pd.DataFrame(rows, columns=["id", "t", "cx", "cy", "w", "h"])
    return an.analyse(df, CFG, (1000, 1000))


def counts(events):
    return sorted(zip(events.kind, events.gate))


W_IN, E_IN, W_OUT, E_OUT = (20, 460), (980, 540), (20, 540), (980, 460)
MID = (500, 500)


def test_normal_crossing():
    j, e = run([W_IN, (280, 460), MID, (720, 460), E_OUT])
    assert (j.status[0], j.entry_gate[0], j.exit_gate[0]) == ("complete", "W", "E")
    assert counts(e) == [("entry", "W"), ("exit", "E")]
    assert j.travel_s[0] == pytest.approx(j.t_ring_out[0] - j.t_ring_in[0]) and j.travel_s[0] > 1


def test_u_turn():
    j, _ = run([W_IN, (280, 460), MID, (600, 600), MID, (280, 540), W_OUT])
    assert (j.status[0], j.entry_gate[0], j.exit_gate[0]) == ("complete", "W", "W")


def test_jitter_on_the_give_way_line_is_one_entry():
    rows = [(1, k / 30, x, 460, 55, 25) for k, x in enumerate(
        [*np.linspace(20, 290, 40), *([296, 304] * 8), *np.linspace(310, 660, 60), *np.linspace(720, 980, 40)])]
    _, e = an.analyse(pd.DataFrame(rows, columns=["id", "t", "cx", "cy", "w", "h"]), CFG, (1000, 1000))
    assert counts(e) == [("entry", "W"), ("exit", "E")]


def test_starting_inside_the_ring():
    j, e = run([MID, (690, 460), (720, 460), E_OUT])
    assert (j.status[0], j.exit_gate[0]) == ("no_entry", "E")
    assert counts(e) == [("exit", "E")]


def test_broken_track_keeps_the_gate_counts():
    j, e = run([W_IN, (280, 460), (450, 470), MID], [MID, (600, 470), (720, 460), E_OUT])
    assert sorted(j.status) == ["no_entry", "no_exit"]
    assert counts(e) == [("entry", "W"), ("exit", "E")]


def test_bypass():
    j, e = run([W_IN, (200, 460), (200, 540), W_OUT])
    assert j.status[0] == "bypass" and np.isnan(j.travel_s[0])
    assert counts(e) == [("entry", "W"), ("exit", "W")]


def test_outer_lane_brush_of_an_exit_mouth():
    t = np.arange(300) / 30
    x = np.r_[np.linspace(20, 290, 60), np.linspace(310, 690, 90), np.full(15, 710.), np.full(75, 650.), np.linspace(720, 980, 60)]
    df = pd.DataFrame({"id": 1, "t": t, "cx": x, "cy": 460, "w": 55, "h": 25})
    j, e = an.analyse(df, CFG, (1000, 1000))
    assert j.status[0] == "complete"
    assert counts(e) == [("entry", "W"), ("exit", "E")]


def test_parked_vehicle():
    j, e = run([(150, 450), (160, 455), (150, 450)])
    assert j.status[0] == "parked" and e.empty


def test_first_seen_at_the_border_or_mid_queue():
    border, _ = run([W_IN, (280, 460), MID])
    mid, _ = run([(200, 460), (280, 460), MID])
    assert border.queue_from_border[0] and not mid.queue_from_border[0]


def test_two_vehicles_under_one_id_are_ambiguous():
    j, _ = run([W_IN, (280, 460), MID, (720, 460), E_OUT, E_IN, (720, 540), MID, (280, 540), W_OUT])
    assert j.status[0] == "ambiguous"


def queued(x_start, stop_s):
    """A car that drives east from x_start at 120 px/s, stops at x=280 for stop_s seconds, then crosses."""
    fps = 30
    approach = np.arange(x_start, 280, 120 / fps)
    xs = np.r_[approach, np.full(int(stop_s * fps), 280.0), np.arange(280, 980, 120 / fps)]
    df = pd.DataFrame({"id": 1, "t": np.arange(len(xs)) / fps, "cx": xs, "cy": 460.0, "w": 55, "h": 25})
    return an.analyse(df, CFG, (1000, 1000))[0].iloc[0]


@pytest.mark.parametrize("stop_s", [0, 3, 12])
def test_waiting_time_of_an_observed_vehicle(stop_s):
    j = queued(20, stop_s)
    assert j.wait_kind == "observed"
    assert j.wait_s == pytest.approx(stop_s, abs=0.5)


def test_vehicle_born_mid_queue_is_excluded_from_waiting_times():
    assert queued(200, 3).wait_kind == "excluded"


def test_vehicle_already_stopped_at_the_border_is_truncated():
    fps = 30
    xs = np.r_[np.full(4 * fps, 60.0), np.arange(60, 980, 4.0)]
    df = pd.DataFrame({"id": 1, "t": np.arange(len(xs)) / fps, "cx": xs, "cy": 460.0, "w": 55, "h": 25})
    j = an.analyse(df, CFG, (1000, 1000))[0].iloc[0]
    assert j.wait_kind == "truncated" and j.wait_s == pytest.approx(4, abs=0.5)


def test_summary_invariants():
    j, e = run([W_IN, (280, 460), MID, (720, 460), E_OUT], [E_IN, (720, 540), MID, (280, 540), W_OUT])
    od, s = an.od_matrix(j, CFG), an.stats(j, e, CFG)
    assert od.values.sum() == j.status.isin(["complete", "bypass"]).sum() == 2
    assert od.values.sum() <= min(sum(g["entries"] for g in s.values()), sum(g["exits"] for g in s.values()))


def test_evaluation_matches_vehicles_and_scores_them():
    import evaluate as ev
    gt = pd.DataFrame({"entry_gate": ["W", "E", "W"], "exit_gate": ["E", "W", "E"], "t_queue_in": np.nan,
                       "t_ring_in": [10.0, 20.0, 30.0], "t_ring_out": [15.0, 26.0, 35.0], "wait_s": [2.0, np.nan, 0.0]})
    sj = pd.DataFrame({"status": ["complete", "complete", "complete"], "entry_gate": ["W", "E", "E"], "exit_gate": ["E", "E", "W"],
                       "t_ring_in": [10.4, 19.7, 50.0], "travel_s": [5.0, 6.0, 4.0], "wait_s": [2.5, 1.0, 0.0],
                       "wait_kind": ["observed", "observed", "observed"]})
    m = ev.vehicle_metrics(gt, sj, (0, 60))
    assert (m["annotated entries"], m["system entries"], m["matched"]) == (3, 3, 2)
    assert m["entry gate accuracy"] == 1.0 and m["exit gate accuracy"] == 0.5
    assert m["waiting time MAE (s)"] == pytest.approx(0.5) and m["waiting time n"] == 1


def test_count_table_uses_only_events_inside_the_window():
    import evaluate as ev
    events = pd.DataFrame({"kind": ["entry", "entry", "exit"], "gate": ["W", "W", "E"], "t": [5.0, 99.0, 8.0]})
    t = ev.count_table({"entry": {"W": 2}, "exit": {"E": 1}}, events, (0, 10), ["W", "E"]).set_index(["kind", "gate"])
    assert t.loc[("entry", "W"), "error"] == -1 and t.loc[("exit", "E"), "error"] == 0


def test_annotation_accumulates_stop_and_go():
    import annotate
    v = annotate.Vehicle()
    for key, t in [("q", 1), ("s", 3), ("g", 5), ("s", 7), ("g", 8.5)]:
        v.mark(key, t)
    v.mark("i", 10, "W")
    assert v.row["wait_s"] == pytest.approx(3.5) and v.row["entry_gate"] == "W" and v.row["t_queue_in"] == 1


def test_demo_overlay_only_shows_what_has_already_happened():
    import viz
    j, e = run([W_IN, (280, 460), MID, (720, 460), E_OUT])
    before, od_before = viz.snapshot(j, e, ["W", "E"], 0.5)
    after, od_after = viz.snapshot(j, e, ["W", "E"], 1e9)
    assert before["W"] == (0, 0, None) and od_before.values.sum() == 0
    assert after["W"][:2] == (1, 0) and after["E"][:2] == (0, 1) and od_after.loc["W", "E"] == 1
