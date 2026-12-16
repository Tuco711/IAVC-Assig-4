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
