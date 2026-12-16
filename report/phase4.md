# Phase 4: gates and journeys

## Method

Each track point (box centre, reference-frame pixels) is assigned to the ring, a gate's queue lane
or a gate's exit lane. Zone visits shorter than 0.25 s are discarded, and a stay under 1 s in an
exit lane followed by the ring again is treated as an outer-lane brush. A crossing is timestamped
at the first frame of the new zone.

- **Entry event** at gate g: queue(g) -> ring. **Exit event** at gate g: ring -> exit lane(g).
  Per-gate counts are event counts, so a track that breaks inside the ring still contributes its
  entry (first fragment) and its exit (second fragment). Broken tracks are not stitched.
- **OD pairs and travel time** come from journeys where both events belong to the same track.
- **Bypass**: queue -> exit lane without reaching the ring. These are real right-turn lanes on 006
  (N->W, E->N, W->S); they count as entry + exit and have no ring travel time.
- Tracks that never move more than their own length are `parked` and produce no events (this also
  removes the two vans parked on 003).

```bash
python src/track.py     videos/video_002.mp4 configs/video_002.json
python src/analytics.py videos/video_002.mp4 configs/video_002.json   # -> out/video_002/{journeys,events}.csv
```

From the detection caches, tracking + journeys take 15-35 s per video.

## Results on the full videos

| | 002 (11.7 min) | 003 (11.0 min) | 006 (19.7 min) |
|---|---:|---:|---:|
| Entry events | 451 | 287 | 1262 |
| Exit events | 456 | 292 | 1301 |
| complete | 435 | 280 | 1025 |
| bypass | 1 | 0 | 218 |
| no_entry | 67 | 17 | 73 |
| no_exit | 48 | 25 | 79 |
| parked | 48 | 27 | 15 |
| **complete or bypass, % of moving tracks** | **79.1%** | **87.0%** | **89.1%** |
| Median ring travel time | 5.7 s | 6.5 s | 6.4 s |

Entries and exits are counted independently and agree within 1.1% (002), 1.7% (003) and 3.1% (006).
This is a consistency check, not an accuracy measurement: that is Phase 6.

## Validation

- `tests/test_analytics.py`: 10 synthetic trajectories with known answers (normal crossing, U-turn,
  jitter on the give-way line, start inside the ring, broken track, bypass, exit-mouth brush,
  parked vehicle, track born mid-queue vs at the border, two vehicles under one ID).
- 20 complete journeys of 002, 5 per entry gate, all outside the held-out window, checked against
  the video frames at ring entry, mid-ring and exit: **20/20 have the same vehicle throughout and
  the right entry and exit gate** (`phase4_journey_check.png`). Checked by the AI assistant.
  The sample is of journeys the system marked complete, so it measures precision, not recall.

## Limitations

- Incomplete tracks (`no_entry`, `no_exit`) include vehicles already inside at the start or still
  inside at the end of the video, as well as broken IDs. They are excluded from the OD matrix, so
  OD totals are lower than the entry/exit counts.
- A track that breaks exactly on a give-way line or exit mouth loses that crossing.
- Gates are not defined for 013 (see `phase1.md`), 007 or 009.

## For Phase 5

`journeys.csv` already has `t_queue_in`, `t_ring_in` and `queue_from_border` (the left-truncation
flag for the south approach of 002).
