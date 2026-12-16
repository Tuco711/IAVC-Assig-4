# Phase 5: traffic analytics

```bash
python src/analytics.py videos/video_002.mp4 configs/video_002.json
```

Writes to `out/video_002/`: `events.csv`, `journeys.csv`, `od_matrix.csv`, `od_matrix.png`, `stats.json`.

## Operational definition of waiting time

For a vehicle that enters the roundabout at gate g, the waiting time is the total time during which
it moves slower than **0.3 vehicle lengths per second** (about 5 km/h for a 4.5 m car) between
joining the entry lane of g and entering the ring. Speed is measured on the track over a 0.5 s window,
in vehicle lengths, so the threshold does not depend on drone altitude.

Censoring:

- **observed**: the vehicle arrives at the image border moving. Only these enter the averages.
- **truncated**: it is already stopped when it appears, because the queue extends out of the image.
  Its wait is a lower bound; reported separately (`n_truncated`, `mean_with_truncated_s`).
- **excluded**: the track is born in the middle of the lane (broken ID or start of the video).

## Waiting time per gate

| Video | Gate | n | Mean (s) | Median (s) | P90 (s) | No stop | Truncated | Mean incl. truncated (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 002 | T | 84 | 3.39 | 0.16 | 8.9 | 54% | 0 | 3.39 |
| 002 | R | 108 | 2.45 | 0.00 | 7.8 | 60% | 0 | 2.45 |
| 002 | B | 126 | 1.44 | 0.00 | 5.1 | 74% | 21 | >= 2.08 |
| 002 | L | 98 | 3.28 | 0.00 | 11.9 | 59% | 2 | >= 3.26 |
| 003 | NW | 56 | 2.24 | 0.00 | 7.5 | 75% | 1 | >= 2.53 |
| 003 | NE | 38 | 1.35 | 0.00 | 5.3 | 74% | 0 | 1.35 |
| 003 | SE | 58 | 0.20 | 0.00 | 0.1 | 93% | 0 | 0.20 |
| 003 | SW | 104 | 0.44 | 0.00 | 2.3 | 86% | 0 | 0.44 |
| 006 | N | 362 | 0.04 | 0.00 | 0.0 | 99% | 13 | >= 0.07 |
| 006 | E | 109 | 16.12 | 9.81 | 36.4 | 17% | 5 | >= 16.20 |
| 006 | S | 262 | 0.30 | 0.00 | 0.2 | 96% | 79 | >= 1.06 |
| 006 | W | 155 | 10.89 | 3.51 | 36.0 | 43% | 52 | >= 12.88 |

"No stop" = waited less than 1 s. On 002 B and on 006 S and W a large share of arrivals is truncated,
so the observed mean understates the real wait at those gates.

## OD matrix, `video_002` (journeys with both gates observed)

| entry \ exit | T | R | B | L |
|---|---:|---:|---:|---:|
| **T** | 0 | 12 | 43 | 26 |
| **R** | 12 | 0 | 47 | 53 |
| **B** | 48 | 60 | 1 | 33 |
| **L** | 33 | 32 | 35 | 1 |

Drawn on the scene, as in the assignment figure: `phase5_od_matrix.png`.

## Sensitivity to the stop threshold, `video_002`

Mean observed wait in seconds:

| Threshold (lengths/s) | T | R | B | L |
|---:|---:|---:|---:|---:|
| 0.10 | 2.23 | 1.66 | 1.19 | 2.29 |
| 0.20 | 2.89 | 2.14 | 1.46 | 2.83 |
| **0.30** | **3.39** | **2.45** | **1.44** | **3.28** |
| 0.45 | 3.95 | 2.88 | 1.76 | 4.04 |
| 0.60 | 4.43 | 3.46 | 1.66 | 4.13 |

Absolute values move with the definition, as expected, but the picture does not: B has the shortest
observed wait at every threshold and T/L the longest.

## Validation

- Unit tests: synthetic vehicles stopped for 0, 3 and 12 s; a vehicle born mid-queue; a vehicle already
  stopped at the border; OD invariants.
- **10 real vehicles from 002, timed blind.** For each one a space-time diagram was built from the raw
  pixels along its lane (`phase5_waiting_check.png`; a stopped car is a horizontal streak), and the
  stop duration was read off it before looking at the system's value. The reading was done by the
  AI assistant.

| Vehicle | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Read (s) | 6.6 | 4.6 | 7.0 | 3.2 | 0.0 | 7.2 | 2.8 | 0.0 | 5.8 | 3.5 |
| System (s) | 6.31 | 4.47 | 8.87 | 3.34 | 0.00 | 8.54 | 4.10 | 0.00 | 6.28 | 4.94 |

Mean absolute error **0.70 s** (target < 1 s), maximum 1.87 s, bias +0.61 s. The largest differences are
vehicles that creep forward in the queue: below the speed threshold, so counted by the system, but not
read as a full stop.

## Limitations

- Waiting before the vehicle enters the field of view is not observable.
- The threshold separates "queueing" from "driving"; slow creeping counts as waiting.
- Short clips (007, 009, 013) are not used for waiting times.
