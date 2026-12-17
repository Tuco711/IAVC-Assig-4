# Phase 6: performance evaluation

## Procedure

Each component is evaluated where it can fail, and the whole system on a time window that was
never used to choose any setting (`heldout_s` in the configs: 531-711 s on 002, 575-665 s on 003).

| What | How | Data | Result | Checked by |
|---|---|---|---|---|
| Detection | precision / recall / AP@0.5 | 31 frames, 6 videos, 450 boxes | 002: P 0.94, R 0.97, AP 0.99 (`phase2.md`) | AI, **human review pending** |
| Tracking | broken-ID and ID-jump rates | 2 min of 002 and of 003 | 97% / 91% clean tracks, no ID jumps (`phase3.md`) | automatic |
| Gate assignment | journeys checked against frames | 20 journeys of 002 | 20/20 correct (`phase4.md`) | AI |
| Waiting time | blind timing from space-time diagrams | 10 vehicles of 002 | MAE 0.70 s (`phase5.md`) | AI |
| **Counts, end to end** | blind count of gate crossings | **held-out** 625-675 s of 002 | **62 / 68 crossings, 8.8% error** (below) | AI, **human annotation pending** |

## End-to-end counts on the held-out window

Crossings were counted on space-time strips of raw pixels sampled across each entry and exit line
(`phase6_crossings.png`: every passing vehicle leaves one blob), before looking at the system output.

| | T | R | B | L | Total |
|---|---:|---:|---:|---:|---:|
| Entries, counted | 7 | 9 | 9 | 10 | 35 |
| Entries, system | 6 | 9 | 8 | 9 | 32 |
| Exits, counted | 4 | 8 | 9 | 12 | 33 |
| Exits, system | 4 | 7 | 8 | 11 | 30 |

- 91.2% of crossings are found. No gate is over-counted; six gates miss one vehicle each.
- Shifting the window by 0.5 s does not remove the deficit, so it is not a window-edge effect.
- This window has direct sun and long shadows for part of its duration, and includes turquoise buses.

```bash
python src/evaluate.py 002 --counts data/gt/video_002_counts_625-675.json
```

## Human ground truth (pending)

The numbers above marked "AI" were annotated or checked by the AI assistant that wrote the code. They
are good evidence but not independent ground truth. `src/annotate.py` is the tool to produce it, and
`src/evaluate.py` computes entry recall/precision, entry and exit gate accuracy, travel-time MAE and
waiting-time MAE from it:

```bash
python src/annotate.py 002 625 675
python src/evaluate.py 002 625 675
```

## Failure cases

See `phase6_failure_cases.png`.

1. **Night** (007): headlights and low contrast; a whole bus is missed.
2. **Queue longer than the field of view** (002, gate B; 006, gates S and W): waiting times are lower bounds.
3. **Long vehicles** (006): the detector may box only the cab.
4. **Vehicles parked on an approach** (003): detected in almost every frame; excluded as `parked`, but they occupy the lane zone.
5. **Junctions with through-traffic outside the ring** (013): the arm -> ring -> arm model does not apply.
6. **Low altitude** (009): vehicles are far larger than in the aerial training data; needs the COCO model.

## Limitations of this evaluation

- Few annotated samples, and most come from 002.
- Detector input size and tracker settings were selected on data from these same videos (outside the held-out windows).
- No box-level tracking benchmark yet: CLEAR-MOT on VisDrone-MOT is implemented but the dataset download is pending.
