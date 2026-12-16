# Phase 1: scene configuration (`video_002`)

## Scene representation

`configs/video_002.json`, all coordinates in pixels of the reference frame (t = 10 s):

- `roi`: road area; car parks and the unconnected road at the top right are outside.
- `ring`: circulating area, bounded by the give-way markings and the exit mouths.
- Gates `T`, `R`, `B`, `L` (top, right, bottom, left, as in the assignment figure), each with
  - `queue`: entry lane(s) from the give-way line up to the image border (entry zone = queue zone),
  - `exit`: exit lane(s),
  - `yield`: the painted give-way line,
  - `sector_deg`: angular sector around `center`. The four sectors partition the circle, so every
    ring crossing maps to exactly one gate and the direction of crossing says entry or exit.
- `start_s` / `end_s`: 8 s to 711 s, excluding the title overlay and the end card.

Traffic is UK: left-hand driving, clockwise circulation. See `phase1_zones.png`.

## Stabilisation

One homography (frame -> reference) every 5 frames, SIFT + ratio test + MAGSAC, matched directly
against the reference frame, cached in `~/.cache/miniproj/video_002/`. 4213 of 4214 samples solved
(the remaining one reuses the previous estimate). Takes about 2.5 min on the M5.

## Validation

**Alignment.** Displacement of 8 static landmarks (chevrons, lane arrows, markings) relative to the
reference frame, template matching, per-frame median over the landmarks, 49 frames spread over the
12 minutes (every 15 s plus the sunny window):

| | median | p95 | max |
|---|---|---|---|
| no stabilisation | 15.0 px | 26.2 px | 31.9 px |
| SIFT homography | 0.0 px | 0.5 px | 1.0 px |

See `phase1_alignment.png` (overcast and direct sun). An earlier ORB version looked fine on most
frames but was ~34 px off at t = 561 s and ~25 px at t = 702 s (long shadows), enough to move the
north gate off the road; hence SIFT.

**Traffic direction.** YOLO11s-OBB + ByteTrack on 900 frames from t = 60 s: all 44 tracks with a
clear radial displacement inside a zone moved towards the roundabout in `queue` zones (23) and away
from it in `exit` zones (21). No in/out label is swapped.

Near the image borders, five off-road static objects give median 0 px and p90 <= 1 px over the same
49 frames. Landmarks painted on the lanes show occasional large errors where traffic covers them.

**Queue visibility.** All four approaches inspected every 15 s over the whole video. T, R and L never
fill their visible approach in the sampled frames. **B does:** only ~250 px lie between its give-way
line and the bottom border, and at t = 132, 147 and 162 s both lanes are queued up to the border.
Waiting times at B during these peaks are left-truncated, i.e. lower bounds (see Phase 5 note).

## Notes for later phases

- Phase 5: still flag tracks that first appear at the image border already stopped inside a queue
  zone (left-truncated wait, a lower bound). A track that first appears mid-zone is an ID break.
- Phase 5: the OD matrix in the assignment figure has a fifth label `C`. It plausibly means
  "already circulating when the track starts" (our `no_entry`); to be decided with the OD overlay.

## Other scenes of the working set

| Video | Config | Validation (`python src/scene.py validate <video> <config>`) |
|---|---|---|
| 003 | full gates NW, NE, SE, SW, clockwise | alignment median 0.0 px; no zone contradicted; 21/21 ring tracks clockwise. NW exit has a single confirming track |
| 006 | full gates N, E, S, W, counter-clockwise (US) | alignment median 0.7 px; all 8 zones confirmed; 31/31 ring tracks counter-clockwise |
| 007, 009 | ROI only | night failure case and an 11 s clip: used for detection / qualitative results |
| 013 | ROI only | not a simple roundabout: trajectories over the full minute show a large share of traffic crossing the junction without entering the ring, so the arm -> ring -> arm gate model does not apply as is |

**Gate assignment rule for Phase 4:** by polygon membership (last `queue` polygon before the ring,
first `exit` polygon after it). The angular sectors are only a fallback: on 006 the north exit and
the east entry overlap in angle, so no radial boundary separates them. A test checks that zones of
different gates do not overlap.

Zone overlays for 003 and 006: `phase1_zones_003.png`, `phase1_zones_006.png`.
