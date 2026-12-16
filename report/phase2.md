# Phase 2: vehicle detection

## Models compared

Both zero-shot, single class `vehicle`, run on the M5 (MPS):

- **obb**: YOLO11s-OBB, DOTA weights (classes small + large vehicle), aerial imagery
- **coco**: YOLO11s, COCO weights (classes car + bus + truck), ground-level imagery

## Test set

31 frames from 6 videos, 450 vehicle boxes, in `data/det_gt.json`. No frame comes from the windows
reserved for the Phase 6 evaluation (`heldout_s` in the configs of 002 and 003).

**How the ground truth was made:** boxes were pre-labelled with the union of both models at
conf >= 0.15, then reviewed frame by frame by the AI assistant (false boxes removed, about 25 vehicles
missed by both models added). It has **not been checked by a human yet**. Because most box
coordinates come from the detectors, IoU matching is somewhat favourable to them.
To check or fix it: `python src/evaluate_det.py review`, then `python src/evaluate_det.py eval`.

## Results

Only vehicles inside the scene ROI. Precision and recall at conf >= 0.25, AP at IoU 0.5.
`selected` = model and input size stored in each scene config. `+ grey` = the final detector, which
merges in confident detections (conf >= 0.4) from a second pass on the grayscale frame; added in
Phase 3 (threshold chosen on these same frames). The two baseline columns are single-pass.
All columns are printed by `python src/evaluate_det.py eval`.

| Scene | GT | obb @1280 P / R / AP | coco @1280 P / R / AP | selected | P / R / AP |
|---|---|---|---|---|---|
| 002 main, overcast + sun | 143 | 0.90 / 0.94 / 0.97 | 0.00 / 0.00 / 0.06 | obb @1024 + grey | **0.94 / 0.97 / 0.99** |
| 003 UK, 120 m altitude | 44 | 0.90 / 0.77 / 0.83 | 0.87 / 0.59 / 0.82 | obb @768 + grey | **0.93 / 0.89 / 0.96** |
| 006 US, multi-lane | 109 | 0.93 / 0.90 / 0.95 | 0.94 / 0.14 / 0.29 | obb @896 + grey | **0.97 / 0.95 / 0.96** |
| 013 dense junction | 127 | 0.93 / 0.91 / 0.97 | 0.98 / 0.33 / 0.66 | obb @1280 + grey | **1.00 / 0.95 / 0.98** |
| 009 4K close-up | 17 | 1.00 / 0.24 / 0.41 | 1.00 / 0.82 / 0.82 | coco @640 | **1.00 / 0.94 / 0.99** |
| 007 night | 5 | 1.00 / 0.60 / 0.60 | - / 0.00 / 0.00 | obb @1280 + grey | 1.00 / 0.60 / 0.60 |

## Findings

- The aerial (DOTA) model is the right default. The COCO model barely detects cars seen from
  straight above, except in the low-altitude close-up (009), where cars are large and show some side.
- **Apparent vehicle size matters more than resolution.** On 003, going from 1280 to 768 px input
  raises AP from 0.83 to 0.95, while 1920 drops it to 0.60. `imgsz` is a per-scene calibration value.
- **Fine-tuning does not look necessary** (provisional until a human has reviewed the ground truth):
  target was recall >= 0.90 on 002, obtained 0.95 zero-shot.
- Model and `imgsz` were chosen on these same 31 frames, so the `selected` column is optimistic.
- 007 has 5 vehicles in total; its numbers are anecdotal. Night is a documented limitation.

## Failure cases

- **Turquoise / cyan vehicles** (cars and buses) are missed repeatedly on 002, over several seconds.
- Vehicles cut by the image border or partly under trees.
- Long vehicles are sometimes boxed only partially (truck with trailer on 006).
- Parked machinery and signs are occasionally detected as vehicles (roadworks on 003, sign on 013);
  static, so they produce no gate crossings.

## Visual inspection

`out/phase2_video_002_130-160s.mp4` (not versioned): 30 s of peak traffic with the selected detector.

## Open items for Phase 3

- ~~Turquoise vehicles never reach `new_track_thresh`.~~ Resolved with the grayscale pass, see `phase3.md`.
- Count ID switches in queues; compare axis-aligned vs rotated IoU matching.
