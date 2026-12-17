# Phase 3: multi-object tracking

## Pipeline

`detect.py` cache -> class-agnostic rotated NMS -> ROI + static-object filter -> ByteTrack in
reference-frame coordinates -> `tracks.csv`. Tracking all 12 minutes of `video_002` from the cache
takes under 40 s on the M5.

```bash
python src/track.py videos/video_002.mp4 configs/video_002.json 130 160 out/clip.mp4
```

Selected settings (defaults in `src/track.py`): rotated IoU, `match_thresh` 0.9, lost tracks kept
2 s, no score fusion, detection/new-track thresholds 0.25, second-stage threshold 0.10.

## Evaluation without annotations

In a fixed top-down view a vehicle can only appear or disappear where the road leaves the image.
We count tracks (>= 5 frames) that start or end more than 110 px away from the image border.
This measures fragmentation; it does **not** detect two vehicles merged into one ID, so
re-associations after gaps > 1 s are reported too and were inspected visually.

## Ablation, `video_002`, 120-240 s (outside the held-out window)

Same detections for every row, static-object filter on in every row.
Reproduce with `python src/evaluate_track.py ablate`.

| Variant | Tracks | Born inside | Died inside | Clean | Gaps > 1 s | Time |
|---|---:|---:|---:|---:|---:|---:|
| ByteTrack, ultralytics defaults | 152 | 44 | 44 | 65.8% | 0 | 5 s |
| + class-agnostic NMS | 108 | 5 | 2 | 93.5% | 0 | 3 s |
| + buffer 2 s, match 0.9 | 101 | 5 | 2 | 93.1% | 1 | 3 s |
| + rotated IoU | 100 | 5 | 2 | 93.0% | 2 | 4 s |
| **+ no score fusion (selected)** | **98** | **2** | **1** | **96.9%** | 4 | 4 s |
| selected, buffer 4 s | 98 | 2 | 1 | 96.9% | 4 | 4 s |
| selected, no stabilisation | 109 | 6 | 6 | 92.7% | 10 | 4 s |
| BoT-SORT (GMC) | 100 | 5 | 2 | 93.0% | 2 | 33 s |
| BoT-SORT + ReID (YOLO11n-cls features) | 100 | 4 | 2 | 94.0% | 2 | 116 s |

The 4 long-gap re-associations of the selected variant were checked by eye (by the AI assistant):
all are the same vehicle, including one stopped at the give-way line.

**ID swaps between neighbouring vehicles.** Neither count above would catch two adjacent cars
exchanging IDs, so we also flag tracks that move more than 0.6 of their own length within 3 frames.
No track is flagged, in any variant above, on either video.

## Same ablation on `video_003`, 120-240 s (settings not tuned on this video, no `ignore` zones)

| Variant | Tracks | Born inside | Died inside | Clean | Gaps > 1 s |
|---|---:|---:|---:|---:|---:|
| ByteTrack, ultralytics defaults | 98 | 22 | 19 | 76.5% | 2 |
| + class-agnostic NMS | 80 | 5 | 4 | 92.5% | 2 |
| + buffer 2 s, match 0.9, rotated IoU | 75 | 5 | 4 | 92.0% | 4 |
| + no score fusion (selected) | 76 | 6 | 5 | 90.8% | 4 |
| BoT-SORT (GMC) | 74 | 4 | 3 | 93.2% | 4 |
| BoT-SORT + ReID | 76 | 6 | 5 | 90.8% | 4 |

The gain from class-agnostic NMS replicates (+16 points). Beyond it, all variants are within a
couple of events of each other: **the finer tuning should be reported as equivalent**, not as an
improvement.

## Findings

1. **Duplicate boxes were the main cause of broken IDs.** The DOTA model has two vehicle classes
   and NMS is per class, so one vehicle could get two boxes. Class-agnostic NMS took tracks starting
   or ending mid-image from 88 to 7.
2. **Static false positives merge identities.** A street cabinet on the east splitter island was
   detected in 94% of the video. Its track stayed alive and captured passing cars: one ID covered a
   van, a red car and a black car. Such objects are listed under `ignore` in the scene config (two
   on 002), found with `python src/evaluate_track.py static 002`. Over the full video they suppressed
   two or more boxes at once in 10 of 16,096 activations, so they are not eating passing traffic.
   The fragmentation count alone would have rewarded this error.
3. **Turquoise vehicles** (Phase 2 failure case) scored 0.07 in colour and 0.65 in grayscale. Merging a
   grayscale inference pass into the detections fixed them (the car at t=132 s keeps one ID for 35 s)
   and improved detection overall; see the updated `evaluate_det.py eval`.
4. **Once detections are clean, the choice of tracker matters little.** BoT-SORT is 8x slower with no
   gain; adding ReID is 30x slower for +1 point, consistent with vehicles looking alike from above.
5. **Stabilisation helps**: without it, clean tracks drop 4 points and long gaps go from 4 to 10.

## Limitations

- Settings were selected on 2 minutes of 002.
- 003 has two vans parked on the SW approach, detected in 100% of the video (around (498, 666) and
  (138, 1002) in reference pixels): add them to its `ignore` zones in Phase 4, and run the same scan on 006.
- No box-level tracking ground truth on our videos; the end-to-end check is the event-level
  evaluation of Phase 6.

## Pending: CLEAR-MOT on VisDrone-MOT val

The evaluator is written and unit tested. The official Google Drive download (1.48 GB, linked from
the VisDrone repository) returned "quota exceeded". With the zip downloaded and extracted:

```bash
python src/evaluate_track.py visdrone <path to VisDrone2019-MOT-val>
```
