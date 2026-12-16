# Phase 0: setup, video audit, feasibility

## Environment

Apple M5, 16 GB, Python 3.12, torch 2.15 (MPS available), ultralytics 8.4.243, OpenCV 5.1.
venv lives outside the synced Drive folder:

```bash
uv venv ~/.venvs/miniproj --python 3.12
```
```bash
uv pip install --python ~/.venvs/miniproj/bin/python -r requirements.txt
```

## Video audit

Full table in `video_audit.csv`, produced by `src/audit.py` (all 21 files decoded end to end).

- **Timing:** constant frame rate and monotonic timestamps in every file (24 to 50 fps). Decoded
  duration matches the container duration within 0.1 s.
- **Unusable heads/tails:** `video_002` and `video_003` have a title overlay until ~7 s (analysis
  starts at 8 s) and a "thank you" card at the end. `video_007` starts on black frames.
- **Camera drift is not negligible.** Median displacement w.r.t. the first usable frame is
  ~29 px on `002`, ~30 px on `003`, ~35 px on `006`, ~75 px on `012`. Fixed image-space gates would
  be wrong, so track points must be mapped to the reference frame by homography before gate
  analysis. Degenerate fits occur on fades and must be rejected; 2 of 29 samples on `002` gave no
  usable homography, so Phase 4 needs a fallback (reuse or interpolate the neighbouring one).
- **Illumination changes** within `002` (overcast to direct sun with long shadows, e.g. t=540 s,
  t=700 s): include both conditions in the detection evaluation frames.
- **Crops:** the original `002` shows the full approach arms; use it, not the crop, for queues.
- `drift_*` is the maximum over a 5x5 grid on the central 80% of the frame, ~30 samples per video.

## Feasibility spike: detect once, track from cache

YOLO11s-OBB (DOTA weights, zero-shot, classes small/large vehicle, imgsz 1280, conf 0.05, MPS),
150 frames of `video_002` from t=60 s, detections saved to `.npz` as axis-aligned boxes, then
ultralytics `BYTETracker` run on the file in a separate process without loading the detector.

- 20.4 frames/s including decode (about 18 min for all of `video_002`, extrapolated).
- 12.9 detections/frame (10.2 at conf >= 0.25).
- 24 IDs over 150 frames, median track length 52 frames, 5 IDs alive in >= 135 frames. ID switches
  have **not** been counted; that is Phase 3.
- Visual check of one frame: the circulating and approaching cars are detected; some parked cars
  off the road are not (irrelevant once the ROI is applied).

The architecture holds. Recall is **not measured yet** (Phase 2), so the fine-tuning decision is open,
but zero-shot OBB looks likely to be enough.

## Related work, checked against the papers

VisDrone was read directly (pp. 12-16 of arXiv 2001.06303); the other six were read by a research
agent from the ar5iv full text. Re-check any number before quoting it in the report.

| Paper | Method and association | Relevance to this project |
|---|---|---|
| VisDrone (2001.06303) | Benchmark. With input detections: CLEAR-MOT + IDF1 (§7.1); without: tracklet AP | Evaluation protocol; coarse "vehicle" class used by COFE (§7.3); entry/exit points as scene prior (§7.4). Authors argue joint detection+tracking is promising (§7.4) |
| ByteTrack (2110.06864) | Kalman + IoU + Hungarian; high-score boxes first, then low-score boxes on leftover tracks (§3, Alg. 1). No trained tracker | **Chosen tracker.** Paper threshold τ=0.6; ultralytics defaults differ, tune in Phase 3. Test numbers in the paper use interpolation (App. D) |
| DeepSORT (1703.07402) | Kalman + Mahalanobis gating + cosine distance on a CNN descriptor, matching cascade (§2) | Ablation. Descriptor trained on pedestrians (MARS); Mahalanobis unreliable under unmodelled camera motion (§2.2), relevant given the measured drift |
| FairMOT (2004.01888) | Joint CenterNet detector + 128-d re-ID head; Kalman + re-ID, then IoU | Is itself a joint model designed to *mitigate* the detection vs re-ID competition (§3, §5.3.3). Re-ID unreliable under partial occlusion. Needs ID-labelled training data |
| CenterTrack (2004.01177) | Predicts offset to previous-frame centre; greedy matching (§4) | Offset head is trained jointly with the detector. "Purely local": no recovery of long-lost tracks, a poor fit for long queue waits |
| MOTR (2105.03247) | Deformable DETR with track queries; no explicit association | 8x V100, 200 epochs on MOT17, 7.5 FPS on V100 (§4.2); inferior to ByteTrack on MOT17 by the authors' own account. Out of our compute budget |
| YOLO11-JDE (2501.13710) | YOLO11s + 128-d re-ID branch, triplet loss; custom tracker | "Self-supervised" = no identity labels (synthetic per-box identities, §4.2). Trained on pedestrian datasets only, so weights are not expected to transfer directly to vehicles |

Conclusion: no change to the planned architecture (YOLO11 detector + ByteTrack, BoT-SORT/DeepSORT as ablation).

The spike is reproducible with `src/spike.py` (`detect`, then `track`). The cache keeps the oriented
box (`cx, cy, w, h, rad, conf, cls`) so detection never has to be re-run to change the box type.

## Open items for later phases

- ~~Phase 4, homography failures when the sun comes out (t=537 s, t=561 s with ORB).~~ Resolved in
  Phase 1 by switching the stabilisation to SIFT; see `phase1.md`.
- **Phase 3, ablation:** ultralytics' ByteTrack matches with rotated IoU (`batch_probiou`) when
  detections carry an angle. Compare axis-aligned vs oriented IoU on ID switches in queues.
- **Phase 3, frame rate:** in ultralytics 8.4.243 `track_buffer` is in raw frames (no fps scaling);
  derive it from each video's real rate (`007` is 50 fps, `012` is 23.976 fps).
