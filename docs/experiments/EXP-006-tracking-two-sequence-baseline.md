# EXP-006: Multi-Sequence Tracking Baseline

## Objective

Evaluate the unchanged FOP-001 tracking baseline
across multiple KITTI development sequences.

## Configuration

- Detector: YOLO11n
- Tracker: Custom Kalman + Hungarian association
- Dataset: KITTI Tracking
- Sequences: 0000, 0001
- Total frames: 601
- Evaluator: TrackEval

## Combined Results

| Metric | Car | Pedestrian |
|---|---:|---:|
| HOTA | 31.900 | 4.740 |
| DetA | 39.207 | 1.499 |
| AssA | 26.887 | 16.801 |
| IDF1 | 43.911 | 2.290 |
| MOTA | 33.655 | -102.400 |
| ID Switches | 160 | 3 |

## Observations

- Car tracking exhibits substantial identity-switch errors.
- Pedestrian tracking exhibits low detection accuracy.
- Tracking performance varies across sequences.

## Engineering Decision

Preserve the current detector and tracker configuration.

Expand baseline evaluation across development sequences
before modifying algorithm parameters.

## Limitations

Results cover only two KITTI development sequences.

These are local TrackEval results and are not
official KITTI leaderboard scores.

## Status

Multi-sequence baseline established.