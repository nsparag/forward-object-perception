# EXP-005: Initial Multi-Object Tracking Baseline

## Objective

Evaluate the integrated FOP-001 perception pipeline
using the KITTI 2D Tracking evaluation protocol.

## Configuration

- Detector: YOLO11n
- Tracker: Custom Kalman + Hungarian association
- Dataset: KITTI Tracking
- Sequence: 0000
- Frames: 154
- Evaluation framework: TrackEval

## Results

| Metric | Car | Pedestrian |
|---|---:|---:|
| HOTA | 34.894 | 5.923 |
| DetA | 35.841 | 0.982 |
| AssA | 35.611 | 35.789 |
| IDF1 | 43.441 | 2.632 |
| MOTA | 6.977 | -678.950 |
| ID Switches | 15 | 0 |

## Observations

Car tracking demonstrates measurable detection and
association performance, with 15 identity switches.

Pedestrian tracking exhibits very low detection accuracy
under the KITTI tracking evaluation protocol.

The causes of these limitations have not yet been
established.

## Engineering Decision

Preserve the current detector and tracker configuration.

No algorithm parameters shall be modified until the
observed performance limitations are investigated.

## Evaluation Scope

These results are from a local evaluation of KITTI
training sequence 0000.

They are not official KITTI leaderboard results.

## Status

Initial tracking baseline established.