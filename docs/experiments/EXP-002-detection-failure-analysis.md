# EXP-002: Detection Localization Failure Analysis

## Objective

Investigate a false negative observed during YOLO11n
evaluation on KITTI sequence 0000, frame 000003.

## Configuration

- Detector: YOLO11n
- Dataset: KITTI Tracking
- Sequence: 0000
- Frame: 000003
- Evaluation IoU threshold: 0.5

## Observation

YOLO detected the pedestrian with confidence 0.7344.

However, the predicted bounding box did not satisfy
the required IoU threshold.

## Results

| Metric | Value |
|---|---:|
| Detection confidence | 0.7344 |
| Bounding-box IoU | 0.4702 |
| Required IoU | 0.5000 |
| Matching result | False Negative |

## Root Cause

The predicted bounding box covers a smaller region
than the KITTI ground-truth bounding box.

The detection was therefore rejected by the matching
algorithm due to insufficient localization overlap.

## Engineering Decision

The IoU threshold shall remain unchanged.

No detector parameters will be modified based on
this single observation.

Further evaluation is required before determining
whether localization errors are systematic.

## Evaluation Limitation

This result comes from the project's simplified
detection matcher, not the official KITTI evaluator.