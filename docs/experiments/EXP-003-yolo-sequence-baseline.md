# EXP-003: YOLO11n Sequence-Level Detection Baseline

## Objective

Establish an initial detection baseline on KITTI
Tracking sequence 0000.

## Configuration

- Detector: YOLO11n
- Device: CPU
- Dataset: KITTI Tracking
- Sequence: 0000
- Frames: 154
- IoU threshold: 0.5

## Results

| Metric | Value |
|---|---:|
| True Positives | 201 |
| False Positives | 738 |
| False Negatives | 64 |
| Precision | 0.2141 |
| Recall | 0.7585 |

## Observations

The detector produced a substantial number of
unmatched predictions.

The current matcher does not implement all KITTI
evaluation preprocessing rules.

Consequently, these results cannot be interpreted
as official KITTI detection accuracy.

## Engineering Decision

Preserve the YOLO11n configuration without modification.

Do not tune confidence thresholds or detector parameters
based on these preliminary results.

## Status

Baseline established.

Official benchmark evaluation remains pending.