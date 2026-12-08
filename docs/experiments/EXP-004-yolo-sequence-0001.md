# EXP-004: YOLO11n Detection Baseline on KITTI 0001

## Objective

Evaluate the unchanged YOLO11n baseline on a second
KITTI development sequence.

## Configuration

- Detector: YOLO11n
- Device: CPU
- Dataset: KITTI Tracking
- Sequence: 0001
- Frames: 447
- IoU threshold: 0.5

## Results

| Metric | Value |
|---|---:|
| True Positives | 2064 |
| False Positives | 981 |
| False Negatives | 729 |
| Precision | 0.6778 |
| Recall | 0.7390 |

## Observations

Precision differs substantially from sequence 0000,
while recall remains relatively similar.

The causes of this difference have not yet been established.

## Engineering Decision

Preserve the existing detector configuration.

No parameter tuning shall be performed based on these
preliminary results.

## Limitations

Results use the simplified detection matcher and are
not official KITTI benchmark scores.

## Status

Baseline recorded.