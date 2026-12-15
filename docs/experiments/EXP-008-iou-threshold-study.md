# EXP-008: IoU Association Threshold Study

## Objective

Evaluate whether increasing the IoU association threshold
reduces identity switches and improves tracking quality.

## Experimental Configuration

- Dataset: KITTI Tracking
- Sequences: 0000-0014
- Frames: 5043
- Evaluator: TrackEval
- Detector: YOLO11n
- Tracker: Custom Kalman + Hungarian

### Controlled Variable

Baseline IoU threshold: 0.3
Experimental IoU threshold: 0.5

All other algorithm parameters remain unchanged.

## Results

| Metric | Car Baseline | Car EXP-008 | Ped Baseline | Ped EXP-008 |
|---|---:|---:|---:|---:|
| HOTA | 35.827 | 32.690 | 17.227 | 16.067 |
| DetA | 37.631 | 35.162 | 15.331 | 11.610 |
| AssA | 35.495 | 31.307 | 20.131 | 22.504 |
| IDF1 | 47.265 | 42.481 | 18.700 | 16.385 |
| MOTA | 36.640 | 38.730 | -21.501 | -12.698 |
| IDSW | 612 | 777 | 123 | 79 |
| Fragmentation | 617 | 607 | 59 | 32 |

## Observations

Increasing the IoU threshold reduced some pedestrian
tracking errors but degraded overall HOTA for both classes.

Car association accuracy deteriorated, and identity
switches increased.

## Engineering Decision

REJECT EXP-008.

Retain the baseline association threshold of 0.3.

## Conclusion

A stricter IoU association threshold does not provide
an overall tracking improvement for the evaluated
development sequences.

Future experiments should investigate association
robustness rather than simply increasing the IoU threshold.

## Status

REJECTED