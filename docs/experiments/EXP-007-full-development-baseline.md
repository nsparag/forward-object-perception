# EXP-007: Full KITTI Development Baseline

## 1. Objective

Establish a reproducible baseline for the FOP-001
Forward Object Perception feature using the KITTI
2D Object Tracking benchmark.

The baseline will serve as the reference for future
detector and multi-object tracking improvements.

## 2. System Configuration

| Parameter | Configuration |
|---|---|
| Feature | FOP-001 |
| Detector | YOLO11n |
| Detector Weights | Pretrained |
| Tracking Algorithm | Custom Kalman + Hungarian |
| Motion Model | Constant Velocity |
| Kalman State Dimension | 8 |
| Association Metric | Bounding Box IoU |
| Association IoU Threshold | 0.3 |
| Track Confirmation | 3 observations |
| Maximum Missed Frames | 5 |
| Execution Device | CPU |
| Evaluation Framework | TrackEval |

## 3. Dataset Configuration

| Parameter | Value |
|---|---|
| Dataset | KITTI Object Tracking |
| Camera | Left Color Camera |
| Development Sequences | 0000-0014 |
| Total Sequences | 15 |
| Total Frames | 5043 |
| Evaluated Classes | Car, Pedestrian |

Evaluation is performed using the KITTI-specific
preprocessing rules implemented in TrackEval.

These results represent a local development-set
evaluation and are not official KITTI leaderboard scores.

## 4. Tracking Evaluation Results

### 4.1 Combined Results

| Metric | Car | Pedestrian |
|---|---:|---:|
| HOTA | 35.827 | 17.227 |
| DetA | 37.631 | 15.331 |
| AssA | 35.495 | 20.131 |
| IDF1 | 47.265 | 18.700 |
| MOTA | 36.640 | -21.501 |
| MOTP | 69.180 | 68.320 |
| ID Switches | 612 | 123 |
| False Negatives | 7280 | 1279 |
| False Positives | 2079 | 751 |
| Fragmentations | 617 | 59 |

### 4.2 Tracking Statistics

| Statistic | Car | Pedestrian |
|---|---:|---:|
| Tracker Detections | 10536 | 1244 |
| Ground Truth Detections | 15737 | 1772 |
| Predicted Track IDs | 884 | 236 |
| Ground Truth Track IDs | 422 | 66 |

## 5. Observations

### 5.1 Car Tracking

- HOTA is 35.827%.
- Detection and association accuracy are both limited.
- 612 identity switches were recorded.
- 617 track fragmentations were recorded.
- False negatives exceed false positives.

### 5.2 Pedestrian Tracking

- HOTA is 17.227%.
- Detection accuracy is substantially lower than for cars.
- 123 identity switches were recorded.
- MOTA is negative due to accumulated tracking errors.
- Both detection and association require investigation.

## 6. Engineering Assessment

The baseline demonstrates that the complete perception
pipeline operates across multiple KITTI sequences.

However, tracking quality is not yet sufficient to
establish release readiness.

The evaluation results indicate potential limitations
in detection, data association, and track lifecycle
management.

The contribution of each component to the observed
errors has not yet been isolated.

## 7. Baseline Freeze

The following configuration is frozen for comparison:

- YOLO11n pretrained detector
- Eight-dimensional constant-velocity Kalman filter
- IoU-based Hungarian data association
- Association threshold: 0.3
- Minimum confirmation observations: 3
- Maximum missed frames: 5
- KITTI development sequences: 0000-0014
- KITTI TrackEval evaluation protocol

Future improvements shall be evaluated against
this configuration using the same dataset and
evaluation procedure.

## 8. Known Limitations

- Evaluation covers only the development dataset.
- Validation sequences 0015-0020 remain reserved.
- Detector accuracy has not been independently
  established using a complete detection AP protocol.
- Tracking performance has not been optimized.
- Real-time processing requirements have not been verified.
- Results are not directly comparable with official
  KITTI test-set leaderboard scores.

## 9. Reproducibility

Development sequence processing:

    bash run_development_sequences.sh

Tracking evaluation:

    ./run_trackeval.sh

Evaluation results:

    trackeval_development.log

The detector, tracker, dataset split, and evaluation
configuration must remain unchanged when reproducing
this baseline.

## 10. Conclusion

FOP-001 has achieved its first complete development-set
tracking evaluation.

The baseline provides measurable detection and
association performance for Car and Pedestrian classes.

Future development will focus on controlled improvements
to the perception pipeline, with each modification
compared against EXP-007.

## Status

BASELINE ESTABLISHED

### Baseline Git Revision

Repository: forward-object-perception

Commit:
72c6240a7bd3a87d455c7007ad3adedbce23a167

This revision identifies the source-code baseline
associated with EXP-007.

### TrackEval Version

Repository: JonathonLuiten/TrackEval

Source Revision:
12c8791b303e0a0b50f753af204249e622d0281a

### NumPy Compatibility

TrackEval was locally patched for compatibility with:

- NumPy 2.2.6
- SciPy 1.15.3
- Python 3.10.12

Compatibility Patch:
docs/patches/trackeval_numpy_compat.patch

Modified TrackEval Modules:

- trackeval/datasets/kitti_2d_box.py
- trackeval/metrics/hota.py
- trackeval/metrics/identity.py

The patch replaces deprecated NumPy type aliases
without intentionally modifying evaluation algorithms.