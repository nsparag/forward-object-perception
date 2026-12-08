# Benchmark Definition

## Reference Dataset

FOP-001 v1.0 shall use the KITTI Object Tracking Benchmark as the
reference dataset for development and evaluation.

## Evaluation Classes

The initial evaluation shall focus on:

- Car
- Pedestrian

## Primary Tracking Metric

- HOTA (Higher Order Tracking Accuracy)

## Supporting Metrics

The following metrics shall be recorded to understand tracking
performance:

- DetA - Detection Accuracy
- AssA - Association Accuracy
- ID switches
- Fragmentation

## Runtime Metrics

The implementation shall also measure:

- Processing FPS
- Mean processing latency
- P95 processing latency

## Purpose

The benchmark provides a standardized and reproducible method for
measuring FOP-001 and comparing its performance against reference
tracking approaches.

## Dataset Split Strategy

The 21 KITTI training sequences shall be divided into
two non-overlapping groups.

### Development Set

Sequences: 0000 through 0014

Purpose:
- Detector development
- Parameter tuning
- Debugging
- Algorithm experimentation

### Validation Set

Sequences: 0015 through 0020

Purpose:
- Independent performance evaluation
- Regression comparison
- Detection and tracking quality assessment

### Data Leakage Prevention

- Dataset splitting shall be performed at sequence level.
- Frames from the same sequence shall not appear in both groups.
- Validation sequences shall not be used for parameter tuning.
- The split shall remain fixed for reproducible comparisons.

### Verified Dataset Statistics

| Dataset | Sequences | Frames |
|---|---|---:|
| Development | 0000-0014 | 5043 |
| Validation | 0015-0020 | 2965 |
| Total | 21 | 8008 |

The frame counts were verified using the KITTI dataset adapter.

The split is fixed at sequence level to prevent frames from
the same driving sequence appearing in both groups.

## Detection Evaluation Protocol

### Objective

Evaluate the YOLO11n baseline detector against KITTI
ground-truth annotations.

### Evaluation Classes

- CAR
- PEDESTRIAN

### Bounding Box Matching

Predicted and ground-truth bounding boxes shall be compared
using Intersection over Union (IoU).

An initial IoU threshold of 0.5 shall be used for matching.

### Evaluation Metrics

- Precision
- Recall
- Average Precision (AP) per class

### Evaluation Rules

- Each ground-truth object may match at most one prediction.
- Matching shall be performed within the same object class.
- Unmatched predictions shall be counted as false positives.
- Unmatched eligible ground-truth objects shall be counted
  as false negatives.
- KITTI ignore regions and class-specific evaluation rules
  shall be handled explicitly before reporting benchmark results.

### Evaluation Status

Protocol definition in progress.

Results shall not be presented as official KITTI benchmark
scores until the official evaluation rules are implemented.

## Evaluation Class Handling

### Status

Pending implementation.

### Observed Issue

During initial evaluation of KITTI sequence 0000, frame 0,
the following class differences were observed:

- KITTI Van versus detector CAR
- KITTI Cyclist versus detector PEDESTRIAN

### Engineering Decision

The evaluation implementation shall preserve original KITTI
ground-truth classes.

Class-specific neighboring categories and DontCare regions
shall be handled according to the official KITTI evaluation
protocol.

No class remapping shall be introduced solely to improve
reported detection accuracy.

### Restriction

Current TP, FP and FN results are preliminary diagnostics
and shall not be reported as official KITTI benchmark scores.

## KITTI Tracking Evaluation Preprocessing

Reference:
TrackEval - Kitti2DBox.get_preprocessed_seq_data()

### Evaluated Classes

- Car
- Pedestrian

### Distractor Classes

- Van for Car evaluation
- Person_sitting for Pedestrian evaluation

### Ground Truth Eligibility

Ground-truth objects are excluded when:

- Occlusion level > 2
- Truncation level > 0
- Object belongs to a distractor class

### Prediction Filtering

The evaluator removes:

- Predictions matched to distractor ground truth
- Predictions matched to ineligible ground truth
- Unmatched predictions with height <= 25 pixels
- Unmatched predictions overlapping more than 50% of
  their area with a DontCare region

### Association

- Hungarian assignment
- Bounding-box IoU threshold: 0.5
- Separate evaluation for Car and Pedestrian

### Engineering Decision

The official TrackEval implementation will be the reference
for KITTI tracking evaluation.

The project's simplified detection matcher will remain
a diagnostic utility and will not be used to claim official
KITTI benchmark performance.