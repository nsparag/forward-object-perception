"""
Feature: FOP-001
Module: Detector Evaluation

Purpose:
    Evaluate the YOLO11n baseline on a KITTI tracking sequence.

Responsibilities:
    - Load KITTI camera frames and ground-truth annotations.
    - Run object detection.
    - Match detections against ground truth.
    - Aggregate TP, FP, and FN.
    - Calculate preliminary precision and recall.

Limitations:
    This uses the project's simplified detection matcher.
    KITTI-specific ignore rules are not implemented.
    Results must not be reported as official KITTI scores.
"""

from src.dataset.kitti_adapter import KittiAdapter
from src.dataset.kitti_labels import KittiLabels
from src.detector.yolo_detector import YoloDetector
from src.evaluation.detection_matching import match_detections


def evaluate_sequence(dataset_root: str, sequence: str) -> None:
    """Evaluate the detector across one complete KITTI sequence."""

    adapter = KittiAdapter(dataset_root, sequence)
    labels = KittiLabels(dataset_root, sequence)
    detector = YoloDetector()

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for index in range(len(adapter)):
        frame = adapter.get_frame(index)

        detections = detector.detect(frame)
        ground_truth = labels.get_frame_annotations(frame.frame_id)

        tp, fp, fn = match_detections(detections, ground_truth)

        total_tp += tp
        total_fp += fp
        total_fn += fn

    # Avoid division by zero when no predictions or GT exist.
    precision_denominator = total_tp + total_fp
    recall_denominator = total_tp + total_fn

    precision = (
        total_tp / precision_denominator
        if precision_denominator > 0 else 0.0
    )

    recall = (
        total_tp / recall_denominator
        if recall_denominator > 0 else 0.0
    )

    print(f"Sequence: {sequence}")
    print(f"Frames: {len(adapter)}")
    print(f"TP: {total_tp}")
    print(f"FP: {total_fp}")
    print(f"FN: {total_fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print("Evaluation: Preliminary, not official KITTI")


if __name__ == "__main__":
    evaluate_sequence(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )