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

def calculate_precision_recall(
    tp: int,
    fp: int,
    fn: int,
) -> tuple[float, float]:
    """
    Calculate detection precision and recall.

    Args:
        tp: Number of true positives.
        fp: Number of false positives.
        fn: Number of false negatives.

    Returns:
        Tuple containing (precision, recall).

    Zero denominators produce 0.0.
    """

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return precision, recall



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

        # Calculate metrics using the verified utility function.
    precision, recall = calculate_precision_recall(
        total_tp,
        total_fp,
        total_fn,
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
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate FOP-001 detector on KITTI"
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Path to KITTI dataset root",
    )

    parser.add_argument(
        "--sequence",
        required=True,
        help="KITTI sequence identifier, e.g. 0000",
    )

    args = parser.parse_args()

    evaluate_sequence(
        dataset_root=args.dataset_root,
        sequence=args.sequence,
    )