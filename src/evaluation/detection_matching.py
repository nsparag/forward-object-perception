"""
Feature: FOP-001
Module: Detection-to-Ground-Truth Matching

Purpose:
    Match predicted object detections against ground-truth
    annotations to support detection performance evaluation.

Responsibilities:
    - Match detections and ground truth by object class.
    - Calculate bounding-box IoU.
    - Enforce one-to-one matching.
    - Identify true positives, false positives, and false negatives.

Evaluation:
    Initial matching threshold: IoU >= 0.5.

    KITTI-specific ignore regions and evaluation rules
    will be handled separately.

Design Constraint:
    This module belongs to the evaluation pipeline.
    It must not be used by the production detector or tracker.
"""

from src.evaluation.iou import calculate_iou
from src.interfaces.detection import Detection
from src.interfaces.ground_truth import GroundTruthObject


def match_detections(
    detections: list[Detection],
    ground_truth: list[GroundTruthObject],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """
    Match predictions with ground-truth objects.

    Returns:
        (true_positives, false_positives, false_negatives)

    Notes:
        - Predictions are processed in descending confidence order.
        - Matching requires the same object class.
        - Each ground-truth object can be matched only once.
        - KITTI-specific ignore rules are not yet implemented.
    """

    # Evaluate only the two supported classes.
    supported_classes = {"CAR", "PEDESTRIAN"}

    eligible_gt = [
        obj for obj in ground_truth
        if obj.object_class.upper() in supported_classes
    ]

    eligible_detections = [
        det for det in detections
        if det.object_class.upper() in supported_classes
    ]

    # Higher-confidence predictions receive matching priority.
    eligible_detections.sort(
        key=lambda det: det.confidence,
        reverse=True,
    )

    matched_gt = set()
    true_positives = 0
    false_positives = 0

    for detection in eligible_detections:
        best_iou = iou_threshold
        best_match = None

        # Find the best unmatched ground-truth object.
        for index, gt in enumerate(eligible_gt):
            if index in matched_gt:
                continue

            if detection.object_class.upper() != gt.object_class.upper():
                continue

            iou = calculate_iou(detection.bbox, gt.bbox)

            if iou >= best_iou:
                best_iou = iou
                best_match = index

        if best_match is not None:
            matched_gt.add(best_match)
            true_positives += 1
        else:
            false_positives += 1

    false_negatives = len(eligible_gt) - len(matched_gt)

    return true_positives, false_positives, false_negatives