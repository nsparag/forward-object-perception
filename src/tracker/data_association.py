"""
Feature: FOP-001
Module: Multi-Object Data Association

Purpose:
    Associate existing object tracks with detections
    from the current camera frame.

Responsibilities:
    - Calculate IoU between predicted track bounding boxes
      and current detections.
    - Construct the association cost matrix.
    - Perform one-to-one Hungarian assignment.
    - Reject matches below the configured IoU threshold.
    - Identify unmatched tracks and detections.

Inputs:
    - Predicted track bounding boxes and object classes.
    - Current-frame Detection objects.

Outputs:
    - Matched track/detection index pairs.
    - Unmatched track indices.
    - Unmatched detection indices.

Design Constraints:
    - Association shall respect object classes.
    - Each track and detection may participate in at most one match.
    - This component shall remain independent of KITTI and YOLO.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.evaluation.iou import calculate_iou
from src.interfaces.detection import Detection


def associate_detections(
    track_boxes: list[tuple[float, float, float, float]],
    track_classes: list[str],
    detections: list[Detection],
    iou_threshold: float = 0.3,
    gating_distances: np.ndarray | None = None,
    gating_threshold: float = 9.488,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """
    Associate predicted tracks with current-frame detections.

    Args:
        track_boxes: Predicted bounding boxes of existing tracks.
        track_classes: Object class associated with each track.
        detections: Current-frame detections.
        iou_threshold: Minimum IoU required for a valid match.

    Returns:
        matches: List of (track_index, detection_index) pairs.
        unmatched_tracks: Indices of tracks without valid matches.
        unmatched_detections: Indices of unused detections.

    Notes:
        - Hungarian assignment provides one-to-one association.
        - Class mismatches are prohibited.
        - IoU threshold is provisional and requires validation.
    """

    num_tracks = len(track_boxes)
    num_detections = len(detections)

    if len(track_classes) != num_tracks:
        raise ValueError(
            "track_boxes and track_classes must have equal lengths"
        )

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")

    # Handle empty inputs without invoking the assignment solver.
    if num_tracks == 0 or num_detections == 0:
        return (
            [],
            list(range(num_tracks)),
            list(range(num_detections)),
        )

    # Initialize association costs.
    # Cost = 1 - IoU for valid same-class pairs.
    cost_matrix = np.full(
        (num_tracks, num_detections),
        np.inf,
        dtype=float,
    )

    for track_idx in range(num_tracks):
        for det_idx, detection in enumerate(detections):

            # Never associate objects of different classes.
            if track_classes[track_idx] != detection.object_class:
                continue

            iou = calculate_iou(
                track_boxes[track_idx],
                detection.bbox,
            )

            # Reject associations with insufficient bounding-box overlap.
            if iou < iou_threshold:
                continue

            # Apply Mahalanobis gating when distances are provided.
            if gating_distances is not None:
                distance = gating_distances[track_idx, det_idx]

                # Reject statistically inconsistent associations.
                if not np.isfinite(distance) or distance > gating_threshold:
                    continue

            # Preserve the original IoU-based assignment cost.
            cost_matrix[track_idx, det_idx] = 1.0 - iou

    # SciPy's assignment solver supports infinite costs,
    # but an entirely infeasible row/column can prevent
    # a complete assignment. Replace forbidden pairs with
    # a large finite penalty before solving.
    solver_cost = np.where(
        np.isfinite(cost_matrix),
        cost_matrix,
        1e6,
    )

    row_indices, col_indices = linear_sum_assignment(solver_cost)

    matches = []

    for track_idx, det_idx in zip(row_indices, col_indices):
        if np.isfinite(cost_matrix[track_idx, det_idx]):
            matches.append((int(track_idx), int(det_idx)))

    matched_tracks = {track_idx for track_idx, _ in matches}
    matched_detections = {det_idx for _, det_idx in matches}

    unmatched_tracks = [
        idx for idx in range(num_tracks)
        if idx not in matched_tracks
    ]

    unmatched_detections = [
        idx for idx in range(num_detections)
        if idx not in matched_detections
    ]

    return matches, unmatched_tracks, unmatched_detections