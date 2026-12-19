"""
Feature: FOP-001
Component: Multi-Object Data Association

Purpose:
    Verify correct association between predicted tracks
    and current-frame detections.
"""

from src.tracker.data_association import associate_detections
from src.interfaces.detection import Detection
import numpy as np

def test_perfect_association():
    """
    Verify that two tracks are correctly associated
    with their corresponding detections.
    """

    track_boxes = [
        (10.0, 10.0, 50.0, 50.0),
        (100.0, 100.0, 150.0, 150.0),
    ]

    track_classes = ["CAR", "PEDESTRIAN"]

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(10.0, 10.0, 50.0, 50.0),
        ),
        Detection(
            object_class="PEDESTRIAN",
            confidence=0.90,
            bbox=(100.0, 100.0, 150.0, 150.0),
        ),
    ]

    matches, unmatched_tracks, unmatched_detections = (
        associate_detections(
            track_boxes,
            track_classes,
            detections,
        )
    )

    assert matches == [(0, 0), (1, 1)]
    assert unmatched_tracks == []
    assert unmatched_detections == []

def test_class_mismatch_association():
    """
    Verify that tracks and detections belonging to
    different object classes cannot be associated.
    """

    track_boxes = [
        (10.0, 10.0, 50.0, 50.0),
    ]

    track_classes = ["CAR"]

    detections = [
        Detection(
            object_class="PEDESTRIAN",
            confidence=0.95,
            bbox=(10.0, 10.0, 50.0, 50.0),
        ),
    ]

    matches, unmatched_tracks, unmatched_detections = (
        associate_detections(
            track_boxes,
            track_classes,
            detections,
        )
    )

    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_detections == [0]

def test_low_iou_association():
    """
    Verify that a detection is not associated with a track
    when IoU is below the configured threshold.
    """

    track_boxes = [
        (10.0, 10.0, 50.0, 50.0),
    ]

    track_classes = ["CAR"]

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(100.0, 100.0, 150.0, 150.0),
        ),
    ]

    matches, unmatched_tracks, unmatched_detections = (
        associate_detections(
            track_boxes,
            track_classes,
            detections,
            iou_threshold=0.3,
        )
    )

    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_detections == [0]

def test_empty_association_inputs():
    """
    Verify that association handles empty track and
    detection lists without errors.
    """

    # No tracks and no detections.
    matches, unmatched_tracks, unmatched_detections = (
        associate_detections([], [], [])
    )

    assert matches == []
    assert unmatched_tracks == []
    assert unmatched_detections == []

    # One existing track, but no detections.
    matches, unmatched_tracks, unmatched_detections = (
        associate_detections(
            [(10.0, 10.0, 50.0, 50.0)],
            ["CAR"],
            [],
        )
    )

    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_detections == []

def test_mahalanobis_gating():
    """
    Verify that Mahalanobis gating rejects a match
    even when bounding-box IoU is sufficient.
    """

    track_boxes = [
        (100.0, 50.0, 200.0, 150.0),
    ]

    track_classes = ["CAR"]

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(100.0, 50.0, 200.0, 150.0),
        )
    ]

    # IoU = 1.0, but Mahalanobis distance exceeds the gate.
    gating_distances = np.array([[15.0]])

    matches, unmatched_tracks, unmatched_detections = (
        associate_detections(
            track_boxes,
            track_classes,
            detections,
            iou_threshold=0.3,
            gating_distances=gating_distances,
            gating_threshold=9.488,
        )
    )

    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_detections == [0]