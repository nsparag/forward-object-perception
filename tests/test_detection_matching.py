"""
Feature: FOP-001
Component: Detection-to-Ground-Truth Matching

Purpose:
    Verify correct one-to-one matching between
    detector predictions and ground-truth annotations.
"""

from src.evaluation.detection_matching import match_detections
from src.interfaces.detection import Detection
from src.interfaces.ground_truth import GroundTruthObject


def test_perfect_detection_match():
    """
    Verify that a prediction matching a ground-truth
    object produces one true positive.
    """

    ground_truth = [
        GroundTruthObject(
            frame_id=0,
            track_id=1,
            object_class="Car",
            bbox=(10.0, 10.0, 50.0, 50.0),
            occlusion=0,
            truncation=0.0,
        )
    ]

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(10.0, 10.0, 50.0, 50.0),
        )
    ]

    tp, fp, fn = match_detections(detections, ground_truth)

    assert tp == 1
    assert fp == 0
    assert fn == 0

def test_duplicate_detections():
    """
    Verify that two detections of the same object
    cannot both be counted as true positives.

    Expected:
        One true positive and one false positive.
    """

    ground_truth = [
        GroundTruthObject(
            frame_id=0,
            track_id=1,
            object_class="Car",
            bbox=(10.0, 10.0, 50.0, 50.0),
            occlusion=0,
            truncation=0.0,
        )
    ]

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(10.0, 10.0, 50.0, 50.0),
        ),
        Detection(
            object_class="CAR",
            confidence=0.85,
            bbox=(10.0, 10.0, 50.0, 50.0),
        ),
    ]

    tp, fp, fn = match_detections(detections, ground_truth)

    assert tp == 1
    assert fp == 1
    assert fn == 0

def test_missing_detection():
    """
    Verify that an undetected ground-truth object
    is counted as a false negative.
    """

    ground_truth = [
        GroundTruthObject(
            frame_id=0,
            track_id=1,
            object_class="Pedestrian",
            bbox=(10.0, 10.0, 50.0, 80.0),
            occlusion=0,
            truncation=0.0,
        )
    ]

    # No detections were produced.
    detections = []

    tp, fp, fn = match_detections(detections, ground_truth)

    assert tp == 0
    assert fp == 0
    assert fn == 1

def test_false_positive_detection():
    """
    Verify that a detection without a corresponding
    ground-truth object is counted as a false positive.
    """

    ground_truth = []

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.90,
            bbox=(10.0, 10.0, 50.0, 50.0),
        )
    ]

    tp, fp, fn = match_detections(detections, ground_truth)

    assert tp == 0
    assert fp == 1
    assert fn == 0

def test_class_mismatch():
    """
    Verify that detections cannot match ground-truth
    objects belonging to a different class.
    """

    ground_truth = [
        GroundTruthObject(
            frame_id=0,
            track_id=1,
            object_class="Pedestrian",
            bbox=(10.0, 10.0, 50.0, 80.0),
            occlusion=0,
            truncation=0.0,
        )
    ]

    detections = [
        Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(10.0, 10.0, 50.0, 80.0),
        )
    ]

    tp, fp, fn = match_detections(detections, ground_truth)

    assert tp == 0
    assert fp == 1
    assert fn == 1