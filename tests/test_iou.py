"""
Feature: FOP-001
Component: Bounding Box IoU

Purpose:
    Verify IoU calculations for normal and edge cases.
"""

import pytest

from src.evaluation.iou import calculate_iou


def test_identical_boxes():
    """Identical bounding boxes must have IoU = 1."""
    box = (10.0, 10.0, 50.0, 50.0)

    assert calculate_iou(box, box) == pytest.approx(1.0)


def test_non_overlapping_boxes():
    """Non-overlapping bounding boxes must have IoU = 0."""
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (20.0, 20.0, 30.0, 30.0)

    assert calculate_iou(box_a, box_b) == pytest.approx(0.0)


def test_partially_overlapping_boxes():
    """Verify IoU for partially overlapping boxes."""
    box_a = (0.0, 0.0, 20.0, 20.0)
    box_b = (10.0, 10.0, 30.0, 30.0)

    # Intersection = 100
    # Union = 400 + 400 - 100 = 700
    expected_iou = 100.0 / 700.0

    assert calculate_iou(box_a, box_b) == pytest.approx(expected_iou)


def test_zero_area_box():
    """A zero-area bounding box must produce IoU = 0."""
    box_a = (10.0, 10.0, 10.0, 30.0)
    box_b = (0.0, 0.0, 50.0, 50.0)

    assert calculate_iou(box_a, box_b) == pytest.approx(0.0)


def test_iou_symmetry():
    """IoU(A, B) must equal IoU(B, A)."""
    box_a = (0.0, 0.0, 20.0, 20.0)
    box_b = (10.0, 10.0, 30.0, 30.0)

    assert calculate_iou(box_a, box_b) == pytest.approx(
        calculate_iou(box_b, box_a)
    )
