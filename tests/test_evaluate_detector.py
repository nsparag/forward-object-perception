"""
Feature: FOP-001
Component: Detector Evaluation

Purpose:
    Verify precision and recall calculations
    using controlled test inputs.
"""

import pytest

from src.evaluation.evaluate_detector import calculate_precision_recall


def test_precision_recall():
    """Verify precision and recall for known TP, FP, and FN."""

    tp = 80
    fp = 20
    fn = 20

    precision, recall = calculate_precision_recall(tp, fp, fn)

    assert precision == pytest.approx(0.8)
    assert recall == pytest.approx(0.8)


def test_precision_recall_zero_counts():
    """
    Verify that zero TP, FP, and FN values
    do not cause division-by-zero errors.
    """

    precision, recall = calculate_precision_recall(
        tp=0,
        fp=0,
        fn=0,
    )

    assert precision == 0.0
    assert recall == 0.0