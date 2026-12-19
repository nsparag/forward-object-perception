"""
Feature: FOP-001
Component: Deep SORT Kalman Filter

Purpose:
    Verify reference-style state and covariance initialization.
"""

import numpy as np

from src.tracker.deep_sort_kalman import DeepSortKalmanFilter


def test_deep_sort_initialization():
    """Verify state initialization from a bounding box."""

    bbox = (100.0, 50.0, 200.0, 150.0)

    kf = DeepSortKalmanFilter(bbox)

    # cx=150, cy=100, aspect_ratio=1, height=100
    expected_state = np.array([
        150.0, 100.0, 1.0, 100.0,
        0.0, 0.0, 0.0, 0.0,
    ])

    np.testing.assert_allclose(kf.x, expected_state)

    # Verify covariance and measurement matrix dimensions.
    assert kf.P.shape == (8, 8)
    assert kf.H.shape == (4, 8)

    # Reference Deep SORT initial covariance values.
    expected_variances = np.array([
        100.0,
        100.0,
        1e-4,
        100.0,
        39.0625,
        39.0625,
        1e-10,
        39.0625,
    ])

    np.testing.assert_allclose(
        np.diag(kf.P),
        expected_variances,
    )


def test_invalid_bounding_box():
    """Verify rejection of zero-height bounding boxes."""

    import pytest

    with pytest.raises(ValueError):
        DeepSortKalmanFilter(
            (100.0, 50.0, 200.0, 50.0)
        )

def test_deep_sort_prediction():
    """
    Verify constant-velocity prediction using
    the reference Deep SORT frame-based model.
    """

    kf = DeepSortKalmanFilter(
        (100.0, 50.0, 200.0, 150.0)
    )

    # Set horizontal velocity to 5 pixels per frame.
    kf.x[4] = 5.0

    initial_variance = kf.P[0, 0]

    # Predict one frame ahead.
    kf.predict(dt=1.0)

    expected_state = np.array([
        155.0, 100.0, 1.0, 100.0,
        5.0, 0.0, 0.0, 0.0,
    ])

    np.testing.assert_allclose(kf.x, expected_state)

    # Prediction should increase position uncertainty.
    assert kf.P[0, 0] > initial_variance

    # Covariance must remain symmetric.
    np.testing.assert_allclose(
        kf.P,
        kf.P.T,
        atol=1e-10,
    )

def test_deep_sort_measurement_update():
    """
    Verify that a new detection corrects the predicted
    state and reduces position uncertainty.
    """

    kf = DeepSortKalmanFilter(
        (100.0, 50.0, 200.0, 150.0)
    )

    # Predict one frame ahead.
    kf.predict(dt=1.0)

    predicted_cx = kf.x[0]
    predicted_variance = kf.P[0, 0]

    # New detection shifted 10 pixels to the right.
    measurement = (110.0, 50.0, 210.0, 150.0)

    kf.update(measurement)

    # Corrected position moves toward the measurement.
    assert predicted_cx < kf.x[0] < 160.0

    # Measurement update reduces position uncertainty.
    assert kf.P[0, 0] < predicted_variance

    # Covariance remains symmetric.
    np.testing.assert_allclose(
        kf.P,
        kf.P.T,
        atol=1e-10,
    )

def test_deep_sort_bounding_box_conversion():
    """
    Verify conversion from Deep SORT state
    back to the standard bounding-box format.
    """

    bbox = (100.0, 50.0, 200.0, 150.0)

    kf = DeepSortKalmanFilter(bbox)

    # Initial conversion must reproduce the input box.
    np.testing.assert_allclose(
        kf.get_bbox(),
        bbox,
        atol=1e-6,
    )

    # Simulate horizontal motion of 5 pixels per frame.
    kf.x[4] = 5.0
    kf.predict(dt=1.0)

    expected_bbox = (105.0, 50.0, 205.0, 150.0)

    np.testing.assert_allclose(
        kf.get_bbox(),
        expected_bbox,
        atol=1e-6,
    )
