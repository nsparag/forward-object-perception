"""
Feature: FOP-001
Component: Bounding Box Kalman Filter

Purpose:
    Verify initialization and state estimation behavior
    of the bounding-box tracking filter.
"""

import numpy as np

from src.tracker.kalman_filter import BoundingBoxKalmanFilter


def test_kalman_filter_initialization():
    """
    Verify that a bounding box initializes the
    Kalman filter state correctly.
    """

    bbox = (100.0, 50.0, 200.0, 150.0)

    kf = BoundingBoxKalmanFilter(bbox)

    # Expected state:
    # cx=150, cy=100, width=100, height=100
    # Initial velocities are zero.
    expected_state = np.array(
        [150.0, 100.0, 100.0, 100.0,
         0.0, 0.0, 0.0, 0.0]
    )

    np.testing.assert_allclose(kf.x, expected_state)

    # Verify covariance and measurement matrix dimensions.
    assert kf.P.shape == (8, 8)
    assert kf.H.shape == (4, 8)
    assert kf.R.shape == (4, 4)

def test_kalman_filter_prediction():
    """
    Verify constant-velocity state prediction.

    A known velocity is assigned to the filter.
    After 0.1 seconds, the predicted position
    should follow the constant-velocity model.
    """

    bbox = (100.0, 50.0, 200.0, 150.0)
    kf = BoundingBoxKalmanFilter(bbox)

    # Set known velocities in pixels per second.
    kf.x[4] = 20.0  # vx
    kf.x[5] = 10.0  # vy

    # Predict after 0.1 seconds.
    kf.predict(dt=0.1)

    expected_state = np.array([
        152.0,  # cx = 150 + 20 * 0.1
        101.0,  # cy = 100 + 10 * 0.1
        100.0,  # width unchanged
        100.0,  # height unchanged
        20.0,   # vx unchanged
        10.0,   # vy unchanged
        0.0,    # vw unchanged
        0.0,    # vh unchanged
    ])

    np.testing.assert_allclose(
        kf.x,
        expected_state,
        rtol=1e-6,
        atol=1e-6,
    )

    # Verify covariance remains symmetric.
    np.testing.assert_allclose(
        kf.P,
        kf.P.T,
        atol=1e-10,
    )

def test_kalman_filter_update():
    """
    Verify that a new measurement corrects the predicted state
    and reduces position uncertainty.
    """

    kf = BoundingBoxKalmanFilter(
        (100.0, 50.0, 200.0, 150.0)
    )

    # Predict the next state.
    kf.predict(dt=0.1)

    predicted_cx = kf.x[0]
    predicted_variance = kf.P[0, 0]

    # New detection is shifted 10 pixels to the right.
    measurement = (110.0, 50.0, 210.0, 150.0)

    kf.update(measurement)

    # Corrected center should move toward the measurement.
    assert predicted_cx < kf.x[0] < 160.0

    # Measurement update should reduce position uncertainty.
    assert kf.P[0, 0] < predicted_variance

    # Covariance should remain symmetric.
    np.testing.assert_allclose(
        kf.P,
        kf.P.T,
        atol=1e-10,
    )

def test_kalman_invalid_dt():
    """
    Verify that the Kalman filter rejects invalid
    prediction time intervals.
    """

    import pytest

    kf = BoundingBoxKalmanFilter(
        (100.0, 50.0, 200.0, 150.0)
    )

    for dt in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            kf.predict(dt)

def test_kalman_gating_distance():
    """
    Verify that Mahalanobis distance increases when
    a detection moves away from the predicted state.
    """

    kf = BoundingBoxKalmanFilter(
        (100.0, 50.0, 200.0, 150.0)
    )

    kf.predict(dt=0.1)

    # Detection matches the predicted bounding box.
    same_bbox = (100.0, 50.0, 200.0, 150.0)

    # Detection is slightly displaced.
    nearby_bbox = (102.0, 50.0, 202.0, 150.0)

    # Detection is far from the predicted track.
    distant_bbox = (300.0, 50.0, 400.0, 150.0)

    d_same = kf.gating_distance(same_bbox)
    d_near = kf.gating_distance(nearby_bbox)
    d_far = kf.gating_distance(distant_bbox)

    # Identical measurement has zero innovation.
    np.testing.assert_allclose(d_same, 0.0, atol=1e-10)

    # Distance increases with measurement displacement.
    assert 0.0 <= d_same < d_near < d_far

    # Distant detection should exceed the provisional gate.
    assert d_far > 9.488

def test_kalman_innovation():
    """
    Verify that innovation represents the difference
    between measurement and predicted state.
    """

    kf = BoundingBoxKalmanFilter(
        (100.0, 50.0, 200.0, 150.0)
    )

    kf.predict(dt=0.1)

    # Measurement shifted 10 pixels to the right.
    measurement = (110.0, 50.0, 210.0, 150.0)

    innovation = kf.get_innovation(measurement)

    expected = np.array([
        10.0,  # Horizontal center difference
        0.0,   # Vertical center difference
        0.0,   # Width difference
        0.0,   # Height difference
    ])

    np.testing.assert_allclose(innovation, expected)