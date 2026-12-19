"""
Feature: FOP-001
Module: Bounding Box Kalman Filter

Purpose:
    Estimate and predict the state of a tracked object
    using a constant-velocity motion model.

State Vector:
    x = [cx, cy, w, h, vx, vy, vw, vh]

Measurement Vector:
    z = [cx, cy, w, h]

Responsibilities:
    - Initialize state from a detected bounding box.
    - Predict object state using elapsed time (dt).
    - Update state using a new detection.
    - Maintain state estimation uncertainty.
    - Provide predicted bounding boxes for data association.

Design:
    This component shall remain independent of YOLO,
    KITTI, and the multi-object track manager.

    Each active track will maintain its own Kalman filter.
"""

import numpy as np


class BoundingBoxKalmanFilter:
    """
    Constant-velocity Kalman filter for 2D bounding-box tracking.

    State:
        [cx, cy, w, h, vx, vy, vw, vh]

    Measurement:
        [cx, cy, w, h]
    """

    def __init__(
        self,
        bbox: tuple[float, float, float, float],
    ):
        """
        Initialize the filter using a detected bounding box.

        Args:
            bbox:
                Bounding box in (xmin, ymin, xmax, ymax) format.
        """

        xmin, ymin, xmax, ymax = bbox

        # Convert bounding-box corners to center and dimensions.
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        width = xmax - xmin
        height = ymax - ymin

        # Initialize position and size from the measurement.
        # Initial velocities are unknown and assumed zero.
        self.x = np.array(
            [cx, cy, width, height, 0.0, 0.0, 0.0, 0.0],
            dtype=float,
        )

        # Initial state covariance.
        # Velocity uncertainty is larger because velocity
        # cannot be determined from a single detection.
        self.P = np.diag(
            [10.0, 10.0, 10.0, 10.0,
             100.0, 100.0, 100.0, 100.0]
        )

        # Measurement matrix:
        # The detector observes center, width, and height.
        self.H = np.zeros((4, 8), dtype=float)
        self.H[:4, :4] = np.eye(4)

        # Initial measurement noise covariance.
        # These values are provisional and require calibration.
        self.R = np.eye(4) * 10.0

    def predict(self, dt: float) -> None:
        """
        Predict the bounding-box state after elapsed time dt.

        Args:
            dt: Time interval in seconds.

        Raises:
            ValueError: If dt is not positive.
        """

        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        # Constant-velocity state transition matrix.
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt

        # Process noise based on a constant-velocity model
        # driven by independent acceleration disturbances.
        # The acceleration variance is provisional.
        acceleration_variance = 10.0

        Q = np.zeros((8, 8))

        for i in range(4):
            Q[i, i] = dt**4 / 4.0
            Q[i, i + 4] = dt**3 / 2.0
            Q[i + 4, i] = dt**3 / 2.0
            Q[i + 4, i + 4] = dt**2

        Q *= acceleration_variance

        # Predict state and estimation uncertainty.
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(
        self,
        bbox: tuple[float, float, float, float],
    ) -> None:
        """
        Correct the predicted state using a detected bounding box.

        Args:
            bbox: Measured box in (xmin, ymin, xmax, ymax) format.

        The Joseph covariance update is used to improve
        numerical stability.
        """

        xmin, ymin, xmax, ymax = bbox

        # Convert bounding-box corners into measurement coordinates.
        z = np.array([
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            xmax - xmin,
            ymax - ymin,
        ])

        # Measurement innovation.
        innovation = z - self.H @ self.x

        # Innovation covariance.
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain, computed without explicitly inverting S.
        K = np.linalg.solve(
            S,
            self.H @ self.P,
        ).T

        # Correct the state estimate.
        self.x = self.x + K @ innovation

        # Joseph-form covariance update.
        I = np.eye(8)
        A = I - K @ self.H

        self.P = A @ self.P @ A.T + K @ self.R @ K.T

    def gating_distance(
        self,
        bbox: tuple[float, float, float, float],
    ) -> float:
        """
        Calculate squared Mahalanobis distance between
        a detection and the predicted Kalman state.

        Args:
            bbox: Detection bounding box (xmin, ymin, xmax, ymax).

        Returns:
            Squared Mahalanobis distance.

        Note:
            Smaller values indicate better statistical
            agreement with the predicted track state.
        """

        xmin, ymin, xmax, ymax = bbox

        # Convert detection to Kalman measurement coordinates.
        z = np.array([
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            xmax - xmin,
            ymax - ymin,
        ])

        # Difference between detection and predicted measurement.
        innovation = z - self.H @ self.x

        # Predicted measurement uncertainty.
        S = self.H @ self.P @ self.H.T + self.R

        # Squared Mahalanobis distance.
        distance = innovation @ np.linalg.solve(S, innovation)

        return float(distance)

    def get_innovation(
        self,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray:
        """
        Return the measurement innovation for a detection.

        Innovation = Measurement - Predicted Measurement

        Args:
            bbox: Detection bounding box (xmin, ymin, xmax, ymax).

        Returns:
            Innovation vector [dcx, dcy, dw, dh].
        """

        # Convert bounding box to measurement coordinates.
        xmin, ymin, xmax, ymax = bbox

        z = np.array([
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            xmax - xmin,
            ymax - ymin,
        ])

        # Calculate innovation using the predicted Kalman state.
        return z - self.H @ self.x

    def get_bbox(self) -> tuple[float, float, float, float]:
        """
        Convert the estimated state into a bounding box.

        Returns:
            Bounding box in (xmin, ymin, xmax, ymax) format.
        """

        cx, cy, width, height = self.x[:4]

        width = max(0.0, width)
        height = max(0.0, height)

        return (
            float(cx - width / 2.0),
            float(cy - height / 2.0),
            float(cx + width / 2.0),
            float(cy + height / 2.0),
        )
