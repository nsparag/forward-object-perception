"""
Feature: FOP-001
Module: Deep SORT Kalman Filter

Purpose:
    Implement the reference Deep SORT motion model
    with height-dependent state uncertainty.

State:
    [cx, cy, aspect_ratio, height,
     vx, vy, va, vh]

Reference:
    github.com/nwojke/deep_sort
"""

import numpy as np


class DeepSortKalmanFilter:
    """Eight-dimensional constant-velocity bounding-box filter."""

    def __init__(
        self,
        bbox: tuple[float, float, float, float],
    ):
        """
        Initialize state and covariance from a detection.

        Args:
            bbox: (xmin, ymin, xmax, ymax).
        """

        xmin, ymin, xmax, ymax = bbox

        width = xmax - xmin
        height = ymax - ymin

        if width <= 0 or height <= 0:
            raise ValueError("Bounding box must have positive dimensions")

        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        aspect_ratio = width / height

        # Reference Deep SORT uncertainty scaling.
        self.std_weight_position = 1.0 / 20
        self.std_weight_velocity = 1.0 / 160

        # Initial velocity is unknown.
        self.x = np.array(
            [cx, cy, aspect_ratio, height, 0.0, 0.0, 0.0, 0.0],
            dtype=float,
        )

        # Initial standard deviations follow Deep SORT.
        std = [
            2 * self.std_weight_position * height,
            2 * self.std_weight_position * height,
            1e-2,
            2 * self.std_weight_position * height,
            10 * self.std_weight_velocity * height,
            10 * self.std_weight_velocity * height,
            1e-5,
            10 * self.std_weight_velocity * height,
        ]

        self.P = np.diag(np.square(std))

        # Detector observes the first four state variables.
        self.H = np.zeros((4, 8), dtype=float)
        self.H[:4, :4] = np.eye(4)

    def predict(self, dt: float = 1.0) -> None:
        """
        Predict the next state using the Deep SORT motion model.

        Args:
            dt: Time interval in frame units.
                Default 1.0 follows the reference implementation.

        The process noise scales with bounding-box height.
        """

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")

        # Constant-velocity state transition.
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt

        # Use positive height for uncertainty scaling.
        h = max(1.0, self.x[3])

        # Reference Deep SORT process-noise standard deviations.
        std = [
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-2,
            self.std_weight_position * h,
            self.std_weight_velocity * h,
            self.std_weight_velocity * h,
            1e-5,
            self.std_weight_velocity * h,
        ]

        Q = np.diag(np.square(std))

        # Kalman prediction.
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(
        self,
        bbox: tuple[float, float, float, float],
    ) -> None:
        """
        Correct the predicted state using a detected bounding box.

        Measurement uncertainty scales with object height,
        following the Deep SORT motion model.
        """

        xmin, ymin, xmax, ymax = bbox

        width = xmax - xmin
        height = ymax - ymin

        if width <= 0 or height <= 0:
            raise ValueError("Bounding box must have positive dimensions")

        # Convert bounding box to [cx, cy, aspect_ratio, height].
        z = np.array([
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            width / height,
            height,
        ])

        # Measurement noise based on predicted object height.
        h = max(1.0, self.x[3])

        std = [
            self.std_weight_position * h,
            self.std_weight_position * h,
            1e-1,
            self.std_weight_position * h,
        ]

        R = np.diag(np.square(std))

        # Calculate innovation and innovation covariance.
        innovation = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R

        # Calculate Kalman gain without explicit matrix inversion.
        K = np.linalg.solve(S, self.H @ self.P).T

        # Correct state estimate.
        self.x = self.x + K @ innovation

        # Joseph-form covariance update for numerical stability.
        I = np.eye(8)
        A = I - K @ self.H

        self.P = A @ self.P @ A.T + K @ R @ K.T
    
    def get_bbox(self) -> tuple[float, float, float, float]:
        """
        Convert the estimated Deep SORT state into a bounding box.

        Returns:
            Bounding box in (xmin, ymin, xmax, ymax) format.
        """

        cx, cy, aspect_ratio, height = self.x[:4]

        # Ensure the estimated dimensions remain positive.
        height = max(1e-6, height)
        width = max(1e-6, aspect_ratio * height)

        return (
            float(cx - width / 2.0),
            float(cy - height / 2.0),
            float(cx + width / 2.0),
            float(cy + height / 2.0),
        )