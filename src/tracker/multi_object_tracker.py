"""
Feature: FOP-001
Module: Multi-Object Tracker

Purpose:
    Maintain persistent identities for multiple road users
    across consecutive camera frames.

Responsibilities:
    - Predict existing tracks using Kalman filters.
    - Associate detections with predicted tracks.
    - Update matched tracks.
    - Initialize tracks for unmatched detections.
    - Manage track lifecycle.
    - Publish standard TrackedObject outputs.

Input:
    List[Detection], timestamp

Output:
    List[TrackedObject]

Design:
    Detection -> Kalman Prediction -> Data Association
              -> Track Management -> TrackedObject List

Constraints:
    - No dependency on KITTI ground truth.
    - No dependency on YOLO-specific data structures.
    - Track IDs must remain unique within a sequence.
    - Tracker state must reset between sequences.
"""

from src.interfaces.detection import Detection
from src.interfaces.tracked_object import TrackState
from src.tracker.kalman_filter import BoundingBoxKalmanFilter


class Track:
    """
    Represents one internally maintained object track.

    Each track owns its Kalman filter and lifecycle information.
    """

    def __init__(self, track_id: int, detection: Detection):
        """
        Initialize a tentative track from a detection.

        Args:
            track_id: Unique identifier assigned by the tracker.
            detection: Detection used to initialize the track.
        """

        self.track_id = track_id
        self.object_class = detection.object_class
        self.confidence = detection.confidence

        # Each track maintains an independent motion estimator.
        self.kf = BoundingBoxKalmanFilter(detection.bbox)

        # New tracks must be confirmed before normal publication.
        self.state = TrackState.TENTATIVE

        # Track age and consecutive observation count.
        self.age = 1
        self.hits = 1

        # Number of consecutive frames without an associated detection.
        self.missed_frames = 0

    def predict(self, dt: float) -> None:
        """
        Predict the track state using its Kalman filter.

        Args:
            dt: Elapsed time since the previous frame, in seconds.

        Responsibilities:
            - Predict the object's bounding-box state.
            - Update the track age.

        Note:
            Prediction does not count as a successful detection.
            The hits counter remains unchanged.
        """

        # Propagate the track's motion state and uncertainty.
        self.kf.predict(dt)

        # Track age counts processed frames, including predictions.
        self.age += 1

    def update(self, detection: Detection) -> None:
        """
        Update the track using an associated detection.

        Args:
            detection: Detection matched to this track.

        Responsibilities:
            - Correct the Kalman filter state.
            - Update detection confidence.
            - Increment successful observation count.
            - Reset the missed-frame counter.
        """

        # Correct the predicted state using the new detection.
        self.kf.update(detection.bbox)

        # Store the confidence of the latest associated detection.
        self.confidence = detection.confidence

        # Record a successful detection association.
        self.hits += 1

        # The object has been observed again.
        self.missed_frames = 0
        # Recover a previously lost track when a matching
        # detection becomes available again.
        if self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED


    def mark_missed(self) -> None:
        """
        Record a frame in which the track was not detected.

        Responsibilities:
            - Increment the consecutive missed-frame counter.
            - Mark a confirmed track as LOST.
            - Preserve the Kalman-predicted state.

        Track termination is handled separately.
        """

        self.missed_frames += 1

        # A confirmed track becomes lost when its detection
        # is temporarily unavailable.
        if self.state == TrackState.CONFIRMED:
            self.state = TrackState.LOST

    def confirm(self, min_hits: int = 3) -> None:
        """
        Confirm a tentative track after sufficient observations.

        Args:
            min_hits: Minimum successful detection associations
                      required for confirmation.

        Note:
            Only tentative tracks can be confirmed.
        """

        if self.state == TrackState.TENTATIVE:
            if self.hits >= min_hits:
                self.state = TrackState.CONFIRMED

    def should_terminate(self, max_missed_frames: int = 5) -> bool:
        """
        Determine whether a track should be terminated.

        Args:
            max_missed_frames:
                Maximum consecutive missed frames allowed.

        Returns:
            True if the track has exceeded the missed-frame limit.
        """

        return self.missed_frames > max_missed_frames