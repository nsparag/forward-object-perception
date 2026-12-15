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

import numpy as np

from src.interfaces.detection import Detection
from src.interfaces.tracked_object import TrackState
from src.tracker.kalman_filter import BoundingBoxKalmanFilter
from src.tracker.data_association import associate_detections
from src.interfaces.tracked_object import TrackedObject
from src.tracker.deep_sort_kalman import DeepSortKalmanFilter


class Track:
    """
    Represents one internally maintained object track.

    Each track owns its Kalman filter and lifecycle information.
    """

    def __init__(self, track_id: int, detection: Detection, motion_model: str = "Deep SORT Kalman",):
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
        # Select the requested Kalman motion model.
        if motion_model == "Original Kalman":
            self.kf = BoundingBoxKalmanFilter(detection.bbox)

        elif motion_model == "Deep SORT Kalman":
            self.kf = DeepSortKalmanFilter(detection.bbox)

        else:
            raise ValueError(
                f"Unsupported motion model: {motion_model}"
            )

        self.motion_model = motion_model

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
        # Original Kalman uses seconds.
        # Deep SORT Kalman uses nominal frame intervals.
        if self.motion_model == "Original Kalman":
            self.kf.predict(dt)

        else:
            frame_dt = dt * 10.0
            self.kf.predict(frame_dt)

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

    def get_bbox(self) -> tuple[float, float, float, float]:
        """
        Return the bounding box estimated by the motion model.

        The Track class does not depend on the internal
        Kalman state representation.
        """
        return self.kf.get_bbox()



class MultiObjectTracker:
    """
    Manages multiple object tracks across camera frames.

    Responsibilities:
        - Maintain active tracks.
        - Assign unique track identifiers.
        - Configure association and lifecycle thresholds.
        - Reset tracking state between sequences.
    """

    def __init__(
        self,
        min_hits: int = 3,
        max_missed_frames: int = 5,
        iou_threshold: float = 0.3,
        motion_model: str = "Deep SORT Kalman",
    ):
        """
        Initialize the multi-object tracker.

        Args:
            min_hits: Observations required to confirm a track.
            max_missed_frames: Maximum tolerated missed frames.
            iou_threshold: Minimum IoU for data association.
        """

        if min_hits < 1:
            raise ValueError("min_hits must be at least 1")

        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be non-negative")

        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")

                # Validate the selected Kalman motion model.
        supported_models = {
            "Original Kalman",
            "Deep SORT Kalman",
        }

        if motion_model not in supported_models:
            raise ValueError(
                f"Unsupported motion model: {motion_model}"
            )

        self.motion_model = motion_model

        self.min_hits = min_hits
        self.max_missed_frames = max_missed_frames
        self.iou_threshold = iou_threshold

        # Active internal tracks.
        self.tracks: list[Track] = []

        # Track IDs are unique within a sequence.
        self.next_track_id = 1

        # Timestamp of the previously processed frame.
        self.last_timestamp: float | None = None

    def reset(self) -> None:
        """
        Reset tracker state before processing a new sequence.
        """

        self.tracks.clear()
        self.next_track_id = 1
        self.last_timestamp = None

    def _create_track(self, detection: Detection) -> Track:
        """
        Create and register a new tentative track.

        Args:
            detection: Detection used to initialize the track.

        Returns:
            Newly created Track with a unique identifier.
        """

        # Allocate the next available track identifier.
        track = Track(
            track_id=self.next_track_id,
            detection=detection,
            motion_model=self.motion_model,
        )

        # Register the track with the manager.
        self.tracks.append(track)

        # Reserve the next identifier.
        self.next_track_id += 1

        return track

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
    ) -> list[TrackedObject]:
        """
        Process detections from one camera frame.

        Args:
            detections: Current-frame object detections.
            timestamp: Current frame timestamp in seconds.

        Returns:
            List of confirmed tracked objects.

        Processing:
            1. Predict existing tracks.
            2. Associate detections with predicted tracks.
            3. Update matched tracks.
            4. Handle unmatched tracks.
            5. Initialize new tracks.
            6. Remove expired tracks.
            7. Publish confirmed tracks.
        """

        # Validate chronological frame processing.
        if not np.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")

        if self.last_timestamp is not None:
            dt = timestamp - self.last_timestamp

            if dt <= 0.0:
                raise ValueError("Timestamps must increase")

            # Predict all existing tracks.
            for track in self.tracks:
                track.predict(dt)

        self.last_timestamp = timestamp

        # Prepare predicted boxes for association.
        track_boxes = [track.get_bbox() for track in self.tracks]
        track_classes = [track.object_class for track in self.tracks]

        matches, unmatched_tracks, unmatched_detections = (
            associate_detections(
                track_boxes,
                track_classes,
                detections,
                iou_threshold=self.iou_threshold,
            )
        )
        
        # Update tracks associated with current detections.
        for track_idx, det_idx in matches:
            track = self.tracks[track_idx]
            track.update(detections[det_idx])
            track.confirm(self.min_hits)

        # Record missed detections.
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()

        # Remove tracks exceeding their missed-frame limit.
        self.tracks = [
            track for track in self.tracks
            if not track.should_terminate(self.max_missed_frames)
        ]

        # Create tracks for detections without associations.
        for det_idx in unmatched_detections:
            track = self._create_track(detections[det_idx])
            track.confirm(self.min_hits)

        # Publish only confirmed tracks.
        outputs = []

        for track in self.tracks:
            if track.state != TrackState.CONFIRMED:
                continue

            outputs.append(
                TrackedObject(
                    track_id=track.track_id,
                    object_class=track.object_class,
                    bbox=track.get_bbox(),
                    confidence=track.confidence,
                    state=track.state,
                    age=track.age,
                )
            )

        return outputs