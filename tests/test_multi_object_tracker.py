"""
Feature: FOP-001
Component: Multi-Object Tracker

Purpose:
    Verify track initialization and lifecycle behavior.
"""

import numpy as np

from src.interfaces.detection import Detection
from src.interfaces.tracked_object import TrackState
from src.tracker.multi_object_tracker import Track
from src.tracker.multi_object_tracker import MultiObjectTracker


def test_track_initialization():
    """Verify that a new detection creates a tentative track."""

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=1, detection=detection)

    # Verify track identity and classification.
    assert track.track_id == 1
    assert track.object_class == "CAR"
    assert track.confidence == 0.95

    # Verify initial lifecycle state.
    assert track.state == TrackState.TENTATIVE
    assert track.age == 1
    assert track.hits == 1
    assert track.missed_frames == 0

    # Verify Kalman filter initialization.
    # Deep SORT state: [cx, cy, aspect_ratio, height, vx, vy, va, vh]
    expected_state = np.array([
        150.0, 100.0, 1.0, 100.0,
        0.0, 0.0, 0.0, 0.0,
    ])

    np.testing.assert_allclose(track.kf.x, expected_state)

def test_track_prediction():
    """
    Verify that prediction updates the track position and age
    without increasing the detection hit count.
    """

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=1, detection=detection)

    # Deep SORT velocity is measured in pixels per frame.
    track.kf.x[4] = 2.0

    # Predict after 0.1 seconds.
    track.predict(dt=0.1)

    # Expected center: 150 + 20 * 0.1 = 152 pixels.
    np.testing.assert_allclose(track.kf.x[0], 152.0)

    # Verify track lifecycle information.
    assert track.age == 2
    assert track.hits == 1
    assert track.missed_frames == 0
    assert track.state == TrackState.TENTATIVE

def test_track_update():
    """
    Verify that an associated detection updates the track
    state, confidence, and observation counters.
    """

    initial_detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=1, detection=initial_detection)

    # Predict the next frame.
    track.predict(dt=0.1)

    predicted_cx = track.kf.x[0]

    # New detection shifted 10 pixels to the right.
    new_detection = Detection(
        object_class="CAR",
        confidence=0.85,
        bbox=(110.0, 50.0, 210.0, 150.0),
    )

    track.update(new_detection)

    # Kalman estimate should move toward the new measurement.
    assert predicted_cx < track.kf.x[0] < 160.0

    # Verify updated track information.
    assert track.confidence == 0.85
    assert track.hits == 2
    assert track.age == 2
    assert track.missed_frames == 0
    assert track.state == TrackState.TENTATIVE

def test_track_mark_missed():
    """
    Verify missed-detection handling for a confirmed track.

    A confirmed track should become LOST without
    changing its identity or detection hit count.
    """

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=1, detection=detection)

    # Simulate a previously confirmed track.
    track.state = TrackState.CONFIRMED

    # Simulate a frame without an associated detection.
    track.mark_missed()

    assert track.track_id == 1
    assert track.state == TrackState.LOST
    assert track.missed_frames == 1
    assert track.hits == 1

def test_track_confirmation():
    """
    Verify that a tentative track becomes confirmed
    only after the required number of observations.
    """

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=1, detection=detection)

    # First observation: track remains tentative.
    track.confirm(min_hits=3)
    assert track.state == TrackState.TENTATIVE

    # Second observation: still tentative.
    track.predict(dt=0.1)
    track.update(detection)
    track.confirm(min_hits=3)
    assert track.state == TrackState.TENTATIVE

    # Third observation: track becomes confirmed.
    track.predict(dt=0.1)
    track.update(detection)
    track.confirm(min_hits=3)

    assert track.state == TrackState.CONFIRMED
    assert track.hits == 3
    assert track.age == 3
    assert track.track_id == 1

def test_track_recovery():
    """
    Verify that a lost track returns to CONFIRMED
    when a matching detection becomes available.

    The original track ID must be preserved.
    """

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=7, detection=detection)

    # Simulate an already confirmed track.
    track.state = TrackState.CONFIRMED

    # Object temporarily disappears.
    track.predict(dt=0.1)
    track.mark_missed()

    assert track.state == TrackState.LOST
    assert track.missed_frames == 1

    # Object reappears with a matching detection.
    track.predict(dt=0.1)
    track.update(detection)

    # Verify successful recovery.
    assert track.state == TrackState.CONFIRMED
    assert track.track_id == 7
    assert track.missed_frames == 0
    assert track.hits == 2

def test_track_termination():
    """
    Verify that a track is terminated only after
    exceeding the configured missed-frame limit.
    """

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=7, detection=detection)
    track.state = TrackState.CONFIRMED

    # Five consecutive missed detections are tolerated.
    for _ in range(5):
        track.mark_missed()

    assert track.missed_frames == 5
    assert track.should_terminate(max_missed_frames=5) is False

    # Sixth missed detection exceeds the allowed limit.
    track.mark_missed()

    assert track.missed_frames == 6
    assert track.should_terminate(max_missed_frames=5) is True

def test_tracker_manager_initialization_and_reset():
    """
    Verify manager configuration, initialization,
    and sequence-level reset behavior.
    """

    tracker = MultiObjectTracker(
        min_hits=3,
        max_missed_frames=5,
        iou_threshold=0.3,
    )

    # Verify initial configuration and state.
    assert tracker.min_hits == 3
    assert tracker.max_missed_frames == 5
    assert tracker.iou_threshold == 0.3
    assert tracker.tracks == []
    assert tracker.next_track_id == 1
    assert tracker.last_timestamp is None

    # Simulate an existing track and processed frame.
    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    tracker.tracks.append(Track(1, detection))
    tracker.next_track_id = 2
    tracker.last_timestamp = 0.1

    # Reset before processing a new sequence.
    tracker.reset()

    assert tracker.tracks == []
    assert tracker.next_track_id == 1
    assert tracker.last_timestamp is None


def test_tracker_unique_track_ids():
    """
    Verify that the tracker manager assigns unique,
    sequential IDs to newly created tracks.
    """

    tracker = MultiObjectTracker()

    detection1 = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    detection2 = Detection(
        object_class="PEDESTRIAN",
        confidence=0.90,
        bbox=(300.0, 100.0, 350.0, 200.0),
    )

    track1 = tracker._create_track(detection1)
    track2 = tracker._create_track(detection2)

    # Verify unique, sequential identifiers.
    assert track1.track_id == 1
    assert track2.track_id == 2

    # Verify both tracks are registered.
    assert len(tracker.tracks) == 2
    assert tracker.next_track_id == 3

    # Newly created tracks must be tentative.
    assert track1.state == TrackState.TENTATIVE
    assert track2.state == TrackState.TENTATIVE

def test_track_bounding_box_conversion():
    """
    Verify conversion from Kalman state representation
    to the standard bounding-box format.
    """

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    track = Track(track_id=1, detection=detection)

    # Initial bounding box should match the detection.
    np.testing.assert_allclose(
        track.get_bbox(),
        detection.bbox,
    )

    # Move horizontally at 2 pixels per frame.
    track.kf.x[4] = 2.0
    track.predict(dt=0.1)

    # Bounding box should move 2 pixels to the right.
    expected_bbox = (102.0, 50.0, 202.0, 150.0)

    np.testing.assert_allclose(
        track.get_bbox(),
        expected_bbox,
    )

def test_tracker_persistent_identity():
    """
    Verify that the same moving car retains its track ID
    across consecutive frames.
    """

    tracker = MultiObjectTracker(min_hits=3)

    track_ids = []

    for frame_id in range(5):
        detection = Detection(
            object_class="CAR",
            confidence=0.95,
            bbox=(
                100.0 + frame_id * 2,
                50.0,
                200.0 + frame_id * 2,
                150.0,
            ),
        )

        tracks = tracker.update(
            detections=[detection],
            timestamp=frame_id * 0.1,
        )

        # A track becomes publishable after 3 observations.
        if frame_id >= 2:
            assert len(tracks) == 1
            assert tracks[0].state == TrackState.CONFIRMED
            track_ids.append(tracks[0].track_id)

    # Verify identity persistence across frames.
    assert track_ids == [1, 1, 1]

def test_tracker_multiple_objects():
    """
    Verify that two moving objects maintain separate,
    persistent identities across consecutive frames.
    """

    tracker = MultiObjectTracker(min_hits=3)

    for frame_id in range(5):
        detections = [
            Detection(
                object_class="CAR",
                confidence=0.95,
                bbox=(
                    100.0 + frame_id * 2,
                    50.0,
                    200.0 + frame_id * 2,
                    150.0,
                ),
            ),
            Detection(
                object_class="PEDESTRIAN",
                confidence=0.90,
                bbox=(
                    300.0 - frame_id,
                    100.0,
                    350.0 - frame_id,
                    200.0,
                ),
            ),
        ]

        tracks = tracker.update(
            detections=detections,
            timestamp=frame_id * 0.1,
        )

        if frame_id >= 2:
            assert len(tracks) == 2

            ids = {track.object_class: track.track_id for track in tracks}

            assert ids["CAR"] == 1
            assert ids["PEDESTRIAN"] == 2

def test_tracker_temporary_loss_and_recovery():
    """
    Verify that a confirmed track retains its identity
    after one missed detection and subsequent recovery.
    """

    tracker = MultiObjectTracker(
        min_hits=3,
        max_missed_frames=5,
    )

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    # Confirm the track over three frames.
    for i in range(3):
        tracks = tracker.update([detection], i * 0.1)

    assert len(tracks) == 1
    original_id = tracks[0].track_id

    # Object is temporarily not detected.
    tracks = tracker.update([], 0.3)

    assert tracks == []
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].state == TrackState.LOST

    # Object reappears.
    tracks = tracker.update([detection], 0.4)

    assert len(tracks) == 1
    assert tracks[0].track_id == original_id
    assert tracks[0].state == TrackState.CONFIRMED

def test_tracker_track_termination():
    """
    Verify that the tracker manager removes a track
    after exceeding the configured missed-frame limit.
    """

    tracker = MultiObjectTracker(
        min_hits=3,
        max_missed_frames=2,
    )

    detection = Detection(
        object_class="CAR",
        confidence=0.95,
        bbox=(100.0, 50.0, 200.0, 150.0),
    )

    # Confirm the track.
    for i in range(3):
        tracks = tracker.update([detection], i * 0.1)

    assert len(tracks) == 1
    original_id = tracks[0].track_id

    # Two missed frames are tolerated.
    tracker.update([], 0.3)
    tracker.update([], 0.4)

    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].track_id == original_id

    # Third missed frame triggers termination.
    tracks = tracker.update([], 0.5)

    assert tracks == []
    assert tracker.tracks == []