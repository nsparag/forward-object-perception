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
    expected_state = np.array([
        150.0, 100.0, 100.0, 100.0,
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

    # Set horizontal velocity to 20 pixels per second.
    track.kf.x[4] = 20.0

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

    # Simulate horizontal motion at 20 pixels per second.
    track.kf.x[4] = 20.0
    track.predict(dt=0.1)

    # Bounding box should move 2 pixels to the right.
    expected_bbox = (102.0, 50.0, 202.0, 150.0)

    np.testing.assert_allclose(
        track.get_bbox(),
        expected_bbox,
    )