"""
Feature: FOP-001
Component: KITTI Tracking Result Writer

Purpose:
    Verify that tracked objects are exported in the
    required KITTI tracking result format.
"""

from src.evaluation.kitti_tracking_writer import KittiTrackingWriter
from src.interfaces.tracked_object import TrackedObject, TrackState


def test_kitti_tracking_writer(tmp_path):
    """Verify a tracked object is written in KITTI format."""

    writer = KittiTrackingWriter(
        output_dir=str(tmp_path),
        sequence="0000",
    )

    track = TrackedObject(
        track_id=7,
        object_class="CAR",
        bbox=(100.0, 50.0, 200.0, 150.0),
        confidence=0.95,
        state=TrackState.CONFIRMED,
        age=5,
    )

    writer.write_frame(frame_id=3, tracks=[track])
    writer.close()

    # Read the generated KITTI result file.
    output_file = tmp_path / "0000.txt"
    lines = output_file.read_text().strip().splitlines()

    assert len(lines) == 1

    fields = lines[0].split()

    # KITTI tracking predictions contain 18 fields.
    assert len(fields) == 18

    assert fields[0] == "3"
    assert fields[1] == "7"
    assert fields[2] == "Car"

    # Verify bounding-box coordinates.
    assert [float(v) for v in fields[6:10]] == [
        100.0, 50.0, 200.0, 150.0
    ]

    # Verify confidence.
    assert float(fields[17]) == 0.95