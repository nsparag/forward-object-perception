"""
Feature: FOP-001
Module: KITTI Tracking Result Writer

Purpose:
    Convert FOP-001 tracked-object outputs into the
    KITTI 2D tracking benchmark result format.

Responsibilities:
    - Receive frame IDs and tracked-object lists.
    - Convert tracked objects into KITTI result records.
    - Preserve object classes and persistent track IDs.
    - Write one result file per KITTI sequence.
    - Include detection confidence values.
    - Populate unused 3D fields with KITTI invalid values.

Design Constraints:
    - Must not access KITTI ground-truth annotations.
    - Must not modify tracker outputs.
    - Must remain separate from the production pipeline.
"""

from pathlib import Path

from src.interfaces.tracked_object import TrackedObject


class KittiTrackingWriter:
    """
    Writes tracked objects in KITTI 2D tracking result format.

    One output file is generated for each sequence.
    """

    def __init__(self, output_dir: str, sequence: str):
        """
        Initialize the KITTI result writer.

        Args:
            output_dir: Directory for tracking result files.
            sequence: KITTI sequence identifier, e.g. "0000".
        """

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.output_path = self.output_dir / f"{sequence}.txt"

        # Start with a clean result file for each evaluation run.
        self.file = open(self.output_path, "w", encoding="utf-8")

    def write_frame(
        self,
        frame_id: int,
        tracks: list[TrackedObject],
    ) -> None:
        """
        Write confirmed tracked objects for one camera frame.

        Args:
            frame_id: KITTI frame identifier.
            tracks: Published tracked objects.
        """

        class_mapping = {
            "CAR": "Car",
            "PEDESTRIAN": "Pedestrian",
        }

        for track in tracks:
            if track.object_class not in class_mapping:
                continue

            xmin, ymin, xmax, ymax = track.bbox

            # KITTI tracking format:
            # frame, track_id, type, truncated, occluded, alpha,
            # bbox(4), dimensions(3), location(3), rotation_y, score.
            fields = [
                str(frame_id),
                str(track.track_id),
                class_mapping[track.object_class],
                "-1", "-1", "-10",
                f"{xmin:.6f}",
                f"{ymin:.6f}",
                f"{xmax:.6f}",
                f"{ymax:.6f}",
                "-1", "-1", "-1",
                "-1000", "-1000", "-1000",
                "-10",
                f"{track.confidence:.6f}",
            ]

            self.file.write(" ".join(fields) + "\n")

    def close(self) -> None:
        """Flush and close the result file."""

        self.file.close()