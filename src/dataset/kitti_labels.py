"""
Feature: FOP-001
Module: KITTI Ground Truth Adapter

Description:
    Reads KITTI Tracking ground-truth annotations and converts
    them into the standard GroundTruthObject representation.

Responsibilities:
    - Read annotations for a selected KITTI sequence.
    - Parse frame IDs, track IDs, classes and bounding boxes.
    - Preserve occlusion and truncation information.
    - Provide annotations for a requested frame.

Design Constraint:
    Ground-truth annotations are used exclusively for evaluation.
    They must not enter the production perception pipeline.
"""

from pathlib import Path

from src.interfaces.ground_truth import GroundTruthObject


class KittiLabels:
    """
    Reader for KITTI Tracking ground-truth annotations.

    Each KITTI sequence has one annotation file containing
    object annotations across multiple frames.
    """

    def __init__(self, dataset_root: str, sequence: str):
        """
        Initialize the ground-truth reader.

        Args:
            dataset_root:
                Root directory of the KITTI dataset.

            sequence:
                KITTI sequence identifier, e.g., "0000".
        """

        self.label_path = (
            Path(dataset_root)
            / "training"
            / "label_02"
            / f"{sequence}.txt"
        )

        # Store annotations indexed by frame ID.
        self.annotations = {}

        self._load_annotations()

    def _load_annotations(self):
        """
        Parse the KITTI annotation file.

        KITTI Tracking annotation fields include:
            frame, track_id, class, truncation, occlusion,
            alpha, bbox_left, bbox_top, bbox_right, bbox_bottom,
            followed by 3D object information.
        """

        with open(self.label_path, "r", encoding="utf-8") as file:
            for line in file:
                fields = line.strip().split()

                if not fields:
                    continue

                frame_id = int(fields[0])
                track_id = int(fields[1])
                object_class = fields[2]

                truncation = float(fields[3])
                occlusion = int(fields[4])

                # KITTI stores 2D bounding boxes in columns 6-9.
                bbox = (
                    float(fields[6]),
                    float(fields[7]),
                    float(fields[8]),
                    float(fields[9]),
                )

                annotation = GroundTruthObject(
                    frame_id=frame_id,
                    track_id=track_id,
                    object_class=object_class,
                    bbox=bbox,
                    occlusion=occlusion,
                    truncation=truncation,
                )

                self.annotations.setdefault(frame_id, []).append(
                    annotation
                )

    def get_frame_annotations(self, frame_id: int):
        """
        Return all annotations belonging to a given frame.

        Args:
            frame_id:
                KITTI frame identifier.

        Returns:
            List of GroundTruthObject instances.
            Returns an empty list when no annotations exist.
        """

        return self.annotations.get(frame_id, [])