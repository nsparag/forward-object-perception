"""
Feature: FOP-001
Module: Ground Truth Interface

Defines the standard representation of annotated objects
used exclusively for perception evaluation.
"""

from dataclasses import dataclass


@dataclass
class GroundTruthObject:
    """
    Represents one annotated object in a camera frame.

    Attributes:
        frame_id: Frame containing the object.
        track_id: Ground-truth object identity.
        object_class: KITTI object category.
        bbox: Bounding box (xmin, ymin, xmax, ymax).
        occlusion: KITTI occlusion level.
        truncation: KITTI truncation fraction.
    """

    frame_id: int
    track_id: int
    object_class: str
    bbox: tuple[float, float, float, float]
    occlusion: int
    truncation: float