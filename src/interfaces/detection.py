"""
Feature: FOP-001
Module: Detection Interface

Defines the standard representation of an object detection.

The interface is independent of the detection model,
allowing different detectors to be integrated without
changing downstream tracking components.
"""

from dataclasses import dataclass


@dataclass
class Detection:
    """
    Represents one detected object in a camera frame.

    Attributes:
        object_class: Detected road-user category.
        confidence: Detection confidence in the range [0, 1].
        bbox: Image-space bounding box in
              (xmin, ymin, xmax, ymax) format.
    """

    object_class: str
    confidence: float
    bbox: tuple[float, float, float, float]