"""
Feature: FOP-001
Module: Tracked Object Interface

Purpose:
    Defines the standard output representation of
    a tracked road user.

Design:
    The interface is independent of the tracking algorithm.

    This allows different trackers to be integrated
    without changing downstream perception consumers.
"""

from dataclasses import dataclass
from enum import Enum


class TrackState(Enum):
    """Lifecycle states of a tracked object."""

    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    LOST = "LOST"


@dataclass
class TrackedObject:
    """
    Represents a road user tracked across camera frames.

    Attributes:
        track_id: Unique identifier within the tracking sequence.
        object_class: Road-user category.
        bbox: Current image-space bounding box.
        confidence: Latest associated detection confidence.
        state: Current track lifecycle state.
        age: Number of frames since track initialization.
    """

    track_id: int
    object_class: str
    bbox: tuple[float, float, float, float]
    confidence: float
    state: TrackState
    age: int