"""
Module: kitti_adapter.py
Feature: FOP-001 - Forward Object Perception

Description:
    Provides an adapter for reading KITTI Tracking dataset images
    and converting them into the standard CameraFrame interface.

Responsibilities:
    - Locate images belonging to a KITTI tracking sequence.
    - Preserve chronological frame ordering.
    - Load and decode RGB camera images.
    - Generate CameraFrame objects.

Design:
    Dataset-specific operations are isolated from the core
    perception pipeline.

    KITTI Dataset -> KittiAdapter -> CameraFrame -> FOP

Assumptions:
    - Images are stored in KITTI's training/image_02 structure.
    - Images use six-digit frame filenames.
    - A nominal frame rate of 10 FPS is assumed.
    - Generated timestamps are relative, not sensor timestamps.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from src.interfaces.camera_frame import CameraFrame


class KittiAdapter:
    """
    Adapter for KITTI Tracking camera image sequences.

    Converts dataset-specific image files into the standard
    CameraFrame representation expected by FOP-001.
    """

    def __init__(self, dataset_root: str, sequence: str):
        """
        Initialize the adapter for a KITTI tracking sequence.

        Args:
            dataset_root:
                Root directory containing the KITTI dataset.

            sequence:
                KITTI sequence identifier, e.g., "0000".
        """

        # Construct the KITTI left-camera image directory.
        self.image_dir = (
            Path(dataset_root) / "training" / "image_02" / sequence
        )

        # Sort filenames to preserve chronological frame ordering.
        self.image_paths = sorted(self.image_dir.glob("*.png"))

    def __len__(self):
        """
        Return the number of frames in the selected sequence.
        """
        return len(self.image_paths)

    def get_frame(self, index: int) -> CameraFrame:
        """
        Load a frame and convert it into the standard interface.

        Args:
            index:
                Zero-based index within the selected sequence.

        Returns:
            CameraFrame:
                Frame identifier, relative timestamp, RGB image,
                image width, and image height.

        Raises:
            IndexError:
                If the requested frame index is outside the sequence.
        """
        # Validate the requested frame index.
        if index < 0 or index >= len(self.image_paths):
            raise IndexError(
                f"Frame index {index} is outside the valid range "
                f"[0, {len(self.image_paths) - 1}]"
            )

        # Resolve the image corresponding to the requested index.
        image_path = self.image_paths[index]

        # Decode the image and explicitly convert it to RGB.
        with Image.open(image_path) as img:
            image = np.array(img.convert("RGB"))

        # NumPy image arrays use (height, width, channels) ordering.
        height, width = image.shape[:2]

        # KITTI tracking sequences are nominally sampled at 10 FPS.
        # This timestamp is derived from the frame index.
        # It must not be interpreted as the original sensor timestamp.
        timestamp = index / 10.0

        # Return the dataset-independent perception input interface.
        return CameraFrame(
            frame_id=int(image_path.stem),
            timestamp=timestamp,
            image=image,
            width=width,
            height=height,
        )