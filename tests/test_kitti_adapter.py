"""
Automated tests for the KITTI Dataset Adapter.

Feature: FOP-001
Component: KittiAdapter

Purpose:
    Verify that KITTI images are correctly converted
    into the standard CameraFrame interface.
"""

from src.dataset.kitti_adapter import KittiAdapter


def test_kitti_frame_loading():
    """Verify loading and conversion of the first KITTI frame."""

    adapter = KittiAdapter(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    frame = adapter.get_frame(0)

    # Verify frame metadata.
    assert frame.frame_id == 0
    assert frame.timestamp == 0.0

    # Verify image dimensions and RGB channels.
    assert frame.image.shape == (375, 1242, 3)
    assert frame.width == 1242
    assert frame.height == 375

    # Verify the sequence contains images.
    assert len(adapter) > 0