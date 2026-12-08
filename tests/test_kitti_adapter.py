"""
Automated tests for the KITTI Dataset Adapter.

Feature: FOP-001
Component: KittiAdapter

Purpose:
    Verify that KITTI images are correctly converted
    into the standard CameraFrame interface.
"""

from src.dataset.kitti_adapter import KittiAdapter
import pytest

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

def test_kitti_frame_index_out_of_range():
    """
    Verify that requesting a frame beyond the sequence
    raises an IndexError.
    """

    adapter = KittiAdapter(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    # The first invalid positive index is equal to the frame count.
    with pytest.raises(IndexError):
        adapter.get_frame(len(adapter))

def test_kitti_negative_frame_index():
    """
    Verify that negative frame indices are rejected.

    A frame index must be a non-negative integer.
    """

    adapter = KittiAdapter(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    with pytest.raises(IndexError):
        adapter.get_frame(-1)

def test_kitti_sequential_frames():
    """
    Verify that consecutive KITTI frames are returned
    in chronological order with consistent timestamps.
    """

    adapter = KittiAdapter(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    frame0 = adapter.get_frame(0)
    frame1 = adapter.get_frame(1)

    # Frame identifiers must increase sequentially.
    assert frame1.frame_id == frame0.frame_id + 1

    # KITTI adapter uses nominal 10 FPS timestamps.
    assert frame1.timestamp - frame0.timestamp == pytest.approx(0.1)

def test_kitti_complete_sequence():
    """
    Verify that every frame in KITTI sequence 0000
    can be loaded successfully.

    This is a dataset integration test.
    """

    adapter = KittiAdapter(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    assert len(adapter) == 154

    for index in range(len(adapter)):
        frame = adapter.get_frame(index)

        # Verify frame ordering and image validity.
        assert frame.frame_id == index
        assert frame.image.size > 0
        assert frame.width > 0
        assert frame.height > 0