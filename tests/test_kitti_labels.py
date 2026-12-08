"""
Feature: FOP-001
Component: KITTI Ground Truth Adapter

Purpose:
    Verify correct parsing of KITTI tracking annotations.
"""

from src.dataset.kitti_labels import KittiLabels


def test_kitti_frame_zero_annotations():
    """Verify ground-truth annotations for KITTI sequence 0000."""

    labels = KittiLabels(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    objects = labels.get_frame_annotations(0)

    # Verify the number of annotations in frame 0.
    assert len(objects) == 5

    # Verify the known pedestrian annotation.
    pedestrian = next(
        obj for obj in objects if obj.track_id == 2
    )

    assert pedestrian.frame_id == 0
    assert pedestrian.object_class == "Pedestrian"
    assert pedestrian.bbox == (
        1106.137292,
        166.576807,
        1204.470628,
        323.876144,
    )
    assert pedestrian.occlusion == 0
    assert pedestrian.truncation == 0.0

def test_pedestrian_identity_across_frames():
    """
    Verify that the KITTI label parser preserves the same
    pedestrian track ID across consecutive frames.
    """

    labels = KittiLabels(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    for frame_id in range(6):
        objects = labels.get_frame_annotations(frame_id)

        pedestrian = next(
            obj for obj in objects
            if obj.track_id == 2
            and obj.object_class == "Pedestrian"
        )

        assert pedestrian.frame_id == frame_id
        assert pedestrian.track_id == 2