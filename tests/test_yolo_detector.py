"""
Feature: FOP-001
Component: YOLO Detector

Purpose:
    Verify integration between the KITTI image adapter
    and the YOLO object detector.
"""

from src.dataset.kitti_adapter import KittiAdapter
from src.detector.yolo_detector import YoloDetector
from src.interfaces.detection import Detection


def test_yolo_detector_on_kitti():
    """
    Verify that YOLO processes a KITTI frame and returns
    detections through the standard FOP interface.
    """

    adapter = KittiAdapter(
        dataset_root="/home/paragn2/DataSets/kitti",
        sequence="0000",
    )

    detector = YoloDetector()
    frame = adapter.get_frame(0)

    detections = detector.detect(frame)

    # Verify the standard output contract.
    assert isinstance(detections, list)

    for detection in detections:
        assert isinstance(detection, Detection)
        assert detection.object_class in {"CAR", "PEDESTRIAN"}
        assert 0.0 <= detection.confidence <= 1.0

        xmin, ymin, xmax, ymax = detection.bbox

        assert 0 <= xmin < xmax <= frame.width
        assert 0 <= ymin < ymax <= frame.height