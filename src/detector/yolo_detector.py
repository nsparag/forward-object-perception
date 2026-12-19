"""
Feature: FOP-001
Module: YOLO Object Detector

Description:
    Implements object detection using a pretrained YOLO model.

Responsibilities:
    - Receive CameraFrame objects.
    - Perform object detection.
    - Convert model outputs into standard Detection objects.
    - Return detections for supported object classes.

Design:
    CameraFrame -> YOLO Detector -> List[Detection]

    YOLO-specific implementation details remain isolated
    from the rest of the perception feature.

Supported Classes (v1.0):
    - CAR
    - PEDESTRIAN

Note:
    YOLO is currently a baseline detector candidate.
    Final detector selection remains pending evaluation.
"""

from ultralytics import YOLO

from src.interfaces.camera_frame import CameraFrame
from src.interfaces.detection import Detection


class YoloDetector:
    """
    YOLO-based object detector for FOP-001.

    Converts YOLO predictions into the standard Detection
    interface used by downstream perception components.
    """

    # COCO class IDs used by the pretrained YOLO11 model.
    SUPPORTED_CLASSES = {
        0: "PEDESTRIAN",  # COCO person
        2: "CAR",         # COCO car
    }

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.25,
    ):
        """
        Initialize the YOLO detector.

        Args:
            model_path: Path to the pretrained YOLO model.
            confidence_threshold: Minimum detection confidence.
        """
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: CameraFrame) -> list[Detection]:
        """
        Detect supported road users in a camera frame.

        Args:
            frame: Input camera frame containing an RGB image.

        Returns:
            List of Detection objects for supported classes.
        """

        # Ultralytics accepts NumPy images in BGR channel order.
        # CameraFrame images are RGB, so convert before inference.
        bgr_image = frame.image[:, :, ::-1].copy()

        # Run inference on the current frame.
        results = self.model.predict(
            source=bgr_image,
            device="cpu",
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections = []

        # Convert model-specific predictions to our standard interface.
        for box in results[0].boxes:
            class_id = int(box.cls.item())

            # Ignore classes outside the FOP-001 v1.0 scope.
            if class_id not in self.SUPPORTED_CLASSES:
                continue

            bbox = tuple(float(v) for v in box.xyxy[0].tolist())

            detections.append(
                Detection(
                    object_class=self.SUPPORTED_CLASSES[class_id],
                    confidence=float(box.conf.item()),
                    bbox=bbox,
                )
            )

        return detections

