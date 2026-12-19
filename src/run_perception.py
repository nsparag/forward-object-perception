"""
Feature: FOP-001
Module: Forward Object Perception Runner

Purpose:
    Execute the complete forward-object perception pipeline
    on sequential camera frames.

Pipeline:
    KITTI Camera Images
        -> CameraFrame
        -> YOLO11n Detector
        -> MultiObjectTracker
        -> TrackedObject List

Responsibilities:
    - Read sequential camera frames.
    - Run object detection.
    - Update the multi-object tracker.
    - Produce tracked objects with persistent identities.

Design Constraints:
    - KITTI ground truth must not enter the perception pipeline.
    - Detector and tracker implementations remain independent.
    - Tracker state must reset between sequences.
"""
from src.dataset.kitti_adapter import KittiAdapter
from src.detector.yolo_detector import YoloDetector
from src.tracker.multi_object_tracker import MultiObjectTracker
from src.evaluation.kitti_tracking_writer import KittiTrackingWriter

def run_perception(
    dataset_root: str,
    sequence: str,
    max_frames: int | None = None,
    motion_model: str = "Deep SORT Kalman",
    confidence_threshold: float = 0.25,
    output_dir: str = "results/tracking",
) -> None:
    """
    Execute forward-object perception on a KITTI sequence.

    Args:
        dataset_root: Root directory of the KITTI dataset.
        sequence: KITTI sequence identifier.
        max_frames: Maximum number of frames to process.

    Note:
        This is an initial integration runner.
        Tracking accuracy is not evaluated here.
    """

    adapter = KittiAdapter(dataset_root, sequence)
    detector = YoloDetector(confidence_threshold=confidence_threshold)
    tracker = MultiObjectTracker(iou_threshold=0.3,motion_model=motion_model)

    # Begin each sequence with a clean tracking state.
    tracker.reset()
    # Store tracking results for KITTI evaluation.
    writer = KittiTrackingWriter(
        output_dir=output_dir,
        sequence=sequence,
    )

    num_frames = (
        len(adapter)
        if max_frames is None
        else min(max_frames, len(adapter))
    )

    for index in range(num_frames):
        frame = adapter.get_frame(index)

        # Detect supported road users.
        detections = detector.detect(frame)

        # Update tracks using current detections and timestamp.
        tracks = tracker.update(
            detections=detections,
            timestamp=frame.timestamp,
        )
        # Export confirmed tracks in KITTI format.
        writer.write_frame(frame.frame_id, tracks)

        print(
            f"Frame {frame.frame_id:06d}: "
            f"Detections={len(detections)}, "
            f"Confirmed Tracks={len(tracks)}"
        )

        for track in tracks:
            print(
                f"  ID={track.track_id}, "
                f"Class={track.object_class}, "
                f"Confidence={track.confidence:.3f}, "
                f"BBox={track.bbox}"
            )
    # Flush and close the KITTI result file.
    writer.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run FOP-001 perception on KITTI"
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
    )

    parser.add_argument(
        "--sequence",
        required=True,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )

    # Select the Kalman motion model.
    parser.add_argument(
        "--motion-model",
        choices=["Original Kalman", "Deep SORT Kalman"],
        default="Deep SORT Kalman",
    )

    parser.add_argument(
        "--output-dir",
        default="results/tracking",
        help="Directory for KITTI tracking output files",
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.25,
        help="YOLO detection confidence threshold",
    )

    args = parser.parse_args()

    run_perception(
        dataset_root=args.dataset_root,
        sequence=args.sequence,
        max_frames=args.max_frames,
        motion_model=args.motion_model,
        confidence_threshold=args.confidence_threshold,
        output_dir=args.output_dir,
    )
