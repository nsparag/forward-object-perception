"""
Feature: FOP-001
Module: Bounding Box IoU

Purpose:
    Calculate Intersection over Union (IoU) between
    two axis-aligned 2D bounding boxes.

Coordinate convention:
    (xmin, ymin, xmax, ymax)

    Coordinates are continuous image-space values.
    No inclusive-pixel (+1) adjustment is applied.
"""


def calculate_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """
    Calculate Intersection over Union of two bounding boxes.

    Args:
        box_a: First bounding box.
        box_b: Second bounding box.

    Returns:
        IoU value between 0.0 and 1.0.
        Returns 0.0 when boxes do not overlap or have zero area.
    """

    # Calculate the intersection rectangle.
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x_right - x_left)
    intersection_height = max(0.0, y_bottom - y_top)

    intersection_area = intersection_width * intersection_height

    # Calculate individual bounding-box areas.
    area_a = max(0.0, box_a[2] - box_a[0]) * max(
        0.0, box_a[3] - box_a[1]
    )

    area_b = max(0.0, box_b[2] - box_b[0]) * max(
        0.0, box_b[3] - box_b[1]
    )

    union_area = area_a + area_b - intersection_area

    if union_area <= 0.0:
        return 0.0

    return intersection_area / union_area