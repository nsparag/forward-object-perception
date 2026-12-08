# FOP-001 Architecture

## High-Level Processing Pipeline

Camera Frame
    ↓
Object Detection
    ↓
Detection Filtering
    ↓
Multi-Object Tracking
    ↓
Track Management
    ↓
Tracked Object List

## Component Responsibilities

### Object Detectio

Responsible for identifying supported road users in the current
camera frame and producing a list of Detection objects.

### Detection Filtering

Responsible for validating and filtering detections before they
are provided to the tracking component.

### Multi-Object Tracking

Responsible for associating current-frame detections with existing
tracks and maintaining object identity across frames.

### Track Management

Responsible for managing the lifecycle of tracks, including:

- Track creation
- Track confirmation
- Temporary track loss
- Track recovery
- Track termination

### Output Publisher

Responsible for converting active tracks into the standard
TrackedObjectList output interface.

### Dataset Adapter

Responsible for converting dataset-specific input into the standard
FOP CameraFrame interface.

For v1.0, a KITTI adapter shall:

- Read KITTI image sequences.
- Preserve frame ordering.
- Generate frame identifiers.
- Provide timing information.
- Convert images into the standard CameraFrame interface.

Dataset-specific logic shall remain outside the core perception feature.

## Baseline Multi-Object Tracker

### Objective

Maintain persistent identities for multiple detected
road users across consecutive camera frames.

### Tracking Approach

The initial tracker shall use:

- Kalman filtering for bounding-box motion prediction.
- Intersection over Union (IoU) for association similarity.
- Hungarian assignment for one-to-one data association.
- Track lifecycle management for initialization,
  confirmation, temporary loss, and termination.

### Processing Sequence

1. Predict existing track states.
2. Associate current detections with predicted tracks.
3. Update matched tracks.
4. Create tentative tracks for unmatched detections.
5. Handle unmatched existing tracks.
6. Apply track lifecycle transitions.
7. Publish tracked objects.

### Design Constraint

The tracker shall use the standard Detection and
TrackedObject interfaces.

The tracker shall not access KITTI ground truth.

### Kalman Filter State Model

The baseline tracker shall use an 8-dimensional
constant-velocity bounding-box state:

x = [cx, cy, w, h, vx, vy, vw, vh]

Where:
- cx, cy: Bounding-box center coordinates
- w, h: Bounding-box width and height
- vx, vy: Center velocity
- vw, vh: Width and height change rates

The measurement vector shall be:

z = [cx, cy, w, h]

The filter shall use frame timestamps to calculate
the prediction interval (dt).

All position and size values are expressed in image pixels.
Velocity terms are expressed in pixels per second.