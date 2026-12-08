# Use Case

## UC-001: Track Forward Road Users

### Description

While the vehicle is moving, the Forward Object Perception feature
shall process images from the forward-facing camera and maintain a
consistent identity for relevant road users across consecutive frames.

### Primary Consumer

Downstream ADAS functions.

### Expected Outcome

For each processed frame, the consumer receives information about
the road users currently being tracked, with the same object retaining
its identity across frames whenever tracking is maintained.