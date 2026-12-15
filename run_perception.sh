#!/bin/bash
set -e

# FOP-001: Forward Object Perception Runner
# Change SEQUENCE to select a KITTI sequence.
# Leave MAX_FRAMES empty to process the complete sequence.

DATASET_ROOT="/home/paragn2/DataSets/kitti"
SEQUENCE="0001"
MAX_FRAMES="5"

CMD=(
    python -m src.run_perception
    --dataset-root "$DATASET_ROOT"
    --sequence "$SEQUENCE"
)

if [ -n "$MAX_FRAMES" ]; then
    CMD+=(--max-frames "$MAX_FRAMES")
fi

"${CMD[@]}"