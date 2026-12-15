#!/bin/bash
set -e

# FOP-001: Development Dataset Evaluation
# Process KITTI development sequences 0000-0014.

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

DATASET_ROOT="/home/paragn2/DataSets/kitti"

for i in $(seq 0 14); do
    SEQUENCE=$(printf "%04d" "$i")

    echo "Processing KITTI sequence: $SEQUENCE"

    python -m src.run_perception \
        --dataset-root "$DATASET_ROOT" \
        --sequence "$SEQUENCE"

    echo "Completed sequence: $SEQUENCE"
done

echo "All development sequences processed."