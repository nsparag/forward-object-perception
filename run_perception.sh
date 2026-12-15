#!/bin/bash
set -euo pipefail

# ============================================================
# FOP-001: Single-Sequence Perception Runner
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

# ------------------------------------------------------------
# User Configuration
# ------------------------------------------------------------

DATASET_ROOT="/home/paragn2/DataSets/kitti"

SEQUENCE="0000"

# Available:
# "Original Kalman"
# "Deep SORT Kalman"
#MOTION_MODEL="Deep SORT Kalman"
MOTION_MODEL="Original Kalman"

# Empty means complete sequence.
MAX_FRAMES="10"

# Automatically run TrackEval after full-sequence processing.
RUN_EVALUATION=true

# ------------------------------------------------------------
# Model Directory
# ------------------------------------------------------------

case "$MOTION_MODEL" in
    "Original Kalman")
        MODEL_DIR="Original_Kalman"
        ;;

    "Deep SORT Kalman")
        MODEL_DIR="Deep_SORT_Kalman"
        ;;

    *)
        echo "ERROR: Unsupported motion model"
        exit 1
        ;;
esac

OUTPUT_DIR="results/benchmarks/$MODEL_DIR/single/$SEQUENCE"

mkdir -p "$OUTPUT_DIR"

# ------------------------------------------------------------
# Run Perception
# ------------------------------------------------------------

echo "============================================"
echo "FOP-001 Perception"
echo "============================================"
echo "Sequence     : $SEQUENCE"
echo "Motion Model : $MOTION_MODEL"
echo "Max Frames   : ${MAX_FRAMES:-ALL}"
echo "============================================"

CMD=(
    python -m src.run_perception
    --dataset-root "$DATASET_ROOT"
    --sequence "$SEQUENCE"
    --motion-model "$MOTION_MODEL"
    --output-dir "$OUTPUT_DIR"
)

if [ -n "$MAX_FRAMES" ]; then
    CMD+=(--max-frames "$MAX_FRAMES")
fi

"${CMD[@]}" > "$OUTPUT_DIR/perception.log" 2>&1

echo "Perception completed."
echo "Predictions: $OUTPUT_DIR/$SEQUENCE.txt"

# ------------------------------------------------------------
# Run Evaluation
# ------------------------------------------------------------

if [ "$RUN_EVALUATION" = true ]; then

    if [ -n "$MAX_FRAMES" ]; then
        echo "TrackEval skipped: partial sequence."
    else
        echo "Running TrackEval..."

        MODEL="$MOTION_MODEL" \
        SPLIT="single" \
        SEQUENCE="$SEQUENCE" \
        bash "$PROJECT_ROOT/run_trackeval.sh"
    fi
fi

echo "Done."