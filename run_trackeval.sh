#!/bin/bash
set -euo pipefail

# ============================================================
# FOP-001: KITTI TrackEval Runner
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

TRACKEVAL_ROOT="$HOME/learning/TrackEval"
DATASET_ROOT="/home/paragn2/DataSets/kitti"

# ------------------------------------------------------------
# Evaluation Configuration
# ------------------------------------------------------------

MODEL="${MODEL:-Deep SORT Kalman}"
SPLIT="${SPLIT:-development}"
SEQUENCE="${SEQUENCE:-0000}"

# ------------------------------------------------------------
# Model Selection
# ------------------------------------------------------------

case "$MODEL" in
    "Original Kalman")
        MODEL_DIR="Original_Kalman"
        ;;

    "Deep SORT Kalman")
        MODEL_DIR="Deep_SORT_Kalman"
        ;;

    *)
        echo "ERROR: Unsupported motion model: $MODEL"
        exit 1
        ;;
esac

# ------------------------------------------------------------
# Dataset Selection
# ------------------------------------------------------------

case "$SPLIT" in

    development)
        START=0
        END=14
        SEQMAP_SPLIT="training"
        PREDICTION_DIR="results/benchmarks/$MODEL_DIR/development"
        ;;

    validation)
        START=15
        END=20
        SEQMAP_SPLIT="val"
        PREDICTION_DIR="results/benchmarks/$MODEL_DIR/validation"
        ;;

    single)
        if [[ ! "$SEQUENCE" =~ ^[0-9]{4}$ ]]; then
            echo "ERROR: SEQUENCE must be four digits."
            exit 1
        fi

        SEQ_NUMBER=$((10#$SEQUENCE))

        if (( SEQ_NUMBER < 0 || SEQ_NUMBER > 20 )); then
            echo "ERROR: Invalid KITTI sequence: $SEQUENCE"
            exit 1
        fi

        START="$SEQ_NUMBER"
        END="$SEQ_NUMBER"

        SEQMAP_SPLIT="training"

        PREDICTION_DIR="results/benchmarks/$MODEL_DIR/single/$SEQUENCE"
        ;;

    *)
        echo "ERROR: Unsupported split: $SPLIT"
        exit 1
        ;;
esac

# ------------------------------------------------------------
# Evaluation Directories
# ------------------------------------------------------------

# Allow experiments to override the default prediction directory.
PREDICTION_DIR="${PREDICTION_DIR_OVERRIDE:-$PREDICTION_DIR}"

EVAL_ROOT="${EVAL_ROOT_OVERRIDE:-results/trackeval_runs/$MODEL_DIR/$SPLIT}"
if [ "$SPLIT" = "single" ]; then
    EVAL_ROOT="$EVAL_ROOT/$SEQUENCE"
fi

GT_DIR="$EVAL_ROOT/gt"
TRACKERS_DIR="$EVAL_ROOT/trackers"
TRACKER_NAME="fop_baseline"
TRACKER_DATA_DIR="$TRACKERS_DIR/$TRACKER_NAME/data"

mkdir -p "$GT_DIR/label_02"
mkdir -p "$TRACKER_DATA_DIR"

SEQMAP_FILE="$GT_DIR/evaluate_tracking.seqmap.$SEQMAP_SPLIT"

# ------------------------------------------------------------
# Prepare Ground Truth and Predictions
# ------------------------------------------------------------

: > "$SEQMAP_FILE"

for i in $(seq "$START" "$END"); do

    SEQ=$(printf "%04d" "$i")

    GT_SOURCE="$DATASET_ROOT/training/label_02/$SEQ.txt"
    IMAGE_DIR="$DATASET_ROOT/training/image_02/$SEQ"
    PRED_SOURCE="$PREDICTION_DIR/$SEQ.txt"

    # Check required files.
    if [ ! -f "$GT_SOURCE" ]; then
        echo "ERROR: Missing ground truth: $GT_SOURCE"
        exit 1
    fi

    if [ ! -d "$IMAGE_DIR" ]; then
        echo "ERROR: Missing image directory: $IMAGE_DIR"
        exit 1
    fi

    if [ ! -f "$PRED_SOURCE" ]; then
        echo "ERROR: Missing predictions: $PRED_SOURCE"
        exit 1
    fi

    # Count frames.
    FRAME_COUNT=$(find "$IMAGE_DIR" -maxdepth 1 \
        -type f -name '*.png' | wc -l)

    if [ "$FRAME_COUNT" -eq 0 ]; then
        echo "ERROR: No frames found for $SEQ"
        exit 1
    fi

    # Verify KITTI record structure.
    if ! awk 'NF != 18 {bad=1} END {exit bad}' "$PRED_SOURCE"; then
        echo "ERROR: Invalid KITTI prediction format: $PRED_SOURCE"
        exit 1
    fi

    # Copy ground truth and predictions.
    cp "$GT_SOURCE" "$GT_DIR/label_02/"
    cp "$PRED_SOURCE" "$TRACKER_DATA_DIR/"

    # Add sequence to evaluation map.
    printf "%s empty empty %s\n" \
        "$SEQ" "$FRAME_COUNT" >> "$SEQMAP_FILE"

done

# ------------------------------------------------------------
# Run TrackEval
# ------------------------------------------------------------

echo "============================================"
echo "FOP-001 TrackEval"
echo "============================================"
echo "Model : $MODEL"
echo "Split : $SPLIT"
echo "Sequences : $START to $END"
echo "============================================"

LOG_FILE="$EVAL_ROOT/trackeval.log"

python "$TRACKEVAL_ROOT/scripts/run_kitti.py" \
    --GT_FOLDER "$PROJECT_ROOT/$GT_DIR" \
    --TRACKERS_FOLDER "$PROJECT_ROOT/$TRACKERS_DIR" \
    --TRACKERS_TO_EVAL "$TRACKER_NAME" \
    --CLASSES_TO_EVAL car pedestrian \
    --SPLIT_TO_EVAL "$SEQMAP_SPLIT" \
    --PLOT_CURVES False \
    > "$LOG_FILE" 2>&1

# ------------------------------------------------------------
# Display Combined Results
# ------------------------------------------------------------

echo
echo "TrackEval completed."
echo "Results: $LOG_FILE"
echo

grep -E "^(HOTA:|CLEAR:|Identity:|COMBINED )" "$LOG_FILE"

echo
echo "Evaluation finished."