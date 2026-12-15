#!/bin/bash
set -euo pipefail

# ============================================================
# FOP-001: Complete Motion Model Benchmark
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

DATASET_ROOT="/home/paragn2/DataSets/kitti"

# ------------------------------------------------------------
# Models to Evaluate
# ------------------------------------------------------------

MODELS=(
    "Original Kalman"
    "Deep SORT Kalman"
)

# ------------------------------------------------------------
# Run Both Models
# ------------------------------------------------------------

for MODEL in "${MODELS[@]}"; do

    case "$MODEL" in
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

    # --------------------------------------------------------
    # Development and Validation
    # --------------------------------------------------------

    for SPLIT in development validation; do

        if [ "$SPLIT" = "development" ]; then
            START=0
            END=14
        else
            START=15
            END=20
        fi

        OUTPUT_DIR="results/benchmarks/$MODEL_DIR/$SPLIT"

        mkdir -p "$OUTPUT_DIR"

        echo "============================================"
        echo "Model : $MODEL"
        echo "Split : $SPLIT"
        echo "============================================"

        # ----------------------------------------------------
        # Generate Predictions
        # ----------------------------------------------------

        for i in $(seq "$START" "$END"); do

            SEQUENCE=$(printf "%04d" "$i")

            echo "Processing sequence $SEQUENCE"

            python -m src.run_perception \
                --dataset-root "$DATASET_ROOT" \
                --sequence "$SEQUENCE" \
                --motion-model "$MODEL" \
                --output-dir "$OUTPUT_DIR" \
                > "$OUTPUT_DIR/${SEQUENCE}.log" 2>&1

            echo "Completed $SEQUENCE"
        done

        # ----------------------------------------------------
        # Run TrackEval
        # ----------------------------------------------------

        echo "Running TrackEval for $MODEL / $SPLIT"

        MODEL="$MODEL" \
        SPLIT="$SPLIT" \
        bash "$PROJECT_ROOT/run_trackeval.sh"

    done
done

echo "============================================"
echo "All motion-model benchmarks completed."
echo "============================================"