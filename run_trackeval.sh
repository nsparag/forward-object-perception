#!/bin/bash
set -e

# FOP-001: KITTI Tracking Evaluation
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
TRACKEVAL_ROOT="$HOME/learning/TrackEval"

python "$TRACKEVAL_ROOT/scripts/run_kitti.py" \
    --GT_FOLDER "$PROJECT_ROOT/results/trackeval/gt" \
    --TRACKERS_FOLDER "$PROJECT_ROOT/results/trackeval/trackers" \
    --TRACKERS_TO_EVAL fop_baseline \
    --CLASSES_TO_EVAL car pedestrian \
    --SPLIT_TO_EVAL training \
    --PLOT_CURVES False