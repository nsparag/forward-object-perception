#!/bin/bash

# FOP-001: YOLO Detector Evaluation
# Modify SEQUENCE to evaluate a different KITTI sequence.

DATASET_ROOT="/home/paragn2/DataSets/kitti"
SEQUENCE="0001"

python -m src.evaluation.evaluate_detector \
    --dataset-root "$DATASET_ROOT" \
    --sequence "$SEQUENCE"