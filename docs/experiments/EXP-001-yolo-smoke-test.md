# EXP-001: YOLO11n Smoke Test

## Objective

Verify that YOLO11n can perform object detection
successfully on the development laptop.

## Test Configuration

- Model: YOLO11n
- Framework: Ultralytics 8.4.230
- PyTorch: 2.14.1+cpu
- Device: CPU
- Processor: Intel Core i7-1165G7
- Input: Ultralytics bus.jpg sample image

## Results

- Persons detected: 4
- Buses detected: 1
- Preprocessing: 5.6 ms
- Inference: 92.9 ms
- Postprocessing: 14.1 ms
- Total processing time: 112.6 ms

## Conclusion

YOLO11n inference executed successfully on the CPU.

This experiment verifies basic inference functionality only.
It does not establish detection accuracy, sustained throughput,
or compliance with FOP-001 performance requirements.

## Status

PASS