# CODE

**Location:** `05_Dynamic_Pallet_Detection/CODE`

## Purpose

Python programs and supporting scripts used by this stage. See per-code READMEs for inputs, function maps and operating instructions.

## Subfolders

- [DOCS](README_From_DOCS.md)

## Files

- `dynamic_live_pallet_detection.py` — [code README](dynamic_live_pallet_detection.py.README.md)

## File types in this folder

`.py`: 1

## Traceability

## Stage-wise source review

`dynamic_live_pallet_detection.py` is the historical standalone tracker and calibration tool. The live loop reuses the conveyor mask until resolution or calibration changes; detection tensors are moved to CPU once per prediction. The historical YOLO11 checkpoint path is retained. Stage 07 has a separate, matching YOLO26 helper; do not substitute one for the other.

## Current Python files

- [`dynamic_live_pallet_detection.py`](dynamic_live_pallet_detection.py) — [code guide](dynamic_live_pallet_detection.py.README.md)
