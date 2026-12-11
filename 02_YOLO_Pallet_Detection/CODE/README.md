# CODE

**Location:** `02_YOLO_Pallet_Detection/CODE`

## Purpose

Python programs and supporting scripts used by this stage. See per-code READMEs for inputs, function maps and operating instructions.

## Subfolders

- [DOCS](README_From_DOCS.md)

## Files

- `evaluate_yolo_pallet_localizer_test.py` — [code README](evaluate_yolo_pallet_localizer_test.py.README.md)
- `train_yolo26_pallet_localizer.py` — [code README](train_yolo26_pallet_localizer.py.README.md)

## File types in this folder

`.py`: 2

## Traceability

## Stage-wise source review

`train_yolo26_pallet_localizer.py` is the historical 20-image experiment (10/5/5), with a cached fallback source-image index. It requires `--allow-rebuild` because it replaces generated data and weights; run only in a disposable copy. `evaluate_yolo_pallet_localizer_test.py` is a historical YOLO11 evaluation requiring the original lab assets, not evaluation of the Stage 00 detector. It transfers detection results to CPU once. The 100-image detector trainer and comparison are in Stage 00.

## Current Python files

- [`evaluate_yolo_pallet_localizer_test.py`](evaluate_yolo_pallet_localizer_test.py) — [code guide](evaluate_yolo_pallet_localizer_test.py.README.md)
- [`train_yolo26_pallet_localizer.py`](train_yolo26_pallet_localizer.py) — [code guide](train_yolo26_pallet_localizer.py.README.md)
