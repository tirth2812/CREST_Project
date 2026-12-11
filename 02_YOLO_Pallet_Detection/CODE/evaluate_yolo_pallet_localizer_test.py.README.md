# evaluate_yolo_pallet_localizer_test.py

**Purpose:** Historical YOLO11 held-out evaluation

Load the original helper and locked test configuration, evaluate five images and compare detections with ground truth. One CPU transfer supplies both coordinates and confidence scores.

## Operating notes

This legacy script requires original lab files, including `crest_pipeline.py` and YOLO11 weights, which are not part of this branch. It is not an evaluation script for the improved Stage 00 detector.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
This historical program executes a sequence at module level; the commented source sections describe its loading, processing and output steps.

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
