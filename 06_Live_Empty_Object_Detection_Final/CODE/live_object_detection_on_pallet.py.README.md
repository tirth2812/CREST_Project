# live_object_detection_on_pallet.py

**Purpose:** Historical two-model live classifier

Load the original tracker helper, detect and track pallets, crop each confirmed box, classify EMPTY/OBJECT_PRESENT and draw results. The fixed conveyor mask is cached.

## Operating notes

Requires the original YOLO11 detector, classifier and helper from the lab. Not the final YOLO26 inspection or PLC routing application.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `load_pallet_stage` | 78 |
| `write_readme` | 104 |
| `crop_pallet` | 227 |
| `normalize_class_name` | 283 |
| `classify_pallet` | 315 |
| `draw_result` | 362 |
| `main` | 604 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
