# live_empty_object_classification.py

**Purpose:** Historical manual crop collector

Detect pallets using the original YOLO11 model, filter by the historical conveyor regions, freeze six crops, assign manual labels and save selected training images. Coordinates and confidences now share a CPU transfer.

## Operating notes

Requires original lab assets, camera and output paths. The six-slot collection workflow is historical; use Stage 07 for dynamic final inspection.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `center_inside_conveyor` | 118 |
| `toggle_label` | 140 |
| `reset_labels` | 155 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
