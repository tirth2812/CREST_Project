# dynamic_live_pallet_detection.py

**Purpose:** Historical dynamic pallet detector

Calibrate the outer and inner conveyor boundaries, filter raw boxes to the valid ring, update the tracker and draw confirmed boxes. The standalone loop caches the mask and transfers detections to CPU once.

## Operating notes

Uses the historical YOLO11 checkpoint and lab paths. Stage 07 uses a different helper; never swap the two copies merely because the filenames match.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `write_readme` | 55 |
| `point_distance` | 243 |
| `normalize_points` | 251 |
| `denormalize_points` | 262 |
| `clean_polygon` | 277 |
| `save_boundary` | 312 |
| `load_boundary` | 338 |
| `create_ring_mask` | 378 |
| `calibration_screen` | 414 |
| `box_iou` | 769 |
| `ring_overlap_ratio` | 819 |
| `box_center_inside_ring` | 881 |
| `DynamicTracker` | 922 |
| `get_yolo_detections` | 1057 |
| `filter_by_ring` | 1115 |
| `draw_live_frame` | 1157 |
| `main` | 1342 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
