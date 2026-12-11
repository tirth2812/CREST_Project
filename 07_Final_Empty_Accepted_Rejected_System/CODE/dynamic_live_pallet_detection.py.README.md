# dynamic_live_pallet_detection.py

**Purpose:** Shared Stage 07 detector helper

Both final scripts dynamically load this helper for boundary loading, ring creation, YOLO detection and filtering. The detection tensor moves to CPU once; the standalone loop caches the mask. The final runners retain their own path tracker and override the detector inference size to 640.

## Operating notes

Keep this exact Stage 07 helper beside Phase 97 and 98. Its standalone detector defaults differ from the integrated runtime. Do not substitute the historical Stage 05 helper.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `write_readme` | 55 |
| `point_distance` | 246 |
| `normalize_points` | 254 |
| `denormalize_points` | 265 |
| `clean_polygon` | 280 |
| `save_boundary` | 315 |
| `load_boundary` | 341 |
| `create_ring_mask` | 381 |
| `calibration_screen` | 417 |
| `box_iou` | 772 |
| `ring_overlap_ratio` | 822 |
| `box_center_inside_ring` | 884 |
| `DynamicTracker` | 925 |
| `get_yolo_detections` | 1075 |
| `filter_by_ring` | 1133 |
| `draw_live_frame` | 1175 |
| `main` | 1360 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
