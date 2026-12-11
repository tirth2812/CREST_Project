# pallet_annotator.py

**Purpose:** Manual pallet annotation

Choose diverse camera images, resume a saved selection, draw boxes and persist annotations in original image coordinates. The selection algorithm updates its distance vector in place.

## Operating notes

Uses the original lab image directory and JSON. Verify these before starting. Editing annotations is intentional; do not run against the only copy of a dataset unless changes are authorized.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `list_class_images` | 34 |
| `image_feature` | 53 |
| `select_diverse_images` | 102 |
| `load_annotations` | 178 |
| `save_annotations` | 206 |
| `build_or_restore_selection` | 220 |
| `class_values` | 304 |
| `class_color` | 318 |
| `PalletAnnotator` | 327 |
| `main` | 852 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
