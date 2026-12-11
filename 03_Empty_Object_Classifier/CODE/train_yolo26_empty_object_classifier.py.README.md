# train_yolo26_empty_object_classifier.py

**Purpose:** Historical EMPTY/OBJECT fair comparison

Reuse the earlier YOLO11 comparison split (95 train and 25 validation images per class), normalize labels, train and record per-class predictions. Redundant label comparisons were removed.

## Operating notes

This is not the final 148-image recipe. Requires the original lab dataset. Run only in a disposable copy with `--allow-rebuild` because generated outputs and weights are replaced.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `collect_images` | 182 |
| `normalize_class` | 203 |
| `verify_dataset` | 227 |
| `evaluate_validation` | 394 |
| `main` | 600 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
