# train_final_marking_classifier.py

**Purpose:** Final X/NO_X marking dataset reproduction

Verify the archived medium-focus 84/15/12 images per class. Explicit training stages train/validation images in a temporary directory and uses the documented core settings; the held-out test images remain untouched.

## Operating notes

Run `python train_final_marking_classifier.py` for a read-only check. For training supply `--train --base-model <trusted-local-YOLO26-classifier.pt> --output <new-directory>`. The original training source, initialization and complete run settings are unavailable; this is a new reproduction recipe. No released model is overwritten.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `verify_dataset` | 19 |
| `main` | 33 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
