# train_final_empty_object.py

**Purpose:** Final EMPTY/OBJECT dataset reproduction

Verify the archived 57/15/2 images per class. With explicit training authorization, stage only train and validation images in a temporary working dataset, fine-tune with the documented core settings and save a separate checkpoint.

## Operating notes

Run `python train_final_empty_object.py` for a read-only check. For training supply `--train --base-model <trusted-local-YOLO26-classifier.pt> --output <new-directory>`. Exact historical initialization and full run options were not supplied; this is a new reproduction recipe, not the recovered original. No test inference by default.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `verify_dataset` | 19 |
| `main` | 33 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
