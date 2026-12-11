# 06_train_pallet_yolo26_100.py

**Purpose:** Improved 100-image detector training

Verify the 80/10/10 split and all 972 annotations, resolve the original checkpoint, then fine-tune YOLO26n with the recorded settings. A temporary YAML points to the selected lab or repository dataset. Labels are counted without allocating a list for each label file.

## Operating notes

Requires the GPU environment, PyYAML and actual Git LFS model weights. The run creates new training output; it does not replace the released detector. Running the script starts training.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `dataset_yaml` | 52 |
| `verify_dataset` | 63 |
| `main` | 156 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
