# 07_compare_pallet_20_vs_100.py

**Purpose:** 20-image versus 100-image detector evaluation

Verify the common ten-image locked test set and its manifest, then evaluate both detector checkpoints with the same parameters. Only test rows are retained from the split manifest.

## Operating notes

No training. Requires both actual checkpoints and the same test dataset. Refuses to overwrite an existing comparison output folder.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `dataset_yaml` | 45 |
| `verify` | 56 |
| `evaluate` | 113 |
| `main` | 155 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
