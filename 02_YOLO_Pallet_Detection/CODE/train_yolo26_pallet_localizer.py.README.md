# train_yolo26_pallet_localizer.py

**Purpose:** Historical 20-image YOLO26 detector training

Load existing annotation and split files, prepare YOLO labels, train the earlier detector, evaluate and save result images. The fallback source-image scan is indexed once per run.

## Operating notes

Historical recipe (10/5/5 split), not the improved Stage 00 model. Run only in a disposable copy using `python train_yolo26_pallet_localizer.py --allow-rebuild`, because it rebuilds generated data and replaces weights. Requires the original annotation files and GPU environment.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `load_json` | 48 |
| `recreate_directory` | 55 |
| `source_image_index` | 61 |
| `find_source_image` | 70 |
| `get_annotation_entry` | 84 |
| `yolo_label_line` | 98 |
| `create_subset` | 115 |
| `metric_value` | 167 |
| `evaluate_model` | 172 |
| `save_test_visuals` | 188 |
| `main` | 204 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
