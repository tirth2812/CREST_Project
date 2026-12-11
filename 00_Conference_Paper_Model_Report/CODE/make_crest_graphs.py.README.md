# make_crest_graphs.py

**Purpose:** Research figure generator

Read recorded epoch metrics, select candidate logs, generate curves, charts and a source manifest. CSV rows are processed as they are read.

## Operating notes

Requires NumPy and Matplotlib. Bundled or original logs must exist for a curve to be drawn; no new model training is performed.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `read_csv` | 72 |
| `value` | 93 |
| `is_detector` | 100 |
| `is_classifier` | 104 |
| `identify_log` | 108 |
| `discover_logs` | 133 |
| `select_logs` | 163 |
| `smooth` | 199 |
| `setup` | 210 |
| `footer` | 225 |
| `save` | 229 |
| `tidy_y` | 241 |
| `line_chart` | 256 |
| `bar_chart` | 289 |
| `grouped_percent` | 310 |
| `stacked_datasets` | 330 |
| `heatmap` | 351 |
| `draw_detector_training` | 369 |
| `draw_classifier_training` | 418 |
| `draw_report_metrics` | 444 |
| `copy_reference_images` | 513 |
| `write_report_and_zip` | 527 |
| `main` | 578 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
