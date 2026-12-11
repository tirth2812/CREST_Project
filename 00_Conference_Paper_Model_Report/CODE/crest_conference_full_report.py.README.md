# crest_conference_full_report.py

**Purpose:** Research report generator

Inspect local model metadata, dataset counts, training logs and validation/test predictions. Counts manifest rows in a stream and uses batched classifier inference already present in the original.

## Operating notes

Historical lab paths and some historical source files/logs are not packaged. Missing data must be reported as missing; this is not the live system.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `say` | 60 |
| `section` | 66 |
| `files_in` | 73 |
| `file_hash` | 82 |
| `describe_model` | 90 |
| `describe_detection_data` | 114 |
| `describe_classification_data` | 164 |
| `training_details` | 191 |
| `historical_symbol_results` | 275 |
| `old_vs_new` | 298 |
| `evaluate_classifier` | 339 |
| `main` | 421 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
