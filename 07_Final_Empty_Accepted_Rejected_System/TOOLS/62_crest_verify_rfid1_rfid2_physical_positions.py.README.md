# 62_crest_verify_rfid1_rfid2_physical_positions.py

**Purpose:** Read-only dual-reader physical station check

Read both RFID word groups in a background thread, record arrival events and associate them with camera snapshots for manual physical verification. Removed a redundant overlay render.

## Operating notes

Use `--self-test` for the offline mapping check or `--console-only` without the camera. Reads PLC inputs; never writes output tags. Physical wiring must still be checked.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `load_camera_rois` | 55 |
| `read_words` | 79 |
| `plc_poll_thread` | 100 |
| `draw_label` | 151 |
| `annotate_frame` | 159 |
| `main` | 187 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
