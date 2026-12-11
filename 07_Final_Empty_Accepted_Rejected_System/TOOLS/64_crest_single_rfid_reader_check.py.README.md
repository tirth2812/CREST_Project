# 64_crest_single_rfid_reader_check.py

**Purpose:** Read-only single-reader check

Read four RFID input words in one PLC request, map known tags and print new physical arrivals with timestamps. Existing polling, empty-latch and error behavior are preserved.

## Operating notes

Run with `--reader 1` or `--reader 2` only when authorized to read the lab PLC. No camera or PLC writes. No additional speed optimization was warranted.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
| Function or class | Line |
|---|---:|
| `read_one_reader` | 27 |
| `stamp` | 45 |
| `main` | 49 |

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
