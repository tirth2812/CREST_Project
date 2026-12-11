# check_box_dropouts.py

**Purpose:** Historical dropout log analysis

Read a recorded CSV and summarize frame box counts, below-usual count intervals and held box-frames. A Counter replaces repeated scans of the count list.

## Operating notes

Supply an existing CSV path as the first argument, or the original lab log directory must exist. No camera, models or PLC are used.

See the [stage code guide](README.md) for the larger pipeline.

## Source map
This historical program executes a sequence at module level; the commented source sections describe its loading, processing and output steps.

## Verification scope

Syntax checked. Targeted offline checks are summarized in the [package audit](../../PACKAGE_AUDIT.md). No new real model inference, retraining or physical actuation is claimed.
