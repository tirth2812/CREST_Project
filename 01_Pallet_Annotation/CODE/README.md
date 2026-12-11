# CODE

**Location:** `01_Pallet_Annotation/CODE`

## Purpose

Python programs and supporting scripts used by this stage. See per-code READMEs for inputs, function maps and operating instructions.

## Subfolders

- [DOCS](README_From_DOCS.md)

## Files

- `pallet_annotator.py` — [code README](pallet_annotator.py.README.md)

## File types in this folder

`.py`: 1

## Traceability

## Stage-wise source review

`pallet_annotator.py` retains saved selections and writes the original-coordinate bounding boxes to JSON. Diversity selection reuses its minimum-distance vector instead of allocating a new vector per sample. The original lab source path is retained.

## Current Python files

- [`pallet_annotator.py`](pallet_annotator.py) — [code guide](pallet_annotator.py.README.md)
