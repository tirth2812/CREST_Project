# CODE

**Location:** `03_Empty_Object_Classifier/CODE`

## Purpose

Python programs and supporting scripts used by this stage. See per-code READMEs for inputs, function maps and operating instructions.

## Subfolders

- [DOCS](README_From_DOCS.md)

## Files

- `train_yolo26_empty_object_classifier.py` — [code README](train_yolo26_empty_object_classifier.py.README.md)

## File types in this folder

`.py`: 1

## Traceability

## Stage-wise source review

`train_yolo26_empty_object_classifier.py` is the older fair comparison (95 train and 25 validation images per class, batch 8, learning rate 0.001); it requires `--allow-rebuild` and original lab data. It is **not** the final 148-image experiment. `train_final_empty_object.py` is a new reproduction entry point for the archived 57/15/2 images per class, using the recorded core settings. It defaults to read-only split verification. The original final trainer and complete run arguments are unavailable. Training requires an explicitly selected trusted YOLO26 classification initialization checkpoint and a new output folder. No archived checkpoint is replaced.

### Verify the archived classifier split (no training)

```cmd
python train_final_empty_object.py
```

For a new experiment only: `python train_final_empty_object.py --train --base-model "C:\path\to\trusted_initialization.pt" --output "C:\path\to\new_run"`. Replace the example paths. The exact original initialization and unspecified training options must be recovered before claiming exact replication.

## Current Python files

- [`train_final_empty_object.py`](train_final_empty_object.py) — [code guide](train_final_empty_object.py.README.md)
- [`train_yolo26_empty_object_classifier.py`](train_yolo26_empty_object_classifier.py) — [code guide](train_yolo26_empty_object_classifier.py.README.md)
