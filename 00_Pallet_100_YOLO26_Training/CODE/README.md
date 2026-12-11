# Code guide

## Stage-wise source review

`06_train_pallet_yolo26_100.py` trains the improved detector, with the recorded 80/10/10 split and 972-label check. `07_compare_pallet_20_vs_100.py` evaluates both checkpoints on the same locked test set. Both use the original lab paths when present, or packaged assets otherwise. A temporary YAML resolves the actual dataset path without editing the archived YAML. The existing trained weights are not overwritten. Training arguments are unchanged; actual training has not been rerun.

## Current Python files

- [`06_train_pallet_yolo26_100.py`](06_train_pallet_yolo26_100.py) — [code guide](06_train_pallet_yolo26_100.py.README.md)
- [`07_compare_pallet_20_vs_100.py`](07_compare_pallet_20_vs_100.py) — [code guide](07_compare_pallet_20_vs_100.py.README.md)
