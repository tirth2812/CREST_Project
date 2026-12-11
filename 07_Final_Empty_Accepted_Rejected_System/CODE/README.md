# CREST conveyor inspection: final runtime

A vision-driven real-time conveyor pallet inspection system for smart manufacturing. The application combines three trained YOLO26 models, path-constrained tracking, temporal decisions, RFID identification and PLC-controlled stopping stations.

## Runtime files

| File | Purpose |
|---|---|
| `97_path_continuity_pistons.py` | Reference integrated runtime; executable logic preserved from Phase 97. |
| `98_optimized_pipeline_pistons.py` | Optimized runtime; same inspection and routing rules, with reduced CPU work. |
| `dynamic_live_pallet_detection.py` | Required detector and conveyor-mask helper; use the reviewed Stage 07 version. |

Earlier numbered live experiments (including Phase 92) are retained on `conveyor-upload`, not in this release. `check_box_dropouts.py` is a historical log-analysis utility, not a runtime entry point. Retain training, annotation and evaluation utilities needed by the other project stages. Do not delete dependencies based on their names alone.

## How the application works

1. Capture a single RGB camera frame. The pallet view uses gamma and CLAHE; the marking view uses a separate enhancement.
2. Detect pallets in the original and enhanced images, merge overlapping detections and reject boxes outside the conveyor mask.
3. Track pallets along the calibrated closed centerline. Suppress duplicates and preserve a confirmed identity through bounded gaps. Estimated boxes are display-only, not new classification evidence.
4. Classify actual pallet crops as EMPTY or OBJECT_PRESENT. Use asymmetric temporal confirmation to reject transient observations.
5. For pallets containing an object, classify the marking in a medium-focus crop. Use clean-view eligibility, a fast new-object window and temporal voting to decide ACCEPTED or REJECTED.
6. Poll both RFID readers in a background thread and map four-word tag values to permanent physical identities using the calibrated camera zones.
7. Maintain classification records by physical pallet ID. Validate current observed identity, station zone, class and fresh RFID evidence before requesting a stop.
8. Render live states and estimated boxes, and record decision and station events. The separate PLC output worker handles timed output requests when explicitly enabled.

## Runtime dependencies

Keep the following existing project assets, with the exact trained weights and saved calibrations:

- `CODE/dynamic_live_pallet_detection.py`
- `MODELS/empty_object_yolo26n_cls_best.pt`
- `MODELS/x_no_x_yolo26n_medium_focus_final_hard_best.pt`
- `CONFIG/conveyor_boundary.json`
- `CONFIG/96_pallet_centerline.json`
- `CONFIG/63_top_rfid_center_zone.json`
- `CONFIG/70_bottom_rfid1_zone.json`
- Improved detector: `C:\Do_Not_Delete_PLC\Conference\00_Pallet_100_YOLO26_Training\pallet_yolo26_100_v2\weights\best.pt`

The runtime uses the exact improved lab checkpoint when available, otherwise the corresponding Stage 00 checkpoint in the repository. It refuses to load Git LFS pointer text as model weights. All supplied model pointers and data are unchanged. The archive contains `conveyor_boundary.json`, but the top/bottom RFID zone files and centerline are missing; see [CONFIG](../CONFIG/README.md) before hardware use.

Python dependencies include Ultralytics, PyTorch with the lab GPU/CUDA setup, OpenCV, NumPy and pylogix. Use the existing lab environment. The runtime helper is explicitly configured with a detector inference image size of 640; the report's documented detector training size is 960. Do not conflate them or change the runtime setting without a measured comparison.

## Windows lab execution

Open CMD and run each command separately:

```cmd
call C:\VLM_Finetune\vlm_env\Scripts\activate.bat
cd /d "C:\Do_Not_Delete_PLC\CREST_YOLO26\07_Final_Empty_Accepted_Rejected_System\CODE"
python -u 97_path_continuity_pistons.py
```

Optimized version with processing-time profiling:

```cmd
python -u 98_optimized_pipeline_pistons.py --profile-pipeline
```

Serial preprocessing comparison:

```cmd
python -u 98_optimized_pipeline_pistons.py --serial-preprocess --profile-pipeline
```

Both default to dry-run for piston output; RFID polling can still connect to the PLC. Confirm the exact local file and current hardware configuration before enabling live actuation. Live output requires `--live --confirm-piston-mapping`, a separately verified physical station mapping, independent PLC-owned output watchdog and interlocks, and an operative emergency stop. A command-line flag is not a machine-safety check.

## Station routing

| State | Top RFID2 / Piston_ST2 | Bottom RFID1 / Piston_ST1 |
|---|---|---|
| ACCEPTED | Timed stop | Pass |
| REJECTED | Pass | Timed stop |
| EMPTY | Pass | Pass |
| Unverified / uncertain | No stop request | No stop request |

Nominal stop duration: 2 seconds. Actual machine behavior is not validated by an offline test. Robot-controlled release is future work.

## Optimization details

The optimized script retains the original Phase 98 LUTs, fixed conveyor mask cache and one-frame-in-flight preprocessing worker. The additional revision indexes association candidates by their shared track and detection instead of scanning every unrelated candidate, and removes two unused local calculations from the frame loop. Model inference order, classification rules, calibrated tracking, RFID checks and PLC code are retained. The reference script was reformatted and commented in the runtime draft. This release also adds the same detector-path fallback and LFS-pointer check to both scripts; no classifier or station rules were changed in that step. Internal historical function names and diagnostics are retained for compatibility.

## Previous draft verification and remaining work

- Both Python files compile.
- The draft Phase 97 executable AST matched its original source before this release added model-path handling.
- Five existing offline self-test functions passed for each runtime, including station routing and RFID association.
- Preprocessing was pixel-identical between reference, original optimized and revised optimized code on three synthetic image sizes.
- Original and revised optimized tracking outputs, internal state and held boxes were identical over 3,000 simulated frames.
- Parallel/serial same-frame outputs matched using a fake detector; conveyor mask cache invalidated on frame-size changes.

Tests used synthetic inputs and a stub for the unavailable Ultralytics import. No real inference, camera, model weights, PLC or piston was used. No new FPS improvement or physical routing accuracy is claimed. The supplied branch archive has now been inspected. For release-specific verification and limitations, see [PACKAGE_AUDIT.md](../../PACKAGE_AUDIT.md).

## Stage-wise source review

The Stage 07 `dynamic_live_pallet_detection.py` helper now transfers a complete detection tensor to CPU before iterating boxes; its standalone loop caches the conveyor mask. Both final runtime entry points remain unchanged in this follow-up. `check_box_dropouts.py` counts box-frequency totals in one pass. **New:** `train_final_marking_classifier.py` provides a documented reproduction entry point for the archived medium-focus X/NO_X dataset (84/15/12 per class). It defaults to read-only split verification and requires explicit `--train`, a trusted local YOLO26 classifier initialization checkpoint and a new output folder to train. It uses the recorded core settings (640, 60 epochs, patience 15, batch 8, AdamW, lr 0.0002, weight decay 0.0005, seed 42); full historical arguments and initialization are not available. It does not evaluate the held-out test set or overwrite deployed weights.

### Verify the archived classifier split (no training)

```cmd
python train_final_marking_classifier.py
```

For a new experiment only: `python train_final_marking_classifier.py --train --base-model "C:\path\to\trusted_initialization.pt" --output "C:\path\to\new_run"`. Replace the example paths. The exact original initialization and unspecified training options must be recovered before claiming exact replication.

## Current Python files

- [`97_path_continuity_pistons.py`](97_path_continuity_pistons.py)
- [`98_optimized_pipeline_pistons.py`](98_optimized_pipeline_pistons.py)
- [`check_box_dropouts.py`](check_box_dropouts.py) — [code guide](check_box_dropouts.py.README.md)
- [`dynamic_live_pallet_detection.py`](dynamic_live_pallet_detection.py) — [code guide](dynamic_live_pallet_detection.py.README.md)
- [`train_final_marking_classifier.py`](train_final_marking_classifier.py) — [code guide](train_final_marking_classifier.py.README.md)
