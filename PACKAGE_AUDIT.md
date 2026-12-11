# Release package audit

Source: the uploaded `conveyor-upload` GitHub source archive (1114 files) and the supplied revised Phase 97/98 runtime draft. This is a release preparation, not a remote GitHub commit.

- The final live entry points are Phase 97 and Phase 98. Removed superseded live runners and their obsolete guides from this branch only; the original branch retains them.
- Existing training, annotation, evaluation, helper and diagnostic Python programs are retained.
- Every supplied non-document, non-Python asset is byte-identical to the original archive, including all datasets, images, saved configurations, results and seven Git LFS `.pt` pointers.
- The improved detector resolves to its original lab path or the matching Stage 00 repository path. Both final runners detect LFS pointer text before inference.
- Missing calibrations: `63_top_rfid_center_zone.json`, `70_bottom_rfid1_zone.json`, `96_pallet_centerline.json`. No substitute files were generated.
- Runtime draft testing was offline and synthetic. The release validation checks syntax, helper interfaces, source preservation and patch applicability. Actual camera, model inference, PLC communication, physical piston behavior and optimized FPS are not verified here.

This replaces the historical Phase 65 packaging audit for the clean branch. The original audit is preserved on `conveyor-upload`.


## Follow-up: stage-wise source review

This follow-up is based on the exact uploaded `conveyor-upload` archive with the previous release review files applied (the patch that the user committed as `458437a`). It changes only `.py` and code documentation `.md` files. No datasets, labels, checkpoints, configuration files or result artifacts are included in the patch. Both final Phase 97/98 source files are byte-identical to the previous release; their shared helper has a targeted CPU transfer improvement.

- 15 previously retained supporting Python scripts reviewed and revised; the single-reader diagnostic receives comments only, as it already batches input words.
- Two new classifier reproduction scripts use archived splits and the recorded core hyperparameters. The original final classifier training files and complete run arguments are absent, so no exact replication is claimed. The historical trainers remain distinguishable and require explicit `--allow-rebuild` before replacing generated data or weights.
- All 19 Python files compile. Synthetic tensor-backed fake detections match both original helper outputs; masks match on three image sizes. Image-selection results match the original for three synthetic feature sets. The archived detector dataset verifies 80/10/10 images and 761/106/105 boxes (972 total). The comparison confirms the ten locked new test images. Both classifier scripts verify their actual archived datasets (148 and 222 images) in read-only mode. Temporary detector YAML leaves the source YAML unchanged. CSV parsing matches original behavior for empty, header-only and invalid-numeric test cases. Historical class normalization and the dual-reader offline mapping self-test pass.
- Real Ultralytics model inference, training, GPU performance, camera/PLC communication and physical piston behavior remain untested in this environment. The old YOLO11 lab-only tools still require their original assets. No missing calibration is fabricated. No GPU speedup is claimed for training; the documented training settings are preserved and the changes target redundant CPU/IO work.
