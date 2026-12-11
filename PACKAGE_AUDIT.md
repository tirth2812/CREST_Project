# Release package audit

Source: the uploaded `conveyor-upload` GitHub source archive (1114 files) and the supplied revised Phase 97/98 runtime draft. This is a release preparation, not a remote GitHub commit.

- The final live entry points are Phase 97 and Phase 98. Removed superseded live runners and their obsolete guides from this branch only; the original branch retains them.
- Existing training, annotation, evaluation, helper and diagnostic Python programs are retained.
- Every supplied non-document, non-Python asset is byte-identical to the original archive, including all datasets, images, saved configurations, results and seven Git LFS `.pt` pointers.
- The improved detector resolves to its original lab path or the matching Stage 00 repository path. Both final runners detect LFS pointer text before inference.
- Missing calibrations: `63_top_rfid_center_zone.json`, `70_bottom_rfid1_zone.json`, `96_pallet_centerline.json`. No substitute files were generated.
- Runtime draft testing was offline and synthetic. The release validation checks syntax, helper interfaces, source preservation and patch applicability. Actual camera, model inference, PLC communication, physical piston behavior and optimized FPS are not verified here.

This replaces the historical Phase 65 packaging audit for the clean branch. The original audit is preserved on `conveyor-upload`.
