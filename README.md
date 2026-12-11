# A Vision-Driven Real-Time Conveyor Pallet Inspection in Smart Manufacturing

Master's project, California State Polytechnic University, Pomona. Developed in the CREST laboratory. The system uses a fixed RGB camera, three YOLO26 models, temporal inspection decisions, RFID identity association and PLC-controlled pallet stopping. Its real-time data can support the digital twin developed by a separate team.

**Branch: `conveyor-final`.** The original `conveyor-upload` branch preserves the historical live experiments. This branch retains the original research stages and assets, but presents two final integrated runtime entry points.

## System pipeline

```text
Camera frame
  -> original and enhanced pallet detection
  -> conveyor mask, duplicate suppression, path-constrained tracking
  -> EMPTY / OBJECT_PRESENT classification
  -> marking classification for occupied pallets
  -> eligible-view voting and persistent inspection state
  -> RFID identity association (parallel PLC polling)
  -> fresh station validation and optional piston request
  -> operator display and logs
```

EMPTY is green, ACCEPTED (check marking) is cyan, and REJECTED (X marking) is red. UNKNOWN/CHECKING indicates insufficient evidence. Temporary visual track IDs are not physical RFID numbers. An uncertain association must not authorize a stop.

## Final runtime

- [Phase 97 reference runtime](07_Final_Empty_Accepted_Rejected_System/CODE/97_path_continuity_pistons.py): integrated inspection, calibrated-path tracking, RFID and timed piston routing.
- [Phase 98 optimized runtime](07_Final_Empty_Accepted_Rejected_System/CODE/98_optimized_pipeline_pistons.py): same intended decision and routing behavior with cached preprocessing, concurrent same-frame preprocessing and reduced redundant tracking computations.
- [Runtime instructions and dependencies](07_Final_Empty_Accepted_Rejected_System/CODE/README.md)
- [Configuration and missing calibration files](07_Final_Empty_Accepted_Rejected_System/CONFIG/README.md)

The runtime defaults to dry-run piston output, but can still read the PLC. Live actuation requires independent verification of wiring, PLC-owned output protection, interlocks and emergency stop. Robot-triggered release is future work.

## Repository organization

| Folder | Purpose |
|---|---|
| [00_Pallet_100_YOLO26_Training](00_Pallet_100_YOLO26_Training/) | Improved detector dataset, training, checkpoint and results |
| [00_Conference_Paper_Model_Report](00_Conference_Paper_Model_Report/) | Research analysis and graph-generation tools |
| [01_Pallet_Annotation](01_Pallet_Annotation/) | Manual bounding-box annotation and images |
| [02_YOLO_Pallet_Detection](02_YOLO_Pallet_Detection/) | Original detector training and evaluation |
| [03_Empty_Object_Classifier](03_Empty_Object_Classifier/) | Object-presence dataset and training |
| [04_Live_Empty_Object_System](04_Live_Empty_Object_System/) | Earlier combined live vision |
| [05_Dynamic_Pallet_Detection](05_Dynamic_Pallet_Detection/) | Tracking and conveyor-region development |
| [06_Live_Empty_Object_Detection_Final](06_Live_Empty_Object_Detection_Final/) | Earlier integrated vision stage |
| [07_Final_Empty_Accepted_Rejected_System](07_Final_Empty_Accepted_Rejected_System/) | Final three-model inspection, RFID, PLC and supporting assets |

Training, annotation, evaluation, and diagnostic tools are retained. They are not additional runtime entry points. Superseded live phases 49, 65, 70 and 92 are available in the original branch instead of this release.

## Model assets and calibration

All supplied datasets, checkpoints and JSON configurations are preserved. The source archive contains Git LFS pointers for seven `.pt` files, not the actual checkpoint bytes. Use a Git checkout with `git lfs pull` and verify the objects before inference. No retraining or checkpoint substitution is implied.

The original conveyor boundary is included. Three saved calibrations were absent from the provided source archive: the top RFID zone, bottom RFID zone and conveyor centerline. They must be recovered or calibrated on the actual lab system before live testing; no invented geometry has been added.

## Validation status

The project report documents historical evaluation results. Do not attribute those measurements to the optimized release without benchmarking it. See [PACKAGE_AUDIT.md](PACKAGE_AUDIT.md) for what was checked and what still requires hardware validation.

## Stage-wise source maintenance

Each retained Python tool has been reviewed. See the `CODE/README.md` and `TOOLS/README.md` files for the stage-specific changes and historical dependencies. The two final runtime scripts remain unchanged from the previous release commit. New classifier reproduction scripts are explicitly identified as new recipes, not recovered original final training scripts. Dataset images, labels, trained weights, saved configurations and original result artifacts remain unchanged by this follow-up patch. No GPU retraining or physical testing was performed.
