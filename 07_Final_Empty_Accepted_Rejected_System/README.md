# Final integrated conveyor inspection

This stage is the main runtime for the three YOLO26 models, path tracking, temporal classification, persistent RFID identity and station-specific PLC requests.

| Folder | Purpose |
|---|---|
| [CODE](CODE/README.md) | Phase 97 reference, Phase 98 optimized, shared detector helper and log-analysis utility |
| [CONFIG](CONFIG/README.md) | Conveyor region and runtime calibration instructions |
| [DATASET](DATASET/README.md) | Original marking datasets retained unchanged |
| [MODELS](MODELS/README.md) | Classifier checkpoints and historical detector |
| [TOOLS](TOOLS/README.md) | Read-only RFID diagnostics |

The improved detector is stored in [Stage 00](../00_Pallet_100_YOLO26_Training/pallet_yolo26_100_v2/weights/). Both final runners use that detector, not the older detector in this stage. Historical training and evaluation stages remain in the repository. The original `conveyor-upload` branch retains previous numbered live phases.

Start with [CODE/README.md](CODE/README.md). Use dry-run and verify the lab setup before live output. The saved RFID zones and centerline were not supplied in the source archive. No hardware or performance claim is made for this release.

## Marking classifier training

See [the CODE guide](CODE/README.md) for the new final-dataset reproduction entry point and its limitations. The existing deployed weights and both runtime scripts are retained.
