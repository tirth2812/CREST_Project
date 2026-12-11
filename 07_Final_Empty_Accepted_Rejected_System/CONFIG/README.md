# Conveyor and RFID calibration

The supplied archive includes the original `conveyor_boundary.json`; it is retained byte-for-byte. Its polygon coordinates are specific to the original camera view.

| File | Status in source archive |
|---|---|
| `conveyor_boundary.json` | Included |
| `63_top_rfid_center_zone.json` | Not included |
| `70_bottom_rfid1_zone.json` | Not included |
| `96_pallet_centerline.json` | Not included |

The missing files are intentionally not fabricated. On the lab computer, preserve existing valid calibrations or perform fresh calibration with the actual camera and conveyor. The final runtime can prompt for centerline calibration, and its Z/B controls edit the RFID zones. Verify exact behavior before saving. Do not enable live output until the station mapping, calibrations and independent machine safety controls have been verified.
