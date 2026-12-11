# Shared detector and conveyor-region helper

`dynamic_live_pallet_detection.py` is the existing Stage 07 dependency, retained unchanged. Both final runtime scripts load it dynamically to read the saved conveyor boundary, build the valid conveyor-ring mask, obtain YOLO detections and filter boxes by the ring. The final scripts implement their own calibrated-path tracking and decision logic and configure the helper's inference size to 640. The related Stage 05 implementation documents earlier tracking development.

Keep this file beside the two final runtime scripts. Do not replace it with an unrelated historical copy.
