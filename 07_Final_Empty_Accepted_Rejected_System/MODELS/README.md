# Trained model checkpoints

The final runtime uses the local `empty_object_yolo26n_cls_best.pt` and `x_no_x_yolo26n_medium_focus_final_hard_best.pt` classifiers. The improved detector is [Stage 00 best.pt](../../00_Pallet_100_YOLO26_Training/pallet_yolo26_100_v2/weights/best.pt), or the matching original lab checkpoint. `pallet_yolo26n_best.pt` is the historical detector, retained for reference.

All `.pt` entries in the supplied archive are Git LFS pointers. The actual binary checkpoints must be retrieved from the existing LFS store or the lab. No model data has been replaced or retrained.
