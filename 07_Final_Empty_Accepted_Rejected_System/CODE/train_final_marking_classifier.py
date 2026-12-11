"""Reproduction entry point for the documented final Final Empty Accepted Rejected System dataset.

The original final training source and complete run arguments are not in the
archive. This is a new, explicit recipe using the recorded core settings, not
an assertion that it recreates the released checkpoint bit for bit.
"""
from pathlib import Path
import argparse
import shutil
import tempfile

STAGE = Path(__file__).resolve().parent.parent
DATASET = STAGE / "DATASET" / "CREST_MEDIUM_FOCUS_AUGMENTED"
CLASSES = ('NO_X', 'X')
COUNTS = dict(zip(("train", "val", "test"), (84, 15, 12)))
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Step 1: Check the published split without moving or changing any images.
def verify_dataset(dataset):
    samples = []
    for split, expected in COUNTS.items():
        for label in CLASSES:
            folder = dataset / split / label
            images = sorted(p for p in folder.iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if len(images) != expected:
                raise ValueError(f"{folder}: expected {expected} images, found {len(images)}")
            print(f"{split} / {label}: {len(images)} images")
            samples.extend((split, label, path) for path in images)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--train", action="store_true", help="Explicitly start a new GPU training run")
    parser.add_argument("--base-model", type=Path, help="Existing, trusted YOLO26 classification initialization checkpoint")
    parser.add_argument("--output", type=Path, help="A new output directory, not an existing experiment")
    args = parser.parse_args()
    samples = verify_dataset(args.dataset)
    print(f"Verified {len(samples)} images; train/validation/test split unchanged.")
    if not args.train:
        return  # Default is a read-only dataset check; no GPU or model load.
    if args.base_model is None or args.output is None:
        parser.error("--train requires --base-model and --output")
    if not args.base_model.is_file():
        parser.error("The initialization checkpoint is missing; no substitute will be downloaded.")
    with args.base_model.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            parser.error("Download the actual Git LFS checkpoint first.")
    if args.output.exists():
        parser.error("Output already exists; choose a new directory.")

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("Activate the laboratory GPU environment before training.")
    model = YOLO(str(args.base_model.resolve()))
    if model.task != "classify":
        raise ValueError("Expected a YOLO26 classification checkpoint, not a detector.")
    # Step 2: Stage only images in a temporary dataset, keeping framework
    # caches and generated files away from the published source dataset.
    # The held-out test split is verified above but never passed to training.
    with tempfile.TemporaryDirectory(prefix="crest_classification_") as temporary:
        working_data = Path(temporary)
        for split, label, source in samples:
            if split == "test":
                continue
            destination = working_data / split / label / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        # Step 3: Fine-tune with the documented core settings. Keep all
        # unrecorded augmentation/scheduler settings at framework defaults;
        # the exact historical initialization and effective options are unknown.
        model.train(
            data=str(working_data), imgsz=640, epochs=60, patience=15,
            batch=8, optimizer="AdamW", lr0=0.0002, weight_decay=0.0005,
            seed=42, deterministic=True, device=0, workers=0, pretrained=True,
            project=str(args.output.resolve().parent), name=args.output.name,
            exist_ok=False, plots=True, save=True,
        )
    # Step 4: Keep the new checkpoint separate. Do not replace release weights.
    print("New run:", model.trainer.save_dir)
    print("Best checkpoint:", Path(model.trainer.save_dir) / "weights" / "best.pt")
    print("No held-out test inference or released checkpoint replacement performed.")


if __name__ == "__main__":
    main()
