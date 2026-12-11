
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager
import csv

import torch
from ultralytics import YOLO

BASE = Path(r"C:\Do_Not_Delete_PLC\Conference")

DATASET = BASE / "00_Pallet_100_YOLO26_Dataset_v2"
STAGE_DIR = Path(__file__).resolve().parent.parent
if not (DATASET / "data.yaml").is_file():
    DATASET = STAGE_DIR / "DATASET" / "100_IMAGE_DETECTOR"
DATA_YAML = DATASET / "data.yaml"

OLD_MODEL = (
    Path(r"C:\Do_Not_Delete_PLC\CREST_YOLO26")
    / "07_Final_Empty_Accepted_Rejected_System"
    / "MODELS"
    / "pallet_yolo26n_best.pt"
)

NEW_MODEL = (
    BASE
    / "00_Pallet_100_YOLO26_Training"
    / "pallet_yolo26_100_v2"
    / "weights"
    / "best.pt"
)

OUTPUT = BASE / "00_Pallet_20_vs_100_Comparison"

if not OLD_MODEL.is_file():
    OLD_MODEL = STAGE_DIR.parent / "02_YOLO_Pallet_Detection" / "MODEL" / "pallet_yolo26n_best.pt"
if not NEW_MODEL.is_file():
    NEW_MODEL = STAGE_DIR / "pallet_yolo26_100_v2" / "weights" / "best.pt"
if not BASE.is_dir():
    OUTPUT = STAGE_DIR / "REPRODUCTION_COMPARISON"

# The saved YAML records the original Windows path. Use a temporary copy for
# a checkout on another computer; never edit the versioned dataset YAML.
@contextmanager
def dataset_yaml():
    import yaml

    with TemporaryDirectory(prefix="crest_detector_") as directory:
        config = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
        config["path"] = str(DATASET.resolve())
        temporary = Path(directory) / "data.yaml"
        temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        yield temporary

# Reject mismatched test files and confirm that all ten test images came from the new source set.
def verify():
    for path in (DATA_YAML, OLD_MODEL, NEW_MODEL):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT.exists():
        raise RuntimeError(
            "Comparison output already exists. "
            "Existing results will not be overwritten."
        )

    image_dir = DATASET / "images" / "test"
    label_dir = DATASET / "labels" / "test"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".bmp"
        )
    )

    labels = sorted(label_dir.glob("*.txt"))

    if len(images) != 10 or len(labels) != 10:
        raise RuntimeError(
            "Expected 10 test images and labels."
        )

    if {p.stem for p in images} != {
        p.stem for p in labels
    }:
        raise RuntimeError(
            "Test image/label mismatch."
        )

    manifest_path = DATASET / "split_manifest.csv"

    with manifest_path.open(
        newline="", encoding="utf-8"
    ) as stream:
        # Only the locked test records matter here; skip the training rows.
        test_rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]

    if (
        len(test_rows) != 10
        or any(
            row["source_type"] != "new_80"
            for row in test_rows
        )
    ):
        raise RuntimeError(
            "Unexpected test split."
        )

    print("Test set verified: 10 new images")

# Evaluate one saved model on the same locked test split with identical settings.
def evaluate(model_path, name):
    print()
    print("=" * 55)
    print(name)
    print("=" * 55)

    with model_path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(f"Git LFS checkpoint not downloaded: {model_path}")
    model = YOLO(str(model_path))

    with dataset_yaml() as runtime_yaml:
        metrics = model.val(
            data=str(runtime_yaml),
            split="test",
            imgsz=960,
            batch=4,
            device=0,
            workers=0,
            conf=0.001,
            iou=0.70,
            max_det=300,
            project=str(OUTPUT),
            name=name,
            exist_ok=False,
            plots=True,
            verbose=False,
        )

    values = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }

    for key, value in values.items():
        print(f"{key}: {value:.4f}")

    return values

# Compare the two checkpoints without changing weights or selecting a new threshold.
def main():
    print("CREST - PALLET MODEL COMPARISON")
    print("Original model remains unchanged.")
    print("No training will be performed.")

    verify()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable.")

    print("GPU:", torch.cuda.get_device_name(0))

    old = evaluate(
        OLD_MODEL,
        "original_20_image_model",
    )

    new = evaluate(
        NEW_MODEL,
        "conference_100_image_model",
    )

    report = [
        "CREST PALLET DETECTION COMPARISON",
        "=" * 55,
        "Dataset: 10 common held-out test images",
        "Evaluation image size: 960",
        "",
        "Metric          Original20    New100    Difference",
    ]

    for key in (
        "precision",
        "recall",
        "map50",
        "map50_95",
    ):
        difference = new[key] - old[key]

        report.append(
            f"{key:15s} "
            f"{old[key]:9.4f} "
            f"{new[key]:9.4f} "
            f"{difference:+9.4f}"
        )

    report.extend([
        "",
        "This is a model-level test comparison.",
        "Visual annotation and split audits are",
        "required before reporting final conclusions.",
        "",
        f"Original model: {OLD_MODEL}",
        f"Conference model: {NEW_MODEL}",
        "",
        "Neither model was modified.",
    ])

    report_path = OUTPUT / "comparison_results.txt"

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print()
    print("\n".join(report))
    print()
    print("Saved:", report_path)

if __name__ == "__main__":
    main()
