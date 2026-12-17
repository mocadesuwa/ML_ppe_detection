"""Prepare and review a standalone single-class YOLO face dataset."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack, cast

from scripts.local_config import FACE_TRAIN_FIELDS, device_name, resolve_training_seed
from src.common import (
    IMAGE_SUFFIXES, local_caches, project_path, publish_path, run_directory, select_device, sha256, validate_run_name,
)
from src.common import load_yaml  # pyright: ignore[reportUnknownVariableType] (untyped YAML boundary)
from src.inference.goggles_geometry import detect_faces, eye_region_patch
if TYPE_CHECKING:
    from src.inference.goggles_types import FaceBox, Frame

SOURCE = "dataset/processed/course300_20261216_yolo"
DATASET = "dataset/processed/face_detect_v1"
BASELINE = "weights/yolov8n-face.onnx"
SPLITS = ("train", "val")
FIELDS: tuple[str, ...] = ("split", "image", "suggested_faces", "review")


def images(folder: Path) -> list[Path]:
    found = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise ValueError(f"No images in {folder}")
    if len({p.stem.casefold() for p in found}) != len(found):
        raise ValueError(f"Multiple images share a label filename in {folder}")
    return found


def split_images(source: Path) -> dict[str, list[Path]]:
    result = {split: images(source / "images" / split) for split in SPLITS}
    held_out = {sha256(path) for path in images(source / "images" / "test")}
    train, val = ({sha256(path) for path in result[split]} for split in SPLITS)
    if (train & val) or ((train | val) & held_out):
        raise ValueError("Identical images overlap train, val, or held-out test")
    return result


def decode(path: Path) -> Frame:
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or not frame.size:
        raise ValueError(f"Cannot decode {path}")
    return frame


def yolo_label(box: FaceBox, width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
              (x2 - x1) / width, (y2 - y1) / height)
    return "0 " + " ".join(f"{value:.8f}" for value in values)


def prepare(source: Path, output: Path, weights: Path) -> dict[str, int]:
    import cv2

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Will not overwrite {output}")
    groups = split_images(source)
    net = cv2.dnn.readNetFromONNX(str(weights))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".face-prepare-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        with (staged / "review.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for split, paths in groups.items():
                image_dir = staged / "images" / split
                label_dir = staged / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                for path in paths:
                    frame = decode(path)
                    boxes, _ = detect_faces(frame, net)
                    height, width = frame.shape[:2]
                    content = "".join(yolo_label(box, width, height) + "\n" for box in boxes)
                    (label_dir / f"{path.stem}.txt").write_text(content, encoding="utf-8")
                    shutil.copyfile(path, image_dir / path.name)
                    writer.writerow(dict(split=split, image=path.name, suggested_faces=len(boxes), review="pending"))
        publish_path(staged, output)
    return {split: len(paths) for split, paths in groups.items()}


def label_count(path: Path) -> int:
    count = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"Expected class 0 and four coordinates: {path}")
        x, y, w, h = map(float, fields[1:])
        if not (all(math.isfinite(v) for v in (x, y, w, h))
                and 0 < w <= 1 and 0 < h <= 1
                and w / 2 - 1e-6 <= x <= 1 - w / 2 + 1e-6
                and h / 2 - 1e-6 <= y <= 1 - h / 2 + 1e-6):
            raise ValueError(f"Box outside normalized image bounds: {path}")
        count += 1
    return count


def check_review(root: Path, expected: Collection[tuple[str, str]]) -> None:
    seen: set[tuple[str, str]] = set()
    pending = 0
    with (root / "review.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("split", ""), row.get("image", ""))
            if key in seen or key not in expected:
                raise ValueError(f"Unexpected/duplicate entry in review.csv: {key}")
            seen.add(key)
            pending += row.get("review") != "approved"
    if len(seen) != len(expected) or pending:
        raise ValueError(f"Manual review incomplete: {pending} pending, {len(expected) - len(seen)} absent")


def write_recipe(root: Path, source: Path, *, save: bool = True) -> Path:
    import yaml

    expected = split_images(source)
    review_keys = {(split, path.name) for split, paths in expected.items() for path in paths}
    check_review(root, review_keys)
    for split, originals in expected.items():
        actual = images(root / "images" / split)
        if [p.name for p in actual] != [p.name for p in originals]:
            raise ValueError(f"{split} images do not match the frozen source")
        if any(sha256(a) != sha256(b) for a, b in zip(actual, originals, strict=True)):
            raise ValueError(f"{split} image bytes differ from the frozen source")
        count = sum(label_count(root / "labels" / split / f"{p.stem}.txt") for p in actual)
        if not count:
            raise ValueError(f"No positive face boxes in {split}")
    recipe = root / "data.yaml"
    content = {"path": root.as_posix(), "train": "images/train", "val": "images/val", "names": {0: "face"}}
    if save:
        recipe.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return recipe


def verify(weights: Path, image: Path) -> dict[str, object]:
    import cv2

    frame = decode(image)
    boxes, raw = detect_faces(frame, cv2.dnn.readNetFromONNX(str(weights)))
    return {"output_shape": raw.shape, "face_boxes": boxes,
            "nonempty_crops": sum(bool(eye_region_patch(frame, box).size) for box in boxes)}


FACE_TRAIN_DEFAULTS: dict[str, str | int] = {
    "model": "yolov8n.pt",
    "data": f"{DATASET}/data.yaml",
    "imgsz": 640,
    "batch": 4,
    "device": 0,
    "workers": 0,
    "epochs": 20,
    "smoke_epochs": 2,
    "project": "results/face_detection",
    "name": "auto",
}


def next_face_run_name(project: Path) -> str:
    highest = 0
    for entry in project.glob("*"):
        match = re.fullmatch(r"face_([0-9]+)", entry.name, re.IGNORECASE)
        if match:
            highest = max(highest, int(match[1]))
    return f"face_{highest + 1:03d}"


class FaceTrainingOptions(TypedDict):
    data: str
    imgsz: int
    batch: int
    device: str | int
    workers: int
    seed: int
    project: str
    name: str
    epochs: int


class FaceTrainer(Protocol):
    def train(self, *, exist_ok: bool, **options: Unpack[FaceTrainingOptions]) -> object: ...


def training_text(plan: Mapping[str, object], key: str) -> str:
    value = plan[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"face_train.{key} must be a non-empty string")
    return value


def training_int(plan: Mapping[str, object], key: str, minimum: int) -> int:
    value = plan[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"Invalid face_train.{key}: {value}")
    return value


def run_face_training(
    settings_path: Path | None, local: Mapping[str, object], overrides: Mapping[str, object], *, start: bool
) -> None:
    """Use approved whole-image labels, independently of classifier settings."""
    settings = cast(dict[str, object], load_yaml(settings_path)) if settings_path is not None else {}
    if unknown := set(settings) - FACE_TRAIN_FIELDS:
        raise ValueError(f"Unknown face training settings: {sorted(unknown)}")
    section = local.get("face_train", {})
    if not isinstance(section, dict):
        raise ValueError("face_train must be a YAML mapping")
    plan: dict[str, object] = {
        **FACE_TRAIN_DEFAULTS, "seed": local.get("seed", 0), "source": SOURCE, **settings,
        **cast(Mapping[str, object], section),
        **{key: value for key, value in overrides.items() if value is not None},
    }
    # Smoke and formal both use this resolved value, not two independent draws.
    seed = resolve_training_seed(plan["seed"])
    imgsz = training_int(plan, "imgsz", 1)
    batch = training_int(plan, "batch", 1)
    epochs = training_int(plan, "epochs", 1)
    smoke_epochs = training_int(plan, "smoke_epochs", 1)
    workers = training_int(plan, "workers", 0)
    if imgsz != 640:
        raise ValueError("The project face detector expects imgsz=640")
    data = project_path(training_text(plan, "data"))
    if data.name != "data.yaml":
        raise ValueError("face_train.data must point to the reviewed dataset's data.yaml")
    source = project_path(training_text(plan, "source"))
    model = training_text(plan, "model")
    if Path(model).suffix.lower() != ".pt":
        raise ValueError("face_train.model must be an initial .pt checkpoint, not the inference ONNX")
    if model != "yolov8n.pt":
        model_path = project_path(model)
        if not model_path.is_file():
            raise FileNotFoundError(f"Initial face checkpoint not found: {model_path}")
        model = str(model_path)
    project = project_path(training_text(plan, "project"))
    name = training_text(plan, "name")
    if name == "auto":
        name = next_face_run_name(project)
    validate_run_name(name)
    target = project / name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new face experiment name: {target}")
    device = device_name(plan["device"])
    write_recipe(data.parent, source, save=False)
    record: dict[str, object] = {
        "stage": "face", "seed": seed, "data": str(data), "model": model,
        "imgsz": imgsz, "batch": batch, "workers": workers, "device": device,
        "project": str(project), "name": name, "epochs": epochs, "smoke_epochs": smoke_epochs,
        "results": str(target), "smoke_results": str(target / "smoke"), "formal_results": str(target / "formal"),
    }
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    if start:
        selected = select_device(device)
        write_recipe(data.parent, source)
        local_caches()
        run_directory(project, name)
        # Instantiate the same initial model twice, never resume formal from smoke.
        for stage, count in (("smoke", smoke_epochs), ("formal", epochs)):
            options: FaceTrainingOptions = {
                "data": str(data), "imgsz": imgsz, "batch": batch, "workers": workers,
                "device": selected, "seed": seed, "project": str(target), "name": stage, "epochs": count,
            }
            fit_face_model(model, options)


def fit_face_model(model: str, options: FaceTrainingOptions) -> None:
    from ultralytics import YOLO  # pyright: ignore[reportPrivateImportUsage] (public lazy export)

    detector = cast(FaceTrainer, YOLO(model, task="detect"))
    detector.train(**options, exist_ok=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check"):
        command = commands.add_parser(name)
        command.add_argument("--source", default=SOURCE)
        command.add_argument("--dataset", default=DATASET)
        if name == "prepare":
            command.add_argument("--prelabel-model", default=BASELINE)
    command = commands.add_parser("verify-onnx")
    command.add_argument("--model", required=True)
    command.add_argument("--image", required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = prepare(project_path(args.source), project_path(args.dataset),
                             project_path(args.prelabel_model))
        elif args.command == "check":
            result = {"data_yaml": str(write_recipe(project_path(args.dataset), project_path(args.source)))}
        else:
            result = verify(project_path(args.model), project_path(args.image))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
