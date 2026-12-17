"""Prepare and review a standalone single-class YOLO face dataset."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING

from src.common import IMAGE_SUFFIXES, project_path, publish_path, sha256
from src.inference.goggles_geometry import detect_faces, eye_region_patch
if TYPE_CHECKING:
    from src.inference.goggles_types import FaceBox, Frame

SOURCE = "dataset/processed/course300_20261216_yolo"
DATASET = "dataset/processed/face_detect_v1"
BASELINE = "weights/yolov8n-face.onnx"
SPLITS = ("train", "val")
FIELDS = ("split", "image", "suggested_faces", "review")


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


def write_recipe(root: Path, source: Path) -> Path:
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
    recipe.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return recipe


def verify(weights: Path, image: Path) -> dict[str, object]:
    import cv2

    frame = decode(image)
    boxes, raw = detect_faces(frame, cv2.dnn.readNetFromONNX(str(weights)))
    return {"output_shape": raw.shape, "face_boxes": boxes,
            "nonempty_crops": sum(bool(eye_region_patch(frame, box).size) for box in boxes)}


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
