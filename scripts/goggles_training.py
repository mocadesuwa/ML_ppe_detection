"""Shared training and development-validation helpers for two-stage YOLO."""
from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, Protocol, TypedDict, cast

import cv2
import numpy as np
from ultralytics import YOLO  # pyright: ignore[reportPrivateImportUsage] (public lazy export)

from scripts import ds_training_io as ds_io
from src.common import sha256 as sha
from src.inference.goggles_geometry import (
    PATCH_SIZE,
    eye_region_patch,
    scored_faces,
    square_pad_resize,
)

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module
    from ultralytics.engine.results import Probs
    from ultralytics.engine.trainer import BaseTrainer

    from src.inference.goggles_types import FaceBox, Frame

CLASSES = ("wearing", "not_wearing")

class ReviewedRow(TypedDict):
    class_ids: list[int]
    filename: str
    sha256: str
    group: int
    box_xyxy: NotRequired[list[int] | None]
    subtype: NotRequired[str]


class ReviewedManifest(TypedDict):
    splits: dict[str, list[ReviewedRow]]


if TYPE_CHECKING:
    class CheckpointPrediction(Protocol):
        probs: Probs | None


    class TrainingModel(Protocol):
        model: Module
        trainer: BaseTrainer

        def train(self, **kwargs: object) -> object: ...
        def predict(self, frame: Frame, *, device: str | int, verbose: bool) -> list[CheckpointPrediction]: ...


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def image(path: Path) -> Frame:
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode {path.name}")
    return frame


class Face:
    def __init__(self, weights: Path) -> None:
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(weights.read_bytes(), np.uint8))

    def boxes(self, frame: Frame) -> list[tuple[FaceBox, float]]:
        detections, _ = scored_faces(frame, self.net, training=True)
        return detections


def face_in_head(face: FaceBox, head: Sequence[float]) -> bool:
    x1,y1,x2,y2 = face
    a,b,c,d = head
    area = max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
    return area/max(1,(x2-x1)*(y2-y1)) >= .65 and a <= (x1+x2)/2 <= c and b <= (y1+y2)/2 <= d


def crop(frame: Frame, box: Sequence[float], *, face: bool) -> Frame:
    x1, y1, x2, y2 = map(int, box)
    if face:
        patch = eye_region_patch(frame, (x1, y1, x2, y2))
    else:
        h, w = frame.shape[:2]
        patch = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if not patch.size:
        raise ValueError("empty crop")
    return square_pad_resize(patch)


def _prepare_rows(
    detector: Face,
    rows_by_split: dict[str, list[dict[str, Any]]],
    *,
    crop_root: Path,
) -> Path:
    data = crop_root / "crops"
    output_rows: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        counts[split] = dict.fromkeys(CLASSES, 0)
        for label in CLASSES:
            (data / split / label).mkdir(parents=True, exist_ok=True)
        for row in rows_by_split.get(split, []):
            if len(row["class_ids"]) != 1:
                continue
            label = CLASSES[row["class_ids"][0]]
            path = Path(str(row["image_path"])).resolve()
            if sha(path) != row["sha256"]:
                raise ValueError(f"changed source: {path.name}")
            frame = image(path)
            head_box = row.get("box_xyxy") or row.get("reference_head")
            faces = [box for box, _ in detector.boxes(frame)]
            if head_box:
                faces = [box for box in faces if face_in_head(box, head_box)]
            face = faces[0] if len(faces) == 1 else None
            destination = None
            if face is not None:
                destination = data / split / label / (path.stem + ".png")
                patch = crop(frame, face, face=True)
                destination.write_bytes(cv2.imencode(".png", patch)[1].tobytes())
                counts[split][label] += 1
            output_rows.append({
                "split": split,
                "label": label,
                "source": str(row.get("filename") or path.name),
                "source_sha": row["sha256"],
                "group": row["group"],
                "reference_head": head_box,
                "subtype": row.get("subtype"),
                "matched_faces": len(faces),
                "face_xyxy": face,
                "crop": destination.relative_to(crop_root).as_posix() if destination else None,
            })
    save(crop_root / "crop_manifest.json", output_rows)
    save(crop_root / "crop_counts.json", counts)
    if min(counts["train"].values()) < 10 or min(counts["val"].values()) < 3:
        raise ValueError(f"Insufficient matched face crops: {counts}")
    return data


def prepare(
    detector: Face,
    *,
    source_dir: Path,
    holdout_dir: Path | None = None,
    crop_root: Path,
) -> Path:
    """Build train/val eye crops into a disposable cache root (never dataset/)."""
    source_dir = Path(source_dir).resolve()
    inferred_base = (
        source_dir.parent.parent
        if source_dir.name == "goggles" and source_dir.parent.name == "dataset"
        else None
    )
    crop_root = ds_io.assert_writable_output(crop_root, base=inferred_base, label="eye crop output")
    if (source_dir / "manifest.csv").is_file():
        base = source_dir.parent.parent
        identity = ds_io.load_course1000_identity(base)
        rows_by_split = {
            "train": cast(list[dict[str, Any]], identity["rows_by_split"]["train"]),
            "val": cast(list[dict[str, Any]], identity["rows_by_split"]["val"]),
        }
        if not rows_by_split["train"] or not rows_by_split["val"]:
            raise ValueError("DS-REF-01 goggles manifest must contain train and val rows")
        return _prepare_rows(detector, rows_by_split, crop_root=crop_root)
    if holdout_dir is None:
        raise ValueError("holdout_dir is required for legacy manifest.json reproduction")
    source = cast(ReviewedManifest, read(source_dir / "manifest.json"))["splits"]
    held = read(holdout_dir / "manifest.json")["rows"]
    assert not ({r["sha256"] for s in ("train","val") for r in source[s]} & {r["sha256"] for r in held})
    assert not ({r["group"] for r in source["train"]} & {r["group"] for r in source["val"]})
    legacy_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for split in ("train", "val"):
        for row in source[split]:
            legacy_rows[split].append({
                **row,
                "image_path": source_dir / "images" / split / row["filename"],
            })
    return _prepare_rows(detector, legacy_rows, crop_root=crop_root)


def train(
    data: str | Path,
    epochs: int,
    name: str,
    *,
    initial: str | Path,
    output: Path,
    device: str | int,
    batch: int = 8,
    seed: int = 42,
    workers: int = 0,
    cache: bool | str = False,
) -> YOLO:
    output = ds_io.assert_writable_output(output, label="training output")
    model = cast("TrainingModel", YOLO(str(initial)))
    before = next(model.model.parameters()).detach().cpu().clone()
    model.train(
        data=str(data), epochs=epochs, batch=batch, imgsz=PATCH_SIZE, device=device,
        project=str(output), name=name, workers=workers, cache=cache, seed=seed, patience=epochs,
        amp=False, plots=False, verbose=False, erasing=0.0, auto_augment=None,
    )
    run = Path(model.trainer.save_dir)
    with (run / "results.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != epochs or not all(
        math.isfinite(float(value)) for row in rows for value in row.values()
    ):
        raise ValueError("Missing epochs or non-finite training numbers")
    best = run / "weights/best.pt"
    checked = YOLO(str(best))
    checkpoint = cast("TrainingModel", checked)
    reloaded = checkpoint.model
    delta = float((next(reloaded.parameters()).detach().cpu() - before).abs().max())
    if delta <= 0:
        raise ValueError("Reloaded checkpoint did not update the first layer")
    blank = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), np.uint8)
    probs = checkpoint.predict(blank, device=device, verbose=False)[0].probs
    if probs is None or not np.isfinite(cast("Tensor", probs.data).cpu().numpy()).all():
        raise ValueError("Best checkpoint could not perform finite classification")
    save(run / "verified.json", {
        "epochs": epochs,
        "first_layer_delta": delta,
        "checkpoint_sha256": sha(best),
        "final": rows[-1],
    })
    return checked
