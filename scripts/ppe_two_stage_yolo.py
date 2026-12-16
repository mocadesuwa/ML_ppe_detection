"""Compatibility helpers for historical, no-veto PPE experiments only.

The current training entry uses goggles_training; current inference uses
create_inference_pipeline. Do not use these legacy scores for release evaluation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
from ultralytics import YOLO

from scripts import goggles_training as _training
from scripts.goggles_training import CLASSES, Face, crop, face_in_head, image, read, save, sha

if TYPE_CHECKING:
    from src.inference.goggles_types import ClassifierOutput, FaceBox, Frame

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/ppe-yolo-two-stage-20261208"
DATA = ROOT / "dataset/processed/head_detection_v5"
BENCH = ROOT / "dataset/processed/head_detection_v5_new_holdout"

DEVICE = 0


def prepare(
    detector: Face, *, source_dir: Path = DATA, holdout_dir: Path = BENCH, crop_root: Path = WORK
) -> Path:
    return _training.prepare(detector, source_dir=source_dir, holdout_dir=holdout_dir, crop_root=crop_root)


def train(
    data: str | Path,
    epochs: int,
    name: str,
    *,
    initial: str | Path = WORK / "yolo11n-cls.pt",
    output: Path = WORK,
    batch: int = 8,
    seed: int = 42,
    device: str | int | None = None,
) -> YOLO:
    return _training.train(
        data, epochs, name, initial=initial, output=output,
        batch=batch, seed=seed, device=DEVICE if device is None else device,
    )


def classify(
    model: YOLO, patch: Frame, *, device: str | int | None = None
) -> tuple[str, float]:
    outputs = model.predict(patch, device=DEVICE if device is None else device, verbose=False)
    result = cast("list[ClassifierOutput]", outputs)[0]
    confidence=float(result.probs.top1conf)
    return (result.names[result.probs.top1] if confidence>=.70 else "unknown"),confidence


def infer(
    detector: Face, model: YOLO, frame: Frame, *, device: str | int | None = None
) -> tuple[str, float | None, FaceBox | None, str]:
    faces=detector.boxes(frame)
    if len(faces)!=1:
        return "unknown",None,None,"no_face" if not faces else "multiple_faces"
    box,face_conf=faces[0]
    status,confidence=classify(model,crop(frame,box,face=True),device=device)
    return status,confidence,box,"low_confidence" if status=="unknown" else "classified"
