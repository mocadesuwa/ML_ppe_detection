"""Compatibility helpers for historical, no-veto PPE experiments only.

The current training entry uses goggles_training; current inference uses
create_inference_pipeline. Do not use these legacy scores for release evaluation.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from scripts import goggles_training as _training
from scripts.goggles_training import CLASSES, Face, crop, face_in_head, image, read, save, sha

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/ppe-yolo-two-stage-20261208"
DATA = ROOT / "dataset/processed/head_detection_v5"
BENCH = ROOT / "dataset/processed/head_detection_v5_new_holdout"

DEVICE = 0


def prepare(detector, *, source_dir=DATA, holdout_dir=BENCH, crop_root=WORK):
    return _training.prepare(detector, source_dir=source_dir, holdout_dir=holdout_dir, crop_root=crop_root)


def train(data, epochs, name, *, initial=WORK / "yolo11n-cls.pt", output=WORK,
          batch=8, seed=42, device=None):
    return _training.train(
        data, epochs, name, initial=initial, output=output,
        batch=batch, seed=seed, device=DEVICE if device is None else device,
    )


def classify(model, patch, *, device=None):
    result=model.predict(patch,device=DEVICE if device is None else device,verbose=False)[0]
    confidence=float(result.probs.top1conf)
    return (result.names[result.probs.top1] if confidence>=.70 else "unknown"),confidence


def infer(detector, model, frame, *, device=None):
    faces=detector.boxes(frame)
    if len(faces)!=1:
        return "unknown",None,None,"no_face" if not faces else "multiple_faces"
    box,face_conf=faces[0]
    status,confidence=classify(model,crop(frame,box,face=True),device=device)
    return status,confidence,box,"low_confidence" if status=="unknown" else "classified"
