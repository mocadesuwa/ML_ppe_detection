"""Round4/Round5 course1000 experiments on the DS-REF-01 read-only dataset layout.

Safety rules:
- Read train/val source rows only from dataset/goggles/ + faces/ metadata; test is never read during training.
- Experiment names must be explicit (no auto/debug numbering) and existing output directories are never overwritten.
- dataset/, weights/ and .archive/ are read-only; persistent results stay under results/<experiment>,
  derived eye crops stay under .cache/dataset_work/temporary/course1000_eye_crops/<experiment>.
- Published/rollback weights are read-only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, cast

import cv2
import numpy as np

from scripts import ds_training_io as ds_io
from scripts import r5_augment
from scripts import r5_preregistration as r5_prereg
from scripts.local_config import device_name
from src.inference import weights_manifest
from src.common import (
    load_yaml,
    local_caches,
    project_path,
    run_directory,
    select_device,
    sha256,
    utc_now,
    validate_run_name,
    write_json,
)
from src.inference.yolo_labels import (
    CLASSIFIER_CONFIDENCE,
    LABELS,
    NOT_WEARING,
    UNKNOWN,
    WEARING,
    WEARING_CONFIDENCE,
    class_names,
)

if TYPE_CHECKING:
    from src.inference.goggles_types import FaceBox, Frame

CLASSES = ("wearing", "not_wearing")
R5_AUGMENT_MODE = "r5_photosem_v1"
R6_COMBO_RECIPE = "r6_hn_plus_photosem_v1"
BEIJING = timezone(timedelta(hours=8))
# DS-REF-01 active entries (read-only); aliases keep reporting code import names.
GOGGLES = ds_io.GOGGLES_REL
FACES = ds_io.FACES_REL
ORIGINALS = ds_io.ORIGINALS_REL
SOURCE_FROZEN = ORIGINALS
DATA = GOGGLES
HOLDOUT = DATA + "/test"
RESULTS = ds_io.RESULTS_REL
# Derived eye crops are disposable cache, never written back into dataset/.
CROPS = ds_io.TEMP_CROPS_REL
CONFIG_DIR = "configs/experiments/course1000"
E01_BASELINE_NAME = "course1000_e01_baseline"
DERIVED_RELATIONS_REL = "dataset/metadata/derived_relations.json"
CROP_MANIFEST_FIELDS = (
    "split",
    "label",
    "source",
    "source_sha",
    "group",
    "reference_head",
    "subtype",
    "matched_faces",
    "face_xyxy",
    "crop",
)
E01_BASELINE_MANIFEST_SHA256 = "857aae2cf931a94909a70f7c814c5e9a05835c8b8597d38f3475baba53985cbe"
E01_BASELINE_MANIFEST_ROWS = 850
E01_BASELINE_CROP_ROWS = 828
E01_BASELINE_COUNTS = {
    "train": {"wearing": 304, "not_wearing": 376},
    "val": {"wearing": 60, "not_wearing": 88},
}
E01_BASELINE_COUNTS_SHA256 = "43bb553890cf118dc19c15c69975abb6876d7c5ea81aec14c3b237e655a9e4db"
PREPARE_E01_COMMAND = (
    "python -m scripts.course1000_experiments prepare-e01-crops --execute"
)
EXPECTED_TOTAL = 1000
EXPECTED_LABELS = {"wearing": 450, "not_wearing": 550}
EXPECTED_SPLITS = {"train": 700, "val": 150, "test": 150}
EXPECTED_SPLIT_LABELS = {
    "train:wearing": 323,
    "train:not_wearing": 377,
    "val:wearing": 61,
    "val:not_wearing": 89,
    "test:wearing": 66,
    "test:not_wearing": 84,
}
EXPECTED_GROUPS = 922
NEW_STRUCTURE_REQUIRED_FIELDS = (
    "goggles_manifest_sha256",
    "goggles_groups_sha256",
    "faces_data_yaml_sha256",
    "originals_sources_sha256",
    "metadata_versions_sha256",
    "structure_sha256",
)
# Historical course1000 baseline (E00) reference: the 2026-12-16 production
# course300 classifier, archived offline after the Round 8 demo-classifier
# switch.  This is NOT the current demo default (E06 seed123); scripts/report
# keep it only for historical E00 metadata/reporting, never for default loading.
PRODUCTION_CLASSIFIER = ".archive/weights/offline/goggles-yolo11n-cls-course300.pt"
PRODUCTION_CLASSIFIER_SHA = "23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3"
FACE_WEIGHTS = "weights/face.onnx"
FACE_SHA = "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046"
INITIAL_WEIGHTS = "results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt"
REVERSE_WEIGHTS = "weights/reverse.pt"
REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"
SELECTION_RULE = (
    "val end-to-end correct desc, not_wearing false positives asc, wearing F1 desc, "
    "coverage decided desc, mean latency ms asc, experiment name asc"
)
DATA_BOUNDARIES = {
    "course1000_val": "development validation split for train/val-only selection; never copied into train",
    "course1000_test": "historical accessed sealed test; never used for training, tuning or seed selection; any new sealed acceptance needs a separate final preregistration",
    "m2_dev": "used for M2/M3 challenge rule exploration; never used for training/tuning",
    "m2_holdout": "historical challenge acceptance set; never used for training/tuning",
}
TIGHT_DEFAULTS = {
    "margin_width": 0.08,
    "top_offset_height": -0.05,
    "height_factor": 0.62,
}
AUGMENT_DEFAULTS = {
    "mode": "none",
    "copies_per_train_image": 1,
    "seed_from_training_seed": True,
    "seed": 42,
    "horizontal_flip_prob": 0.5,
    "rotation_degrees": [-6.0, 6.0],
    "scale": [0.92, 1.08],
    "contrast_alpha": [0.92, 1.08],
    "brightness_delta": [-10.0, 10.0],
    "blur_prob": 0.15,
    "blur_sigma": [0.3, 0.8],
    "jpeg_prob": 0.3,
    "jpeg_quality": [85, 95],
}
HARD_NEGATIVE_DEFAULTS = {
    "mode": "none",
    "source_model": "results/course1000_e01_baseline/formal/weights/best.pt",
    "false_positive_copies": 3,
    "false_negative_copies": 2,
    "low_margin_threshold": 0.20,
    "low_margin_copies": 2,
}


def beijing_now() -> str:
    return datetime.now(BEIJING).isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_r5_name(name: str) -> dict[str, Any] | None:
    try:
        return r5_prereg.parse_experiment_name(name)
    except r5_prereg.PreregistrationError:
        return None


def validate_experiment_name(name: object) -> str:
    """Require an explicit course1000 experiment name; reject auto/debug/E08 names."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("Experiment name must be a non-empty string without surrounding whitespace")
    validate_run_name(name)
    lowered = name.lower()
    if lowered in {"auto", "debug"} or "debug" in lowered:
        raise ValueError(
            "Automatic debug numbering and debug experiment names are disabled; "
            "use an explicit course1000_e0x_<purpose> or course1000_r5_e07..e12_*_s<seed> name"
        )
    if re.fullmatch(r"course1000_e0[1-6]_[A-Za-z0-9][A-Za-z0-9_-]*", name):
        return name
    try:
        return r5_prereg.validate_experiment_name(name)
    except ValueError as error:
        raise ValueError(
            "Experiment name must match course1000_e01..e06_<explicit-purpose> or an explicit "
            f"Round5 course1000_r5_e07..e12_*_s<seed> name (E08 is not selected): {error}"
        ) from error


def _merge_defaults(value: object, defaults: dict[str, Any], label: str) -> dict[str, Any]:
    if value is None:
        merged = dict(defaults)
    elif isinstance(value, dict):
        merged = {**defaults, **cast("dict[str, Any]", value)}
    else:
        raise ValueError(f"{label} must be a YAML mapping")
    return merged


def validate_experiment_config(
    config: dict[str, Any],
    *,
    name_override: str | None = None,
    seed_override: int | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Validate and normalize an explicit experiment plan without touching the filesystem."""
    base = (root or project_path(".")).resolve()
    plan = dict(config)
    name = validate_experiment_name(name_override if name_override is not None else plan.get("name"))
    plan["name"] = name
    if seed_override is not None:
        plan["seed"] = seed_override
    for key in ("data", "holdout", "source_frozen", "face_weights", "initial_weights", "device"):
        if not isinstance(plan.get(key), str) or not plan[key].strip():
            raise ValueError(f"Missing or invalid config field: {key}")
    for key, minimum in (("epochs", 1), ("smoke_epochs", 1), ("batch", 1), ("seed", 0)):
        value = plan.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {key}: {value}")
    r5_parsed = _parse_r5_name(name)
    if r5_parsed is not None:
        r5_prereg.validate_seed_suffix(name, plan["seed"])
        for field in ("stage", "experiment_id"):
            value = plan.get(field)
            if value is not None and value != r5_parsed["stage"]:
                raise ValueError(
                    f"Config {field} {value!r} does not match experiment name stage {r5_parsed['stage']!r}"
                )
    workers = plan.get("dataloader_workers", 0)
    if type(workers) is not int or workers < 0 or workers > 16:
        raise ValueError(f"Invalid dataloader_workers: {workers}")
    plan["dataloader_workers"] = workers
    cache = plan.get("cache", False)
    if cache not in (False, True, "ram", "disk"):
        raise ValueError(f"Invalid cache: {cache}")
    plan["cache"] = cache
    if plan["device"] in {"cpu", "auto"}:
        raise ValueError("Training requires an explicit CUDA device such as '0'")

    data_path = (base / plan["data"]).resolve() if not Path(plan["data"]).is_absolute() else Path(plan["data"]).resolve()
    holdout_path = (
        (base / plan["holdout"]).resolve() if not Path(plan["holdout"]).is_absolute() else Path(plan["holdout"]).resolve()
    )
    frozen_path = (
        (base / plan["source_frozen"]).resolve()
        if not Path(plan["source_frozen"]).is_absolute()
        else Path(plan["source_frozen"]).resolve()
    )
    expected_data = (base / GOGGLES).resolve()
    expected_holdout = (expected_data / "test").resolve()
    expected_originals = (base / ORIGINALS).resolve()
    if data_path != expected_data:
        raise ValueError(f"Training data must be the read-only DS-REF-01 goggles root: {expected_data}")
    if holdout_path != expected_holdout:
        raise ValueError(f"Holdout boundary must stay at the goggles test split: {expected_holdout}")
    if frozen_path != expected_originals:
        raise ValueError(f"Stable source originals root must be {expected_originals}")
    if data_path == expected_holdout or data_path.name == "test":
        raise ValueError("Refusing to use a test-only path as training data")
    resolved_face = weights_manifest.classify_weight_path(plan["face_weights"], "face", root=base)
    if resolved_face != FACE_WEIGHTS:
        raise ValueError(f"Training face detector weights must be {FACE_WEIGHTS}")
    # Frozen experiment configs keep their historical alias strings; normalize
    # to the standard path so archived legacy alias files are not required.
    plan["face_weights"] = FACE_WEIGHTS

    geometry = str(plan.get("crop_geometry", "production"))
    if geometry not in {"production", "tight_eye_v1"}:
        raise ValueError(f"Unknown crop_geometry: {geometry}")
    plan["crop_geometry"] = geometry
    plan["crop_params"] = _merge_defaults(
        plan.get("crop_params"), TIGHT_DEFAULTS if geometry == "tight_eye_v1" else {}, "crop_params"
    )
    raw_augment = plan.get("augment")
    raw_mode = raw_augment.get("mode") if isinstance(raw_augment, dict) else None
    if raw_mode == R5_AUGMENT_MODE:
        if r5_parsed is None:
            raise ValueError("augment.mode=r5_photosem_v1 requires an explicit Round5 experiment name")
        if geometry != "production":
            raise ValueError("r5_photosem_v1 keeps production crop geometry only")
        augment = r5_augment.validate_params(raw_augment)
    else:
        augment = _merge_defaults(raw_augment, AUGMENT_DEFAULTS, "augment")
        if augment["mode"] not in {"none", "offline_mild_v1"}:
            raise ValueError(f"Unknown augment mode: {augment['mode']}")
        if augment["mode"] != "none":
            if geometry != "production":
                raise ValueError("Augmentation ablation keeps production crop geometry only")
            copies = augment.get("copies_per_train_image")
            if type(copies) is not int or copies < 1:
                raise ValueError("augment.copies_per_train_image must be a positive integer")
            for key in ("rotation_degrees", "scale", "contrast_alpha", "brightness_delta", "blur_sigma", "jpeg_quality"):
                pair = augment[key]
                if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, (int, float)) for v in pair):
                    raise ValueError(f"augment.{key} must be a two-number list")
                if float(pair[0]) > float(pair[1]):
                    raise ValueError(f"augment.{key} lower bound exceeds upper bound")
            if float(augment["scale"][0]) <= 0 or float(augment["contrast_alpha"][0]) <= 0:
                raise ValueError("augment scale/contrast bounds must be positive")
    plan["augment"] = augment
    combo_recipe = plan.get("combo_recipe")
    if combo_recipe is not None:
        if combo_recipe != R6_COMBO_RECIPE:
            raise ValueError(f"Unknown combo_recipe: {combo_recipe!r}")
        if r5_parsed is None or "_r6_" not in name:
            raise ValueError("combo_recipe requires an explicit Round6 R5-style experiment name containing _r6_")
        if geometry != "production" or augment["mode"] != R5_AUGMENT_MODE:
            raise ValueError("r6_hn_plus_photosem_v1 requires production crops with r5_photosem_v1 augmentation")
        plan["combo_recipe"] = combo_recipe
    hard_negative = _merge_defaults(plan.get("hard_negative"), HARD_NEGATIVE_DEFAULTS, "hard_negative")
    if hard_negative["mode"] not in {"none", "e01_train_misclassification_oversample_v1"}:
        raise ValueError(f"Unknown hard_negative mode: {hard_negative['mode']}")
    if hard_negative["mode"] != "none":
        allow_combo = plan.get("combo_recipe") == R6_COMBO_RECIPE
        if geometry != "production" or (augment["mode"] != "none" and not allow_combo):
            raise ValueError("Hard-negative ablation changes only train resampling on the E01 baseline recipe")
        if allow_combo and hard_negative["mode"] != "e01_train_misclassification_oversample_v1":
            raise ValueError("combo_recipe requires train-only hard-sample oversampling")
        source_model = Path(str(hard_negative["source_model"]))
        source_path = source_model.resolve() if source_model.is_absolute() else (base / source_model).resolve()
        expected_source = (base / "results/course1000_e01_baseline/formal/weights/best.pt").resolve()
        if source_path != expected_source:
            raise ValueError("Hard-negative mining must use the train-only E01 baseline checkpoint path")
        for key in ("false_positive_copies", "false_negative_copies", "low_margin_copies"):
            if type(hard_negative[key]) is not int or hard_negative[key] < 1:
                raise ValueError(f"hard_negative.{key} must be a positive integer")
    if plan.get("combo_recipe") == R6_COMBO_RECIPE and hard_negative["mode"] != "e01_train_misclassification_oversample_v1":
        raise ValueError("combo_recipe requires train-only hard-sample oversampling")
    plan["hard_negative"] = hard_negative
    plan["selection_rule"] = plan.get("selection_rule", SELECTION_RULE)
    plan["data_boundaries"] = DATA_BOUNDARIES
    plan["test_usage"] = "sealed final acceptance only; never used for training, hyperparameters, seed or threshold selection"
    return plan


def assert_train_val_rows(
    rows: list[dict[str, Any]], context: str, *, train_only: bool = False
) -> None:
    """Guard every crop/manifest row: only train and val may ever be consumed by experiments."""
    if not isinstance(rows, list):
        raise ValueError(f"{context}: expected a row list")
    bad = sorted({str(row.get("split")) for row in rows if row.get("split") not in {"train", "val"}})
    if bad:
        raise ValueError(f"{context}: refusing non-train/val splits {bad}")
    if train_only:
        non_train = sorted({str(row.get("split")) for row in rows if row.get("split") != "train"})
        if non_train:
            raise ValueError(f"{context}: train-only artifact contains splits {non_train}")


def hard_negative_copies(label: str, expected: str, predicted: str, p_wearing: float, config: dict[str, Any]) -> tuple[str | None, int]:
    """Pure deterministic oversampling rule over train-only predictions."""
    if label not in CLASSES or expected not in CLASSES:
        raise ValueError("Unexpected class label")
    if expected == "not_wearing" and predicted == "wearing":
        return "false_positive_hard_negative", int(config["false_positive_copies"])
    if expected == "wearing" and predicted == "not_wearing":
        return "false_negative_hard_positive", int(config["false_negative_copies"])
    threshold = float(config.get("low_margin_threshold", 0.20))
    if abs(float(p_wearing) - 0.5) <= threshold:
        return "low_margin_train_sample", int(config["low_margin_copies"])
    return None, 1


def _hardlink_or_copy(source: Path, destination: Path) -> str:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing crop file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copyfile(source, destination)
        return "copy"


def tight_eye_patch(frame: Frame, box: FaceBox, params: dict[str, Any]) -> Frame:
    """Alternative tighter eye-region crop around the located face box."""
    left, top, right, bottom = box
    width = max(1, right - left)
    height = max(1, bottom - top)
    margin = round(float(params["margin_width"]) * width)
    left = max(0, left - margin)
    right = min(frame.shape[1], right + margin)
    shifted_top = top + round(float(params["top_offset_height"]) * height)
    lower = min(frame.shape[0], shifted_top + round(float(params["height_factor"]) * height))
    patch = frame[max(0, shifted_top):max(0, lower), left:right]
    if not patch.size:
        raise ValueError("Empty tight eye crop")
    return patch


def tight_eye_crop_patch(frame: Frame, box: FaceBox, params: dict[str, Any]) -> Frame:
    from src.inference.goggles_geometry import square_pad_resize

    return square_pad_resize(tight_eye_patch(frame, box, params))


def src_inference_hashes() -> dict[str, Any]:
    directory = project_path("src/inference")
    files = {
        path.name: sha256(path)
        for path in sorted(directory.glob("*.py"))
        if path.is_file()
    }
    combined_input = "".join(f"{name}:{digest}\n" for name, digest in files.items())
    combined = sha256_bytes(combined_input.encode("utf-8"))
    return {"files": files, "combined_sha256": combined, "captured_at_beijing": beijing_now()}


def sha256_bytes(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


def _json_crlf_bytes(value: object) -> bytes:
    """Serialize JSON in the historical Windows-E01 format (CRLF, no trailing newline)."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    return text.replace("\n", "\r\n").encode("utf-8")


def environment_info() -> dict[str, Any]:
    import torch
    import ultralytics

    info: dict[str, Any] = {
        "captured_at_beijing": beijing_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "total_memory_bytes": int(props.total_memory),
            "total_memory_gib": round(props.total_memory / 1024**3, 3),
            "count": torch.cuda.device_count(),
        }
    return info


def module_sha256_map() -> dict[str, str]:
    """Pin the runner, trainer and Round5 module sources used for an experiment."""
    code_root = Path(__file__).resolve().parents[1]
    locations = {
        "course1000_experiments_module": code_root / "scripts" / "course1000_experiments.py",
        "goggles_training_module": code_root / "scripts" / "goggles_training.py",
        "r5_augment_module": code_root / "scripts" / "r5_augment.py",
        "r5_preregistration_module": code_root / "scripts" / "r5_preregistration.py",
        "ds_training_io_module": code_root / "scripts" / "ds_training_io.py",
    }
    return {name: sha256(path) for name, path in locations.items()}


def _resolve_base_path(value: str | Path, base: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _combined_relative_sha(root: Path, relative_paths: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in sorted(relative_paths):
        digest.update(f"{relative}:{sha256(root / relative)}\n".encode("utf-8"))
    return digest.hexdigest()


def _assert_output(path: Path, *, base: Path, label: str) -> Path:
    return ds_io.assert_writable_output(path, base=base, label=label)


def load_course1000_identity(base: Path, *, verify_image_hashes: bool = True) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        ds_io.load_course1000_identity(base, verify_image_hashes=verify_image_hashes),
    )


def validate_course1000_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """Enforce frozen course1000 invariants on the DS-REF-01 manifest view."""
    counts = cast(dict[str, Any], identity["counts"])
    if counts["total"] != EXPECTED_TOTAL:
        raise ValueError(f"Course1000 total must be {EXPECTED_TOTAL}, got {counts['total']}")
    if counts["labels"] != EXPECTED_LABELS:
        raise ValueError(f"Course1000 labels must be {EXPECTED_LABELS}, got {counts['labels']}")
    if counts["splits"] != EXPECTED_SPLITS:
        raise ValueError(f"Course1000 splits must be {EXPECTED_SPLITS}, got {counts['splits']}")
    for key, expected in EXPECTED_SPLIT_LABELS.items():
        actual = counts["split_labels"].get(key, 0)
        if actual != expected:
            raise ValueError(f"Course1000 split-label {key} must be {expected}, got {actual}")
    if identity["groups_count"] != EXPECTED_GROUPS:
        raise ValueError(f"Course1000 groups must be {EXPECTED_GROUPS}, got {identity['groups_count']}")
    if identity["cross_split_groups"]:
        raise ValueError(
            f"Course1000 groups must not cross splits: {identity['cross_split_groups']}"
        )
    return identity


def _validated_e01_manifest_sha256(base: Path, manifest_path: Path) -> str:
    """Cross-check an existing E01 baseline crop manifest against stable recorded hashes."""
    digest = sha256(manifest_path)
    results_record = base / RESULTS / E01_BASELINE_NAME / "crop_build_record.json"
    if results_record.is_file():
        record = read_json(results_record)
        expected = record.get("crop_manifest_sha256") if isinstance(record, dict) else None
        if expected != digest:
            raise ValueError(
                f"E01 baseline crop manifest SHA-256 {digest} does not match E01 result "
                f"crop_build_record {expected!r}: {manifest_path}"
            )
    metadata_path = base / DERIVED_RELATIONS_REL
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
        geometry = metadata.get("crop_geometry") if isinstance(metadata, dict) else None
        evidence = geometry.get("evidence") if isinstance(geometry, dict) else None
        expected = evidence.get("crop_manifest_sha256") if isinstance(evidence, dict) else None
        if expected is not None:
            if expected != E01_BASELINE_MANIFEST_SHA256:
                raise ValueError(
                    "Derived metadata crop_manifest_sha256 does not match pinned E01 baseline manifest SHA-256"
                )
            if digest != expected:
                raise ValueError(
                    f"E01 baseline crop manifest SHA-256 {digest} does not match derived metadata "
                    f"{expected!r}: {manifest_path}"
                )
    return digest


def preflight_r5_augmentation(plan: dict[str, Any], *, root: Path | None = None) -> dict[str, Any]:
    """Dry-run E07 train-only r5_photosem_v1 planning without creating any directory."""
    base = (root or project_path(".")).resolve()
    if plan["augment"]["mode"] != R5_AUGMENT_MODE:
        raise ValueError(f"Not an {R5_AUGMENT_MODE} plan")
    base_root = base / CROPS / "course1000_e01_baseline"
    manifest_path = base_root / "crop_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"E01 baseline crop manifest is required for E07 preflight: {manifest_path}. "
            f"Preflight never rebuilds caches; prepare the E01 baseline explicitly first: {PREPARE_E01_COMMAND}"
        )
    manifest_sha = _validated_e01_manifest_sha256(base, manifest_path)
    rows = cast(list[dict[str, Any]], read_json(manifest_path))
    assert_train_val_rows(rows, "E01 baseline crop manifest")
    output_root = _assert_output(base / CROPS / str(plan["name"]), base=base, label="E07 crop output")
    result = r5_augment.apply_r5_photosem_augmentation(
        manifest_path,
        output_root,
        params=plan["augment"],
        training_seed=int(plan["seed"]),
        experiment_name=str(plan["name"]),
        dry_run=True,
        base=base,
    )
    if not result.get("dry_run") or int(result.get("created", -1)) != 0:
        raise RuntimeError("R5 augmentation preflight must be a zero-write dry-run")
    assert_train_val_rows(result["records"], "r5 augmentation preflight records", train_only=True)
    if result["val_combined_sha256_before"] != result["val_combined_sha256_after"]:
        raise RuntimeError("Val source crops changed during E07 dry-run")
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"E07 output directory exists after dry-run preflight: {output_root}")
    return {
        "dry_run": True,
        "mode": result["mode"],
        "schema_version": result["schema_version"],
        "experiment_name": result["experiment_name"],
        "training_seed": result["training_seed"],
        "rng_seed": result["rng_seed"],
        "planned_copies": result["planned_copies"],
        "created_copies": result["created"],
        "records_count": len(result["records"]),
        "counts": result["counts"],
        "params": result["params"],
        "base_crops_root": str(base_root),
        "base_crop_manifest_sha256": manifest_sha,
        "output_root": str(output_root),
        "val_files_checked": result["val_files_checked"],
        "val_combined_sha256_before": result["val_combined_sha256_before"],
        "val_combined_sha256_after": result["val_combined_sha256_after"],
        "val_files_sha256_match": result["val_combined_sha256_before"] == result["val_combined_sha256_after"],
        "train_only": result["train_only"],
        "val_test_untouched": result["val_test_untouched"],
    }


def validate_training_preregistration(
    prereg_path: str | Path,
    *,
    plan: dict[str, Any],
    config_path: Path,
    identity: dict[str, Any],
    initial_weights_sha256: str,
    base: Path,
) -> tuple[dict[str, Any], str]:
    """Require a final non-draft Round5 preregistration bound to DS-REF-01 files."""
    resolved = _resolve_base_path(prereg_path, base)
    record = r5_prereg.load_preregistration(resolved, base=base, require_final=True)
    if record.get("experiment_name") != plan["name"]:
        raise ValueError(
            f"Preregistration experiment_name {record.get('experiment_name')!r} does not match plan {plan['name']!r}"
        )
    if record.get("seed") != plan["seed"]:
        raise ValueError(f"Preregistration seed {record.get('seed')!r} does not match plan seed {plan['seed']!r}")
    r5_prereg.verify_preregistration_match(
        record,
        config_snapshot_path=config_path,
        data_manifest_path=Path(str(identity["goggles_manifest_path"])),
        base=base,
    )
    if record.get("data_version") != identity["data_version"]:
        raise ValueError(
            f"Preregistration data_version {record.get('data_version')!r} must match active version "
            f"{identity['data_version']!r}"
        )
    expected_hashes = {
        "data_manifest_sha256": identity["goggles_manifest_sha256"],
        "derived_training_manifest_sha256": identity["faces_data_yaml_sha256"],
        "source_frozen_manifest_sha256": identity["originals_sources_sha256"],
        "goggles_groups_sha256": identity["goggles_groups_sha256"],
        "metadata_versions_sha256": identity["metadata_versions_sha256"],
        "structure_sha256": identity["structure_sha256"],
    }
    for field, expected in expected_hashes.items():
        if record.get(field) != expected:
            raise ValueError(
                f"Preregistration {field} must bind the DS-REF-01 active file SHA-256; "
                "create a new preregistration for the new structure (historical preregistrations are read-only)"
            )
    initial = cast(dict[str, Any], record["weights"])["initial_weights"]
    if initial.get("sha256") != initial_weights_sha256:
        raise ValueError("Preregistration initial_weights SHA-256 does not match the configured initial weights")
    planned_initial = _resolve_base_path(str(plan["initial_weights"]), base)
    recorded_initial = _resolve_base_path(str(initial.get("path")), base)
    if planned_initial != recorded_initial:
        raise ValueError(
            f"Preregistration initial_weights path {initial.get('path')!r} does not match configured initial weights"
        )
    if record.get("thresholds") != r5_prereg.default_thresholds():
        raise ValueError("Preregistration must keep production thresholds 0.70/0.50")
    return record, sha256(resolved)


# ----------------------------- crop building -----------------------------


def _canonical_e01_row(raw: object, index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"E01 baseline metadata row {index} must be a JSON object")
    values = cast(dict[str, Any], raw)
    if set(values) != set(CROP_MANIFEST_FIELDS):
        raise ValueError(
            f"E01 baseline metadata row {index} keys differ from historical crop manifest fields: "
            f"{sorted(values)}"
        )
    return {field: values[field] for field in CROP_MANIFEST_FIELDS}


def _load_e01_baseline_metadata(base: Path) -> dict[str, Any]:
    """Load and strictly validate the stable E01 baseline definition in DS-REF-01 metadata."""
    metadata_path = base / DERIVED_RELATIONS_REL
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Stable DS-REF-01 derived relations metadata is required: {metadata_path}")
    metadata = cast(dict[str, Any], read_json(metadata_path))
    crop_geometry = metadata.get("crop_geometry")
    if not isinstance(crop_geometry, dict):
        raise ValueError(f"Missing crop_geometry relation in {metadata_path}")
    geometry = cast(dict[str, Any], crop_geometry)
    if geometry.get("geometry_name") != "production":
        raise ValueError(f"E01 baseline crop geometry must be production, got {geometry.get('geometry_name')!r}")
    evidence = geometry.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError(f"Missing crop_geometry.evidence in {metadata_path}")
    evidence_map = cast(dict[str, Any], evidence)
    if evidence_map.get("crop_manifest_sha256") != E01_BASELINE_MANIFEST_SHA256:
        raise ValueError(
            "Derived metadata crop_manifest_sha256 "
            f"{evidence_map.get('crop_manifest_sha256')!r} does not match pinned E01 baseline manifest "
            f"SHA-256 {E01_BASELINE_MANIFEST_SHA256}"
        )
    if evidence_map.get("crop_manifest_rows") != E01_BASELINE_MANIFEST_ROWS:
        raise ValueError(
            f"Derived metadata crop_manifest_rows {evidence_map.get('crop_manifest_rows')!r} "
            f"does not match expected {E01_BASELINE_MANIFEST_ROWS}"
        )
    if evidence_map.get("crop_counts_sha256") not in (None, E01_BASELINE_COUNTS_SHA256):
        raise ValueError("Derived metadata crop_counts_sha256 does not match pinned E01 baseline counts")

    geometry_rel = str(evidence_map.get("geometry_source_path") or "")
    detector_rel = str(evidence_map.get("detector_weights_path") or "")
    if not geometry_rel or not detector_rel:
        raise ValueError("Derived metadata crop_geometry.evidence must pin geometry source and detector weights")
    geometry_path = _resolve_base_path(geometry_rel, base)
    if not geometry_path.is_file() or sha256(geometry_path) != evidence_map.get("geometry_source_sha256"):
        raise ValueError(f"Production crop geometry source missing or SHA mismatch: {geometry_path}")
    detector_path = _resolve_base_path(detector_rel, base)
    detector_sha = sha256(detector_path) if detector_path.is_file() else None
    if detector_sha != evidence_map.get("detector_weights_sha256"):
        raise ValueError(f"E01 baseline detector weights missing or SHA mismatch: {detector_path}")
    if detector_sha != FACE_SHA:
        raise ValueError("E01 baseline detector weights do not match pinned FACE_SHA")

    rows_raw = geometry.get("rows")
    if not isinstance(rows_raw, list) or len(rows_raw) != E01_BASELINE_MANIFEST_ROWS:
        raise ValueError(
            f"Derived metadata crop_geometry.rows must contain {E01_BASELINE_MANIFEST_ROWS} rows"
        )
    rows = [_canonical_e01_row(raw, index) for index, raw in enumerate(rows_raw)]
    assert_train_val_rows(rows, "E01 baseline crop manifest")

    row_counts = {split: dict.fromkeys(CLASSES, 0) for split in ("train", "val")}
    counts = {split: dict.fromkeys(CLASSES, 0) for split in ("train", "val")}
    crop_paths: set[str] = set()
    crop_rows = 0
    for index, row in enumerate(rows):
        split = str(row["split"])
        label = str(row["label"])
        source = row["source"]
        source_sha = row["source_sha"]
        matched_faces = row["matched_faces"]
        if split not in counts or label not in CLASSES:
            raise ValueError(f"E01 baseline metadata row {index} has invalid split/label: {split}/{label}")
        if not isinstance(source, str) or not source or Path(source).name != source:
            raise ValueError(f"E01 baseline metadata row {index} has invalid source filename: {source!r}")
        if not isinstance(source_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha):
            raise ValueError(f"E01 baseline metadata row {index} has invalid source_sha")
        if type(matched_faces) is not int or matched_faces < 0:
            raise ValueError(f"E01 baseline metadata row {index} has invalid matched_faces: {matched_faces!r}")
        row_counts[split][label] += 1
        crop = row.get("crop")
        if crop is None:
            if matched_faces == 1 or row.get("face_xyxy") is not None:
                raise ValueError(f"E01 baseline metadata row {index} has inconsistent no-crop fields")
            continue
        if matched_faces != 1:
            raise ValueError(f"E01 baseline metadata row {index} has crop with matched_faces={matched_faces}")
        if (
            not isinstance(crop, str)
            or not crop
            or Path(crop).is_absolute()
            or ".." in Path(crop).parts
            or ":" in Path(crop).parts
        ):
            raise ValueError(f"E01 baseline metadata row {index} has unsafe crop path: {crop!r}")
        expected_crop = f"crops/{split}/{label}/{Path(source).stem}.png"
        if crop != expected_crop:
            raise ValueError(
                f"E01 baseline metadata row {index} crop path {crop!r} does not match source geometry {expected_crop!r}"
            )
        if crop in crop_paths:
            raise ValueError(f"Duplicate crop path in E01 baseline metadata: {crop}")
        crop_paths.add(crop)
        face = row.get("face_xyxy")
        if not (isinstance(face, list) and len(face) == 4 and all(type(value) is int for value in face)):
            raise ValueError(f"E01 baseline metadata row {index} has invalid face_xyxy: {face!r}")
        left, top, right, bottom = cast(list[int], face)
        if left < 0 or top < 0 or right <= left or bottom <= top:
            raise ValueError(f"E01 baseline metadata row {index} has out-of-range face_xyxy: {face!r}")
        counts[split][label] += 1
        crop_rows += 1

    if counts != E01_BASELINE_COUNTS:
        raise ValueError(f"E01 baseline metadata crop counts {counts} do not match pinned {E01_BASELINE_COUNTS}")
    if crop_rows != E01_BASELINE_CROP_ROWS:
        raise ValueError(
            f"E01 baseline metadata has {crop_rows} crop rows; expected {E01_BASELINE_CROP_ROWS}"
        )
    summary = geometry.get("crop_manifest_summary")
    if isinstance(summary, dict):
        expected_summary = {
            "rows_total": len(rows),
            "splits": {split: sum(1 for row in rows if row["split"] == split) for split in ("train", "val")},
            "rows_by_split_label": dict(sorted(
                (f"{split}:{label}", row_counts[split][label])
                for split in ("train", "val") for label in CLASSES
            )),
            "rows_with_crop": crop_rows,
            "rows_without_crop": len(rows) - crop_rows,
            "crop_counts": counts,
        }
        for key, value in expected_summary.items():
            if key in summary and summary[key] != value:
                raise ValueError(
                    f"Derived metadata crop_manifest_summary mismatch for {key}: {summary[key]!r} != {value!r}"
                )
    manifest_bytes = _json_crlf_bytes(rows)
    manifest_sha = sha256_bytes(manifest_bytes)
    if manifest_sha != E01_BASELINE_MANIFEST_SHA256:
        raise ValueError(
            f"E01 baseline metadata rows reproduce manifest SHA-256 {manifest_sha}, "
            f"expected {E01_BASELINE_MANIFEST_SHA256}"
        )
    counts_bytes = _json_crlf_bytes(counts)
    if sha256_bytes(counts_bytes) != E01_BASELINE_COUNTS_SHA256:
        raise ValueError("E01 baseline metadata counts do not reproduce pinned crop_counts SHA-256")

    results_record = base / RESULTS / E01_BASELINE_NAME / "crop_build_record.json"
    results_record_meta: dict[str, Any] | None = None
    if results_record.is_file():
        record = cast(dict[str, Any], read_json(results_record))
        if record.get("crop_manifest_sha256") != E01_BASELINE_MANIFEST_SHA256:
            raise ValueError(f"E01 result crop_build_record manifest SHA mismatch: {results_record}")
        if record.get("crop_manifest_rows") != len(rows):
            raise ValueError(f"E01 result crop_build_record row count mismatch: {results_record}")
        if record.get("effective_counts") not in (None, counts):
            raise ValueError(f"E01 result crop_build_record counts mismatch: {results_record}")
        results_record_meta = {
            "path": ds_io.display_path(results_record, base),
            "sha256": sha256(results_record),
        }

    return {
        "metadata_path": metadata_path,
        "metadata_sha256": sha256(metadata_path),
        "rows": rows,
        "manifest_bytes": manifest_bytes,
        "manifest_sha256": manifest_sha,
        "counts": counts,
        "row_counts": row_counts,
        "counts_bytes": counts_bytes,
        "counts_sha256": sha256_bytes(counts_bytes),
        "crop_rows": crop_rows,
        "results_record": results_record_meta,
        "geometry": {
            "name": "production",
            "source_path": geometry_rel,
            "source_sha256": evidence_map.get("geometry_source_sha256"),
            "detector_weights_path": detector_rel,
            "detector_weights_sha256": evidence_map.get("detector_weights_sha256"),
        },
        "tif_to_png": metadata.get("tif_to_png") or [],
    }


def _map_e01_rows_to_identity(
    base: Path,
    rows: list[dict[str, Any]],
    tif_entries: object,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any], str]], dict[str, int]]:
    identity = validate_course1000_identity(load_course1000_identity(base))
    by_uid: dict[str, dict[str, Any]] = {}
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for item in cast(list[dict[str, Any]], identity["rows"]):
        uid = str(item["uid"])
        if uid in by_uid:
            raise ValueError(f"Duplicate DS-REF-01 uid: {uid}")
        by_uid[uid] = item
        digest = str(item.get("sha256") or "").lower()
        if digest:
            by_sha.setdefault(digest, []).append(item)

    if not isinstance(tif_entries, list):
        raise ValueError("Derived metadata tif_to_png must be a list")
    tif_map: dict[str, str] = {}
    for index, entry in enumerate(cast(list[Any], tif_entries)):
        if not isinstance(entry, dict):
            raise ValueError(f"Derived metadata tif_to_png entry {index} must be an object")
        entry_map = cast(dict[str, Any], entry)
        yolo_filename = entry_map.get("yolo_filename")
        uid = entry_map.get("uid")
        if not isinstance(yolo_filename, str) or not yolo_filename or not isinstance(uid, str) or not uid:
            raise ValueError(f"Derived metadata tif_to_png entry {index} missing yolo_filename/uid")
        if yolo_filename in tif_map:
            raise ValueError(f"Duplicate tif_to_png yolo_filename: {yolo_filename}")
        tif_map[yolo_filename] = uid
        tif_rows = entry_map.get("crop_geometry_rows")
        if tif_rows is not None:
            matches = [row for row in rows if row["source"] == yolo_filename]
            if tif_rows != matches:
                raise ValueError(
                    f"Derived metadata tif_to_png crop_geometry_rows mismatch for {yolo_filename}"
                )

    mapping_counts: Counter[str] = Counter()
    mapped: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for row in rows:
        digest = str(row["source_sha"]).lower()
        candidates = [
            item for item in by_sha.get(digest, [])
            if item["split"] == row["split"] and item["label"] == row["label"]
        ]
        current: dict[str, Any] | None = None
        method = ""
        if len(candidates) == 1:
            current = candidates[0]
            method = "display_sha256"
        elif len(candidates) > 1:
            raise ValueError(
                f"Ambiguous DS-REF-01 image for E01 crop row {row['source']}: "
                f"{[item['uid'] for item in candidates]}"
            )
        else:
            uid = tif_map.get(str(row["source"]))
            if uid is not None:
                candidate = by_uid.get(uid)
                if (
                    candidate is not None
                    and candidate["split"] == row["split"]
                    and candidate["label"] == row["label"]
                ):
                    current = candidate
                    method = "tif_to_png_uid"
        if current is None:
            raise ValueError(
                f"Cannot map E01 baseline metadata row {row['split']}/{row['label']}/{row['source']} "
                f"(source_sha={row['source_sha']}) to a DS-REF-01 dataset/goggles image"
            )
        mapping_counts[method] += 1
        mapped.append((row, current, method))
    return identity, mapped, dict(mapping_counts)


def prepare_e01_baseline_crops(
    *,
    root: Path | None = None,
    output_root: str | Path | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    """Explicitly rebuild the deterministic E01 baseline crop cache from DS-REF-01 metadata.

    This command never runs implicitly during preflight. Inputs are the frozen E01 crop
    manifest rows recorded in ``dataset/metadata/derived_relations.json`` plus the stable
    DS-REF-01 ``dataset/goggles`` images; the historical manifest/counts hashes must match
    before anything is written. Existing output directories are never overwritten.
    """
    base = (root or project_path(".")).resolve()
    target = (
        _assert_output(_resolve_base_path(output_root, base), base=base, label="E01 baseline crop output")
        if output_root is not None
        else _assert_output(base / CROPS / E01_BASELINE_NAME, base=base, label="E01 baseline crop output")
    )
    if target.name != E01_BASELINE_NAME:
        raise ValueError(
            f"E01 baseline crop output directory must be named {E01_BASELINE_NAME!r}: {target}"
        )
    if target.exists() or target.is_symlink():
        raise FileExistsError(
            f"E01 baseline crop output already exists and is never overwritten: {target}"
        )

    loaded = _load_e01_baseline_metadata(base)
    rows = cast(list[dict[str, Any]], loaded["rows"])
    identity, mapped, mapping_counts = _map_e01_rows_to_identity(
        base, rows, loaded["tif_to_png"]
    )
    result: dict[str, Any] = {
        "schema_version": "e01_baseline_crop_prepare_v1",
        "experiment": E01_BASELINE_NAME,
        "geometry": "production",
        "dry_run": not execute,
        "created": False,
        "output_root": str(target),
        "output_root_display": ds_io.display_path(target, base),
        "source_metadata": {
            "path": ds_io.display_path(cast(Path, loaded["metadata_path"]), base),
            "sha256": loaded["metadata_sha256"],
        },
        "results_crop_build_record": loaded["results_record"],
        "geometry_source": loaded["geometry"],
        "data_version": identity["data_version"],
        "source_image_mapping": mapping_counts,
        "rows_total": len(rows),
        "rows_without_crop": len(rows) - int(loaded["crop_rows"]),
        "rows_with_crop": loaded["crop_rows"],
        "row_counts": cast(dict[str, Any], loaded["row_counts"]),
        "counts": loaded["counts"],
        "manifest_sha256": loaded["manifest_sha256"],
        "manifest_bytes": len(cast(bytes, loaded["manifest_bytes"])),
        "counts_sha256": loaded["counts_sha256"],
        "module_sha256": module_sha256_map(),
        "note": (
            "Explicit deterministic rebuild from DS-REF-01 metadata crop_geometry.rows and stable "
            "dataset/goggles images; preflight never invokes this and never reads rollback/old trees."
        ),
    }
    if not execute:
        return result

    from src.inference.goggles_geometry import eye_region_patch, square_pad_resize

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.prepare-", dir=target.parent))
    try:
        crop_entries: list[str] = []
        crop_tree = hashlib.sha256()
        crop_bytes_total = 0
        for row, current, _method in mapped:
            crop = row.get("crop")
            if crop is None:
                continue
            source_path = Path(str(current["image_path"]))
            content = source_path.read_bytes()
            if sha256_bytes(content) != str(current["sha256"]).lower():
                raise ValueError(f"Source image SHA mismatch during crop preparation: {source_path}")
            frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot decode source image during crop preparation: {source_path}")
            face = cast("FaceBox", tuple(int(value) for value in row["face_xyxy"]))
            patch = square_pad_resize(eye_region_patch(frame, face))
            ok, encoded = cv2.imencode(".png", patch)
            if not ok:
                raise RuntimeError("PNG encoding failed during E01 baseline crop preparation")
            output_bytes = encoded.tobytes()
            destination = stage / Path(str(crop))
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"Duplicate staged crop output: {destination}")
            destination.write_bytes(output_bytes)
            crop_entries.append(f"{crop}:{sha256_bytes(output_bytes)}")
            crop_bytes_total += len(output_bytes)
        if len(crop_entries) != int(loaded["crop_rows"]):
            raise RuntimeError("E01 baseline crop count mismatch during preparation")
        for entry in sorted(crop_entries):
            crop_tree.update(f"{entry}\n".encode("utf-8"))
        (stage / "crop_manifest.json").write_bytes(cast(bytes, loaded["manifest_bytes"]))
        (stage / "crop_counts.json").write_bytes(cast(bytes, loaded["counts_bytes"]))
        if sha256(stage / "crop_manifest.json") != E01_BASELINE_MANIFEST_SHA256:
            raise RuntimeError("Staged E01 baseline crop manifest SHA mismatch")
        if sha256(stage / "crop_counts.json") != E01_BASELINE_COUNTS_SHA256:
            raise RuntimeError("Staged E01 baseline crop counts SHA mismatch")
        actual_pngs = sum(1 for path in (stage / "crops").rglob("*.png") if path.is_file())
        if actual_pngs != int(loaded["crop_rows"]):
            raise RuntimeError(f"Staged crop file count {actual_pngs} != {loaded['crop_rows']}")
        result.update({
            "dry_run": False,
            "created": True,
            "prepared_at_beijing": beijing_now(),
            "crops_written": len(crop_entries),
            "crop_bytes_total": crop_bytes_total,
            "crop_tree_sha256": crop_tree.hexdigest(),
        })
        write_json(stage / "crop_prepare_record.json", result)
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"E01 baseline crop output appeared during preparation and is never overwritten: {target}"
            )
        stage.rename(target)
        return result
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def _is_full_e01_crops_plan(plan: dict[str, Any]) -> bool:
    return (
        plan.get("name") == E01_BASELINE_NAME
        and plan.get("crop_geometry") == "production"
        and plan.get("augment", {}).get("mode") == "none"
        and plan.get("hard_negative", {}).get("mode") == "none"
    )


def require_e01_baseline_crops(base_root: Path, *, context: str = "E01 baseline crops") -> list[dict[str, Any]]:
    """Validate the pinned E01 train/val crop manifest and declared files without writing."""
    manifest_path = base_root / "crop_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"E01 baseline crop manifest is required first: {manifest_path}. "
            f"Prepare the E01 baseline explicitly: {PREPARE_E01_COMMAND}"
        )
    manifest_sha = sha256(manifest_path)
    if manifest_sha != E01_BASELINE_MANIFEST_SHA256:
        raise ValueError(
            f"{context}: E01 baseline crop manifest SHA-256 {manifest_sha} does not match "
            f"pinned {E01_BASELINE_MANIFEST_SHA256}; rebuild only via {PREPARE_E01_COMMAND}"
        )
    rows = read_json(manifest_path)
    assert_train_val_rows(rows, f"{context}: E01 baseline crop manifest")
    typed_rows = cast("list[dict[str, Any]]", rows)
    if not typed_rows:
        raise ValueError(f"{context}: E01 baseline crop manifest is empty")
    crops_dir = base_root / "crops"
    if not crops_dir.is_dir():
        raise FileNotFoundError(f"E01 baseline crop files are required first: {crops_dir}")
    resolved_root = base_root.resolve()
    crop_rows = 0
    for row in typed_rows:
        crop = row.get("crop")
        if crop is None:
            continue
        if not isinstance(crop, str) or not crop.strip():
            raise ValueError(f"{context}: invalid E01 baseline crop path {crop!r}")
        relative = Path(crop)
        if relative.is_absolute() or ".." in relative.parts or ":" in relative.parts:
            raise ValueError(f"{context}: E01 baseline crop path escapes crop root: {crop!r}")
        crop_path = (base_root / relative).resolve()
        try:
            crop_path.relative_to(resolved_root)
        except ValueError as error:
            raise ValueError(f"{context}: E01 baseline crop path escapes crop root: {crop!r}") from error
        if not crop_path.is_file():
            raise FileNotFoundError(f"{context}: missing E01 baseline crop file: {crop_path}")
        crop_rows += 1
    if crop_rows == 0:
        raise ValueError(f"{context}: E01 baseline crop manifest has no crop files")
    return typed_rows


def copy_base_crops(base_root: Path, target_root: Path) -> dict[str, Any]:
    rows = require_e01_baseline_crops(base_root, context="E01 baseline crop copy")
    copied = Counter()
    for relative in sorted({str(row["crop"]) for row in rows if row.get("crop")}):
        source = base_root / relative
        destination = target_root / relative
        copied[_hardlink_or_copy(source, destination)] += 1
    shutil.copyfile(base_root / "crop_manifest.json", target_root / "crop_manifest.json")
    if (base_root / "crop_counts.json").is_file():
        shutil.copyfile(base_root / "crop_counts.json", target_root / "crop_counts.json")
    return {
        "base_crops_root": str(base_root),
        "base_crop_manifest_sha256": sha256(base_root / "crop_manifest.json"),
        "copied_files": dict(copied),
    }


def merge_base_crops_without_overwrite(base_root: Path, target_root: Path) -> dict[str, Any]:
    """Merge E01 base train+val crops into an already-augmented root; never overwrite files."""
    manifest_path = base_root / "crop_manifest.json"
    rows = require_e01_baseline_crops(base_root, context="E07 base crop merge")
    if not target_root.is_dir():
        raise FileNotFoundError(f"Target crop root must already exist before base merge: {target_root}")
    if target_root.resolve() == base_root.resolve():
        raise ValueError("Base and target crop roots must differ")
    copied: Counter[str] = Counter()
    for relative in sorted({str(row["crop"]) for row in rows if row.get("crop")}):
        path = base_root / relative
        destination = target_root / relative
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing crop while merging base crops: {destination}")
        copied[_hardlink_or_copy(path, destination)] += 1
    manifest_destination = target_root / "crop_manifest.json"
    if manifest_destination.exists() or manifest_destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing crop manifest: {manifest_destination}")
    shutil.copyfile(manifest_path, manifest_destination)
    return {
        "base_crops_root": str(base_root),
        "base_crop_manifest_sha256": sha256(manifest_path),
        "copied_files": dict(copied),
        "overwrote_existing": False,
    }


def _resolve_crop_source_image(data_dir: Path, split: str, label: str, row: dict[str, Any], base: Path) -> Path:
    filename = str(row.get("source") or row.get("filename") or "")
    if not filename:
        raise ValueError(f"Crop row has no source filename: {row.get('source_sha')}")
    candidates = [
        data_dir / "images" / split / filename,  # legacy derived view (explicit reproduction)
        data_dir / split / label / filename,  # DS-REF-01 goggles/<split>/<label>/<file>
        base / GOGGLES / split / label / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing source image for {split}/{label}/{filename}; checked {candidates}")


def prepare_tight_crops(
    base_root: Path, target_root: Path, data_dir: Path, params: dict[str, Any], *, base: Path | None = None
) -> dict[str, Any]:
    from scripts.goggles_training import CLASSES as TRAIN_CLASSES
    from scripts.goggles_training import image
    from src.inference.goggles_geometry import square_pad_resize

    manifest_path = base_root / "crop_manifest.json"
    rows = require_e01_baseline_crops(base_root, context="tight crop source manifest")
    counts: dict[str, dict[str, int]] = {split: dict.fromkeys(TRAIN_CLASSES, 0) for split in ("train", "val")}
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)
        split = str(row["split"])
        label = str(row["label"])
        if row.get("crop"):
            source_path = _resolve_crop_source_image(
                data_dir, split, label, row, base or data_dir.parent.parent
            )
            if sha256(source_path) != row.get("source_sha"):
                raise ValueError(f"Changed source image: {source_path}")
            frame = image(source_path)
            box = tuple(int(v) for v in row["face_xyxy"])
            patch = square_pad_resize(tight_eye_patch(frame, cast("FaceBox", box), params))
            # crop paths in base manifest are relative to the base root ("crops/train/...").
            destination = target_root / "crops" / split / label / (Path(str(row["source"])).stem + ".png")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(cv2.imencode(".png", patch)[1].tobytes())
            new_row["crop"] = destination.relative_to(target_root).as_posix()
            new_row["geometry"] = "tight_eye_v1"
            counts[split][label] += 1
        output_rows.append(new_row)
    minimum = {"train": 10, "val": 3}
    for split in ("train", "val"):
        if min(counts[split].values()) < minimum[split]:
            raise ValueError(f"Insufficient tight eye crops: {counts}")
    write_json(target_root / "crop_manifest.json", output_rows)
    write_json(target_root / "crop_counts.json", counts)
    write_json(target_root / "crop_geometry.json", {
        "geometry": "tight_eye_v1",
        "params": params,
        "base_crops_root": str(base_root),
        "base_crop_manifest_sha256": sha256(manifest_path),
        "note": "Same located face boxes and train/val populations as E01; only crop geometry changed.",
    })
    return {
        "base_crops_root": str(base_root),
        "base_crop_manifest_sha256": sha256(manifest_path),
        "geometry": "tight_eye_v1",
        "params": params,
    }


def _augment_patch(patch: np.ndarray, rng: np.random.Generator, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = patch.shape[:2]
    used: dict[str, Any] = {}
    result = patch.copy()
    flip = bool(rng.random() < float(params["horizontal_flip_prob"]))
    if flip:
        result = cv2.flip(result, 1)
    used["horizontal_flip"] = flip
    angle = float(rng.uniform(*map(float, params["rotation_degrees"])))
    scale = float(rng.uniform(*map(float, params["scale"])))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    result = cv2.warpAffine(
        result, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    used["rotation_degrees"] = round(angle, 4)
    used["scale"] = round(scale, 4)
    alpha = float(rng.uniform(*map(float, params["contrast_alpha"])))
    beta = float(rng.uniform(*map(float, params["brightness_delta"])))
    result = np.clip(result.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    used["contrast_alpha"] = round(alpha, 4)
    used["brightness_delta"] = round(beta, 3)
    blur_sigma: float | None = None
    if rng.random() < float(params["blur_prob"]):
        blur_sigma = float(rng.uniform(*map(float, params["blur_sigma"])))
        result = cv2.GaussianBlur(result, (0, 0), blur_sigma)
    used["blur_sigma"] = round(blur_sigma, 4) if blur_sigma is not None else None
    jpeg_quality: int | None = None
    if rng.random() < float(params["jpeg_prob"]):
        low, high = map(int, params["jpeg_quality"])
        jpeg_quality = int(rng.integers(low, high + 1))
        ok, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG compression simulation failed")
        result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    used["jpeg_quality"] = jpeg_quality
    return result, used


def apply_offline_augmentation(
    crop_root: Path, params: dict[str, Any], training_seed: int
) -> dict[str, Any]:
    """Add deterministic mild augmentation copies to the train split only; val stays untouched."""
    manifest_path = crop_root / "crop_manifest.json"
    rows = cast(list[dict[str, Any]], read_json(manifest_path))
    assert_train_val_rows(rows, "augmentation base manifest")
    if params["mode"] != "offline_mild_v1":
        raise ValueError(f"Unsupported augmentation mode: {params['mode']}")
    rng_seed = int(training_seed if params.get("seed_from_training_seed", True) else params.get("seed", 42))
    rng = np.random.default_rng(rng_seed)
    counts_path = crop_root / "crop_counts.json"
    counts = cast(dict[str, dict[str, int]], read_json(counts_path))
    records: list[dict[str, Any]] = []
    created = 0
    for row in sorted((r for r in rows if r["split"] == "train" and r.get("crop")), key=lambda r: str(r["crop"])):
        rel = str(row["crop"])
        source_crop = crop_root / rel
        if not source_crop.is_file():
            raise FileNotFoundError(f"Missing base crop: {source_crop}")
        encoded = np.frombuffer(source_crop.read_bytes(), np.uint8)
        patch = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if patch is None:
            raise ValueError(f"Cannot decode crop: {source_crop}")
        label = str(row["label"])
        split = "train"
        for copy_index in range(1, int(params["copies_per_train_image"]) + 1):
            augmented, used = _augment_patch(patch, rng, params)
            output = crop_root / "crops" / split / label / f"{source_crop.stem}_aug{copy_index}.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                raise FileExistsError(f"Augmented crop already exists: {output}")
            output.write_bytes(cv2.imencode(".png", augmented)[1].tobytes())
            counts[split][label] += 1
            created += 1
            records.append({
                "split": split,
                "label": label,
                "source_crop": rel,
                "source_filename": row.get("source"),
                "output": output.relative_to(crop_root).as_posix(),
                "copy_index": copy_index,
                "params": used,
                "rng_seed": rng_seed,
            })
    assert_train_val_rows(records, "augmentation manifest", train_only=True)
    write_json(crop_root / "augmentation_manifest.json", {
        "mode": params["mode"],
        "split": "train_only",
        "val_untouched": True,
        "rng_seed": rng_seed,
        "training_seed": training_seed,
        "params": params,
        "created": created,
        "records": records,
    })
    write_json(counts_path, counts)
    return {"mode": params["mode"], "rng_seed": rng_seed, "created": created, "params": params}


def _predict_crop_probabilities(model: Any, paths: list[Path], *, device: str) -> list[dict[str, Any]]:
    if not paths:
        return []
    outputs = model.predict(source=[str(path) for path in paths], device=device, verbose=False)
    results = cast(list[Any], outputs)
    if len(results) != len(paths):
        raise RuntimeError(f"Prediction count mismatch: {len(results)} != {len(paths)}")
    predictions: list[dict[str, Any]] = []
    for result in results:
        names = class_names(result.names)
        if set(names.values()) != set(LABELS):
            raise RuntimeError(f"Unexpected classifier labels: {names}")
        probabilities = {
            name: float(result.probs.data[index]) for index, name in names.items()
        }
        top1_index = int(result.probs.top1)
        predictions.append({
            "top1": names[top1_index],
            "p_wearing": probabilities["wearing"],
            "p_not_wearing": probabilities["not_wearing"],
        })
    return predictions


def apply_hard_negative_oversampling(
    crop_root: Path, params: dict[str, Any], *, source_model: Path
) -> dict[str, Any]:
    """Oversample train-only hard samples mined by the E01 baseline; val/test/M2 never enter."""
    from ultralytics import YOLO

    if params["mode"] != "e01_train_misclassification_oversample_v1":
        raise ValueError(f"Unsupported hard-negative mode: {params['mode']}")
    if not source_model.is_file():
        raise FileNotFoundError(f"Missing E01 source model for hard-negative mining: {source_model}")
    manifest_path = crop_root / "crop_manifest.json"
    rows = cast(list[dict[str, Any]], read_json(manifest_path))
    assert_train_val_rows(rows, "hard-negative base manifest")
    train_rows = sorted((r for r in rows if r["split"] == "train" and r.get("crop")), key=lambda r: str(r["crop"]))
    paths = [crop_root / str(row["crop"]) for row in train_rows]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing train crop: {path}")
    model = YOLO(str(source_model), task="classify")
    predictions = _predict_crop_probabilities(model, paths, device="cpu")
    counts_path = crop_root / "crop_counts.json"
    counts = cast(dict[str, dict[str, int]], read_json(counts_path))
    records: list[dict[str, Any]] = []
    summary = Counter()
    created = 0
    for row, path, prediction in zip(train_rows, paths, predictions, strict=True):
        expected = str(row["label"])
        predicted = str(prediction["top1"])
        kind, copies_total = hard_negative_copies(
            expected, expected, predicted, float(prediction["p_wearing"]), params
        )
        extra_files: list[str] = []
        if kind is not None:
            for copy_index in range(2, copies_total + 1):
                output = path.with_name(f"{path.stem}_hardneg_extra{copy_index - 1}{path.suffix}")
                if output.exists():
                    raise FileExistsError(f"Hard-sample copy already exists: {output}")
                _hardlink_or_copy(path, output)
                counts["train"][expected] += 1
                extra_files.append(output.relative_to(crop_root).as_posix())
                created += 1
            summary[kind] += 1
        records.append({
            "split": "train",
            "label": expected,
            "source": row.get("source"),
            "crop": row.get("crop"),
            "prediction": predicted,
            "p_wearing": round(float(prediction["p_wearing"]), 6),
            "p_not_wearing": round(float(prediction["p_not_wearing"]), 6),
            "kind": kind,
            "copies_total": copies_total if kind is not None else 1,
            "extra_files": extra_files,
        })
    assert_train_val_rows(records, "hard_negative manifest", train_only=True)
    write_json(crop_root / "hard_negative_manifest.json", {
        "mode": params["mode"],
        "split": "train_only",
        "val_test_m2_untouched": True,
        "source_model": str(source_model),
        "source_model_sha256": sha256(source_model),
        "params": params,
        "summary": dict(summary),
        "created_extra_files": created,
        "note": (
            "Mined exclusively from course1000 train crops with the E01 baseline checkpoint. "
            "In-sample train predictions are a bias limitation; no val/test/M2 samples were used."
        ),
        "records": records,
    })
    write_json(counts_path, counts)
    return {
        "mode": params["mode"],
        "source_model": str(source_model),
        "source_model_sha256": sha256(source_model),
        "summary": dict(summary),
        "created_extra_files": created,
        "params": params,
    }


def build_crops_for_plan(
    plan: dict[str, Any],
    crop_root: Path,
    *,
    root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    base = (root or project_path(".")).resolve()
    crop_root = _assert_output(Path(crop_root), base=base, label="crop output")
    data_dir = base / plan["data"]
    holdout_dir = base / plan["holdout"]
    base_crops_root = base / CROPS / E01_BASELINE_NAME
    name = plan["name"]
    geometry = plan["crop_geometry"]
    augment = plan["augment"]
    hard_negative = plan["hard_negative"]
    full_prepare = _is_full_e01_crops_plan(plan)
    record: dict[str, Any] = {
        "experiment": name,
        "geometry": geometry,
        "augment": augment,
        "hard_negative": hard_negative,
        "built_at_beijing": beijing_now(),
    }
    if full_prepare:
        from scripts.goggles_training import Face, prepare

        face = base / plan["face_weights"]
        if sha256(face) != FACE_SHA:
            raise ValueError("Face detector weights SHA mismatch")
        data_path = prepare(
            Face(face), source_dir=data_dir, holdout_dir=holdout_dir, crop_root=crop_root
        )
        counts = cast(dict[str, dict[str, int]], read_json(crop_root / "crop_counts.json"))
        record.update({
            "prepared_from": "full face detection over DS-REF-01 goggles train/val",
            "base_counts": counts,
            "effective_counts": counts,
        })
        data_path = crop_root / "crops"
    else:
        if not (base_crops_root / "crop_manifest.json").is_file():
            raise FileNotFoundError(
                f"E01 baseline crops are required first: {base_crops_root}. "
                f"Prepare the E01 baseline explicitly: {PREPARE_E01_COMMAND}"
            )
        _validated_e01_manifest_sha256(base, base_crops_root / "crop_manifest.json")
        if augment["mode"] == R5_AUGMENT_MODE:
            if geometry != "production":
                raise ValueError("r5_photosem_v1 keeps production crop geometry only")
            allow_combo = plan.get("combo_recipe") == R6_COMBO_RECIPE
            if hard_negative["mode"] != "none" and not allow_combo:
                raise ValueError("r5_photosem_v1 cannot be combined with hard_negative resampling")
            if crop_root.exists() or crop_root.is_symlink():
                raise FileExistsError(f"E07 crop root already exists and is never overwritten: {crop_root}")
            base_manifest_path = base_crops_root / "crop_manifest.json"
            base_rows = cast(list[dict[str, Any]], read_json(base_manifest_path))
            assert_train_val_rows(base_rows, "E01 baseline crop manifest")
            r5_result = r5_augment.apply_r5_photosem_augmentation(
                base_manifest_path,
                crop_root,
                params=augment,
                training_seed=int(plan["seed"]),
                experiment_name=name,
                dry_run=False,
                base=base,
            )
            if r5_result.get("dry_run") or int(r5_result["created"]) != int(r5_result["planned_copies"]):
                raise RuntimeError("R5 augmentation did not create the full planned train-only copies")
            merge_record = merge_base_crops_without_overwrite(base_crops_root, crop_root)
            if sha256(crop_root / "crop_manifest.json") != r5_result["source_manifest_sha256"]:
                raise RuntimeError("Merged crop manifest differs from the E01 baseline manifest")
            val_crops = [str(row["crop"]) for row in base_rows if row["split"] == "val" and row.get("crop")]
            target_val_hash = _combined_relative_sha(crop_root, val_crops)
            if target_val_hash != r5_result["val_combined_sha256_before"]:
                raise RuntimeError("Target val crops do not match the E01 baseline SHA-256")
            for relative in val_crops:
                if (crop_root / relative).read_bytes() != (base_crops_root / relative).read_bytes():
                    raise RuntimeError(f"Target val crop bytes differ from E01 baseline: {relative}")
            val_dir = crop_root / "crops" / "val"
            if val_dir.exists() and any(val_dir.rglob("*_aug*")):
                raise RuntimeError("Augmented files are forbidden in the val split")
            counts_path = crop_root / "crop_counts.json"
            counts = r5_result["counts"]["effective_if_combined_with_base"]
            write_json(counts_path, counts)
            hard_negative_application: dict[str, Any] | None = None
            if hard_negative["mode"] != "none":
                source_model_value = str(hard_negative["source_model"])
                source_model = Path(source_model_value)
                if not source_model.is_absolute():
                    source_model = base / source_model
                hard_negative_application = apply_hard_negative_oversampling(
                    crop_root, hard_negative, source_model=source_model.resolve()
                )
            augmentation_manifest_path = crop_root / "augmentation_manifest.json"
            augmentation_counts_path = crop_root / "augmentation_counts.json"
            module_hashes = module_sha256_map()
            record.update({
                "base_counts": r5_result["counts"]["base"],
                "effective_counts": counts,
                "base_crops_merge": merge_record,
                "augmentation": {
                    "mode": R5_AUGMENT_MODE,
                    "schema_version": r5_result["schema_version"],
                    "split": r5_result["split"],
                    "train_only": r5_result["train_only"],
                    "val_test_untouched": r5_result["val_test_untouched"],
                    "training_seed": r5_result["training_seed"],
                    "rng_seed": r5_result["rng_seed"],
                    "params": r5_result["params"],
                    "planned_copies": r5_result["planned_copies"],
                    "created_copies": r5_result["created"],
                    "counts": r5_result["counts"],
                    "val_files_checked": r5_result["val_files_checked"],
                    "val_combined_sha256_before": r5_result["val_combined_sha256_before"],
                    "val_combined_sha256_after": r5_result["val_combined_sha256_after"],
                    "val_combined_sha256_target": target_val_hash,
                    "val_bytes_unchanged": True,
                    "val_files_sha256_match": target_val_hash == r5_result["val_combined_sha256_before"],
                    "base_crop_manifest": str((base_crops_root / "crop_manifest.json").resolve()),
                    "base_crop_manifest_sha256": r5_result["source_manifest_sha256"],
                    "base_crop_manifest_merged_sha256": sha256(crop_root / "crop_manifest.json"),
                    "augmentation_manifest": "augmentation_manifest.json",
                    "augmentation_manifest_sha256": sha256(augmentation_manifest_path),
                    "augmentation_counts": "augmentation_counts.json",
                    "augmentation_counts_sha256": sha256(augmentation_counts_path),
                    "r5_augment_module_sha256": module_hashes["r5_augment_module"],
                    "r5_preregistration_module_sha256": module_hashes["r5_preregistration_module"],
                },
            })
            if hard_negative_application is not None:
                record["hard_negative_application"] = hard_negative_application
                record["combo_recipe"] = plan.get("combo_recipe")
        else:
            if geometry == "production":
                record.update(copy_base_crops(base_crops_root, crop_root))
            else:
                record.update(
                    prepare_tight_crops(base_crops_root, crop_root, data_dir, plan["crop_params"], base=base)
                )
            if augment["mode"] != "none":
                record["augmentation"] = apply_offline_augmentation(crop_root, augment, int(plan["seed"]))
            if hard_negative["mode"] != "none":
                source_model_value = str(hard_negative["source_model"])
                source_model = Path(source_model_value)
                if not source_model.is_absolute():
                    source_model = base / source_model
                record["hard_negative"] = apply_hard_negative_oversampling(
                    crop_root, hard_negative, source_model=source_model.resolve()
                )
        counts = cast(dict[str, dict[str, int]], read_json(crop_root / "crop_counts.json"))
        record["effective_counts"] = counts
        data_path = crop_root / "crops"
        record["effective_crop_files"] = {
            split: sum(1 for p in (data_path / split).rglob("*.png") if p.is_file())
            for split in ("train", "val")
        }
    manifest_path = crop_root / "crop_manifest.json"
    rows = cast(list[dict[str, Any]], read_json(manifest_path))
    assert_train_val_rows(rows, "crop manifest")
    record["crop_manifest_sha256"] = sha256(manifest_path)
    record["crop_manifest_rows"] = len(rows)
    record["crop_files_used"] = sorted(
        str(path.relative_to(crop_root)) for path in data_path.rglob("*.png") if path.is_file()
    )
    if not record["crop_files_used"]:
        raise ValueError("No crop files were produced")
    write_json(crop_root / "crop_build_record.json", record)
    return data_path, record


# ----------------------------- training -----------------------------


def preflight_plan(
    config_path: Path,
    *,
    name_override: str | None = None,
    seed_override: int | None = None,
    root: Path | None = None,
    preregistration_path: str | Path | None = None,
    require_preregistration: bool = False,
) -> dict[str, Any]:
    base = (root or project_path(".")).resolve()
    raw = cast(dict[str, Any], load_yaml(config_path))
    plan = validate_experiment_config(raw, name_override=name_override, seed_override=seed_override, root=base)
    is_r5_plan = _parse_r5_name(str(plan["name"])) is not None
    if is_r5_plan and require_preregistration and preregistration_path is None:
        raise ValueError(
            "Round5 training --start requires a final non-draft preregistration JSON (--preregistration)"
        )
    identity = validate_course1000_identity(load_course1000_identity(base))
    face = base / plan["face_weights"]
    if not face.is_file() or sha256(face) != FACE_SHA:
        raise ValueError(f"Face detector weights missing or SHA mismatch: {face}")
    initial = Path(plan["initial_weights"])
    initial_path = initial if initial.is_absolute() else base / initial
    if not initial_path.is_file():
        raise FileNotFoundError(f"Missing initial classifier weights: {initial_path}")
    expected_hashes = {
        "config": sha256(config_path),
        "goggles_manifest": identity["goggles_manifest_sha256"],
        "goggles_groups": identity["goggles_groups_sha256"],
        "faces_data_yaml": identity["faces_data_yaml_sha256"],
        "originals_sources": identity["originals_sources_sha256"],
        "metadata_versions": identity["metadata_versions_sha256"],
        "structure": identity["structure_sha256"],
        "face_weights": sha256(face),
        "initial_weights": sha256(initial_path),
        **module_sha256_map(),
    }
    base_crops_root = base / CROPS / E01_BASELINE_NAME
    if plan["augment"]["mode"] == R5_AUGMENT_MODE:
        base_crop_manifest = base_crops_root / "crop_manifest.json"
        if not base_crop_manifest.is_file():
            raise FileNotFoundError(
                f"E01 baseline crop manifest is required for E07: {base_crop_manifest}. "
                f"Preflight never rebuilds caches; prepare the E01 baseline explicitly first: {PREPARE_E01_COMMAND}"
            )
        expected_hashes["e01_base_crop_manifest"] = _validated_e01_manifest_sha256(
            base, base_crop_manifest
        )
    elif not _is_full_e01_crops_plan(plan):
        require_e01_baseline_crops(base_crops_root, context=f"{plan['name']} E01 baseline crops")
        expected_hashes["e01_base_crop_manifest"] = _validated_e01_manifest_sha256(
            base, base_crops_root / "crop_manifest.json"
        )
    if plan["hard_negative"]["mode"] != "none":
        source = Path(str(plan["hard_negative"]["source_model"]))
        source_path = (source if source.is_absolute() else base / source).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing E01 source checkpoint for hard-negative mining: {source_path}")
        expected_hashes["hard_negative_source_model"] = sha256(source_path)
    run = _assert_output(base / RESULTS / str(plan["name"]), base=base, label="experiment results")
    crops = _assert_output(base / CROPS / str(plan["name"]), base=base, label="experiment crops")
    for directory in (run, crops):
        if directory.exists():
            raise FileExistsError(f"Choose a new explicit experiment name: {directory}")
    prereg_metadata: dict[str, Any] | None = None
    if preregistration_path is not None:
        prereg_record, prereg_sha = validate_training_preregistration(
            preregistration_path,
            plan=plan,
            config_path=config_path,
            identity=identity,
            initial_weights_sha256=expected_hashes["initial_weights"],
            base=base,
        )
        expected_hashes["preregistration"] = prereg_sha
        prereg_resolved = _resolve_base_path(preregistration_path, base)
        prereg_metadata = {
            "path": ds_io.display_path(prereg_resolved, base),
            "sha256": prereg_sha,
            "experiment_name": prereg_record["experiment_name"],
            "experiment_id": prereg_record.get("experiment_id"),
            "seed": prereg_record["seed"],
            "created_at_beijing": prereg_record.get("created_at_beijing"),
            "preregistration_status": prereg_record.get("preregistration_status"),
            "draft_only": prereg_record.get("draft_only"),
            "config_snapshot_sha256": prereg_record.get("config_snapshot_sha256"),
            "data_manifest_sha256": prereg_record.get("data_manifest_sha256"),
            "derived_training_manifest_sha256": prereg_record.get("derived_training_manifest_sha256"),
            "source_frozen_manifest_sha256": prereg_record.get("source_frozen_manifest_sha256"),
            "goggles_groups_sha256": prereg_record.get("goggles_groups_sha256"),
            "metadata_versions_sha256": prereg_record.get("metadata_versions_sha256"),
            "structure_sha256": prereg_record.get("structure_sha256"),
            "initial_weights": cast(dict[str, Any], prereg_record["weights"])["initial_weights"],
            "thresholds": prereg_record.get("thresholds"),
            "one_shot_test_policy": prereg_record.get("test_split_policy"),
            "candidate_weights": cast(dict[str, Any], prereg_record["weights"]).get("candidate_weights"),
        }
    r5_preflight: dict[str, Any] | None = None
    if plan["augment"]["mode"] == R5_AUGMENT_MODE:
        r5_preflight = preflight_r5_augmentation(plan, root=base)
    payload: dict[str, Any] = {
        **plan,
        "data_version": identity["data_version"],
        "structure_layout": "ds_ref_01_v1",
        "config_path": str(config_path),
        "sha256": expected_hashes,
        "results": str(run),
        "eye_crops": str(crops),
        "data_boundaries": DATA_BOUNDARIES,
        "selection_rule": plan.get("selection_rule", SELECTION_RULE),
    }
    if prereg_metadata is not None:
        payload["preregistration"] = prereg_metadata
    if r5_preflight is not None:
        payload["r5_augmentation_preflight"] = r5_preflight
    return payload


def run_training(
    config_path: Path,
    *,
    start: bool = False,
    name_override: str | None = None,
    seed_override: int | None = None,
    root: Path | None = None,
    preregistration_path: str | Path | None = None,
) -> dict[str, Any] | None:
    base = (root or project_path(".")).resolve()
    plan = preflight_plan(
        config_path,
        name_override=name_override,
        seed_override=seed_override,
        root=base,
        preregistration_path=preregistration_path,
        require_preregistration=start,
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not start:
        return None
    name = str(plan["name"])
    run = Path(str(plan["results"]))
    crops_root = Path(str(plan["eye_crops"]))
    selected_device = select_device(str(plan["device"]))
    local_caches()
    from scripts.goggles_training import train

    run_directory(_assert_output(base / RESULTS, base=base, label="results root"), name)
    started_at = time.perf_counter()
    started_beijing = beijing_now()
    base_record: dict[str, Any] = {
        **plan,
        "status": "preparing",
        "environment": environment_info(),
        "src_inference_at_train_start": src_inference_hashes(),
        "started_at_beijing": started_beijing,
        "started_at_utc": utc_now(),
    }
    try:
        write_json(run / "run.json", base_record)
        shutil.copyfile(config_path, run / "config_snapshot.yaml")
        if plan["augment"]["mode"] == R5_AUGMENT_MODE:
            if crops_root.exists() or crops_root.is_symlink():
                raise FileExistsError(f"E07 crop root already exists and is never overwritten: {crops_root}")
        else:
            run_directory(base / CROPS, name)
        crop_root = Path(str(plan["eye_crops"]))
        crop_data, crop_record = build_crops_for_plan(plan, crop_root, root=base)
        base_record["crop_build"] = crop_record
        base_record["data_version"] = plan["data_version"]
        base_record["goggles_manifest_sha256"] = plan["sha256"]["goggles_manifest"]
        base_record["goggles_groups_sha256"] = plan["sha256"]["goggles_groups"]
        base_record["faces_data_yaml_sha256"] = plan["sha256"]["faces_data_yaml"]
        base_record["originals_sources_sha256"] = plan["sha256"]["originals_sources"]
        base_record["metadata_versions_sha256"] = plan["sha256"]["metadata_versions"]
        base_record["structure_sha256"] = plan["sha256"]["structure"]
        base_record["augmentation_manifest_sha256"] = (
            crop_record.get("augmentation", {}).get("augmentation_manifest_sha256")
            if isinstance(crop_record.get("augmentation"), dict)
            else None
        )
        base_record["augmentation_counts_sha256"] = (
            crop_record.get("augmentation", {}).get("augmentation_counts_sha256")
            if isinstance(crop_record.get("augmentation"), dict)
            else None
        )
        write_json(run / "crop_build_record.json", crop_record)
        formal = run / "formal"
        stage_results: dict[str, Any] = {}
        for stage, epochs in (("smoke", int(plan["smoke_epochs"])), ("formal", int(plan["epochs"]))):
            base_record["status"] = stage
            write_json(run / "run.json", base_record)
            stage_started = time.perf_counter()
            print(f"\n=== {name} | {stage} | epochs={epochs} | seed={plan['seed']} | device={selected_device} ===", flush=True)
            initial_path = Path(str(plan["initial_weights"]))
            if not initial_path.is_absolute():
                initial_path = base / initial_path
            train(
                crop_data,
                epochs,
                stage,
                initial=initial_path,
                output=run,
                batch=int(plan["batch"]),
                seed=int(plan["seed"]),
                device=selected_device,
                workers=int(plan["dataloader_workers"]),
                cache=plan["cache"],
            )
            stage_dir = run / stage
            with (stage_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            accuracy_key = "metrics/accuracy_top1"
            peak = max(rows, key=lambda row: float(row[accuracy_key]))
            best = stage_dir / "weights" / "best.pt"
            verified = read_json(stage_dir / "verified.json")
            stage_results[stage] = {
                "epochs": epochs,
                "elapsed_seconds": round(time.perf_counter() - stage_started, 3),
                "results_csv": str((stage_dir / "results.csv").relative_to(base).as_posix()),
                "args_yaml": str((stage_dir / "args.yaml").relative_to(base).as_posix()),
                "verified_json": str((stage_dir / "verified.json").relative_to(base).as_posix()),
                "weights_best": str(best.relative_to(base).as_posix()),
                "weights_best_sha256": sha256(best),
                "weights_last": str((stage_dir / "weights" / "last.pt").relative_to(base).as_posix()),
                "weights_last_sha256": sha256(stage_dir / "weights" / "last.pt"),
                "final_row": rows[-1],
                "peak_accuracy_row": peak,
                "verified": verified,
            }
            print(
                f"{stage} 完成：{len(rows)} 轮 | {stage_results[stage]['elapsed_seconds']}s | "
                f"末轮 Top-1 {float(rows[-1][accuracy_key]):.4f} | "
                f"最高 Top-1 {float(peak[accuracy_key]):.4f} | best SHA {stage_results[stage]['weights_best_sha256']}",
                flush=True,
            )
        # Ensure the formal checkpoint was indeed used for the selected formal weights.
        if not formal.joinpath("weights", "best.pt").is_file():
            raise FileNotFoundError(f"Missing formal best checkpoint: {formal / 'weights' / 'best.pt'}")
        base_record.update({
            "status": "completed",
            "completed_at_beijing": beijing_now(),
            "completed_at_utc": utc_now(),
            "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            "stages": stage_results,
            "formal_best_weights": stage_results["formal"]["weights_best"],
            "formal_best_sha256": stage_results["formal"]["weights_best_sha256"],
            "src_inference_at_train_end": src_inference_hashes(),
            "selection_rule": plan.get("selection_rule", SELECTION_RULE),
            "test_used": False,
        })
        write_json(run / "run.json", base_record)
        print(f"\n=== 正式训练完成 | {name} | 总耗时 {base_record['elapsed_seconds']}s ===", flush=True)
        print(f"最佳权重：{formal / 'weights' / 'best.pt'}", flush=True)
        print(f"权重 SHA-256：{base_record['formal_best_sha256']}", flush=True)
        return base_record
    except (Exception, KeyboardInterrupt) as error:
        base_record.update({
            "status": "failed",
            "error": str(error),
            "failed_at_beijing": beijing_now(),
            "elapsed_seconds": round(time.perf_counter() - started_at, 3),
        })
        write_json(run / "run.json", base_record)
        raise


# ----------------------------- evaluation -----------------------------


@contextlib.contextmanager
def evaluation_patches(
    *, reverse_enabled: bool, crop_geometry: str, crop_params: dict[str, Any]
) -> Iterator[None]:
    import src.inference.goggles_reverse as reverse_module
    import src.inference.goggles_rotation as rotation_module

    original_reverse = reverse_module.apply_reverse
    original_crop = rotation_module.crop_eye_region
    try:
        if not reverse_enabled:
            def _identity(owner: Any, result: Any, capture: Any) -> Any:
                del owner, capture
                return result

            reverse_module.apply_reverse = _identity
        if crop_geometry == "tight_eye_v1":
            params = {**TIGHT_DEFAULTS, **crop_params}
            rotation_module.crop_eye_region = lambda frame, box: tight_eye_crop_patch(frame, box, params)
        elif crop_geometry != "production":
            raise ValueError(f"Unknown crop geometry: {crop_geometry}")
        yield
    finally:
        reverse_module.apply_reverse = original_reverse
        rotation_module.crop_eye_region = original_crop


def _decision_metrics(
    rows: list[dict[str, Any]],
    *,
    expected_key: str = "expected_label",
    predicted_key: str = "predicted_role",
) -> dict[str, Any]:
    expected_labels = ("wearing", "not_wearing")
    decision_labels = ("wearing", "not_wearing", "unknown")
    matrix: dict[str, dict[str, int]] = {
        expected: {predicted: 0 for predicted in decision_labels} for expected in expected_labels
    }
    for row in rows:
        expected = str(row[expected_key])
        predicted = str(row[predicted_key])
        if expected not in matrix:
            raise ValueError(f"Unexpected expected label: {expected}")
        if predicted not in matrix[expected]:
            raise ValueError(f"Unexpected predicted role: {predicted}")
        matrix[expected][predicted] += 1
    total = len(rows)
    correct = sum(1 for row in rows if row[predicted_key] == row[expected_key])
    decided = sum(1 for row in rows if row[predicted_key] != "unknown")
    abstained = total - decided
    expected_wearing = sum(matrix["wearing"].values())
    expected_not = sum(matrix["not_wearing"].values())
    tp = matrix["wearing"]["wearing"]
    fp = matrix["not_wearing"]["wearing"]
    fn = expected_wearing - tp
    tn = matrix["not_wearing"]["not_wearing"]
    predicted_wearing = tp + fp
    precision = tp / predicted_wearing if predicted_wearing else 0.0
    recall = tp / expected_wearing if expected_wearing else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    reasons = Counter(str(row.get("reason", "")) for row in rows)
    reasons_by_expected = {
        expected: dict(sorted(Counter(
            str(row.get("reason", "")) for row in rows if row[expected_key] == expected
        ).items()))
        for expected in expected_labels
    }
    abstain_by_expected = {
        expected: sum(1 for row in rows if row[expected_key] == expected and row[predicted_key] == "unknown")
        for expected in expected_labels
    }
    return {
        "total": total,
        "correct": correct,
        "errors": total - correct,
        "accuracy": {
            "correct": correct, "denominator": total, "errors": total - correct,
            "rate": round(correct / total, 6) if total else 0.0,
        },
        "coverage": {
            "decided": decided, "denominator": total, "abstained": abstained,
            "rate": round(decided / total, 6) if total else 0.0,
        },
        "decided_accuracy": {
            "correct": correct, "denominator": decided, "errors": decided - correct,
            "rate": round(correct / decided, 6) if decided else 0.0,
        },
        "abstained": {"count": abstained, "denominator": total, "rate": round(abstained / total, 6) if total else 0.0},
        "abstain_by_expected": abstain_by_expected,
        "expected_counts": {"wearing": expected_wearing, "not_wearing": expected_not},
        "predicted_counts": {
            "wearing": sum(matrix[e]["wearing"] for e in expected_labels),
            "not_wearing": sum(matrix[e]["not_wearing"] for e in expected_labels),
            "unknown": sum(matrix[e]["unknown"] for e in expected_labels),
        },
        "wearing_positive": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "predicted_wearing": predicted_wearing,
            "precision": {
                "tp": tp, "tp_plus_fp": predicted_wearing,
                "rate": round(precision, 6) if predicted_wearing else None,
            },
            "recall": {
                "tp": tp, "tp_plus_fn": expected_wearing,
                "rate": round(recall, 6) if expected_wearing else None,
            },
            "f1": {
                "value": round(f1, 6) if (predicted_wearing and expected_wearing) else None,
                "tp": tp, "fp": fp, "fn": fn,
            },
        },
        "not_wearing_false_positive_rate": {
            "false_positives": fp,
            "denominator": expected_not,
            "rate": round(fp / expected_not, 6) if expected_not else None,
            "errors": fp,
        },
        "per_class": {
            "wearing": {
                "total": expected_wearing,
                "correct": tp,
                "false_negative": fn,
                "errors": expected_wearing - tp,
                "predicted_wearing": tp,
                "predicted_not_wearing": matrix["wearing"]["not_wearing"],
                "abstained": matrix["wearing"]["unknown"],
                "accuracy": {
                    "correct": tp, "denominator": expected_wearing, "errors": expected_wearing - tp,
                    "rate": round(tp / expected_wearing, 6) if expected_wearing else None,
                },
            },
            "not_wearing": {
                "total": expected_not,
                "correct": tn,
                "false_positive_as_wearing": fp,
                "errors": expected_not - tn,
                "predicted_not_wearing": tn,
                "predicted_wearing": fp,
                "abstained": matrix["not_wearing"]["unknown"],
                "accuracy": {
                    "correct": tn, "denominator": expected_not, "errors": expected_not - tn,
                    "rate": round(tn / expected_not, 6) if expected_not else None,
                },
            },
        },
        "confusion_matrix": {
            "expected_order": list(expected_labels),
            "predicted_order": list(decision_labels),
            "matrix": [
                [matrix[expected][predicted] for predicted in decision_labels]
                for expected in expected_labels
            ],
        },
        "reasons": dict(sorted(reasons.items())),
        "reasons_by_expected": reasons_by_expected,
    }


def summarize_evaluation(
    rows: list[dict[str, Any]], meta: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metrics = _decision_metrics(rows)
    localized_rows = [row for row in rows if row.get("face_box") is not None]
    localized_correct = sum(1 for row in localized_rows if row["correct"])
    metrics["localization"] = {
        "face_box_returned": len(localized_rows),
        "denominator": len(rows),
        "rate": round(len(localized_rows) / len(rows), 6) if rows else 0.0,
        "note": "course1000 has no manual head boxes; counts returned face_box only",
    }
    metrics["classification_after_reverse_on_localized"] = {
        "correct": localized_correct,
        "denominator": len(localized_rows),
        "errors": len(localized_rows) - localized_correct,
        "rate": round(localized_correct / len(localized_rows), 6) if localized_rows else 0.0,
    }
    errors = [
        {
            "index": row["index"],
            "uid": row.get("uid"),
            "source_path": row.get("source_path"),
            "expected_label": row["expected_label"],
            "predicted_label": row["predicted_label"],
            "predicted_role": row["predicted_role"],
            "reason": row["reason"],
            "probabilities": row.get("probabilities"),
            "face_box": row.get("face_box"),
        }
        for row in rows
        if not row["correct"]
    ]
    return {"meta": meta, "metrics": metrics}, errors


def _prediction_role(label: str | None) -> str:
    if label == WEARING:
        return "wearing"
    if label == NOT_WEARING:
        return "not_wearing"
    return "unknown"


def run_evaluation(
    weights: Path,
    *,
    split: str,
    out_dir: Path,
    device: str = "cpu",
    reverse_enabled: bool = True,
    crop_geometry: str = "production",
    crop_params: dict[str, Any] | None = None,
    resize_oversize: bool = False,
    expected_weights_sha256: str | None = None,
    note: str = "",
    split_source: Path | None = None,
    root: Path | None = None,
    preregistration_path: str | Path | None = None,
    config_snapshot_path: str | Path | None = None,
    ledger_path: str | Path | None = None,
    results_root: str | Path | None = None,
    data_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    from scripts.val import predict_validation_image
    from src.inference.goggles_yolo import create_inference_pipeline

    base = (root or project_path(".")).resolve()
    if split not in {"val", "test"}:
        raise ValueError("split must be val or test")
    if split_source is not None:
        raise ValueError("split_source legacy override is retired; read DS-REF-01 dataset/goggles/manifest.csv")
    out_dir = _assert_output(out_dir, base=base, label="evaluation output")
    if out_dir.exists():
        raise FileExistsError(f"Evaluation output already exists: {out_dir}")
    weights = weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing candidate weights: {weights}")
    digest = sha256(weights)
    if expected_weights_sha256 is not None and digest != expected_weights_sha256:
        raise ValueError(f"Weight SHA mismatch: expected {expected_weights_sha256}, got {digest}")
    if not reverse_enabled and crop_geometry != "production":
        raise ValueError("Reverse ablation keeps production crop geometry")
    identity = validate_course1000_identity(load_course1000_identity(base, verify_image_hashes=False))
    manifest_path = Path(str(identity["goggles_manifest_path"]))
    manifest_sha = str(identity["goggles_manifest_sha256"])
    prereg_resolved = _resolve_base_path(preregistration_path, base) if preregistration_path is not None else None
    config_resolved = _resolve_base_path(config_snapshot_path, base) if config_snapshot_path is not None else None
    data_resolved = (
        _resolve_base_path(data_manifest_path, base)
        if data_manifest_path is not None
        else manifest_path
    )
    claim_record: dict[str, Any] | None = None
    prereg_sha: str | None = None
    if split == "test":
        if prereg_resolved is None:
            raise ValueError(
                "Test evaluation requires a final non-draft preregistration (--preregistration); "
                "refused before creating the output directory"
            )
        if config_resolved is None:
            raise ValueError(
                "Test evaluation requires --config-snapshot matching the preregistration; "
                "refused before creating the output directory"
            )
        claim_record = r5_prereg.claim_test_evaluation(
            prereg_resolved,
            eval_dir=out_dir,
            split=split,
            config_snapshot_path=config_resolved,
            data_manifest_path=data_resolved,
            weights_path=weights,
            ledger_path=ledger_path if ledger_path is not None else r5_prereg.DEFAULT_LEDGER_PATH,
            expected_weights_sha256=digest,
            results_root=results_root if results_root is not None else (base / RESULTS),
            base=base,
        )
        prereg_sha = sha256(prereg_resolved)
    elif prereg_resolved is not None:
        record = r5_prereg.load_preregistration(prereg_resolved, base=base, require_final=True)
        if config_resolved is not None:
            r5_prereg.verify_preregistration_match(
                record,
                config_snapshot_path=config_resolved,
                data_manifest_path=data_resolved,
                base=base,
            )
        prereg_sha = sha256(prereg_resolved)
    rows_source = cast(list[dict[str, Any]], identity["rows_by_split"][split])
    if not rows_source:
        raise ValueError(f"No {split} rows in DS-REF-01 goggles manifest")
    src_before = src_inference_hashes()
    pipeline = create_inference_pipeline(
        device_name(device), classifier_weights=weights
    )
    params = {**TIGHT_DEFAULTS, **(crop_params or {})}
    predictions: list[dict[str, Any]] = []
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=False)
    resized_count = 0
    rejected_count = 0
    try:
        with evaluation_patches(
            reverse_enabled=reverse_enabled, crop_geometry=crop_geometry, crop_params=params
        ):
            for index, row in enumerate(rows_source):
                source_path = Path(str(row["image_path"])).resolve()
                if not source_path.is_file():
                    raise FileNotFoundError(f"Missing DS-REF-01 source image: {source_path}")
                content = source_path.read_bytes()
                if sha256_bytes(content) != row.get("sha256"):
                    raise ValueError(f"Source image hash changed: {source_path}")
                expected = str(row["label"])
                was_resized = False
                try:
                    raw_result, was_resized = predict_validation_image(
                        pipeline, content, resize_oversize=resize_oversize
                    )
                    result = cast(dict[str, Any], dict(raw_result))
                except Exception as error:
                    from src.inference.image_io import ImageInputError

                    if not isinstance(error, ImageInputError):
                        raise
                    rejected_count += 1
                    result = {
                        "label": UNKNOWN,
                        "reason": "input_rejected",
                        "elapsed_ms": 0.0,
                        "device": "cpu",
                        "face_box": None,
                    }
                resized_count += int(was_resized)
                predicted_role = _prediction_role(result.get("label"))
                face_box = result.get("face_box")
                if isinstance(face_box, tuple):
                    face_box = list(face_box)
                row_out = {
                    "index": index,
                    "uid": row.get("uid"),
                    "key": row.get("key"),
                    "source_path": row["path"],
                    "source_sha256": row["sha256"],
                    "expected_label": expected,
                    "predicted_label": result.get("label"),
                    "predicted_role": predicted_role,
                    "correct": predicted_role == expected,
                    "reason": result.get("reason"),
                    "probabilities": result.get("probabilities"),
                    "face_box": face_box,
                    "elapsed_ms": result.get("elapsed_ms"),
                    "device": result.get("device"),
                    "resized": bool(was_resized),
                    "weights_sha256": result.get("weights_sha256", digest),
                    "face_weights_sha256": result.get("face_weights_sha256"),
                }
                predictions.append(row_out)
    finally:
        elapsed = round(time.perf_counter() - started, 3)
    src_after = src_inference_hashes()
    elapsed_values = [float(row["elapsed_ms"]) for row in predictions if row.get("elapsed_ms") is not None]
    meta = {
        "evaluated_at_beijing": beijing_now(),
        "evaluated_at_utc": utc_now(),
        "split": split,
        "split_total": len(rows_source),
        "data_version": identity["data_version"],
        "structure_layout": "ds_ref_01_v1",
        "data_manifest": ds_io.display_path(manifest_path, base),
        "data_manifest_sha256": manifest_sha,
        "goggles_groups_sha256": identity["goggles_groups_sha256"],
        "faces_data_yaml_sha256": identity["faces_data_yaml_sha256"],
        "originals_sources_sha256": identity["originals_sources_sha256"],
        "metadata_versions_sha256": identity["metadata_versions_sha256"],
        "structure_sha256": identity["structure_sha256"],
        "weights_path": str(weights),
        "weights_sha256": digest,
        "reverse_enabled": reverse_enabled,
        "reverse_weights": REVERSE_WEIGHTS,
        "crop_geometry": crop_geometry,
        "crop_params": params if crop_geometry == "tight_eye_v1" else {},
        "device": device,
        "input_profile": "oversized_jpeg_resized_to_1600" if resize_oversize else "original_upload",
        "resize_oversize": resize_oversize,
        "resized_count": resized_count,
        "input_rejected_count": rejected_count,
        "elapsed_seconds": elapsed,
        "mean_elapsed_ms": round(sum(elapsed_values) / len(elapsed_values), 2) if elapsed_values else None,
        "src_inference_before": src_before,
        "src_inference_after": src_after,
        "src_inference_changed_during_eval": src_before["combined_sha256"] != src_after["combined_sha256"],
        "note": note,
        "data_boundaries": DATA_BOUNDARIES,
        "test_used_for_selection": False,
        "preregistration_path": (
            ds_io.display_path(prereg_resolved, base) if prereg_resolved is not None else None
        ),
        "preregistration_sha256": prereg_sha,
        "one_shot_test_guard": "claim_test_evaluation_enforced" if split == "test" else "not_required_for_val",
        "test_evaluation_claim": claim_record,
    }
    metrics_record, errors = summarize_evaluation(predictions, meta)
    write_json(out_dir / "metrics.json", metrics_record)
    write_json(out_dir / "predictions.json", predictions)
    write_json(out_dir / "errors.json", errors)
    print(json.dumps({"weights": str(weights), "weights_sha256": digest, "split": split,
                      "out_dir": str(out_dir), "metrics": metrics_record["metrics"]},
                     ensure_ascii=False, indent=2), flush=True)
    return metrics_record


def classify_crops(
    weights: Path,
    crop_root: Path,
    out_path: Path,
    *,
    device: str = "cpu",
    expected_weights_sha256: str | None = None,
) -> dict[str, Any]:
    """Evaluate raw/thresholded classifier decisions on val crops (no gates or reverse)."""
    from ultralytics import YOLO

    out_path = ds_io.assert_writable_output(out_path, label="classifier crop evaluation")
    if out_path.exists():
        raise FileExistsError(f"Classifier crop evaluation already exists: {out_path}")
    weights = weights.resolve()
    digest = sha256(weights)
    if expected_weights_sha256 is not None and digest != expected_weights_sha256:
        raise ValueError(f"Weight SHA mismatch: expected {expected_weights_sha256}, got {digest}")
    manifest_path = crop_root / "crop_manifest.json"
    rows = cast(list[dict[str, Any]], read_json(manifest_path))
    assert_train_val_rows(rows, "classifier crop manifest")
    val_rows = [row for row in rows if row["split"] == "val" and row.get("crop")]
    if not val_rows:
        raise ValueError("No val crops found")
    model = YOLO(str(weights), task="classify")
    paths = [crop_root / str(row["crop"]) for row in val_rows]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing val crop: {path}")
    outputs = cast(list[Any], model.predict(source=[str(path) for path in paths], device=device, verbose=False))
    if len(outputs) != len(paths):
        raise RuntimeError("Classifier prediction count mismatch")
    src = src_inference_hashes()
    predictions: list[dict[str, Any]] = []
    for index, (row, path, result) in enumerate(zip(val_rows, paths, outputs, strict=True)):
        names = class_names(result.names)
        if set(names.values()) != set(LABELS):
            raise RuntimeError(f"Unexpected classifier labels: {names}")
        probabilities = {LABELS[name]: float(result.probs.data[class_id]) for class_id, name in names.items()}
        top1_name = names[int(result.probs.top1)]
        top_label = LABELS[top1_name]
        threshold = WEARING_CONFIDENCE if top_label == WEARING else CLASSIFIER_CONFIDENCE
        if probabilities[top_label] < threshold:
            predicted_label, reason = UNKNOWN, "yolo_low_confidence"
        else:
            predicted_label, reason = top_label, "yolo_classified"
        predictions.append({
            "index": index,
            "source": row.get("source"),
            "source_uid": row.get("source_uid"),
            "crop": str(row["crop"]),
            "expected_label": str(row["label"]),
            "predicted_label": predicted_label,
            "predicted_role": _prediction_role(predicted_label),
            "raw_top1_role": top1_name,
            "raw_argmax_correct": top1_name == row["label"],
            "probabilities": probabilities,
            "reason": reason,
            "correct": _prediction_role(predicted_label) == row["label"],
        })
    metrics = _decision_metrics(predictions)
    raw_correct = sum(1 for row in predictions if row["raw_argmax_correct"])
    metrics["raw_argmax"] = {
        "correct": raw_correct,
        "denominator": len(predictions),
        "errors": len(predictions) - raw_correct,
        "rate": round(raw_correct / len(predictions), 6),
    }
    errors = [row for row in predictions if not row["correct"]]
    payload = {
        "meta": {
            "evaluated_at_beijing": beijing_now(),
            "weights_path": str(weights),
            "weights_sha256": digest,
            "crop_manifest": str(manifest_path),
            "crop_manifest_sha256": sha256(manifest_path),
            "device": device,
            "src_inference": src,
            "note": (
                "Raw/thresholded classifier decisions on val crops only; no validity gates or "
                "reverse exclusion applied. Denominator is matched val crops, not all 150 val images."
            ),
        },
        "metrics": metrics,
        "predictions": predictions,
        "errors": errors,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, payload)
    print(json.dumps({"crop_classifier_metrics": {
        "weights": str(weights), "weights_sha256": digest,
        "total": metrics["total"], "accuracy": metrics["accuracy"],
        "wearing_positive": metrics["wearing_positive"],
        "not_wearing_false_positive_rate": metrics["not_wearing_false_positive_rate"],
    }}, ensure_ascii=False, indent=2), flush=True)
    return payload


# ----------------------------- CLI -----------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train", help="Preflight (default) or start CUDA training with --start")
    train_parser.add_argument("--config", required=True, help="Explicit experiment YAML under configs/experiments/course1000/")
    train_parser.add_argument("--name", help="Explicit experiment name override (auto/debug forbidden)")
    train_parser.add_argument("--seed", type=int, help="Explicit fixed seed override")
    train_parser.add_argument(
        "--preregistration",
        help="Final non-draft Round5 preregistration JSON bound to DS-REF-01 manifests (required for Round5 --start)",
    )
    train_parser.add_argument("--start", action="store_true", help="Actually run CUDA training after preflight")
    train_parser.description = (
        "Preflight (default) or start CUDA training. Reads dataset/goggles + dataset/faces metadata; "
        "writes results/<name> and .cache/dataset_work/temporary/course1000_eye_crops/<name> only."
    )

    eval_parser = sub.add_parser("evaluate", help="Evaluate weights through the unified inference pipeline")
    eval_parser.add_argument("--weights", required=True)
    eval_parser.add_argument("--split", choices=("val", "test"), required=True)
    eval_parser.add_argument(
        "--out",
        required=True,
        help="Writable output under results/ or .cache/dataset_work/ (never dataset/, .archive/, weights/)",
    )
    eval_parser.add_argument("--device", default="cpu")
    eval_parser.add_argument("--reverse", choices=("on", "off"), default="on")
    eval_parser.add_argument("--crop-geometry", choices=("production", "tight_eye_v1"), default="production")
    eval_parser.add_argument("--resize-oversize", action="store_true")
    eval_parser.add_argument("--expected-sha256")
    eval_parser.add_argument("--preregistration", help="DS-REF-01 bound preregistration JSON (required for --split test)")
    eval_parser.add_argument("--config-snapshot", help="Config snapshot bound in preregistration (required for --split test)")
    eval_parser.add_argument(
        "--ledger",
        help="Append-only one-shot test evaluation ledger path (default: results/r5_test_evaluation_ledger.jsonl)",
    )
    eval_parser.add_argument("--results-root", help="Results root checked for existing test evaluations")
    eval_parser.add_argument("--note", default="")

    crop_parser = sub.add_parser("classify-crops", help="Evaluate classifier decisions directly on val crops")
    crop_parser.add_argument("--weights", required=True)
    crop_parser.add_argument("--crop-root", required=True)
    crop_parser.add_argument(
        "--out",
        required=True,
        help="Writable output under results/ or .cache/dataset_work/ (never dataset/, .archive/, weights/)",
    )
    crop_parser.add_argument("--device", default="cpu")
    crop_parser.add_argument("--expected-sha256")

    prepare_parser = sub.add_parser(
        "prepare-e01-crops",
        help="Explicitly rebuild the deterministic E01 baseline crop cache from DS-REF-01 metadata",
    )
    prepare_parser.add_argument(
        "--output-root",
        help=(
            "Fresh explicit output directory named course1000_e01_baseline under results/ or "
            ".cache/dataset_work/ (default: .cache/dataset_work/temporary/course1000_eye_crops/course1000_e01_baseline)"
        ),
    )
    prepare_parser.add_argument(
        "--execute",
        action="store_true",
        help="Write validated crops and manifest (default is validation-only dry-run)",
    )
    prepare_parser.description = (
        "Rebuild the historical E01 baseline crop manifest/crops from dataset/metadata/derived_relations.json "
        "and stable DS-REF-01 dataset/goggles images. Dry-run by default; never called by preflight; "
        "existing output directories are never overwritten."
    )

    args = parser.parse_args(argv)
    if args.command == "train":
        try:
            run_training(
                project_path(args.config),
                start=args.start,
                name_override=args.name,
                seed_override=args.seed,
                preregistration_path=(
                    project_path(args.preregistration) if args.preregistration else None
                ),
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))
    elif args.command == "evaluate":
        try:
            run_evaluation(
                project_path(args.weights),
                split=args.split,
                out_dir=project_path(args.out),
                device=args.device,
                reverse_enabled=args.reverse == "on",
                crop_geometry=args.crop_geometry,
                resize_oversize=args.resize_oversize,
                expected_weights_sha256=args.expected_sha256,
                note=args.note,
                preregistration_path=(
                    project_path(args.preregistration) if args.preregistration else None
                ),
                config_snapshot_path=(
                    project_path(args.config_snapshot) if args.config_snapshot else None
                ),
                ledger_path=project_path(args.ledger) if args.ledger else None,
                results_root=project_path(args.results_root) if args.results_root else None,
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))
    elif args.command == "classify-crops":
        try:
            classify_crops(
                project_path(args.weights),
                project_path(args.crop_root),
                project_path(args.out),
                device=args.device,
                expected_weights_sha256=args.expected_sha256,
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))
    elif args.command == "prepare-e01-crops":
        try:
            result = prepare_e01_baseline_crops(
                output_root=args.output_root,
                execute=args.execute,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
