"""Personal YAML overrides shared by the training and inference commands."""
from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, cast

from src.common import normalize_device, project_path, validate_run_name
from src.common import load_yaml  # pyright: ignore[reportUnknownVariableType] (untyped YAML boundary)
from src.inference import weights_manifest
from src.inference.goggles_yolo import (
    CLASSIFIER_WEIGHTS,
    FACE_WEIGHTS,
    GogglesYoloClassifier,
    create_inference_pipeline,
)

DEFAULT_CONFIG = "configs/goggles_yolo.yaml"
LOCAL_CONFIG = "configs/local.yaml"
LEGACY_ACTIVE_DATASET_PREFIXES = (
    "dataset/processed/",
    "dataset/interim/",
    "dataset/dataset/",
)
FACE_TRAIN_FIELDS = {"model", "data", "source", "imgsz", "batch", "device", "workers", "epochs",
                     "project", "name", "seed", "smoke_epochs"}
FACE_VAL_FIELDS = {"weights", "data", "source", "imgsz", "batch", "device", "workers", "project", "name"}
SECTIONS = {
    "face_val": FACE_VAL_FIELDS,
    "face_train": FACE_TRAIN_FIELDS,
    "data": {"train", "holdout"},
    "model": {"face", "classifier", "reverse"},
    "train": {"name", "device", "initial_weights", "epochs", "smoke_epochs", "batch"},
    "predict": {"image"},
    "val": {"resize_oversize"},
    "server": {"port", "device", "open_browser"},
}


def load_local() -> dict[str, Any]:
    path = project_path(LOCAL_CONFIG)
    if not path.exists():
        return {}
    local = cast(dict[str, Any], load_yaml(path))
    for key in local:
        if key not in SECTIONS and key not in ("device", "seed", "experiment"):
            raise ValueError(f"Unknown local setting: {key}")
    for section, fields in SECTIONS.items():
        values = local.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be a YAML mapping")
        for key, value in cast(dict[str, Any], values).items():
            if key not in fields:
                raise ValueError(f"Unknown local setting: {section}.{key}")
            if (key in ("image", "train", "holdout", "initial_weights", "face", "classifier", "reverse")
                    or (section == "face_train" and key in ("model", "data", "project", "source"))
                    or (section == "face_val" and key in ("weights", "data", "source", "project"))):
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{section}.{key} must be a non-empty path")
    if "experiment" in local:
        validate_run_name(local["experiment"])
    if not isinstance(local.get("val", {}).get("resize_oversize", False), bool):
        raise ValueError("val.resize_oversize must be true or false")
    server = local.get("server", {})
    if "port" in server and (type(server["port"]) is not int or not 0 <= server["port"] <= 65535):
        raise ValueError("server.port must be an integer from 0 to 65535")
    if not isinstance(server.get("open_browser", True), bool):
        raise ValueError("server.open_browser must be true or false")
    return local


def validate_active_dataset_paths(local: dict[str, Any]) -> dict[str, Any]:
    """Reject legacy local overrides for training/validation without rewriting user files.

    Precedence stays CLI > configs/local.yaml > base config.  Existing personal
    settings are never auto-migrated; a legacy dataset override must be removed
    or updated by the user/manager to the DS-REF-01 layout before training/val.
    """
    checks = (
        ("data", "train"),
        ("data", "holdout"),
        ("face_train", "data"),
        ("face_train", "source"),
        ("face_val", "data"),
        ("face_val", "source"),
    )
    for section, key in checks:
        values = local.get(section)
        if not isinstance(values, dict):
            continue
        raw = values.get(key)
        if not isinstance(raw, str):
            continue
        normalized = raw.replace("\\", "/").strip()
        if any(
            normalized == prefix.rstrip("/") or normalized.startswith(prefix)
            for prefix in LEGACY_ACTIVE_DATASET_PREFIXES
        ):
            raise ValueError(
                f"Legacy local config path {section}.{key}={raw!r} is retired; update configs/local.yaml "
                "to the DS-REF-01 dataset/ layout or remove the override"
            )
    return local


def device_name(value: object) -> str:
    if isinstance(value, str) and value.startswith("cuda:") and value[5:].isdigit():
        value = value[5:]
    return normalize_device(value)


def resolve_training_seed(value: object) -> int:
    """Resolve a fixed or random seed once for one training invocation."""
    if isinstance(value, str) and value == "random":
        return secrets.randbits(31)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Invalid seed: {value}; expected a non-negative integer or random")
    return value


def training_plan(
    base: dict[str, Any], local: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    plan = base.copy()
    data = local.get("data", {})
    model = local.get("model", {})
    train = local.get("train", {})
    if "train" in data:
        plan["data"] = data["train"]
    if "holdout" in data:
        plan["holdout"] = data["holdout"]
    if "face" in model:
        plan["face_weights"] = model["face"]
    for key in ("device", "seed"):
        if key in local:
            plan[key] = local[key]
    plan.update(train)
    if "experiment" in local:
        plan["name"] = local["experiment"]
    plan.update({key: value for key, value in overrides.items() if value is not None})
    if "seed" in plan:
        plan["seed"] = resolve_training_seed(plan["seed"])
    return plan


def inference_pipeline(
    local: dict[str, Any],
    device: str | None,
    weights: str | None,
    face_weights: str = FACE_WEIGHTS,
    *,
    require_release: bool = False,
) -> GogglesYoloClassifier:
    model = local.get("model", {})
    face = project_path(model.get("face", face_weights))
    if require_release:
        if "experiment" in local:
            raise ValueError(
                "Round 7 demo server uses the fixed release weights; "
                "remove experiment from configs/local.yaml"
            )
        if weights is not None:
            raise ValueError("Round 7 demo server does not accept custom classifier weights")
        for component, key, value in (
            ("face", "face", face),
            ("classifier", "classifier", project_path(model.get("classifier", CLASSIFIER_WEIGHTS))),
            ("reverse", "reverse", project_path(model["reverse"]) if "reverse" in model else None),
        ):
            if value is not None and not weights_manifest.is_release_weight_path(value, component):
                raise ValueError(
                    f"Round 7 demo server requires release weights for model.{key}: {model.get(key)!r}"
                )
    if weights is None and "experiment" in local:
        weights = f"results/{local['experiment']}/formal/weights/best.pt"
    classifier = project_path(
        weights if weights is not None else model.get("classifier", CLASSIFIER_WEIGHTS)
    )
    requested = device if device is not None else local.get("device", "cpu")
    # Canonical and legacy release aliases go through the factory's manifest
    # release validation; explicit experiment/custom paths stay unregistered.
    if weights_manifest.is_release_weight_path(face, "face"):
        face = None
    if weights_manifest.is_release_weight_path(classifier, "classifier"):
        classifier = None
    reverse: Path | None = None
    if "reverse" in model:
        reverse_path = project_path(model["reverse"])
        reverse = None if weights_manifest.is_release_weight_path(reverse_path, "reverse") else reverse_path
    return create_inference_pipeline(
        device_name(requested),
        face_weights=face,
        classifier_weights=classifier,
        reverse_weights=reverse,
    )
