"""Validate a stage-one face checkpoint without training or changing inference."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, cast

from scripts.face_stage import FACE_TRAIN_DEFAULTS, SOURCE, images, write_recipe
from scripts.local_config import FACE_VAL_FIELDS, device_name
from src.common import config_path, local_caches, project_path, run_directory, select_device
from src.common import sha256, validate_run_name, write_json
from src.common import load_yaml  # pyright: ignore[reportUnknownVariableType] (untyped YAML boundary)


class FaceDetector(Protocol):
    @property
    def task(self) -> object: ...

    @property
    def names(self) -> object: ...

    def val(
        self, *, data: str, split: str, imgsz: int, batch: int, workers: int,
        device: str | int, project: str, name: str, exist_ok: bool, plots: bool, augment: bool,
    ) -> object: ...


def evaluate(
    weights: Path, data: Path, *, imgsz: int, batch: int, workers: int,
    device: str | int, project: Path, name: str,
) -> dict[str, float]:
    from ultralytics import YOLO  # pyright: ignore[reportPrivateImportUsage] (public lazy export)

    from ultralytics.utils.metrics import DetMetrics

    model = cast(FaceDetector, YOLO(str(weights)))
    if model.task != "detect" or model.names != {0: "face"}:
        raise ValueError("Expected a single-class face detection checkpoint")
    metrics = model.val(
        data=str(data), split="val", imgsz=imgsz, batch=batch, workers=workers, device=device,
        project=str(project), name=name, exist_ok=True, plots=True, augment=False,
    )
    if not isinstance(metrics, DetMetrics):
        raise RuntimeError("No detection metrics returned by validation")
    precision, recall, map50, map50_95 = metrics.mean_results()
    return {"precision": float(precision), "recall": float(recall),
            "map50": float(map50), "map50_95": float(map50_95)}


def section(config: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a YAML mapping")
    # load_local has checked that all section keys are known strings.
    return cast(Mapping[str, object], value)


def text_setting(plan: Mapping[str, object], key: str) -> str:
    value = plan.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"face_val.{key} must be a non-empty string")
    return value


def int_setting(plan: Mapping[str, object], key: str, minimum: int) -> int:
    value = plan.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"Invalid face_val.{key}: {value}")
    return value


def run_face_validation(
    settings_path: Path | None, local: Mapping[str, object],
    overrides: Mapping[str, object], *, start: bool
) -> None:
    settings = cast(dict[str, object], load_yaml(settings_path)) if settings_path is not None else {}
    if unknown := set(settings) - FACE_VAL_FIELDS:
        raise ValueError(f"Unknown face validation settings: {sorted(unknown)}")
    inherited_keys = ("data", "imgsz", "device", "batch", "workers")
    train: dict[str, object] = {**FACE_TRAIN_DEFAULTS, "source": SOURCE, **section(local, "face_train")}
    plan: dict[str, object] = {**{key: train[key] for key in (*inherited_keys, "source")},
            "project": "results/face_validation", "name": None,
            **settings, **section(local, "face_val"),
            **{key: value for key, value in overrides.items() if value is not None}}
    if not plan.get("weights"):
        raise ValueError("Specify --weights or set face_val.weights in configs/local.yaml")
    weights = project_path(text_setting(plan, "weights"))
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError(f"Expected an existing face detector .pt checkpoint: {weights}")
    imgsz = int_setting(plan, "imgsz", 1)
    batch = int_setting(plan, "batch", 1)
    workers = int_setting(plan, "workers", 0)
    if imgsz != 640:
        raise ValueError("The project face detector expects imgsz=640")
    device = device_name(plan["device"])
    data = project_path(text_setting(plan, "data"))
    source = project_path(text_setting(plan, "source"))
    if data.name != "data.yaml":
        raise ValueError("face_val.data must point to the reviewed dataset's data.yaml")
    recipe = cast(dict[str, object], load_yaml(data))
    expected = {"train": "images/train", "val": "images/val", "names": {0: "face"}}
    if set(recipe) != {"path", *expected} or any(recipe[key] != value for key, value in expected.items()):
        raise ValueError("The face dataset data.yaml does not match the reviewed train/val recipe")
    if config_path(recipe["path"], "path", data.parent) != data.parent:
        raise ValueError("The face dataset data.yaml points outside its reviewed directory")
    write_recipe(data.parent, source, save=False)
    project = project_path(text_setting(plan, "project"))
    name = plan.get("name")
    if name is None:
        raise ValueError("Specify --name or set a fixed face_val.name in configs/local.yaml")
    if name == "auto":
        raise ValueError(
            "Automatic face numbering is disabled; pass --name <experiment> "
            "or set face_val.name to a fixed name (for example face_val_v1)"
        )
    validate_run_name(name)
    target = project / name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new face validation name: {target}")
    record: dict[str, object] = {
        "stage": "face", "split": "val", "images": len(images(data.parent / "images" / "val")),
        "weights": str(weights), "weights_sha256": sha256(weights), "data": str(data),
        "source": str(source), "name": name, "device": device, "imgsz": imgsz,
        "batch": batch, "workers": workers, "results": str(target),
    }
    if not start:
        print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
        return

    selected = select_device(device)
    local_caches()
    run_directory(project, name)
    values = evaluate(weights, data, imgsz=imgsz, batch=batch, workers=workers,
                      device=selected, project=project, name=name)
    report = {**record, "metrics": values}
    write_json(target / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
