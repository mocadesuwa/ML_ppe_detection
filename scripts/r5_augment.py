"""Round5 E07 train-only deterministic augmentation (``r5_photosem_v1``).

Implements the R5-03 draft augmentation parameters with explicit semantic
guards: mild horizontal flip, rotation/scale, contrast/brightness, grayscale,
channel-gain color cast, Gaussian blur and JPEG compression.  Erasing,
occlusion, heavy cropping or label-changing transforms are forbidden.

Safety properties:
* only ``train`` split rows are augmented; ``val`` rows and source files are
  never written (source val crop SHA-256 is snapshotted before/after);
* ``test``/``holdout`` rows in a crop manifest are rejected;
* augmented copies are only written into a fresh, explicitly named Round5
  experiment output directory; existing directories are never overwritten;
* ``dry_run=True`` is the default and writes nothing;
* identical seed and source inputs produce identical augmented bytes and
  deterministic manifest records;
* ``augmentation_manifest.json`` and ``augmentation_counts.json`` are written
  on execute.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from scripts import ds_training_io as ds_io
from scripts.r5_preregistration import validate_experiment_name

MODE = "r5_photosem_v1"
CLASSES = ("wearing", "not_wearing")
DEFAULT_ROOT = Path(__file__).resolve().parents[1]

R5_PHOTOSEM_DEFAULTS: dict[str, Any] = {
    "mode": MODE,
    "copies_per_train_image": 1,
    "seed_from_training_seed": True,
    "seed": 42,
    "horizontal_flip_prob": 0.5,
    "rotation_degrees": [-8.0, 8.0],
    "scale": [0.90, 1.10],
    "contrast_alpha": [0.80, 1.20],
    "brightness_delta": [-30.0, 30.0],
    "grayscale_prob": 0.15,
    "color_cast_prob": 0.15,
    "color_cast_channel_gain": [0.90, 1.10],
    "blur_prob": 0.10,
    "blur_sigma": [0.20, 0.60],
    "jpeg_prob": 0.30,
    "jpeg_quality": [70, 95],
    "semantic_guard": (
        "Train split only. Mild photometric/grayscale/color-cast/geometry/blur/compression changes. "
        "No erasing, occlusion, heavy cropping, or label-changing transforms. Val crops must remain "
        "byte-identical (SHA-verified) to E01 val crops."
    ),
}
ALLOWED_PARAM_KEYS = frozenset(R5_PHOTOSEM_DEFAULTS)
FORBIDDEN_TRANSFORM_KEYS = frozenset({
    "erasing",
    "erasing_prob",
    "random_erasing",
    "cutout",
    "occlusion",
    "occlusion_prob",
    "mosaic",
    "mixup",
    "cutmix",
    "heavy_crop",
    "random_crop",
    "perspective",
    "shear",
    "elastic",
    "stretch",
    "paste",
    "object_dropout",
    "label_change",
    "augment_erasing",
})


def _resolve(path: str | Path, base: Path | None = None) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value.resolve()
    return ((base or DEFAULT_ROOT) / value).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _require_number(value: object, field: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{field} must be <= {maximum}")
    return number


def _pair(value: object, field: str, *, low_bound: float, high_bound: float) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must be a two-number list")
    low = _require_number(value[0], f"{field}[0]", minimum=low_bound, maximum=high_bound)
    high = _require_number(value[1], f"{field}[1]", minimum=low_bound, maximum=high_bound)
    if low > high:
        raise ValueError(f"{field} lower bound exceeds upper bound")
    return [low, high]


def _probability(value: object, field: str) -> float:
    return _require_number(value, field, minimum=0.0, maximum=1.0)


def validate_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge defaults and validate ``r5_photosem_v1`` parameters (reject unsafe transforms)."""
    if params is not None and not isinstance(params, Mapping):
        raise ValueError("Augmentation params must be a mapping")
    supplied = dict(cast(Mapping[str, Any], params or {}))
    for key in supplied:
        lowered = str(key).lower()
        if key in FORBIDDEN_TRANSFORM_KEYS or any(
            token in lowered for token in ("eras", "occlu", "cutout", "mosaic", "mixup", "cutmix", "heavy_crop")
        ):
            raise ValueError(f"Forbidden augmentation parameter {key!r}: erasing/occlusion/semantic-destruction is not allowed")
        if key not in ALLOWED_PARAM_KEYS:
            raise ValueError(f"Unknown r5_photosem_v1 augmentation parameter: {key}")
    merged = copy.deepcopy(R5_PHOTOSEM_DEFAULTS)
    merged.update(copy.deepcopy(supplied))
    if merged["mode"] != MODE:
        raise ValueError(f"Unsupported augmentation mode: {merged['mode']!r}; expected {MODE!r}")
    if type(merged["copies_per_train_image"]) is not int or not 1 <= merged["copies_per_train_image"] <= 8:
        raise ValueError("copies_per_train_image must be an integer from 1 to 8")
    if not isinstance(merged["seed_from_training_seed"], bool):
        raise ValueError("seed_from_training_seed must be a boolean")
    if type(merged["seed"]) is not int or merged["seed"] < 0:
        raise ValueError("seed must be a non-negative integer")
    for key in ("horizontal_flip_prob", "grayscale_prob", "color_cast_prob", "blur_prob", "jpeg_prob"):
        merged[key] = _probability(merged[key], key)
    merged["rotation_degrees"] = _pair(merged["rotation_degrees"], "rotation_degrees", low_bound=-12.0, high_bound=12.0)
    merged["scale"] = _pair(merged["scale"], "scale", low_bound=0.85, high_bound=1.15)
    merged["contrast_alpha"] = _pair(merged["contrast_alpha"], "contrast_alpha", low_bound=0.75, high_bound=1.25)
    merged["brightness_delta"] = _pair(merged["brightness_delta"], "brightness_delta", low_bound=-45.0, high_bound=45.0)
    merged["color_cast_channel_gain"] = _pair(
        merged["color_cast_channel_gain"], "color_cast_channel_gain", low_bound=0.80, high_bound=1.20
    )
    blur_sigma = _pair(merged["blur_sigma"], "blur_sigma", low_bound=0.01, high_bound=1.0)
    merged["blur_sigma"] = blur_sigma
    quality = merged["jpeg_quality"]
    if not isinstance(quality, (list, tuple)) or len(quality) != 2:
        raise ValueError("jpeg_quality must be a two-integer list")
    low_q, high_q = quality
    if type(low_q) is not int or type(high_q) is not int or not (50 <= low_q <= high_q <= 100):
        raise ValueError("jpeg_quality must be two integers with 50 <= low <= high <= 100")
    merged["jpeg_quality"] = [int(low_q), int(high_q)]
    if not isinstance(merged["semantic_guard"], str) or not merged["semantic_guard"].strip():
        raise ValueError("semantic_guard must be a non-empty string")
    return merged


def augment_patch(
    patch: np.ndarray,
    rng: np.random.Generator,
    params: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply deterministic ``r5_photosem_v1`` transforms to one BGR crop patch."""
    if not isinstance(patch, np.ndarray) or patch.ndim != 3 or patch.shape[2] != 3 or patch.size == 0:
        raise ValueError("Augmentation input must be a non-empty 3-channel image array")
    if patch.dtype != np.uint8:
        raise ValueError("Augmentation input must have dtype uint8")
    config = validate_params(params)
    height, width = patch.shape[:2]
    result = patch.copy()
    used: dict[str, Any] = {}

    flip = bool(rng.random() < float(config["horizontal_flip_prob"]))
    if flip:
        result = cv2.flip(result, 1)
    used["horizontal_flip"] = flip

    angle = float(rng.uniform(*map(float, config["rotation_degrees"])))
    scale = float(rng.uniform(*map(float, config["scale"])))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    result = cv2.warpAffine(
        result, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    used["rotation_degrees"] = round(angle, 4)
    used["scale"] = round(scale, 4)

    alpha = float(rng.uniform(*map(float, config["contrast_alpha"])))
    beta = float(rng.uniform(*map(float, config["brightness_delta"])))
    result = np.clip(result.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    used["contrast_alpha"] = round(alpha, 4)
    used["brightness_delta"] = round(beta, 3)

    color_cast = bool(rng.random() < float(config["color_cast_prob"]))
    cast_gains: list[float] | None = None
    if color_cast:
        low_gain, high_gain = map(float, config["color_cast_channel_gain"])
        cast_gains = [round(float(rng.uniform(low_gain, high_gain)), 4) for _ in range(3)]
        gain_array = np.asarray(cast_gains, dtype=np.float32).reshape(1, 1, 3)
        result = np.clip(result.astype(np.float32) * gain_array, 0, 255).astype(np.uint8)
    used["color_cast"] = color_cast
    used["color_cast_channel_gain"] = cast_gains

    grayscale = bool(rng.random() < float(config["grayscale_prob"]))
    if grayscale:
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    used["grayscale"] = grayscale

    blur_sigma: float | None = None
    if rng.random() < float(config["blur_prob"]):
        blur_sigma = float(rng.uniform(*map(float, config["blur_sigma"])))
        result = cv2.GaussianBlur(result, (0, 0), blur_sigma)
    used["blur_sigma"] = round(blur_sigma, 4) if blur_sigma is not None else None

    jpeg_quality: int | None = None
    if rng.random() < float(config["jpeg_prob"]):
        low_q, high_q = map(int, config["jpeg_quality"])
        jpeg_quality = int(rng.integers(low_q, high_q + 1))
        ok, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG compression simulation failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("JPEG compression decode failed")
        result = decoded
    used["jpeg_quality"] = jpeg_quality
    return result, used


def _combined_file_hash(entries: list[tuple[str, Path]]) -> str:
    digest = hashlib.sha256()
    for relative, path in sorted(entries, key=lambda item: item[0]):
        digest.update(f"{relative}:{_sha256_file(path)}\n".encode("utf-8"))
    return digest.hexdigest()


def _validate_crop_row(row: object, index: int, source_root: Path) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"Crop manifest row {index} must be a mapping")
    values = dict(cast(Mapping[str, Any], row))
    split = values.get("split")
    if split not in {"train", "val"}:
        raise ValueError(
            f"Crop manifest row {index} has split {split!r}; train-only augmentation accepts train/val rows only "
            "(test/holdout/dev rows are refused so boundaries stay separated)"
        )
    label = values.get("label")
    if label not in CLASSES:
        raise ValueError(f"Crop manifest row {index} has invalid label {label!r}")
    crop = values.get("crop")
    if crop is None:
        return values
    if not isinstance(crop, str) or not crop.strip():
        raise ValueError(f"Crop manifest row {index} has invalid crop path")
    crop_path = Path(crop)
    if crop_path.is_absolute() or ".." in crop_path.parts or ":" in crop_path.parts:
        raise ValueError(f"Crop manifest row {index} crop path must stay inside the source crop root: {crop!r}")
    source_crop = (source_root / crop_path).resolve()
    try:
        source_crop.relative_to(source_root.resolve())
    except ValueError as error:
        raise ValueError(f"Crop manifest row {index} escapes source crop root: {crop!r}") from error
    if not source_crop.is_file():
        raise FileNotFoundError(f"Missing source crop: {source_crop}")
    values["_crop_path"] = crop_path.as_posix()
    values["_source_crop"] = source_crop
    return values


def apply_r5_photosem_augmentation(
    manifest_path: str | Path,
    output_root: str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    training_seed: int = 42,
    experiment_name: str | None = None,
    dry_run: bool = True,
    base: Path | None = None,
) -> dict[str, Any]:
    """Create deterministic train-only augmented copies in a fresh explicit experiment dir.

    ``manifest_path`` is a crop manifest JSON (paths relative to its parent crop
    root).  ``output_root`` must not exist and its basename (or explicit
    ``experiment_name``) must match an explicit allowed Round5 experiment name.
    """
    if type(training_seed) is not int or training_seed < 0:
        raise ValueError("training_seed must be a non-negative integer")
    config = validate_params(params)
    resolved_manifest = _resolve(manifest_path, base)
    if not resolved_manifest.is_file():
        raise FileNotFoundError(f"Missing crop manifest: {resolved_manifest}")
    resolved_output = _resolve(output_root, base)
    ds_io.assert_writable_output(
        resolved_output, base=base or DEFAULT_ROOT, label="augmentation output"
    )
    if experiment_name is not None:
        name = validate_experiment_name(experiment_name)
        if resolved_output.name != name:
            raise ValueError(
                f"output_root basename {resolved_output.name!r} must equal explicit experiment_name {name!r}"
            )
    else:
        validate_experiment_name(resolved_output.name)
    if resolved_output.exists() or resolved_output.is_symlink():
        raise FileExistsError(f"Output directory already exists and is never overwritten: {resolved_output}")

    source_root = resolved_manifest.parent
    raw_rows = _read_json(resolved_manifest)
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("Crop manifest must be a non-empty JSON list")
    rows = [_validate_crop_row(row, index, source_root) for index, row in enumerate(raw_rows)]
    val_entries: list[tuple[str, Path]] = []
    train_rows: list[dict[str, Any]] = []
    base_counts: dict[str, dict[str, int]] = {split: dict.fromkeys(CLASSES, 0) for split in ("train", "val")}
    for row in rows:
        source_crop = row.get("_source_crop")
        if source_crop is None:
            continue
        split = cast(str, row["split"])
        label = cast(str, row["label"])
        base_counts[split][label] += 1
        if split == "val":
            val_entries.append((cast(str, row["_crop_path"]), cast(Path, source_crop)))
        else:
            train_rows.append(row)
    if not train_rows:
        raise ValueError("No train split crops found for augmentation")
    train_rows.sort(key=lambda row: str(row["crop"]))
    val_hash_before = _combined_file_hash(val_entries)

    rng_seed = int(training_seed if config["seed_from_training_seed"] else config["seed"])
    rng = np.random.default_rng(rng_seed)
    copies = int(config["copies_per_train_image"])
    records: list[dict[str, Any]] = []
    planned_outputs: set[str] = set()
    staged_files: list[tuple[str, bytes]] = []
    for row in train_rows:
        source_crop = cast(Path, row["_source_crop"])
        label = cast(str, row["label"])
        encoded_source = source_crop.read_bytes()
        patch = cv2.imdecode(np.frombuffer(encoded_source, np.uint8), cv2.IMREAD_COLOR)
        if patch is None:
            raise ValueError(f"Cannot decode source crop: {source_crop}")
        if patch.ndim != 3 or patch.shape[2] != 3:
            raise ValueError(f"Source crop is not a 3-channel image: {source_crop}")
        for copy_index in range(1, copies + 1):
            augmented, used = augment_patch(patch, rng, config)
            if augmented.shape != patch.shape:
                raise RuntimeError("Augmented patch shape changed unexpectedly")
            output_relative = f"crops/train/{label}/{source_crop.stem}_aug{copy_index}.png"
            if output_relative in planned_outputs:
                raise ValueError(f"Duplicate planned augmented output path: {output_relative}")
            planned_outputs.add(output_relative)
            ok, encoded_output = cv2.imencode(".png", augmented)
            if not ok:
                raise RuntimeError("PNG encoding failed")
            output_bytes = encoded_output.tobytes()
            records.append({
                "split": "train",
                "label": label,
                "source_crop": cast(str, row["_crop_path"]),
                "source_filename": row.get("source"),
                "source_group": row.get("group"),
                "source_sha256": row.get("source_sha"),
                "output": output_relative,
                "copy_index": copy_index,
                "params": used,
                "rng_seed": rng_seed,
                "output_sha256": _sha256_bytes(output_bytes),
            })
            if not dry_run:
                staged_files.append((output_relative, output_bytes))

    augmented_counts: dict[str, dict[str, int]] = {
        "train": dict.fromkeys(CLASSES, 0),
        "val": dict.fromkeys(CLASSES, 0),
    }
    for record in records:
        augmented_counts["train"][cast(str, record["label"])] += 1
    effective_counts = {
        split: {
            label: base_counts[split][label] + augmented_counts[split][label]
            for label in CLASSES
        }
        for split in ("train", "val")
    }
    counts = {
        "base": base_counts,
        "augmented": augmented_counts,
        "effective_if_combined_with_base": effective_counts,
        "source_manifest_rows": len(rows),
        "augmented_records": len(records),
    }
    if not dry_run:
        resolved_output.mkdir(parents=True, exist_ok=False)
        for relative, output_bytes in staged_files:
            destination = resolved_output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"Augmented crop already exists: {destination}")
            destination.write_bytes(output_bytes)
    created = 0 if dry_run else len(records)
    val_hash_after = _combined_file_hash(val_entries)
    if val_hash_after != val_hash_before:
        raise RuntimeError("Val source crops changed during augmentation; refusing to continue")
    display_base = (base or DEFAULT_ROOT).resolve()
    payload: dict[str, Any] = {
        "schema_version": "r5_augmentation_manifest_v1",
        "mode": MODE,
        "split": "train_only",
        "train_only": True,
        "val_test_untouched": True,
        "experiment_name": resolved_output.name,
        "source_root": ds_io.display_path(source_root, display_base),
        "source_manifest_path": ds_io.display_path(resolved_manifest, display_base),
        "source_manifest_sha256": _sha256_file(resolved_manifest),
        "output_root": ds_io.display_path(resolved_output, display_base),
        "training_seed": training_seed,
        "rng_seed": rng_seed,
        "params": config,
        "val_files_checked": len(val_entries),
        "val_combined_sha256_before": val_hash_before,
        "val_combined_sha256_after": val_hash_after,
        "counts": counts,
        "created_copies": created,
        "planned_copies": len(records),
        "records": records,
    }
    manifest_path_out: str | None = None
    counts_path_out: str | None = None
    if not dry_run:
        manifest_destination = resolved_output / "augmentation_manifest.json"
        counts_destination = resolved_output / "augmentation_counts.json"
        _write_json(manifest_destination, payload)
        _write_json(counts_destination, counts)
        manifest_path_out = ds_io.display_path(manifest_destination, display_base)
        counts_path_out = ds_io.display_path(counts_destination, display_base)
    return {
        **payload,
        "dry_run": dry_run,
        "created": created,
        "manifest_path": manifest_path_out,
        "counts_path": counts_path_out,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Source crop_manifest.json (train/val rows only)")
    parser.add_argument(
        "--output-root",
        required=True,
        help=(
            "Fresh explicit Round5 experiment directory under .cache/dataset_work/temporary/ or results/ "
            "(never dataset/, .archive/, weights/)"
        ),
    )
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--params", help="Optional JSON file with r5_photosem_v1 parameter overrides")
    parser.add_argument("--experiment-name", help="Optional explicit name; must equal output root basename")
    parser.add_argument("--execute", action="store_true", help="Write outputs (default is dry-run)")
    args = parser.parse_args(argv)
    try:
        params = None
        if args.params:
            param_path = _resolve(args.params)
            if not param_path.is_file():
                raise FileNotFoundError(f"Missing params JSON: {param_path}")
            params = _read_json(param_path)
        result = apply_r5_photosem_augmentation(
            args.manifest,
            args.output_root,
            params=params,
            training_seed=args.training_seed,
            experiment_name=args.experiment_name,
            dry_run=not args.execute,
        )
        summary = {
            "dry_run": result["dry_run"],
            "experiment_name": result["experiment_name"],
            "mode": result["mode"],
            "rng_seed": result["rng_seed"],
            "planned_copies": result["planned_copies"],
            "created_copies": result["created_copies"],
            "counts": result["counts"],
            "val_files_checked": result["val_files_checked"],
            "val_combined_sha256_before": result["val_combined_sha256_before"],
            "val_combined_sha256_after": result["val_combined_sha256_after"],
            "manifest_path": result["manifest_path"],
            "counts_path": result["counts_path"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
