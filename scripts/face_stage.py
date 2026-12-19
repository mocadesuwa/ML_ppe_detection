"""Prepare and review a standalone single-class YOLO face dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack, cast

from scripts import ds_training_io as ds_io
from scripts.local_config import FACE_TRAIN_FIELDS, device_name, resolve_training_seed
from src.common import (
    IMAGE_SUFFIXES, config_path, local_caches, project_path, publish_path, run_directory, select_device,
    sha256, validate_run_name,
)
from src.common import load_yaml  # pyright: ignore[reportUnknownVariableType] (untyped YAML boundary)
from src.inference.goggles_geometry import detect_faces, eye_region_patch
if TYPE_CHECKING:
    from src.inference.goggles_types import FaceBox, Frame

SOURCE = "dataset/originals"
DATASET = "dataset/faces"
BASELINE = "weights/yolov8n-face.onnx"
SPLITS = ("train", "val")
EXPECTED_SPLIT_COUNTS = {"train": 210, "val": 45}
EXPECTED_TOTAL = 255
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
    output = ds_io.assert_writable_output(output, label="prepared face dataset")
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


def label_boxes_from_text(text: str, path: Path | str) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for line in text.splitlines():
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
        boxes.append((x, y, w, h))
    return boxes


def label_count(path: Path) -> int:
    return len(label_boxes_from_text(path.read_text(encoding="utf-8-sig"), path))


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


def is_new_layout_dataset(root: Path) -> bool:
    """Return True for the DS-REF-01 dataset/faces layout (even if metadata is missing)."""
    return root.name == "faces" and root.parent.name == "dataset"


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return cast(dict[str, object], value)


def _json_object(data: bytes, label: str) -> dict[str, object]:
    try:
        payload = json.loads(data.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Cannot parse {label}: {error}") from error
    return _mapping(payload, label)


def _verify_checksum_entry(
    files_table: Mapping[str, object], relative: str, digest: str, size: int
) -> None:
    entry = files_table.get(relative)
    if not isinstance(entry, dict):
        raise ValueError(f"Missing metadata checksum entry for {relative}")
    if entry.get("sha256") != digest or entry.get("bytes") != size:
        raise ValueError(f"Metadata checksum mismatch for {relative}")


def validate_new_layout(root: Path, source: Path) -> dict[str, object]:
    """Fail-closed validation of the frozen DS-REF-01 dataset/faces layout.

    This validates the active dataset and its checksums-bound review evidence
    without requiring dataset/faces/review.csv, a test split, old trees or
    path_map, and never writes any dataset file.
    """
    if not root.is_dir():
        raise ValueError(f"Missing DS-REF-01 faces dataset: {root}")
    if not is_new_layout_dataset(root):
        raise ValueError(f"Not a DS-REF-01 dataset/faces layout: {root}")
    dataset_root = root.parent
    metadata_dir = dataset_root / "metadata"
    originals_root = dataset_root / "originals"
    if source.resolve() != originals_root.resolve():
        raise ValueError(
            f"DS-REF-01 face dataset requires face_train.source={originals_root}, got {source}"
        )
    if not source.is_dir() or not (source / "images").is_dir():
        raise ValueError(f"Missing originals images directory: {source / 'images'}")
    for name in ("sources.csv", "licenses.json"):
        if not (source / name).is_file():
            raise ValueError(f"Missing originals evidence file: {source / name}")

    entries = sorted(path.name for path in root.iterdir())
    if entries != ["data.yaml", "images", "labels"]:
        raise ValueError(f"Unexpected dataset/faces entries: {entries}")
    for kind in ("images", "labels"):
        kind_dir = root / kind
        if not kind_dir.is_dir() or kind_dir.is_symlink():
            raise ValueError(f"Missing dataset/faces/{kind} directory")
        splits = sorted(path.name for path in kind_dir.iterdir())
        if "test" in splits:
            raise ValueError(f"DS-REF-01 faces dataset has no test split; do not create {kind}/test")
        if splits != ["train", "val"] or any(
            not (kind_dir / split).is_dir() or (kind_dir / split).is_symlink() for split in splits
        ):
            raise ValueError(f"Unexpected dataset/faces/{kind} split directories: {splits}")

    image_paths: dict[str, list[Path]] = {}
    label_paths: dict[str, list[Path]] = {}
    for split in SPLITS:
        image_paths[split] = images(root / "images" / split)
        label_dir = root / "labels" / split
        labels = sorted(path for path in label_dir.iterdir() if path.is_file())
        if len(labels) != EXPECTED_SPLIT_COUNTS[split]:
            raise ValueError(
                f"Expected {EXPECTED_SPLIT_COUNTS[split]} {split} labels, found {len(labels)}"
            )
        if any(path.suffix.lower() != ".txt" for path in labels):
            raise ValueError(f"Unexpected non-label file in {label_dir}")
        if len({path.stem.casefold() for path in labels}) != len(labels):
            raise ValueError(f"Duplicate label stems in {label_dir}")
        label_paths[split] = labels
        if len(image_paths[split]) != EXPECTED_SPLIT_COUNTS[split]:
            raise ValueError(
                f"Expected {EXPECTED_SPLIT_COUNTS[split]} {split} images, "
                f"found {len(image_paths[split])}"
            )

    image_names = [path.name for split in SPLITS for path in image_paths[split]]
    image_stems = [path.stem.casefold() for split in SPLITS for path in image_paths[split]]
    if len(set(image_names)) != EXPECTED_TOTAL or len(set(image_stems)) != EXPECTED_TOTAL:
        raise ValueError("Duplicate/cross-split image filename or stem in dataset/faces")
    for split in SPLITS:
        image_stems_for_split = {path.stem for path in image_paths[split]}
        label_stems_for_split = {path.stem for path in label_paths[split]}
        if image_stems_for_split != label_stems_for_split:
            raise ValueError(f"{split} images and labels do not correspond")

    actual_hashes: dict[str, tuple[int, str]] = {}
    image_hashes: dict[str, tuple[str, str]] = {}
    for split in SPLITS:
        for path in image_paths[split]:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            actual_hashes[f"faces/images/{split}/{path.name}"] = (len(data), digest)
            if digest in image_hashes:
                other = image_hashes[digest]
                raise ValueError(
                    f"Duplicate/cross-split image content: {split}/{path.name} and {other[0]}/{other[1]}"
                )
            image_hashes[digest] = (split, path.name)
        for path in label_paths[split]:
            data = path.read_bytes()
            actual_hashes[f"faces/labels/{split}/{path.name}"] = (
                len(data), hashlib.sha256(data).hexdigest()
            )
    data_yaml_path = root / "data.yaml"
    data_bytes = data_yaml_path.read_bytes()
    data_sha = hashlib.sha256(data_bytes).hexdigest()
    actual_hashes["faces/data.yaml"] = (len(data_bytes), data_sha)

    recipe = _mapping(load_yaml(data_yaml_path), "dataset/faces/data.yaml")
    if set(recipe) != {"path", "train", "val", "names"}:
        raise ValueError(
            "dataset/faces/data.yaml must contain only relative path, train, val and 0:face names"
        )
    raw_path_value = recipe.get("path")
    if not isinstance(raw_path_value, str) or not raw_path_value.strip():
        raise ValueError("dataset/faces/data.yaml path must be a non-empty relative path")
    normalized_path = raw_path_value.replace("\\", "/")
    if (
        Path(raw_path_value).is_absolute()
        or normalized_path.startswith("/")
        or ".." in normalized_path.split("/")
        or config_path(raw_path_value, "path", root) != root.resolve()
    ):
        raise ValueError("dataset/faces/data.yaml path must stay relative to dataset/faces")
    for key, expected in (("train", "images/train"), ("val", "images/val")):
        value = recipe.get(key)
        if value != expected:
            raise ValueError(f"dataset/faces/data.yaml {key} must be {expected!r}")
        if config_path(value, key, root) != (root / expected).resolve():
            raise ValueError(f"dataset/faces/data.yaml {key} escapes dataset/faces")
    if recipe.get("names") != {0: "face"}:
        raise ValueError("dataset/faces/data.yaml must declare only class 0: face")

    metadata_rel_paths = {
        "metadata/versions.json": metadata_dir / "versions.json",
        "metadata/faces_labels_manifest.json": metadata_dir / "faces_labels_manifest.json",
        "metadata/faces_mapping.jsonl": metadata_dir / "faces_mapping.jsonl",
        "metadata/derived_relations.json": metadata_dir / "derived_relations.json",
        "metadata/checksums.json": metadata_dir / "checksums.json",
    }
    metadata_bytes: dict[str, bytes] = {}
    for relative, path in metadata_rel_paths.items():
        if not path.is_file():
            raise ValueError(f"Missing DS-REF-01 metadata file: {path}")
        metadata_bytes[relative] = path.read_bytes()

    checksums = _json_object(metadata_bytes["metadata/checksums.json"], "metadata/checksums.json")
    files_table = _mapping(checksums.get("files"), "metadata/checksums.json files")
    faces_keys = {key for key in files_table if isinstance(key, str) and key.startswith("faces/")}
    expected_faces_keys = set(actual_hashes)
    if faces_keys != expected_faces_keys:
        missing = sorted(expected_faces_keys - faces_keys)
        extra = sorted(faces_keys - expected_faces_keys)
        raise ValueError(
            f"faces checksums binding mismatch: missing={missing[:3]} extra={extra[:3]}"
        )
    for relative, (size, digest) in actual_hashes.items():
        _verify_checksum_entry(files_table, relative, digest, size)
    for relative in (
        "metadata/versions.json", "metadata/faces_labels_manifest.json",
        "metadata/faces_mapping.jsonl", "metadata/derived_relations.json",
    ):
        data = metadata_bytes[relative]
        _verify_checksum_entry(
            files_table, relative, hashlib.sha256(data).hexdigest(), len(data)
        )

    versions = _json_object(metadata_bytes["metadata/versions.json"], "metadata/versions.json")
    active_versions = _mapping(versions.get("active_versions"), "versions.active_versions")
    face_version = _mapping(active_versions.get("face_detect_v1"), "versions face_detect_v1")
    logical_counts = _mapping(face_version.get("logical_counts"), "face_detect_v1.logical_counts")
    if (
        face_version.get("version_id") != "face_detect_v1"
        or face_version.get("kind") != "face_detection_dataset"
        or face_version.get("status") != "frozen_source_online_in_faces"
    ):
        raise ValueError("versions.json face_detect_v1 identity mismatch")
    if (
        logical_counts.get("images") != EXPECTED_TOTAL
        or logical_counts.get("labels") != EXPECTED_TOTAL
        or logical_counts.get("train") != EXPECTED_SPLIT_COUNTS["train"]
        or logical_counts.get("val") != EXPECTED_SPLIT_COUNTS["val"]
        or logical_counts.get("test") is not None
        or logical_counts.get("class_order") != {"0": "face"}
    ):
        raise ValueError(f"versions.json faces counts/class mismatch: {logical_counts}")
    targets = _mapping(face_version.get("targets"), "face_detect_v1.targets")
    if (
        targets.get("images") != "dataset/faces/images/{train,val}/"
        or targets.get("labels") != "dataset/faces/labels/{train,val}/"
        or targets.get("data_yaml") != "dataset/faces/data.yaml"
    ):
        raise ValueError("versions.json faces targets mismatch")

    manifest = _json_object(
        metadata_bytes["metadata/faces_labels_manifest.json"], "metadata/faces_labels_manifest.json"
    )
    if (
        manifest.get("schema") != "dataset_faces_labels_manifest_v2"
        or manifest.get("target_dataset") != "dataset/faces"
        or manifest.get("labels_are_real_face_boxes") is not True
        or manifest.get("labels_are_not_goggles_markers") is not True
        or manifest.get("class_order") != [{"id": 0, "name": "face"}]
    ):
        raise ValueError("faces_labels_manifest.json identity/label semantics mismatch")
    summary = _mapping(manifest.get("summary"), "faces_labels_manifest.summary")
    expected_summary: dict[str, object] = {
        "total_labels": EXPECTED_TOTAL,
        "by_split": {"train": 210, "val": 45},
        "by_class_id": {"0": 255},
        "by_class_name": {"face": 255},
        "nonempty_labels": 255,
        "boxes_per_file": {"1": 255},
        "boxes_total": 255,
        "review_status": {"approved": 255},
        "no_test_split": True,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            raise ValueError(f"faces_labels_manifest.json summary.{key} mismatch: {summary.get(key)!r}")
    integrity = _mapping(manifest.get("integrity"), "faces_labels_manifest.integrity")
    if (
        integrity.get("source_label_files_exist") != EXPECTED_TOTAL
        or integrity.get("source_label_sha_recomputed_matched") != EXPECTED_TOTAL
        or integrity.get("source_labels_one_line_class0_face") != EXPECTED_TOTAL
        or integrity.get("source_label_boxes_valid_normalized_xywh") != EXPECTED_TOTAL
        or integrity.get("full_image_marker_labels") != 0
    ):
        raise ValueError("faces_labels_manifest.json integrity review evidence mismatch")

    source_evidence = _mapping(
        manifest.get("source_manifest_and_evidence"), "faces_labels_manifest.source_manifest_and_evidence"
    )
    review_evidence = _mapping(
        source_evidence.get("review_csv"), "faces_labels_manifest.review_csv evidence"
    )
    review_path = review_evidence.get("path")
    review_bytes = review_evidence.get("bytes")
    review_sha = review_evidence.get("sha256")
    if (
        not isinstance(review_path, str) or not review_path.strip()
        or review_evidence.get("exists") is not True
        or type(review_bytes) is not int or review_bytes <= 0
        or not _is_sha256(review_sha)
    ):
        raise ValueError("faces_labels_manifest.json has incomplete source review.csv evidence")
    source_data_yaml = _mapping(source_evidence.get("data_yaml"), "faces_labels_manifest.data_yaml evidence")
    source_data_sha = source_data_yaml.get("sha256")
    if (
        not isinstance(source_data_yaml.get("path"), str) or not str(source_data_yaml["path"]).strip()
        or not _is_sha256(source_data_sha)
        or type(source_data_yaml.get("bytes")) is not int
    ):
        raise ValueError("faces_labels_manifest.json has incomplete source data.yaml evidence")
    manifest_data_yaml = _mapping(manifest.get("data_yaml"), "faces_labels_manifest.data_yaml")
    if (
        manifest_data_yaml.get("target_path") != "dataset/faces/data.yaml"
        or manifest_data_yaml.get("target_sha256_expected") != data_sha
        or manifest_data_yaml.get("target_bytes") != len(data_bytes)
        or manifest_data_yaml.get("relative_path_only") is not True
        or manifest_data_yaml.get("test_partition") is not None
        or manifest_data_yaml.get("no_empty_test_directory") is not True
    ):
        raise ValueError("faces_labels_manifest.json data.yaml binding mismatch")

    records_value = manifest.get("records")
    if not isinstance(records_value, list) or len(records_value) != EXPECTED_TOTAL:
        raise ValueError(
            f"faces_labels_manifest.json must contain {EXPECTED_TOTAL} reviewed records"
        )
    records: dict[str, dict[str, object]] = {}
    box_by_uid: dict[str, list[float]] = {}
    label_content_by_uid: dict[str, str] = {}
    split_seen = {"train": 0, "val": 0}
    boxes_total = 0
    approved_records = 0
    for raw_record in records_value:
        record = _mapping(raw_record, "faces_labels_manifest record")
        uid = record.get("uid")
        if not isinstance(uid, str) or not uid.strip() or uid in records:
            raise ValueError(f"Invalid/duplicate faces label record uid: {uid!r}")
        split = record.get("split")
        if split not in SPLITS:
            raise ValueError(f"Invalid split for face record {uid}: {split!r}")
        split_seen[split] += 1
        image_name = record.get("image_filename")
        label_name = record.get("label_filename")
        if (
            not isinstance(image_name, str) or Path(image_name).name != image_name
            or not isinstance(label_name, str) or Path(label_name).name != label_name
            or label_name != f"{Path(image_name).stem}.txt"
        ):
            raise ValueError(f"Invalid image/label filename pairing for face record {uid}")
        image_rel = f"faces/images/{split}/{image_name}"
        label_rel = f"faces/labels/{split}/{label_name}"
        if image_rel not in actual_hashes or label_rel not in actual_hashes:
            raise ValueError(f"Face record {uid} references missing image/label file")
        if record.get("target_label_path") != f"dataset/{label_rel}":
            raise ValueError(f"Face record {uid} target_label_path mismatch")
        if record.get("class_id") != 0 or record.get("class_name") != "face":
            raise ValueError(f"Face record {uid} must be class 0:face")
        if record.get("review_status") != "approved":
            raise ValueError(f"Face record {uid} review evidence is not approved")
        approved_records += 1
        label_size, label_sha = actual_hashes[label_rel]
        image_size, image_sha = actual_hashes[image_rel]
        if (
            record.get("target_sha256_expected") != label_sha
            or record.get("source_sha256") != label_sha
            or record.get("source_label_bytes") != label_size
        ):
            raise ValueError(f"Face record {uid} label hash/bytes mismatch")
        label_text = (root / "labels" / split / label_name).read_bytes().decode("utf-8")
        if record.get("label_content") != label_text:
            raise ValueError(f"Face record {uid} label content mismatch")
        boxes = label_boxes_from_text(label_text, root / "labels" / split / label_name)
        if len(boxes) != 1:
            raise ValueError(f"Face record {uid} must contain exactly one real face box")
        boxes_total += len(boxes)
        expected_box = record.get("box_normalized_xywh")
        if (
            not isinstance(expected_box, list) or len(expected_box) != 4
            or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in expected_box)
        ):
            raise ValueError(f"Face record {uid} box metadata invalid")
        if any(abs(a - float(b)) > 1e-6 for a, b in zip(boxes[0], expected_box, strict=True)):
            raise ValueError(f"Face record {uid} label box differs from reviewed metadata")
        box_by_uid[uid] = [float(value) for value in expected_box]
        label_content_by_uid[uid] = label_text
        original = _mapping(record.get("original"), f"face record {uid} original")
        canonical_path = original.get("canonical_path")
        if original.get("sha256") != image_sha or not isinstance(canonical_path, str):
            raise ValueError(f"Face record {uid} original hash mismatch")
        canonical_parts = canonical_path.replace("\\", "/").split("/")
        expected_canonical_name = f"{image_sha}{Path(image_name).suffix.lower()}"
        if (
            len(canonical_parts) < 3
            or canonical_parts[-3] != "originals"
            or canonical_parts[-2] != "images"
            or canonical_parts[-1] != expected_canonical_name
        ):
            raise ValueError(f"Face record {uid} canonical original path invalid: {canonical_path}")
        original_path = source / "images" / expected_canonical_name
        if not original_path.is_file() or original_path.stat().st_size != image_size:
            raise ValueError(f"Face record {uid} canonical original missing/size mismatch")
        face_image_path = root / "images" / split / image_name
        try:
            samefile = face_image_path.samefile(original_path)
        except OSError as error:
            raise ValueError(f"Face record {uid} cannot verify originals hardlink: {error}") from error
        if not samefile:
            raise ValueError(f"Face record {uid} image is not linked to canonical original")
        records[uid] = record
    if (
        split_seen != EXPECTED_SPLIT_COUNTS
        or boxes_total != EXPECTED_TOTAL
        or approved_records != EXPECTED_TOTAL
    ):
        raise ValueError(
            f"Faces review split/box/approval mismatch: splits={split_seen} "
            f"boxes={boxes_total} approved={approved_records}"
        )

    mapping_text = metadata_bytes["metadata/faces_mapping.jsonl"].decode("utf-8-sig")
    mapping_lines = [line for line in mapping_text.splitlines() if line.strip()]
    if len(mapping_lines) != EXPECTED_TOTAL:
        raise ValueError(f"faces_mapping.jsonl must contain {EXPECTED_TOTAL} records")
    mapping_by_uid: dict[str, dict[str, object]] = {}
    for line in mapping_lines:
        item = _mapping(json.loads(line), "faces_mapping.jsonl record")
        uid = item.get("uid")
        if not isinstance(uid, str) or not uid.strip() or uid in mapping_by_uid:
            raise ValueError(f"Invalid/duplicate faces_mapping uid: {uid!r}")
        mapping_by_uid[uid] = item
    if set(mapping_by_uid) != set(records):
        raise ValueError("faces_mapping.jsonl uid set differs from faces_labels_manifest.json")
    for uid, record in records.items():
        item = mapping_by_uid[uid]
        split = record["split"]
        image_name = record["image_filename"]
        label_name = record["label_filename"]
        image_rel = f"faces/images/{split}/{image_name}"
        label_rel = f"faces/labels/{split}/{label_name}"
        image_sha = actual_hashes[image_rel][1]
        label_sha = actual_hashes[label_rel][1]
        if (
            item.get("schema") != "faces_mapping_v2"
            or item.get("split") != split
            or item.get("filename") != image_name
            or item.get("label_filename") != label_name
        ):
            raise ValueError(f"faces_mapping record {uid} identity mismatch")
        original = _mapping(record["original"], f"face record {uid} original")
        mapping_original = _mapping(item.get("original"), f"faces_mapping {uid} original")
        if (
            mapping_original.get("sha256") != image_sha
            or mapping_original.get("bytes") != actual_hashes[image_rel][0]
            or mapping_original.get("canonical_path") != original.get("canonical_path")
        ):
            raise ValueError(f"faces_mapping record {uid} original binding mismatch")
        source_info = _mapping(item.get("face_detect_source"), f"faces_mapping {uid} face_detect_source")
        if (
            source_info.get("review_status") != "approved"
            or source_info.get("review_csv_path") != review_path
            or source_info.get("image_sha256") != image_sha
            or source_info.get("label_sha256") != label_sha
            or source_info.get("label_content") != label_content_by_uid[uid]
            or source_info.get("data_yaml_sha256") != source_data_sha
        ):
            raise ValueError(f"faces_mapping record {uid} review/source hash binding mismatch")
        faces_info = _mapping(item.get("faces"), f"faces_mapping {uid} faces")
        if (
            faces_info.get("target_image_path") != f"dataset/{image_rel}"
            or faces_info.get("target_image_sha256_expected") != image_sha
            or faces_info.get("target_label_path") != f"dataset/{label_rel}"
            or faces_info.get("target_label_sha256_expected") != label_sha
            or faces_info.get("image_action") != "hardlink_canonical_original"
            or faces_info.get("image_link_source_target_path") != original.get("canonical_path")
            or faces_info.get("image_samefile_with_original_expected") is not True
            or faces_info.get("label_action") != "copy_bytes_verify_sha256"
            or faces_info.get("label_class_id") != 0
            or faces_info.get("label_class_name") != "face"
            or faces_info.get("label_kind") != "real_face_box_class0"
        ):
            raise ValueError(f"faces_mapping record {uid} target binding mismatch")
        face_label = _mapping(item.get("face_label"), f"faces_mapping {uid} face_label")
        mapped_box = face_label.get("box_normalized_xywh")
        if (
            face_label.get("class_id") != 0
            or face_label.get("class_name") != "face"
            or face_label.get("is_real_face_box") is not True
            or face_label.get("is_whole_image_marker") is not False
            or not isinstance(mapped_box, list) or len(mapped_box) != 4
            or any(abs(float(a) - b) > 1e-6 for a, b in zip(mapped_box, box_by_uid[uid], strict=True))
        ):
            raise ValueError(f"faces_mapping record {uid} real face box semantics mismatch")

    derived = _json_object(metadata_bytes["metadata/derived_relations.json"], "metadata/derived_relations.json")
    evidence_files = _mapping(derived.get("evidence_files_sha256"), "derived_relations.evidence_files_sha256")
    review_binding = _mapping(evidence_files.get(review_path), "derived_relations review.csv evidence")
    if (
        review_binding.get("sha256") != review_sha
        or review_binding.get("bytes") != review_bytes
        or review_binding.get("exists") is not True
    ):
        raise ValueError("derived_relations.json review.csv binding mismatch")
    view_relation = _mapping(derived.get("faces_view_relation"), "derived_relations.faces_view_relation")
    if (
        view_relation.get("images") != EXPECTED_TOTAL
        or view_relation.get("labels") != EXPECTED_TOTAL
        or view_relation.get("splits") != {"train": 210, "val": 45, "test": 0}
        or view_relation.get("no_test_partition") is not True
        or view_relation.get("no_empty_test_directory") is not True
        or view_relation.get("class_order") != [{"id": 0, "name": "face"}]
        or view_relation.get("data_yaml_target_sha256") != data_sha
    ):
        raise ValueError("derived_relations.json faces_view_relation mismatch")

    return {
        "layout": "ds_ref_01_faces",
        "images": EXPECTED_TOTAL,
        "labels": EXPECTED_TOTAL,
        "train": EXPECTED_SPLIT_COUNTS["train"],
        "val": EXPECTED_SPLIT_COUNTS["val"],
        "boxes": boxes_total,
        "review_approved": approved_records,
        "data_yaml_sha256": data_sha,
        "source": str(source),
    }


def _legacy_write_recipe(root: Path, source: Path, *, save: bool) -> Path:
    import yaml

    recipe = root / "data.yaml"
    target = ds_io.assert_writable_output(recipe, label="legacy face data.yaml") if save else recipe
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
    content = {"path": root.as_posix(), "train": "images/train", "val": "images/val", "names": {0: "face"}}
    if save:
        target.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return recipe


def write_recipe(root: Path, source: Path, *, save: bool = True) -> Path:
    if is_new_layout_dataset(root):
        validate_new_layout(root, source)
        return root / "data.yaml"
    return _legacy_write_recipe(root, source, save=save)


def verify(weights: Path, image: Path) -> dict[str, object]:
    import cv2

    frame = decode(image)
    boxes, raw = detect_faces(frame, cv2.dnn.readNetFromONNX(str(weights)))
    return {"output_shape": raw.shape, "face_boxes": boxes,
            "nonempty_crops": sum(bool(eye_region_patch(frame, box).size) for box in boxes)}


FACE_TRAIN_DEFAULTS: dict[str, object] = {
    "model": "yolov8n.pt",
    "data": f"{DATASET}/data.yaml",
    "imgsz": 640,
    "batch": 4,
    "device": 0,
    "workers": 0,
    "epochs": 20,
    "smoke_epochs": 2,
    "project": "results/face_detection",
    "name": None,
}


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
    name = plan.get("name")
    if name is None:
        raise ValueError("Specify --name or set a fixed face_train.name in configs/local.yaml")
    if name == "auto":
        raise ValueError(
            "Automatic face numbering is disabled; pass --name <experiment> "
            "or set face_train.name to a fixed name (for example face_formal_v1)"
        )
    validate_run_name(name)
    target = project / name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new face experiment name: {target}")
    device = device_name(plan["device"])
    write_recipe(data.parent, source, save=False)
    record: dict[str, object] = {
        "stage": "face", "seed": seed, "data": str(data), "source": str(source), "model": model,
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
    prepare = commands.add_parser(
        "prepare",
        help="Legacy-only: prelabel an explicit historical old-layout source into a new writable directory",
        description=(
            "Legacy explicit reproduction only. DS-REF-01 dataset/faces is frozen and already reviewed; "
            "prepare cannot write inside the formal dataset/ tree and never overwrites an existing directory."
        ),
    )
    check = commands.add_parser(
        "check",
        help="Validate current DS-REF-01 dataset/faces (read-only) or an explicit historical old-layout dataset",
        description=(
            "Default validation targets DS-REF-01 dataset/faces + dataset/originals and verifies metadata "
            "review/hash evidence without writing frozen files. Explicit legacy --dataset paths keep the "
            "historical review.csv/split checks and can write only to non-protected directories."
        ),
    )
    for command in (prepare, check):
        command.add_argument(
            "--source",
            default=SOURCE,
            help=(
                "Source directory (default: dataset/originals, the DS-REF-01 originals library for check). "
                "Legacy explicit prepare/check reproduction must pass an old-layout source containing "
                "images/{train,val,test}."
            ),
        )
        command.add_argument(
            "--dataset",
            default=DATASET,
            help=(
                "Face dataset directory (default: dataset/faces, the frozen DS-REF-01 layout; check is "
                "read-only). Explicit legacy --dataset paths use historical review.csv/split semantics "
                "for reproduction only; formal dataset/ paths are protected from writes."
            ),
        )
    prepare.add_argument(
        "--prelabel-model",
        default=BASELINE,
        help=(
            "Legacy-only ONNX face prelabel weights used by prepare (default: weights/yolov8n-face.onnx). "
            "Never used to recreate or overwrite the frozen DS-REF-01 dataset/faces."
        ),
    )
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
