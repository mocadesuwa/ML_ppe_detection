"""DS-REF-01 training/evaluation I/O guards and read-only new-layout loader.

The formal ``dataset/`` tree is read-only for training, experiment, conversion
and report scripts.  This module centralizes:

* project-relative new-layout resolution (delegating to ``src.dataset_layout``
  so there is one path resolver, not a second path map);
* write guards that reject ``dataset/`` (including old ``dataset/interim`` /
  ``dataset/processed`` trees), ``weights/``, ``.archive/`` and other source
  directories, and keep temporary repository outputs under
  ``.cache/dataset_work/``;
* parsing of ``dataset/goggles/manifest.csv`` and its companion metadata for
  course1000 train/val and evaluation rows.

Legacy ``manifest.json``/path-map reading stays in the explicit historical
convert/audit paths; formal loaders call :func:`load_course1000_identity` and
never fall back to old trees.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from src import dataset_layout as layout

REPO_ROOT = Path(layout.ROOT).resolve()
DATASET_REL = "dataset"
GOGGLES_REL = "dataset/goggles"
FACES_REL = "dataset/faces"
ORIGINALS_REL = "dataset/originals"
METADATA_REL = "dataset/metadata"
GOGGLES_MANIFEST_REL = f"{GOGGLES_REL}/manifest.csv"
GOGGLES_GROUPS_REL = f"{GOGGLES_REL}/groups.json"
FACES_DATA_YAML_REL = f"{FACES_REL}/data.yaml"
ORIGINALS_SOURCES_REL = f"{ORIGINALS_REL}/sources.csv"
VERSIONS_REL = f"{METADATA_REL}/versions.json"
RESULTS_REL = "results"
TEMP_WORK_REL = ".cache/dataset_work"
TEMP_CROPS_REL = f"{TEMP_WORK_REL}/temporary/course1000_eye_crops"
EXPECTED_ACTIVE_VERSION_KEY = "course1000"

# Directories that are never valid write outputs for active scripts.
PROTECTED_OUTPUT_RELS = (
    "dataset",
    "weights",
    ".archive",
    ".git",
    "src",
    "scripts",
    "configs",
    "docs",
    "tests",
    "web",
    "server",
)
ALLOWED_REPO_OUTPUT_ROOTS = ("results", ".cache")
LAYOUT_ERROR = layout.DatasetLayoutError


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path, base: Path | None = None) -> str:
    root = (base or REPO_ROOT).resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except (OSError, ValueError):
        return resolved.as_posix()


def assert_writable_output(path: str | Path, *, base: str | Path | None = None, label: str = "output") -> Path:
    """Resolve and validate a writable output path without creating it.

    The formal dataset tree (old and new), weights, archive, source and docs
    directories are rejected.  Repository-local outputs must be under
    ``results/`` or ``.cache/dataset_work/``.  Explicit paths outside the
    project root (for example isolated test/CI temporary roots) are allowed.
    """
    root = Path(base).resolve() if base is not None else REPO_ROOT.resolve()
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    for check_root in {root, REPO_ROOT.resolve()}:
        for relative in PROTECTED_OUTPUT_RELS:
            protected = (check_root / relative).resolve()
            if resolved == protected or protected in resolved.parents:
                raise ValueError(f"{label} must not write inside protected directory {relative!r}: {resolved}")
    try:
        repo_relative = resolved.relative_to(REPO_ROOT.resolve())
    except (OSError, ValueError):
        return resolved
    parts = repo_relative.parts
    if not parts or parts[0] not in ALLOWED_REPO_OUTPUT_ROOTS:
        raise ValueError(
            f"{label} inside the repository must be under results/ or .cache/dataset_work/: {resolved}"
        )
    if parts[0] == ".cache":
        work = (REPO_ROOT / TEMP_WORK_REL).resolve()
        if resolved != work and work not in resolved.parents:
            raise ValueError(f"{label} under .cache/ must stay inside {TEMP_WORK_REL}/: {resolved}")
    return resolved


def _active_course1000_version(versions: dict[str, Any]) -> str:
    active = versions.get("active")
    if isinstance(active, dict) and isinstance(active.get(EXPECTED_ACTIVE_VERSION_KEY), str):
        value = active[EXPECTED_ACTIVE_VERSION_KEY].strip()
        if value:
            return value
    for key in ("active_course1000", "course1000_active"):
        value = versions.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    active_versions = versions.get("active_versions")
    if isinstance(active_versions, dict):
        entry = active_versions.get("course1000_v1_20261219")
        if isinstance(entry, dict):
            return str(entry.get("version_id") or "course1000_v1_20261219")
        for version_id, item in active_versions.items():
            if isinstance(item, dict) and item.get("kind") == "active_classification_dataset":
                return str(item.get("version_id") or version_id)
    raise ValueError(
        "dataset/metadata/versions.json must declare active.course1000 or "
        "active_versions course1000 (for example "
        '{"active": {"course1000": "course1000_v1_20261219"}})'
    )


def _select(row: dict[str, str], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _load_groups(payload: Any) -> dict[str, str]:
    """Map sample uid/key -> group name for common groups.json shapes."""
    lookup: dict[str, str] = {}
    entries: list[Any] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("groups"), list):
            entries = cast(list[Any], payload["groups"])
        else:
            for group_name, members in payload.items():
                if isinstance(members, list):
                    for member in members:
                        if isinstance(member, str) and member.strip():
                            lookup[member.strip()] = str(group_name)
    elif isinstance(payload, list):
        entries = payload
    for item in entries:
        if not isinstance(item, dict):
            continue
        item_map = cast(dict[str, Any], item)
        group_name = _select(
            {key: str(value) for key, value in item_map.items() if isinstance(value, (str, int))},
            ("group", "group_key", "id", "name"),
        )
        if not group_name:
            continue
        members = item_map.get("members") or item_map.get("uids") or item_map.get("samples") or []
        if isinstance(members, list):
            for member in members:
                if isinstance(member, str) and member.strip():
                    lookup[member.strip()] = group_name
                elif isinstance(member, dict):
                    member_map = cast(dict[str, Any], member)
                    uid = member_map.get("uid") or member_map.get("key") or member_map.get("id")
                    if isinstance(uid, (str, int)) and str(uid).strip():
                        lookup[str(uid).strip()] = group_name
    return lookup


def _resolve_row_image(
    base: Path,
    *,
    raw_path: str,
    split: str,
    label: str,
    expected_sha: str,
    uid: str,
) -> Path:
    goggles_root = (base / GOGGLES_REL).resolve()
    candidates: list[str] = []
    if raw_path:
        normalized = raw_path.replace("\\", "/").lstrip("./")
        candidates.append(normalized)
        if not normalized.startswith(f"{DATASET_REL}/"):
            candidates.append(f"{GOGGLES_REL}/{normalized}")
            candidates.append(f"{GOGGLES_REL}/{split}/{label}/{normalized}")
    for candidate in candidates:
        try:
            resolved = layout.resolve_new_data_path(
                candidate, root=base, verify_sha256=expected_sha, expect="file"
            )
        except (layout.DatasetLayoutError, OSError):
            continue
        try:
            resolved.relative_to(goggles_root)
        except ValueError:
            raise ValueError(
                f"Goggles manifest image must stay inside {GOGGLES_REL}/: {candidate!r}"
            )
        return resolved
    # Contract fallback: locate the unique class-directory image by uid/stem.
    class_dir = (goggles_root / split / label).resolve()
    if uid and class_dir.is_dir():
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and (path.name in (uid, raw_path) or path.stem == uid):
                if sha256_file(path) != expected_sha:
                    raise ValueError(f"Goggles image SHA-256 mismatch: {path}")
                return path
    raise FileNotFoundError(
        f"Cannot resolve goggles image for uid={uid!r} split={split!r} label={label!r} "
        f"path={raw_path!r} inside {GOGGLES_REL}/; check manifest.csv image column and "
        "DS-REF-01 layout"
    )


def load_course1000_identity(
    base: str | Path | None = None,
    *,
    verify_image_hashes: bool = True,
    allow_missing_test_images: bool = False,
) -> dict[str, Any]:
    """Load the active DS-REF-01 course1000 goggles/faces identity (read-only).

    Raises a clear error when the new structure is incomplete; it never falls
    back to ``dataset/processed``, ``dataset/interim`` or ``path_map.v1.json``.
    """
    root = Path(base).resolve() if base is not None else REPO_ROOT.resolve()
    versions = layout.load_versions(root)
    data_version = _active_course1000_version(versions)
    manifest_path = layout.resolve_new_data_path(
        GOGGLES_MANIFEST_REL, root=root, expect="file"
    )
    groups_path = layout.resolve_new_data_path(
        GOGGLES_GROUPS_REL, root=root, expect="file"
    )
    faces_yaml_path = layout.resolve_new_data_path(
        FACES_DATA_YAML_REL, root=root, expect="file"
    )
    sources_path = layout.resolve_new_data_path(
        ORIGINALS_SOURCES_REL, root=root, expect="file"
    )
    versions_path = layout.resolve_new_data_path(
        VERSIONS_REL, root=root, expect="file"
    )
    try:
        groups_payload = json.loads(groups_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot parse goggles groups metadata {groups_path}: {error}") from error
    group_lookup = _load_groups(groups_payload)

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        required = {"split", "label"}
        missing = sorted(required - headers)
        if missing:
            raise ValueError(f"Goggles manifest.csv missing required columns {missing}: {manifest_path}")
        sha_columns = ("display_sha256_expected", "display_sha256", "sha256", "image_sha256")
        if not any(column in headers for column in sha_columns):
            raise ValueError(
                f"Goggles manifest.csv missing a SHA-256 column (one of {sha_columns}): {manifest_path}"
            )
        raw_rows = list(reader)

    rows: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    seen_paths: set[str] = set()
    for index, raw in enumerate(raw_rows):
        row = {str(key): (value if isinstance(value, str) else "") for key, value in raw.items() if key is not None}
        uid = _select(row, ("uid", "sample_id", "id")) or _select(row, ("key",))
        key = _select(row, ("key", "uid", "sample_id"))
        if not uid:
            raise ValueError(f"Goggles manifest row {index} missing uid")
        if uid in seen_uids:
            raise ValueError(f"Duplicate goggles uid in manifest: {uid}")
        seen_uids.add(uid)
        split = _select(row, ("split",)).lower()
        label = _select(row, ("label",)).lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Goggles manifest row {uid} has invalid split {split!r}")
        if label not in {"wearing", "not_wearing"}:
            raise ValueError(f"Goggles manifest row {uid} has invalid label {label!r}")
        image_sha = _select(
            row,
            ("display_sha256_expected", "display_sha256", "sha256", "source_sha256", "image_sha256", "original_sha256"),
        ).lower()
        if len(image_sha) != 64 or any(ch not in "0123456789abcdef" for ch in image_sha):
            raise ValueError(f"Goggles manifest row {uid} has invalid sha256 {image_sha!r}")
        raw_path = _select(
            row,
            ("display_path", "image", "relative_path", "path", "file", "filename", "original_canonical_path"),
        )
        if split == "test" and allow_missing_test_images and not raw_path:
            image_path = root / GOGGLES_REL / split / label / "missing-test-manifest-only"
        else:
            if not verify_image_hashes:
                # Resolve path existence without re-hashing every file.
                resolved_candidates = []
                if raw_path:
                    normalized = raw_path.replace("\\", "/").lstrip("./")
                    for candidate in (
                        normalized,
                        normalized if normalized.startswith(f"{DATASET_REL}/") else f"{GOGGLES_REL}/{normalized}",
                        normalized if normalized.startswith(f"{DATASET_REL}/") else f"{GOGGLES_REL}/{split}/{label}/{normalized}",
                    ):
                        try:
                            resolved_candidates.append(layout.resolve_new_data_path(candidate, root=root, expect="file"))
                        except layout.DatasetLayoutError:
                            continue
                if not resolved_candidates:
                    raise FileNotFoundError(f"Cannot resolve goggles image for {uid!r}")
                image_path = resolved_candidates[-1]
            else:
                image_path = _resolve_row_image(
                    root,
                    raw_path=raw_path,
                    split=split,
                    label=label,
                    expected_sha=image_sha,
                    uid=uid,
                )
        relative_image = display_path(image_path, root)
        if relative_image in seen_paths:
            raise ValueError(f"Duplicate goggles image path in manifest: {relative_image}")
        seen_paths.add(relative_image)
        group_name = _select(row, ("group_key", "group", "source_group", "group_id"))
        if not group_name:
            group_name = group_lookup.get(uid) or group_lookup.get(key) or uid
        rows.append({
            "uid": uid,
            "key": key or uid,
            "split": split,
            "label": label,
            "class_ids": [0 if label == "wearing" else 1],
            "group": group_name,
            "group_key": group_name,
            "sha256": image_sha,
            "source_sha": image_sha,
            "source_sha256": image_sha,
            "filename": image_path.name,
            "source": image_path.name,
            "path": relative_image,
            "image_path": image_path,
            "subtype": _select(row, ("subtype", "type")) or label,
            # DS-REF-01 manifest.csv stores prelabel face_box metadata only; it
            # has no verified manual reference head boxes.  Keep face_box_*
            # metadata separate and never promote predictions to reference heads.
            "face_box_present": _select(row, ("face_box_present",)).lower() in {"true", "1", "yes"},
            "face_box_status": _select(row, ("face_box_status",)) or None,
            "face_box_origin": _select(row, ("face_box_origin",)) or None,
            "reference_head": None,
            "box_xyxy": None,
            "raw": row,
        })

    if not rows:
        raise ValueError(f"Goggles manifest.csv contains no records: {manifest_path}")
    group_names = sorted({str(row["group"]) for row in rows})
    group_ids = {name: index for index, name in enumerate(group_names)}
    for row in rows:
        row["group_id"] = group_ids[str(row["group"])]
        row["group"] = group_ids[str(row["group"])]
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        rows_by_split[str(row["split"])].append(row)
    labels = Counter(str(row["label"]) for row in rows)
    splits = Counter(str(row["split"]) for row in rows)
    split_labels = Counter(f"{row['split']}:{row['label']}" for row in rows)
    group_splits: dict[str, set[str]] = {}
    for row in rows:
        group_splits.setdefault(str(row["group_key"]), set()).add(str(row["split"]))
    cross_split = {group: sorted(values) for group, values in group_splits.items() if len(values) > 1}
    reference_head_by_split = {
        split: sum(1 for row in rows_by_split[split] if row.get("box_xyxy") or row.get("reference_head"))
        for split in ("train", "val", "test")
    }
    reference_heads = {
        "available": sum(reference_head_by_split.values()),
        "total": len(rows),
        "by_split": reference_head_by_split,
        "source": None,
        "note": (
            "DS-REF-01 manifest.csv has no verified manual reference head boxes; "
            "face_box_* columns are prelabel/prediction metadata and are never used "
            "as reference heads. Rows without manual head boxes stay uncounted."
        ),
    }

    hashes = {
        "goggles_manifest_sha256": sha256_file(manifest_path),
        "goggles_groups_sha256": sha256_file(groups_path),
        "faces_data_yaml_sha256": sha256_file(faces_yaml_path),
        "originals_sources_sha256": sha256_file(sources_path),
        "metadata_versions_sha256": sha256_file(versions_path),
    }
    combined = hashlib.sha256()
    for key in sorted(hashes):
        combined.update(f"{key}:{hashes[key]}\n".encode("utf-8"))
    return {
        "base": root,
        "data_version": data_version,
        "goggles_manifest_path": manifest_path,
        "goggles_groups_path": groups_path,
        "faces_data_yaml_path": faces_yaml_path,
        "originals_sources_path": sources_path,
        "metadata_versions_path": versions_path,
        **hashes,
        "structure_sha256": combined.hexdigest(),
        "rows": rows,
        "rows_by_split": rows_by_split,
        "groups_count": len(group_names),
        "cross_split_groups": cross_split,
        "reference_heads": reference_heads,
        "counts": {
            "total": len(rows),
            "labels": dict(sorted(labels.items())),
            "splits": dict(sorted(splits.items())),
            "split_labels": dict(sorted(split_labels.items())),
        },
    }
