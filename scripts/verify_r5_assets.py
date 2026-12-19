"""Read-only Round5 asset/version verification aligned with DS-REF-01 layout.

Checks:
1. Released/rollback production weights exist and match fixed SHA-256 values in
   the production release records. ``weights/manifest.json`` exists, has a valid
   schema v1 shape, its standard/legacy release names and rollback entry agree
   with the fixed published SHA-256 values, and the files match.
2. The formal dataset root follows the new physical layout: only README.md and
   the allowed business directories, directory depth <= 3, no reparse points,
   no empty directories and no legacy/agent trees. The retired Round10
   ``dataset/videos`` directory and its dedicated cache must be absent.
3. New metadata (``metadata/versions.json``, ``statistics.json``,
   ``checksums.json``, ``exclusions.csv``) exists, parses and self-verifies:
   every checksum entry must resolve inside the new dataset tree and match its
   declared SHA-256/size. Active metadata must not list retired ``videos``
   entries and must declare the Round10 ``video_retirement`` archive record
   (frozen video snapshots under ``metadata/versions`` remain preserved).
4. ``goggles/manifest.csv`` preserves 1000 records (450/550, 700/150/150, 922
   groups, zero cross-split groups) and ``challenge/manifest.csv`` preserves
   201 physical items (200 challenge + 1 fixed regression, dev 120/holdout 80).
   Manifest paths are project-relative new-layout paths resolved directly
   without ``path_map``, archive or cache fallbacks, and match SHA-256/size.
5. The M4 candidate weight ``d863...`` is present under ``results/`` and absent
   from ``weights/``.
6. Protected data/weights/results paths are ignored and not tracked/staged in Git.
7. Experiment configs use explicit names (no auto/debug/E08); Round5 names follow
   the ``course1000_r5_eXX..._s<seed>`` convention.
8. A machine-readable manifest/report can be generated. The default invocation is
   read-only; writing requires ``--output-dir`` and inside the repository is
   restricted to ``.cache/dataset_work/validation/verify_r5_assets/`` (or an
   explicit path outside the repo).

This script never writes dataset/weights/results/docs/tracked files and does not
run training, GPU work, inference or dataset evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TOOL_NAME = "scripts/verify_r5_assets.py"
TOOL_VERSION = "1.2"
SCHEMA_VERSION = "r5_08_asset_version_manifest_v1"
BEIJING_TZ = timezone(timedelta(hours=8))

DATASET_REL = "dataset"
DEFAULT_OUTPUT_DIR_REL = ".cache/dataset_work/validation/verify_r5_assets"
ALLOWED_OUTPUT_PREFIX_REL = ".cache/dataset_work/validation"
NEW_LAYOUT_ROOT_FILE = "README.md"
NEW_LAYOUT_ALLOWED_ROOT = (
    NEW_LAYOUT_ROOT_FILE,
    "originals",
    "goggles",
    "faces",
    "challenge",
    "metadata",
)
NEW_LAYOUT_REQUIRED_ROOT = (
    NEW_LAYOUT_ROOT_FILE,
    "originals",
    "goggles",
    "faces",
    "challenge",
    "metadata",
)
NEW_LAYOUT_MAX_DIR_DEPTH = 3
NEW_LAYOUT_REQUIRED_FILES = (
    "README.md",
    "originals/sources.csv",
    "originals/licenses.json",
    "goggles/manifest.csv",
    "goggles/groups.json",
    "faces/data.yaml",
    "challenge/manifest.csv",
    "metadata/versions.json",
    "metadata/statistics.json",
    "metadata/checksums.json",
    "metadata/exclusions.csv",
)
NEW_LAYOUT_REQUIRED_DIRS = (
    "originals/images",
    "goggles/train/wearing",
    "goggles/train/not_wearing",
    "goggles/val/wearing",
    "goggles/val/not_wearing",
    "goggles/test/wearing",
    "goggles/test/not_wearing",
    "faces/images/train",
    "faces/images/val",
    "faces/labels/train",
    "faces/labels/val",
    "challenge/non_human",
    "challenge/eyewear",
    "challenge/low_quality",
    "challenge/occlusion",
)
NEW_LAYOUT_FORBIDDEN_PART_PREFIXES = ("codebuddy", "path_map")
RETIRED_VIDEOS_ROOT_NAME = "videos"
RETIRED_VIDEOS_CACHE_REL = ".cache/dataset_work/conversion/challenge_videos"
RETIRED_VIDEO_PACK_KEYS = ("m5_realvideo", "m5b_30clip")
VIDEO_RETIREMENT_VERSION_REQUIRED_FIELDS = (
    "retired_at_beijing",
    "reason",
    "active_removed",
    "archive_root",
    "archive_manifest",
    "archive_manifest_sha256",
    "archive_verify",
    "archive_verify_sha256",
    "restore_doc",
    "counts",
    "legacy_frozen_snapshot_refs",
    "archived_paths",
    "schema_note",
)
VIDEO_RETIREMENT_STATISTICS_REQUIRED_FIELDS = (
    "active",
    "retired_at_beijing",
    "reason",
    "active_path",
    "active_files",
    "active_bytes",
    "archived_path",
    "archive_root",
    "archive_manifest",
    "archive_manifest_sha256",
    "restore_doc",
    "challenge_videos_cache",
    "frozen_snapshot_refs_preserved",
)
VIDEO_RETIREMENT_CHECKSUMS_REQUIRED_FIELDS = (
    "retired_at_beijing",
    "reason",
    "active_removed",
    "archive_root",
    "archive_manifest",
    "archive_manifest_sha256",
    "archive_verify",
    "archive_verify_sha256",
    "restore_doc",
    "removed_from_active",
    "retired_cache",
    "frozen_snapshot_refs_preserved",
    "schema_note",
)
NEW_LAYOUT_LEGACY_PATH_FRAGMENTS = (
    "dataset/processed/",
    "dataset/raw/",
    "dataset/interim/",
    "dataset/path_map.v1.json",
    ".archive/",
    ".cache/",
)
NEW_DATASET_EXPECTED_GOGGLES = {
    "total": 1000,
    "labels": {"wearing": 450, "not_wearing": 550},
    "splits": {"train": 700, "val": 150, "test": 150},
    "split_labels": {
        "train:wearing": 323,
        "train:not_wearing": 377,
        "val:wearing": 61,
        "val:not_wearing": 89,
        "test:wearing": 66,
        "test:not_wearing": 84,
    },
    "groups": 922,
}
NEW_DATASET_EXPECTED_CHALLENGE = {
    "total": 201,
    "challenge": 200,
    "fixed_regression": 1,
    "splits": {"dev": 120, "holdout": 80},
    "labels": {"wearing": 15, "not_wearing": 70, "unable_to_determine": 115},
}

FROZEN_SNAPSHOT_EXPECTED: tuple[dict[str, str], ...] = (
    {
        "name": "course1000_manifest_snapshot",
        "path": "dataset/metadata/frozen/course1000_v1_20261219/manifest.json",
        "sha256": "fc0593b75bf6f26d5b42e60e2c49bb7f7ed4d68e9ccc1eca63d163307e30779a",
    },
    {
        "name": "course1000_index_snapshot",
        "path": "dataset/metadata/frozen/course1000_v1_20261219/index.csv",
        "sha256": "ffad68a0c935f25f172a71a3b3b2288ac0963a78129f1f60fdf87ac3f295fe0c",
    },
    {
        "name": "course1000_freeze_snapshot",
        "path": "dataset/metadata/frozen/course1000_v1_20261219/freeze_record.json",
        "sha256": "f089bb3966df02454c860625de75db86b8cd32589bb934d84f685441df88018e",
    },
    {
        "name": "course1000_groups_snapshot",
        "path": "dataset/metadata/frozen/course1000_v1_20261219/groups.json",
        "sha256": "0a5e096ef2624c67daa7d072b8473a0eda8471f4d44eba97a0f14dcfb6a06c64",
    },
    {
        "name": "course300_manifest_snapshot",
        "path": "dataset/metadata/frozen/course300_20261216/manifest.json",
        "sha256": "426432c91b142ba51409dad5d41d46349533c3c8b1cd7bd43892df16f66e2f88",
    },
    {
        "name": "challenge200_manifest_snapshot",
        "path": "dataset/metadata/frozen/challenge200_m2_20261219/manifest.json",
        "sha256": "6b425de5afb00ff0c37e25864e68a4d63d596fa40e97973e3d449795a004a7bc",
    },
    {
        "name": "challenge200_index_snapshot",
        "path": "dataset/metadata/frozen/challenge200_m2_20261219/index.csv",
        "sha256": "5dbe307f36ca53528542e9eb3ad10bbec58f001624b3f0c52eea0d8ce377aee9",
    },
    {
        "name": "challenge200_freeze_snapshot",
        "path": "dataset/metadata/frozen/challenge200_m2_20261219/freeze_record.json",
        "sha256": "ae0ba3dd614c449e6f62fbd7f5dd04abaf5b0c902f294f2cca6bc5fcff511f3b",
    },
)

PRODUCTION_RECORD_REL = "docs/releases/production-2026-12-16.md"
DEMO_RELEASE_RECORD_REL = "docs/releases/demo-2026-12-19-course1000-e06-seed123.md"
PREVIOUS_DEFAULT_CLASSIFIER_SHA = "23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3"
OFFLINE_PREVIOUS_DEFAULT_REL = ".archive/weights/offline/goggles-yolo11n-cls-course300.pt"
DEMO_CLASSIFIER_SHA = "d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff"
FIXED_FACE_SHA = "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046"
FIXED_REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"

RELEASED_WEIGHTS: tuple[dict[str, str], ...] = (
    {
        "role": "production_face_localization",
        "path": "weights/face.onnx",
        "sha256": "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046",
        "release_record": PRODUCTION_RECORD_REL,
    },
    {
        "role": "demo_classifier_course1000_e06_seed123",
        "path": "weights/goggles.pt",
        "sha256": DEMO_CLASSIFIER_SHA,
        "release_record": DEMO_RELEASE_RECORD_REL,
    },
    {
        "role": "production_reverse_type",
        "path": "weights/reverse.pt",
        "sha256": "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626",
        "release_record": PRODUCTION_RECORD_REL,
    },
)

WEIGHTS_MANIFEST_REL = "weights/manifest.json"
WEIGHTS_MANIFEST_SCHEMA_VERSION = 1
MANIFEST_CANONICAL_WEIGHTS = (
    "weights/face.onnx",
    "weights/goggles.pt",
    "weights/reverse.pt",
)
# Only byte-identical face/reverse aliases remain.  The old course300 classifier
# path is an offline rollback, not an alias of the active E06 demo classifier;
# mapping it would silently switch/falsely claim release weight resolution.
MANIFEST_LEGACY_ALIASES = {
    "weights/yolov8n-face.onnx": "weights/face.onnx",
    "weights/goggles-reverse-type.pt": "weights/reverse.pt",
}
MANIFEST_LEGACY_BY_CANONICAL = {
    canonical: legacy for legacy, canonical in MANIFEST_LEGACY_ALIASES.items()
}
MANIFEST_REQUIRED_FIELDS = ("release", "weights", "offline_evidence", "compatibility")
MANIFEST_REMOVED_ACTIVE_FIELDS = ("candidates", "initialization", "rollback")
MANIFEST_LEGACY_EXPECTED_SHAS = {
    "weights/face.onnx": "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046",
    "weights/reverse.pt": "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626",
}
OFFLINE_ARCHIVE_REL = ".archive/weights/offline"
OFFLINE_CHECKSUMS_REL = ".archive/weights/offline/CHECKSUMS.json"
OFFLINE_ROLLBACK_ORIGINAL_PATH = "weights/goggles-yolo11n-cls-reverse-v1.pt"
OFFLINE_ROLLBACK_ARCHIVED_PATH = ".archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt"
OFFLINE_ROLLBACK_SHA = "2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645"
OFFLINE_BASE_PATHS = ("weights/yolo11n.pt", "weights/yolo26n.pt")
WEIGHTS_DIR_ALLOWED_FILES = ("face.onnx", "goggles.pt", "reverse.pt", "manifest.json", "README.md", ".gitkeep")
WEIGHTS_DIR_REQUIRED_FILES = ("face.onnx", "goggles.pt", "reverse.pt", "manifest.json", "README.md")

PATH_MAP_REL = "dataset/path_map.v1.json"

M4_CANDIDATE = {
    "result_dir": "results/course1000_e06_seed123",
    "path": "results/course1000_e06_seed123/formal/weights/best.pt",
    "sha256": "d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff",
    "experiment": "course1000_e06_seed123",
}

PROTECTED_IGNORE_DIRS = (
    "dataset",
    "weights",
    "results",
    ".archive",
    ".cache",
    "docs/change_logs",
)
REQUIRED_IGNORE_NEGATIONS = ("weights/.gitkeep", "results/.gitkeep")
ALLOWED_TRACKED_PROTECTED = {
    "weights/.gitkeep",
    "weights/manifest.json",
    "weights/README.md",
    "results/.gitkeep",
    "docs/data_sources/README.md",
}
PROTECTED_TRACKED_PREFIXES = {
    "dataset/": "dataset",
    "weights/": "weights",
    "results/": "results",
    ".archive/": ".archive",
    ".cache/": ".cache",
    "docs/change_logs/": "docs_change_logs",
}
PROTECTED_TRACKED_EXACT = {"docs/goggles_eval_review.json": "local_review"}

REQUIRED_COURSE1000_CONFIGS = (
    "e00_baseline.yaml",
    "e01_baseline.yaml",
    "e02_augment.yaml",
    "e03_tight_crop.yaml",
    "e04_hard_negative.yaml",
    "e05_reverse_ablation.yaml",
    "e06_seed42.yaml",
    "e06_seed123.yaml",
    "e06_seed777.yaml",
    "e07_augment_r5.yaml",
)
COURSE1000_NAME_RE = re.compile(r"^course1000_e0([0-6])_[A-Za-z0-9][A-Za-z0-9_-]*$")
R5_EXPERIMENT_NAME_RE = re.compile(r"^course1000_r5_e(07|08|09|10|11|12)[a-z0-9_]*_s([0-9]+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class VerificationError(ValueError):
    """Raised when a mapped path cannot be resolved safely."""


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def beijing_now() -> str:
    return datetime.now(BEIJING_TZ).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _result(issues: list[str], warnings: list[str], details: dict[str, Any]) -> dict[str, Any]:
    ok = not issues
    status = "fail" if issues else ("pass_with_warnings" if warnings else "pass")
    return {"ok": ok, "status": status, "issues": issues, "warnings": warnings, "details": details}


def _safe_rel_path(value: object) -> bool:
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    if "\\" in value or value.startswith("/"):
        return False
    if re.match(r"^[A-Za-z]:", value):
        return False
    parts = value.split("/")
    return not any(part in ("", ".", "..") for part in parts)


def _normalize_logical_path(value: object) -> str:
    if not isinstance(value, str):
        raise VerificationError(f"Logical path must be a string: {value!r}")
    normalized = value.replace("\\", "/")
    if not _safe_rel_path(normalized):
        raise VerificationError(f"Unsafe logical path: {value!r}")
    return normalized


def _root_path(root: Path, relative: str) -> Path:
    if not _safe_rel_path(relative):
        raise VerificationError(f"Unsafe relative path: {relative!r}")
    resolved_root = root.resolve()
    candidate = (resolved_root / relative).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as error:
        raise VerificationError(f"Path escapes repository root: {relative}") from error
    return candidate


def _select_indices(total: int, limit: int | None) -> list[int]:
    if total <= 0:
        return []
    if limit is None or limit <= 0 or limit >= total:
        return list(range(total))
    if limit == 1:
        return [0]
    indices = {round(i * (total - 1) / (limit - 1)) for i in range(limit)}
    return sorted(indices)


# ---------------------------------------------------------------------------
# 1. Released/rollback weights
# ---------------------------------------------------------------------------


def _check_weights_directory(root: Path) -> tuple[list[str], dict[str, Any]]:
    """Verify weights/ contains only the single-demo assets and manifest docs."""
    issues: list[str] = []
    weights_dir = root / "weights"
    forbidden = sorted(
        set(MANIFEST_LEGACY_ALIASES)
        | {OFFLINE_ROLLBACK_ORIGINAL_PATH}
        | set(OFFLINE_BASE_PATHS)
    )
    report: dict[str, Any] = {
        "path": "weights",
        "exists": weights_dir.is_dir(),
        "allowed_files": list(WEIGHTS_DIR_ALLOWED_FILES),
        "required_files": list(WEIGHTS_DIR_REQUIRED_FILES),
        "entries": [],
        "forbidden_present": [],
        "ok": False,
    }
    if not weights_dir.is_dir():
        issues.append("weights_dir_missing: weights")
        return issues, report
    for path in sorted(weights_dir.rglob("*")):
        relative = path.relative_to(root).as_posix()
        entry = {
            "path": relative,
            "is_dir": path.is_dir(),
            "bytes": path.stat().st_size if path.is_file() else None,
        }
        report["entries"].append(entry)
        if path.is_dir():
            issues.append(f"weights_dir_unexpected_directory: {relative}")
            continue
        inner = path.relative_to(weights_dir).as_posix()
        if inner not in WEIGHTS_DIR_ALLOWED_FILES:
            issues.append(f"weights_dir_unexpected_file: {relative}")
    for name in WEIGHTS_DIR_REQUIRED_FILES:
        if not (weights_dir / name).is_file():
            issues.append(f"weights_dir_missing_required: weights/{name}")
    for relative in forbidden:
        if (root / relative).exists():
            report["forbidden_present"].append(relative)
            issues.append(f"offline_weight_present_in_weights: {relative}")
    report["ok"] = not issues
    return issues, report


def check_offline_archive(root: Path) -> dict[str, Any]:
    """Validate .archive/weights/offline/CHECKSUMS.json when the archive exists."""
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    archive_dir = root / OFFLINE_ARCHIVE_REL
    checksums_path = root / OFFLINE_CHECKSUMS_REL
    details: dict[str, Any] = {
        "archive_dir": OFFLINE_ARCHIVE_REL,
        "checksums_path": OFFLINE_CHECKSUMS_REL,
        "exists": checksums_path.is_file(),
        "archive_exists": archive_dir.is_dir(),
        "entries": [],
        "schema_version": None,
    }
    if not archive_dir.exists() and not checksums_path.exists():
        warnings.append("offline_archive_absent")
        return _result(issues, warnings, details)
    if not archive_dir.is_dir():
        issues.append(f"offline_archive_dir_missing: {OFFLINE_ARCHIVE_REL}")
        return _result(issues, warnings, details)
    if not checksums_path.is_file():
        issues.append(f"offline_checksums_missing: {OFFLINE_CHECKSUMS_REL}")
        return _result(issues, warnings, details)
    try:
        payload = _read_json(checksums_path)
    except (OSError, ValueError) as error:
        issues.append(f"offline_checksums_invalid_json: {error}")
        return _result(issues, warnings, details)
    if not isinstance(payload, dict):
        issues.append("offline_checksums_root_not_object")
        return _result(issues, warnings, details)
    schema_version = payload.get("schema_version")
    details["schema_version"] = schema_version
    if schema_version is not None and schema_version != 1:
        issues.append(f"offline_checksums_schema_invalid: {schema_version!r}")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        issues.append("offline_checksums_files_invalid: expected non-empty list")
        return _result(issues, warnings, details)
    listed_archived: set[str] = set()
    seen_original: set[str] = set()
    for index, item in enumerate(files):
        label = f"offline_checksums.files[{index}]"
        if not isinstance(item, dict):
            issues.append(f"offline_checksum_entry_invalid: {label} must be object")
            continue
        original = item.get("original_path")
        archived = item.get("archived_path")
        digest = item.get("sha256")
        bytes_value = item.get("bytes")
        reason = item.get("reason")
        restore = item.get("restore_method")
        entry_ok = True
        if not _safe_rel_path(original) or not original.startswith("weights/"):
            issues.append(f"offline_checksum_entry_invalid: {label}.original_path={original!r}")
            entry_ok = False
        if (
            not _safe_rel_path(archived)
            or not archived.startswith(OFFLINE_ARCHIVE_REL + "/")
            or archived != f"{OFFLINE_ARCHIVE_REL}/{Path(original).name}"
        ):
            issues.append(f"offline_checksum_entry_invalid: {label}.archived_path={archived!r}")
            entry_ok = False
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            issues.append(f"offline_checksum_entry_invalid: {label}.sha256={digest!r}")
            entry_ok = False
        if not isinstance(bytes_value, int) or isinstance(bytes_value, bool) or bytes_value < 0:
            issues.append(f"offline_checksum_entry_invalid: {label}.bytes={bytes_value!r}")
            entry_ok = False
        if not isinstance(reason, str) or not reason.strip():
            issues.append(f"offline_checksum_entry_invalid: {label}.reason")
            entry_ok = False
        if not isinstance(restore, str) or not restore.strip():
            issues.append(f"offline_checksum_entry_invalid: {label}.restore_method")
            entry_ok = False
        if not entry_ok:
            continue
        assert isinstance(original, str) and isinstance(archived, str)
        assert isinstance(digest, str) and isinstance(bytes_value, int)
        if original in seen_original:
            issues.append(f"offline_checksum_duplicate_original: {original}")
        seen_original.add(original)
        if archived in listed_archived:
            issues.append(f"offline_checksum_duplicate_archived: {archived}")
        listed_archived.add(archived)
        archived_path = root / archived
        archived_exists = archived_path.is_file()
        actual_sha = sha256_file(archived_path) if archived_exists else None
        actual_bytes = archived_path.stat().st_size if archived_exists else None
        matches = bool(archived_exists and actual_sha == digest and actual_bytes == bytes_value)
        if not archived_exists:
            issues.append(f"offline_archived_file_missing: {archived}")
        else:
            if actual_bytes != bytes_value:
                issues.append(
                    f"offline_archived_bytes_mismatch: {archived} actual={actual_bytes} expected={bytes_value}"
                )
            if actual_sha != digest:
                issues.append(
                    f"offline_archived_sha_mismatch: {archived} actual={actual_sha} expected={digest}"
                )
        original_exists = (root / original).is_file()
        if original_exists:
            issues.append(f"offline_original_present_in_weights: {original}")
        details["entries"].append(
            {
                "original_path": original,
                "archived_path": archived,
                "expected_sha256": digest,
                "actual_sha256": actual_sha,
                "expected_bytes": bytes_value,
                "actual_bytes": actual_bytes,
                "exists": archived_exists,
                "matches_expected": matches,
                "original_in_weights": original_exists,
            }
        )
    if archive_dir.is_dir():
        for path in sorted(archive_dir.iterdir()):
            relative = path.relative_to(root).as_posix()
            if path.is_file() and path == checksums_path:
                continue
            if path.is_dir():
                issues.append(f"offline_archive_unexpected_directory: {relative}")
            elif relative not in listed_archived:
                issues.append(f"offline_archive_unlisted_file: {relative}")
    details["ok"] = not issues
    return _result(issues, warnings, details)


def _check_weights_manifest(
    root: Path,
    expected_by_canonical: dict[str, str],
    expected_rollback: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Read-only validation of weights/manifest.json and standard/legacy files."""
    manifest_issues: list[str] = []
    manifest_path = root / WEIGHTS_MANIFEST_REL
    report: dict[str, Any] = {
        "path": WEIGHTS_MANIFEST_REL,
        "exists": manifest_path.is_file(),
        "sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "schema_version": None,
        "ok": False,
        "production": [],
        "legacy": [],
        "rollback": None,
        "offline_evidence": {"present": False},
        "issues": manifest_issues,
    }
    if not manifest_path.is_file():
        manifest_issues.append(f"weights_manifest_missing: {WEIGHTS_MANIFEST_REL}")
    payload: Any = None
    if manifest_path.is_file():
        try:
            payload = _read_json(manifest_path)
        except (OSError, ValueError) as error:
            manifest_issues.append(f"weights_manifest_invalid_json: {error}")
    if payload is not None and not isinstance(payload, dict):
        manifest_issues.append("weights_manifest_root_not_object")
        payload = None

    entries_by_path: dict[str, dict[str, Any]] = {}
    legacy_paths_by_canonical: dict[str, list[str]] = {}
    if isinstance(payload, dict):
        schema_version = payload.get("schema_version")
        report["schema_version"] = schema_version
        if type(schema_version) is not int or schema_version != WEIGHTS_MANIFEST_SCHEMA_VERSION:
            manifest_issues.append(f"weights_manifest_schema_invalid: {schema_version!r}")
        for key in MANIFEST_REQUIRED_FIELDS:
            if key not in payload:
                manifest_issues.append(f"weights_manifest_schema_invalid: missing {key}")
        for key in MANIFEST_REMOVED_ACTIVE_FIELDS:
            if key in payload:
                manifest_issues.append(
                    f"weights_manifest_schema_invalid: legacy active field present {key}"
                )
        release = payload.get("release")
        if not isinstance(release, dict):
            manifest_issues.append("weights_manifest_release_invalid: expected object")
        else:
            for field in ("id", "label", "status", "published", "model_name", "architecture", "training_dataset", "notes"):
                if field not in release:
                    manifest_issues.append(f"weights_manifest_release_invalid: missing {field}")
            dataset = release.get("training_dataset")
            if not isinstance(dataset, dict):
                manifest_issues.append("weights_manifest_release_invalid: training_dataset must be object")
            else:
                for field in ("id", "label"):
                    value = dataset.get(field)
                    if not isinstance(value, str) or not value.strip():
                        manifest_issues.append(f"weights_manifest_release_invalid: training_dataset.{field}")
        offline = payload.get("offline_evidence")
        if not isinstance(offline, dict) or not offline:
            manifest_issues.append("weights_manifest_offline_evidence_invalid: expected non-empty object")
        else:
            report["offline_evidence"]["present"] = True
            report["offline_evidence"]["loaded_as_active_weights"] = offline.get("loaded_as_active_weights")
            if offline.get("loaded_as_active_weights") not in (None, False):
                manifest_issues.append(
                    "weights_manifest_offline_evidence_invalid: loaded_as_active_weights must be false"
                )
        if not isinstance(payload.get("compatibility"), (str, list, dict)):
            manifest_issues.append("weights_manifest_schema_invalid: compatibility must be string/list/object")

        weights = payload.get("weights")
        if not isinstance(weights, list) or len(weights) != 3:
            manifest_issues.append("weights_manifest_production_invalid: weights must contain exactly 3 entries")
            weights = weights if isinstance(weights, list) else []
        for index, entry in enumerate(weights):
            label = f"weights[{index}]"
            if not isinstance(entry, dict):
                manifest_issues.append(f"weights_manifest_production_invalid: {label} must be object")
                continue
            path = entry.get("path")
            if not isinstance(path, str) or path not in MANIFEST_CANONICAL_WEIGHTS:
                manifest_issues.append(f"weights_manifest_production_invalid: {label}.path={path!r}")
                continue
            if path in entries_by_path:
                manifest_issues.append(f"weights_manifest_production_invalid: duplicate path {path}")
                continue
            entries_by_path[path] = entry
            role = entry.get("role")
            if role != "demo":
                manifest_issues.append(f"weights_manifest_production_invalid[{path}]: role={role!r}")
            component = entry.get("component")
            if not isinstance(component, str) or not component.strip():
                manifest_issues.append(f"weights_manifest_production_invalid[{path}]: component")
            digest = entry.get("sha256")
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                manifest_issues.append(f"weights_manifest_production_invalid[{path}]: sha256")
            bytes_value = entry.get("bytes")
            if not isinstance(bytes_value, int) or isinstance(bytes_value, bool) or bytes_value < 0:
                manifest_issues.append(f"weights_manifest_production_invalid[{path}]: bytes")
            legacy_paths = entry.get("legacy_paths", [])
            if not isinstance(legacy_paths, list):
                manifest_issues.append(f"weights_manifest_legacy_invalid[{path}]: legacy_paths must be list")
            else:
                seen_legacy: set[str] = set()
                for legacy in legacy_paths:
                    if (
                        not isinstance(legacy, str)
                        or not legacy.startswith("weights/")
                        or not _safe_rel_path(legacy)
                    ):
                        manifest_issues.append(f"weights_manifest_legacy_invalid[{path}]: {legacy!r}")
                        continue
                    if legacy in seen_legacy:
                        manifest_issues.append(f"weights_manifest_legacy_invalid[{path}]: duplicate {legacy}")
                        continue
                    seen_legacy.add(legacy)
                    canonical = MANIFEST_LEGACY_ALIASES.get(legacy)
                    if canonical is None:
                        manifest_issues.append(
                            f"weights_manifest_legacy_invalid[{path}]: unknown alias {legacy}"
                        )
                    elif canonical != path:
                        manifest_issues.append(
                            f"weights_manifest_legacy_invalid[{path}]: {legacy} aliases {canonical}"
                        )
                legacy_paths_by_canonical[path] = list(seen_legacy)

        rollback_report: dict[str, Any] = {
            "path": OFFLINE_ROLLBACK_ORIGINAL_PATH,
            "archived_path": OFFLINE_ROLLBACK_ARCHIVED_PATH,
            "expected_sha256": expected_rollback,
            "manifest_sha256": None,
            "exists": (root / OFFLINE_ROLLBACK_ORIGINAL_PATH).is_file(),
            "archived_exists": (root / OFFLINE_ROLLBACK_ARCHIVED_PATH).is_file(),
            "matches_expected": False,
        }
        if expected_rollback is None:
            manifest_issues.append(f"weights_manifest_expected_sha_missing: {OFFLINE_ROLLBACK_ORIGINAL_PATH}")
        if isinstance(offline, dict):
            rollback_obj = offline.get("rollback")
            if rollback_obj is None:
                manifest_issues.append("weights_manifest_rollback_missing")
            elif not isinstance(rollback_obj, dict):
                manifest_issues.append("weights_manifest_rollback_invalid: expected object")
            else:
                digest = rollback_obj.get("sha256")
                if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                    manifest_issues.append("weights_manifest_rollback_invalid: sha256")
                else:
                    rollback_report["manifest_sha256"] = digest
                    if expected_rollback is not None and digest != expected_rollback:
                        manifest_issues.append(
                            f"weights_manifest_rollback_sha_mismatch: manifest={digest} expected={expected_rollback}"
                        )
                bytes_value = rollback_obj.get("bytes")
                if not isinstance(bytes_value, int) or isinstance(bytes_value, bool) or bytes_value < 0:
                    manifest_issues.append("weights_manifest_rollback_invalid: bytes")
                if rollback_obj.get("role") != "rollback":
                    manifest_issues.append(f"weights_manifest_rollback_invalid: role={rollback_obj.get('role')!r}")
                if rollback_obj.get("original_path") != OFFLINE_ROLLBACK_ORIGINAL_PATH:
                    manifest_issues.append(
                        f"weights_manifest_rollback_invalid: original_path={rollback_obj.get('original_path')!r}"
                    )
                if rollback_obj.get("archived_path") != OFFLINE_ROLLBACK_ARCHIVED_PATH:
                    manifest_issues.append(
                        f"weights_manifest_rollback_invalid: archived_path={rollback_obj.get('archived_path')!r}"
                    )
                rollback_report["bytes"] = bytes_value
                rollback_report["version"] = rollback_obj.get("version")
                rollback_report["matches_expected"] = bool(
                    expected_rollback is not None
                    and rollback_report["manifest_sha256"] == expected_rollback
                    and isinstance(bytes_value, int)
                    and not isinstance(bytes_value, bool)
                    and bytes_value >= 0
                    and rollback_obj.get("role") == "rollback"
                    and rollback_obj.get("original_path") == OFFLINE_ROLLBACK_ORIGINAL_PATH
                    and rollback_obj.get("archived_path") == OFFLINE_ROLLBACK_ARCHIVED_PATH
                    and not rollback_report["exists"]
                )
        report["rollback"] = rollback_report

    for canonical in MANIFEST_CANONICAL_WEIGHTS:
        expected_sha = expected_by_canonical.get(canonical)
        if expected_sha is None:
            manifest_issues.append(f"weights_manifest_expected_sha_missing: {canonical}")
        entry = entries_by_path.get(canonical)
        manifest_sha = entry.get("sha256") if isinstance(entry, dict) else None
        manifest_bytes = entry.get("bytes") if isinstance(entry, dict) else None
        if isinstance(payload, dict) and entry is None:
            manifest_issues.append(f"weights_manifest_production_missing: {canonical}")
        if entry is not None and expected_sha is not None and manifest_sha != expected_sha:
            manifest_issues.append(
                f"weights_manifest_sha_mismatch[{canonical}]: manifest={manifest_sha} expected={expected_sha}"
            )
        legacy_expected = MANIFEST_LEGACY_BY_CANONICAL.get(canonical)
        registered_legacy = legacy_paths_by_canonical.get(canonical, [])
        if legacy_expected is not None and entry is not None and legacy_expected not in registered_legacy:
            manifest_issues.append(
                f"weights_manifest_legacy_missing[{canonical}]: {legacy_expected}"
            )
        standard_path = root / canonical
        standard_exists = standard_path.is_file()
        standard_actual = sha256_file(standard_path) if standard_exists else None
        standard_bytes = standard_path.stat().st_size if standard_exists else None
        standard_matches = bool(standard_exists and expected_sha is not None and standard_actual == expected_sha)
        if not standard_exists:
            manifest_issues.append(f"manifest_standard_weight_missing: {canonical}")
        elif expected_sha is not None and standard_actual != expected_sha:
            manifest_issues.append(
                f"manifest_standard_weight_sha_mismatch: {canonical} actual={standard_actual} expected={expected_sha}"
            )
        if (
            standard_exists
            and isinstance(manifest_bytes, int)
            and not isinstance(manifest_bytes, bool)
            and standard_bytes != manifest_bytes
        ):
            manifest_issues.append(
                f"manifest_standard_weight_bytes_mismatch: {canonical} actual={standard_bytes} manifest={manifest_bytes}"
            )
        if entry is not None and isinstance(manifest_sha, str) and SHA256_RE.fullmatch(manifest_sha) and standard_exists and standard_actual != manifest_sha:
            manifest_issues.append(
                f"manifest_standard_weight_sha_mismatch: {canonical} actual={standard_actual} manifest={manifest_sha}"
            )
        report["production"].append(
            {
                "path": canonical,
                "component": entry.get("component") if isinstance(entry, dict) else None,
                "manifest_sha256": manifest_sha,
                "expected_sha256": expected_sha,
                "actual_sha256": standard_actual,
                "exists": standard_exists,
                "matches_expected": standard_matches,
                "bytes": standard_bytes,
            }
        )
        if legacy_expected is not None:
            legacy_path = root / legacy_expected
            legacy_exists = legacy_path.is_file()
            legacy_actual = sha256_file(legacy_path) if legacy_exists else None
            legacy_expected_sha = MANIFEST_LEGACY_EXPECTED_SHAS[canonical]
            legacy_report = {
                "path": legacy_expected,
                "canonical": canonical,
                "expected_sha256": legacy_expected_sha,
                "actual_sha256": legacy_actual,
                "exists_in_weights": legacy_exists,
                "archived_path": f"{OFFLINE_ARCHIVE_REL}/{Path(legacy_expected).name}",
                "documented_in_manifest": legacy_expected in registered_legacy,
                "matches_expected": bool(legacy_expected in registered_legacy and not legacy_exists),
                "matches_standard": standard_matches,
            }
            report["legacy"].append(legacy_report)

    report["ok"] = not manifest_issues
    return manifest_issues, report


def check_release_weights(
    root: Path,
    *,
    expected: tuple[dict[str, str], ...] | list[dict[str, str]] = RELEASED_WEIGHTS,
    check_release_docs: bool = True,
) -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    weights: list[dict[str, Any]] = []
    for spec in expected:
        path = root / spec["path"]
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        matches = bool(exists and actual == spec["sha256"])
        if not exists:
            issues.append(f"weight_missing[{spec['role']}]: {spec['path']}")
        elif not matches:
            issues.append(
                f"weight_sha_mismatch[{spec['role']}]: {spec['path']} actual={actual} expected={spec['sha256']}"
            )
        weights.append(
            {
                "role": spec["role"],
                "path": spec["path"],
                "expected_sha256": spec["sha256"],
                "actual_sha256": actual,
                "exists": exists,
                "matches_expected": matches,
                "bytes": path.stat().st_size if exists else None,
                "release_record": spec.get("release_record"),
            }
        )
    expected_by_canonical: dict[str, str] = {}
    for spec in expected:
        path = spec["path"]
        if path in MANIFEST_CANONICAL_WEIGHTS:
            expected_by_canonical[path] = spec["sha256"]
        elif path in MANIFEST_LEGACY_ALIASES:
            expected_by_canonical[MANIFEST_LEGACY_ALIASES[path]] = spec["sha256"]
    manifest_issues, manifest_report = _check_weights_manifest(
        root,
        expected_by_canonical,
        OFFLINE_ROLLBACK_SHA,
    )
    issues.extend(manifest_issues)
    dir_issues, weights_dir_report = _check_weights_directory(root)
    issues.extend(dir_issues)
    offline_archive_result = check_offline_archive(root)
    issues.extend(offline_archive_result["issues"])
    warnings.extend(offline_archive_result["warnings"])

    # The formal 2026-12-16 production record (course300-20261216) must remain
    # intact and document face/reverse/previous-default classifier hashes even
    # though the demo default classifier is E06 seed123 (demo-only selection).
    production_record_path = root / PRODUCTION_RECORD_REL
    production_record_report: dict[str, Any] = {
        "path": PRODUCTION_RECORD_REL,
        "exists": production_record_path.is_file(),
        "sha256": sha256_file(production_record_path) if production_record_path.is_file() else None,
        "required_hashes": {},
        "missing_hashes": [],
    }
    if not production_record_path.is_file():
        issues.append(f"production_record_missing: {PRODUCTION_RECORD_REL}")
    else:
        text = production_record_path.read_text(encoding="utf-8", errors="replace").lower()
        required = {
            "face": FIXED_FACE_SHA,
            "reverse": FIXED_REVERSE_SHA,
            "previous_default_classifier": PREVIOUS_DEFAULT_CLASSIFIER_SHA,
        }
        for label, digest in required.items():
            present = digest.lower() in text
            production_record_report["required_hashes"][label] = {"sha256": digest, "present": present}
            if not present:
                production_record_report["missing_hashes"].append(digest)
                issues.append(
                    f"production_record_missing_sha[{label}]: {PRODUCTION_RECORD_REL} does not contain {digest}"
                )
    offline_previous_default_report: dict[str, Any] = {
        "path": OFFLINE_PREVIOUS_DEFAULT_REL,
        "expected_sha256": PREVIOUS_DEFAULT_CLASSIFIER_SHA,
        "exists": (root / OFFLINE_PREVIOUS_DEFAULT_REL).is_file(),
        "actual_sha256": None,
        "matches_expected": False,
    }
    archive_present = (root / OFFLINE_ARCHIVE_REL).is_dir() or (root / OFFLINE_CHECKSUMS_REL).is_file()
    if archive_present:
        previous_path = root / OFFLINE_PREVIOUS_DEFAULT_REL
        if not previous_path.is_file():
            issues.append(f"offline_previous_default_missing: {OFFLINE_PREVIOUS_DEFAULT_REL}")
        else:
            previous_sha = sha256_file(previous_path)
            offline_previous_default_report["actual_sha256"] = previous_sha
            if previous_sha != PREVIOUS_DEFAULT_CLASSIFIER_SHA:
                issues.append(
                    f"offline_previous_default_sha_mismatch: {OFFLINE_PREVIOUS_DEFAULT_REL} "
                    f"actual={previous_sha} expected={PREVIOUS_DEFAULT_CLASSIFIER_SHA}"
                )
            else:
                offline_previous_default_report["matches_expected"] = True
    documents: list[dict[str, Any]] = []
    if check_release_docs:
        doc_specs: list[dict[str, str]] = list(expected)
        rollback_spec = {
            "role": "rollback_classifier",
            "path": OFFLINE_ROLLBACK_ORIGINAL_PATH,
            "sha256": OFFLINE_ROLLBACK_SHA,
            "release_record": "docs/releases/production-2026-12-09.md",
        }
        if not any(
            spec.get("sha256") == rollback_spec["sha256"]
            and spec.get("release_record") == rollback_spec["release_record"]
            for spec in doc_specs
        ):
            doc_specs.append(rollback_spec)
        by_doc: dict[str, list[dict[str, str]]] = {}
        for spec in doc_specs:
            doc = spec.get("release_record")
            if doc:
                by_doc.setdefault(doc, []).append(spec)
        for doc_rel, specs in sorted(by_doc.items()):
            doc_path = root / doc_rel
            if not doc_path.is_file():
                issues.append(f"release_record_missing: {doc_rel}")
                documents.append({"path": doc_rel, "exists": False, "missing_hashes": [s["sha256"] for s in specs]})
                continue
            text = doc_path.read_text(encoding="utf-8", errors="replace").lower()
            missing = [s["sha256"] for s in specs if s["sha256"].lower() not in text]
            for spec in specs:
                if spec["sha256"].lower() in text:
                    continue
                issues.append(
                    f"release_record_missing_sha[{spec['role']}]: {doc_rel} does not contain {spec['sha256']}"
                )
            documents.append(
                {
                    "path": doc_rel,
                    "exists": True,
                    "sha256": sha256_file(doc_path),
                    "checked_hashes": [s["sha256"] for s in specs],
                    "missing_hashes": missing,
                }
            )
    return _result(
        issues,
        warnings,
        {
            "weights": weights,
            "release_documents": documents,
            "manifest": manifest_report,
            "weights_dir": weights_dir_report,
            "offline_archive": offline_archive_result,
            "production_record_2026_12_16": production_record_report,
            "offline_previous_default_classifier": offline_previous_default_report,
        },
    )


# ---------------------------------------------------------------------------
# 2. Frozen metadata
# ---------------------------------------------------------------------------


def check_frozen_metadata(
    root: Path,
    *,
    expected: tuple[dict[str, str], ...] | list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    root = Path(root)
    if expected is None:
        metadata_result = verify_new_metadata(root)
        return metadata_result
    issues: list[str] = []
    items: list[dict[str, Any]] = []
    for spec in expected:
        path = root / spec["path"]
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        matches = bool(exists and actual == spec["sha256"])
        if not exists:
            issues.append(f"frozen_file_missing[{spec['name']}]: {spec['path']}")
        elif not matches:
            issues.append(
                f"frozen_sha_mismatch[{spec['name']}]: {spec['path']} actual={actual} expected={spec['sha256']}"
            )
        items.append(
            {
                "name": spec["name"],
                "path": spec["path"],
                "expected_sha256": spec["sha256"],
                "actual_sha256": actual,
                "exists": exists,
                "matches_expected": matches,
                "bytes": path.stat().st_size if exists else None,
            }
        )
    return _result(issues, [], {"files": items, "checked": len(items), "matched": sum(1 for i in items if i["matches_expected"])})


def _entry_is_reparse(entry: os.DirEntry[str]) -> bool:
    """Detect symlinks/junctions/reparse points without following them."""
    try:
        if entry.is_symlink():
            return True
        junction = getattr(entry, "is_junction", None)
        if callable(junction) and junction():
            return True
        st = entry.stat(follow_symlinks=False)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0) or 0
    return bool(attrs & 0x400)


def _resolve_new_dataset_target(root: Path, raw: object) -> tuple[Path, str]:
    """Resolve a project-relative (or dataset-relative) new-layout path safely."""
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise VerificationError(f"Unsafe or empty dataset path: {raw!r}")
    if "\\" in raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise VerificationError(f"Path must be POSIX project-relative: {raw!r}")
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise VerificationError(f"Unsafe path segment in: {raw!r}")
    normalized = "/".join(parts)
    for fragment in NEW_LAYOUT_LEGACY_PATH_FRAGMENTS:
        if normalized == fragment.rstrip("/") or normalized.startswith(fragment):
            raise VerificationError(f"Legacy/archive/cache path is forbidden in new layout: {raw}")
    if normalized.startswith(DATASET_REL + "/"):
        relative = normalized[len(DATASET_REL) + 1 :]
    else:
        relative = normalized
    legacy_relative = ("processed/", "raw/", "interim/", "path_map.v1.json", "codebuddy")
    if any(relative == prefix.rstrip("/") or relative.startswith(prefix) for prefix in legacy_relative):
        raise VerificationError(f"Legacy path is forbidden in new layout: {raw}")
    if "__pycache__" in relative.split("/") or any(
        part.startswith(NEW_LAYOUT_FORBIDDEN_PART_PREFIXES) for part in relative.split("/")
    ):
        raise VerificationError(f"Agent/cache path is forbidden in new layout: {raw}")
    dataset_root = (root / DATASET_REL).resolve()
    target = (dataset_root / relative).resolve()
    try:
        target.relative_to(dataset_root)
    except ValueError as error:
        raise VerificationError(f"Path escapes dataset root: {raw}") from error
    return target, normalized


def verify_physical_structure(root: Path) -> dict[str, Any]:
    """Check the DS-REF-01 target tree shape without following reparse points."""
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {
        "dataset_rel": DATASET_REL,
        "allowed_root_entries": list(NEW_LAYOUT_ALLOWED_ROOT),
        "max_directory_depth": NEW_LAYOUT_MAX_DIR_DEPTH,
    }
    dataset = root / DATASET_REL
    dataset_is_reparse = dataset.is_symlink() or (
        hasattr(os.path, "isjunction") and os.path.isjunction(dataset)
    )
    if dataset_is_reparse:
        issues.append("new_structure_root_is_reparse_point: dataset")
        details["issues_kind"] = "waiting_for_cutover_or_invalid_layout"
        return _result(issues, warnings, details)
    if not dataset.exists():
        issues.append(f"new_structure_missing: {DATASET_REL}")
        details["issues_kind"] = "waiting_for_cutover"
        return _result(issues, warnings, details)
    if not dataset.is_dir():
        issues.append(f"new_structure_root_not_directory: {DATASET_REL}")
        return _result(issues, warnings, details)

    unexpected_root: list[str] = []
    missing_root: list[str] = []
    reparse_points: list[str] = []
    empty_dirs: list[str] = []
    hidden_entries: list[str] = []
    legacy_names: list[str] = []
    depth_exceeded: list[str] = []
    errors: list[str] = []
    seen_files: set[str] = set()
    seen_dirs: set[str] = set()
    root_entries: dict[str, str] = {}
    files_count = 0
    dirs_count = 0
    max_dir_depth = 0
    stack: list[tuple[Path, list[str], int]] = [(dataset, [], 0)]
    while stack:
        current, rel_parts, dir_depth = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda item: item.name)
        except OSError as error:
            errors.append(f"{'/'.join(rel_parts) or '.'}: {error}")
            issues.append(f"new_structure_unreadable: {'/'.join(rel_parts) or '.'}: {error}")
            continue
        if rel_parts and not entries:
            rel_dir = "/".join(rel_parts)
            empty_dirs.append(rel_dir)
            issues.append(f"empty_directory_in_new_structure: {rel_dir}")
        for entry in entries:
            name = entry.name
            parts = rel_parts + [name]
            rel = "/".join(parts)
            is_dir = entry.is_dir(follow_symlinks=False)
            is_file = entry.is_file(follow_symlinks=False)
            if dir_depth == 0:
                if name not in NEW_LAYOUT_ALLOWED_ROOT:
                    unexpected_root.append(name)
                    issues.append(f"unexpected_root_entry: {name}")
                root_entries[name] = "dir" if is_dir else ("file" if is_file else "other")
            if name.startswith("."):
                hidden_entries.append(rel)
                issues.append(f"hidden_entry_in_new_structure: {rel}")
            if (
                name.startswith(NEW_LAYOUT_FORBIDDEN_PART_PREFIXES)
                or name == "__pycache__"
                or (name == "dataset" and is_dir and dir_depth > 0)
            ):
                legacy_names.append(rel)
                issues.append(f"agent_or_legacy_name_in_new_structure: {rel}")
            if _entry_is_reparse(entry):
                reparse_points.append(rel)
                issues.append(f"reparse_point_in_new_structure: {rel}")
                continue
            if is_dir:
                new_depth = dir_depth + 1
                dirs_count += 1
                max_dir_depth = max(max_dir_depth, new_depth)
                seen_dirs.add(rel)
                if new_depth > NEW_LAYOUT_MAX_DIR_DEPTH:
                    depth_exceeded.append(f"{rel} (depth={new_depth})")
                    issues.append(f"directory_depth_exceeded: {rel} depth={new_depth} max={NEW_LAYOUT_MAX_DIR_DEPTH}")
                stack.append((Path(entry.path), parts, new_depth))
            elif is_file:
                files_count += 1
                seen_files.add(rel)
            else:
                issues.append(f"new_structure_unsupported_entry: {rel}")

    for required in NEW_LAYOUT_REQUIRED_ROOT:
        if required not in root_entries:
            missing_root.append(required)
            issues.append(f"required_root_entry_missing: {required}")
    if RETIRED_VIDEOS_ROOT_NAME in root_entries:
        issues.append(f"retired_videos_still_active: {RETIRED_VIDEOS_ROOT_NAME}")
    if "README.md" in root_entries and root_entries.get("README.md") != "file":
        issues.append("root_entry_wrong_type: README.md (expected file)")
    for required_file in NEW_LAYOUT_REQUIRED_FILES:
        if required_file not in seen_files:
            issues.append(f"required_new_layout_file_missing: {required_file}")
    for required_dir in NEW_LAYOUT_REQUIRED_DIRS:
        if required_dir not in seen_dirs:
            issues.append(f"required_new_layout_dir_missing: {required_dir}")
    readme = dataset / NEW_LAYOUT_ROOT_FILE
    if readme.is_file():
        try:
            if not readme.read_text(encoding="utf-8-sig").strip():
                issues.append("new_layout_readme_empty: README.md")
        except (OSError, UnicodeError) as error:
            issues.append(f"new_layout_readme_unreadable: {error}")

    root_names = set(root_entries)
    if "metadata" not in root_names and bool(root_names & {"processed", "raw", "interim", "path_map.v1.json"}):
        details["issues_kind"] = "waiting_for_cutover"
    details.update(
        {
            "root_entries": root_entries,
            "retired_videos_absent": RETIRED_VIDEOS_ROOT_NAME not in root_entries,
            "missing_required_root": missing_root,
            "unexpected_root_entries": unexpected_root[:30],
            "files_count": files_count,
            "dirs_count": dirs_count,
            "max_directory_depth": max_dir_depth,
            "depth_exceeded": depth_exceeded[:30],
            "reparse_points": reparse_points[:30],
            "empty_dirs": empty_dirs[:30],
            "hidden_entries": hidden_entries[:30],
            "legacy_or_agent_names": legacy_names[:30],
            "errors": errors[:30],
        }
    )
    return _result(issues, warnings, details)


def _iter_json_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            strings.extend(_iter_json_strings(item))
    elif isinstance(value, list):
        for item in value:
            strings.extend(_iter_json_strings(item))
    return strings


def _extract_checksum_entries(payload: Any) -> list[dict[str, Any]]:
    """Extract checksum records from common metadata/checksums.json shapes."""
    entries: list[dict[str, Any]] = []
    seen: set[tuple[object, object]] = set()
    sha_keys = ("sha256", "sha", "digest", "hash")
    path_keys = ("path", "file", "relative_path", "file_path", "name", "target_relpath", "target_path", "goggles_path", "new_path")
    bytes_keys = ("bytes", "size", "size_bytes")

    def add(entry: dict[str, Any]) -> None:
        path = entry.get("path")
        sha = entry.get("sha256")
        if isinstance(sha, str):
            sha = sha.lower()
        key = (path, sha)
        if key in seen:
            return
        seen.add(key)
        item = {"path": path, "sha256": sha}
        for key_name in bytes_keys:
            if key_name in entry:
                item["bytes"] = entry[key_name]
                break
        entries.append(item)

    def looks_entry(obj: dict[str, Any]) -> bool:
        path = next((obj[k] for k in path_keys if isinstance(obj.get(k), str)), None)
        sha = next((obj[k] for k in sha_keys if isinstance(obj.get(k), str)), None)
        return path is not None and sha is not None

    def is_path_mapping(obj: dict[str, Any]) -> bool:
        if not obj or not all(isinstance(k, str) for k in obj):
            return False
        if not all(isinstance(v, (str, dict)) for v in obj.values()):
            return False
        if any(k in obj for k in ("schema", "schema_version", "algorithm")):
            return False
        return any(
            (isinstance(v, str) and SHA256_RE.fullmatch(v.lower()))
            or ("/" in k or k.endswith((".json", ".csv", ".yaml", ".yml", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".txt", ".md", ".mp4")))
            for k, v in obj.items()
        )

    def add_path_mapping(mapping: dict[str, Any]) -> None:
        for path, value in mapping.items():
            if not isinstance(path, str):
                continue
            if isinstance(value, str):
                add({"path": path, "sha256": value.lower()})
            elif isinstance(value, dict):
                sha = next((value[k] for k in sha_keys if isinstance(value.get(k), str)), None)
                if isinstance(sha, str):
                    item = {"path": path, "sha256": sha.lower()}
                    for key_name in bytes_keys:
                        if key_name in value:
                            item["bytes"] = value[key_name]
                            break
                    add(item)

    def walk(obj: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(obj, dict):
            if looks_entry(obj):
                path = next(obj[k] for k in path_keys if isinstance(obj.get(k), str))
                sha = next(obj[k] for k in sha_keys if isinstance(obj.get(k), str))
                item: dict[str, Any] = {"path": path, "sha256": sha.lower()}
                for key_name in bytes_keys:
                    if key_name in obj:
                        item["bytes"] = obj[key_name]
                        break
                add(item)
                return
            if is_path_mapping(obj):
                add_path_mapping(obj)
                return
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    walk(value, depth + 1)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, (dict, list)):
                    walk(item, depth + 1)

    # Final checksums.json lists authoritative target_files; ignore provenance
    # freeze maps elsewhere in the payload. Pending/null entries are reported
    # separately by verify_new_metadata.
    if isinstance(payload, dict) and isinstance(payload.get("target_files"), list):
        for item in payload["target_files"]:
            if isinstance(item, dict) and looks_entry(item):
                walk(item)
        return entries
    walk(payload)
    return entries


def _load_json_file(path: Path, label: str, issues: list[str]) -> Any | None:
    if not path.is_file():
        issues.append(f"new_metadata_file_missing: {label}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeError) as error:
        issues.append(f"new_metadata_json_invalid[{label}]: {error}")
        return None


def _check_csv_header(path: Path, label: str, issues: list[str]) -> bool:
    if not path.is_file():
        issues.append(f"new_metadata_file_missing: {label}")
        return False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
    except (OSError, UnicodeError, csv.Error) as error:
        issues.append(f"new_metadata_csv_invalid[{label}]: {error}")
        return False
    if not header or not any(str(cell).strip() for cell in header):
        issues.append(f"new_metadata_csv_header_missing: {label}")
        return False
    return True


def _retired_video_path(value: object) -> bool:
    """Return True when a path points at the retired active videos tree."""
    if not isinstance(value, str):
        return False
    normalized = value.replace("\\", "/").strip("/")
    if normalized.startswith(DATASET_REL + "/"):
        normalized = normalized[len(DATASET_REL) + 1 :]
    return normalized == RETIRED_VIDEOS_ROOT_NAME or normalized.startswith(RETIRED_VIDEOS_ROOT_NAME + "/")


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sha256_str(value: object) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def _check_text_fields(label: str, block: dict[str, Any], fields: tuple[str, ...], issues: list[str]) -> None:
    for field in fields:
        if not _nonempty_str(block.get(field)):
            issues.append(f"{label}_invalid: {field}")


def _check_archive_declaration(label: str, block: dict[str, Any], issues: list[str]) -> None:
    """Validate archive path/SHA declarations shared by retirement metadata."""
    archive_root = block.get("archive_root")
    valid_root = isinstance(archive_root, str) and _safe_rel_path(archive_root.rstrip("/"))
    if not valid_root:
        issues.append(f"{label}_invalid: archive_root")
    root_prefix = (archive_root or "").rstrip("/") + "/" if valid_root else None
    for field in ("archive_manifest", "archive_verify", "restore_doc", "archived_path"):
        if field not in block:
            continue
        value = block.get(field)
        valid_path = isinstance(value, str) and _safe_rel_path(value)
        if not valid_path or root_prefix is None or not value.startswith(root_prefix):
            issues.append(f"{label}_invalid: {field}")
    for field in ("archive_manifest_sha256", "archive_verify_sha256"):
        if field not in block:
            continue
        if not _sha256_str(block.get(field)):
            issues.append(f"{label}_invalid: {field}")


def _validate_frozen_snapshot_refs(
    root: Path,
    refs: Any,
    issues: list[str],
    details: dict[str, Any],
) -> None:
    """Verify preserved frozen video snapshots under dataset/metadata/versions."""
    if not isinstance(refs, dict) or not refs:
        issues.append("versions_video_retirement_invalid: legacy_frozen_snapshot_refs must be non-empty object")
        return
    verified = 0
    for key in RETIRED_VIDEO_PACK_KEYS:
        entry = refs.get(key)
        if not isinstance(entry, dict):
            issues.append(f"versions_video_retirement_invalid: legacy_frozen_snapshot_refs.{key} missing")
            continue
        snapshot_dir = entry.get("snapshot_dir")
        expected_prefix = "dataset/metadata/versions/"
        if (
            not isinstance(snapshot_dir, str)
            or not snapshot_dir.startswith(expected_prefix)
            or not _safe_rel_path(snapshot_dir.rstrip("/"))
        ):
            issues.append(f"versions_video_retirement_invalid: legacy_frozen_snapshot_refs.{key}.snapshot_dir")
            continue
        files = entry.get("files")
        if not isinstance(files, dict) or not files:
            issues.append(f"versions_video_retirement_invalid: legacy_frozen_snapshot_refs.{key}.files")
            continue
        for relative, spec in files.items():
            if (
                not isinstance(relative, str)
                or not _safe_rel_path(relative)
                or not relative.startswith(snapshot_dir.rstrip("/") + "/")
            ):
                issues.append(f"versions_video_retirement_invalid: legacy_frozen_snapshot_refs.{key}.files path")
                continue
            if (
                not isinstance(spec, dict)
                or not _sha256_str(spec.get("sha256"))
                or not isinstance(spec.get("bytes"), int)
                or isinstance(spec.get("bytes"), bool)
                or spec["bytes"] < 0
            ):
                issues.append(f"versions_video_retirement_invalid: legacy_frozen_snapshot_refs.{key}.files[{relative}]")
                continue
            path = root / relative
            if not path.is_file():
                issues.append(f"frozen_video_snapshot_missing: {relative}")
                continue
            actual_sha = sha256_file(path)
            if actual_sha != spec["sha256"]:
                issues.append(
                    f"frozen_video_snapshot_sha_mismatch: {relative} actual={actual_sha} expected={spec['sha256']}"
                )
                continue
            actual_bytes = path.stat().st_size
            if actual_bytes != spec["bytes"]:
                issues.append(
                    f"frozen_video_snapshot_bytes_mismatch: {relative} actual={actual_bytes} expected={spec['bytes']}"
                )
                continue
            verified += 1
    details["frozen_snapshot_files_verified"] = verified


def _check_archive_files(
    root: Path,
    block: dict[str, Any],
    issues: list[str],
    details: dict[str, Any],
) -> None:
    """Verify archive manifest/verify/restore files when the archive is present.

    Offline/sandbox fixtures may omit the archive; in that case metadata schema
    is still validated without requiring .archive files.
    """
    archive_root = block.get("archive_root")
    manifest = block.get("archive_manifest")
    if not _nonempty_str(archive_root) or not _nonempty_str(manifest):
        return
    archive_root = archive_root.rstrip("/")
    if not _safe_rel_path(archive_root) or not _safe_rel_path(manifest) or not manifest.startswith(archive_root + "/"):
        return
    details["archive_root"] = archive_root
    if not (root / archive_root).exists():
        details["archive_present"] = False
        return
    details["archive_present"] = True
    manifest_path = root / manifest
    expected_sha = block.get("archive_manifest_sha256")
    details["archive_manifest"] = manifest
    details["archive_manifest_sha256"] = expected_sha
    if not manifest_path.is_file():
        issues.append(f"video_retirement_archive_manifest_missing: {manifest}")
    else:
        try:
            _read_json(manifest_path)
        except (OSError, ValueError, UnicodeError) as error:
            issues.append(f"video_retirement_archive_manifest_invalid_json: {manifest}: {error}")
        actual_sha = sha256_file(manifest_path)
        if isinstance(expected_sha, str) and actual_sha == expected_sha:
            details["archive_manifest_verified"] = True
        else:
            issues.append(
                f"video_retirement_archive_manifest_sha_mismatch: {manifest} actual={actual_sha} expected={expected_sha}"
            )
    verify_rel = block.get("archive_verify")
    if _nonempty_str(verify_rel) and _safe_rel_path(verify_rel) and verify_rel.startswith(archive_root + "/"):
        verify_path = root / verify_rel
        expected_verify_sha = block.get("archive_verify_sha256")
        if not verify_path.is_file():
            issues.append(f"video_retirement_archive_verify_missing: {verify_rel}")
        else:
            try:
                _read_json(verify_path)
            except (OSError, ValueError, UnicodeError) as error:
                issues.append(f"video_retirement_archive_verify_invalid_json: {verify_rel}: {error}")
            actual_verify_sha = sha256_file(verify_path)
            if isinstance(expected_verify_sha, str) and actual_verify_sha != expected_verify_sha:
                issues.append(
                    f"video_retirement_archive_verify_sha_mismatch: {verify_rel} "
                    f"actual={actual_verify_sha} expected={expected_verify_sha}"
                )
    restore_rel = block.get("restore_doc")
    if _nonempty_str(restore_rel) and _safe_rel_path(restore_rel) and restore_rel.startswith(archive_root + "/"):
        if not (root / restore_rel).is_file():
            issues.append(f"video_retirement_restore_doc_missing: {restore_rel}")


def _validate_video_retirement(
    root: Path,
    dataset: Path,
    versions: Any,
    statistics: Any,
    checksums: Any,
    issues: list[str],
) -> dict[str, Any]:
    """Validate Round10 video retirement: active videos absent + traceability."""
    details: dict[str, Any] = {
        "active_dataset_videos_absent": not (dataset / RETIRED_VIDEOS_ROOT_NAME).exists(),
        "active_cache_absent": not (root / RETIRED_VIDEOS_CACHE_REL).exists(),
        "versions_declared": False,
        "statistics_declared": False,
        "checksums_declared": False,
        "archive_present": False,
        "archive_root": None,
        "archive_manifest": None,
        "archive_manifest_sha256": None,
        "archive_manifest_verified": False,
        "frozen_snapshot_files_verified": 0,
        "ok": False,
    }
    issue_start = len(issues)
    if not details["active_dataset_videos_absent"]:
        issues.append(f"retired_videos_still_active: dataset/{RETIRED_VIDEOS_ROOT_NAME}")
    if not details["active_cache_absent"]:
        issues.append(f"retired_videos_cache_still_active: {RETIRED_VIDEOS_CACHE_REL}")

    readme_path = dataset / "README.md"
    if readme_path.is_file():
        try:
            readme_text = readme_path.read_text(encoding="utf-8-sig", errors="replace")
        except (OSError, UnicodeError):
            readme_text = ""
        if (
            "originals/goggles/faces/challenge/videos/metadata" in readme_text
            or re.search(r"(?m)^\s{2}videos/\s", readme_text)
        ):
            issues.append("dataset_readme_lists_retired_videos_active")

    archive_block: dict[str, Any] | None = None
    if isinstance(versions, dict):
        conventions = versions.get("path_conventions")
        if isinstance(conventions, dict):
            business_dirs = conventions.get("business_directories")
            if isinstance(business_dirs, list) and RETIRED_VIDEOS_ROOT_NAME in business_dirs:
                issues.append("versions_business_directories_include_retired_videos")
        active_versions = versions.get("active_versions")
        if isinstance(active_versions, dict):
            for key, entry in active_versions.items():
                if key in RETIRED_VIDEO_PACK_KEYS:
                    issues.append(f"versions_active_versions_include_retired_video_pack: {key}")
                    continue
                for text in _iter_json_strings(entry):
                    if _retired_video_path(text):
                        issues.append(f"versions_active_version_references_retired_videos[{key}]: {text}")
                        break
        derived = versions.get("derived_records")
        if isinstance(derived, dict):
            for key, value in derived.items():
                for text in _iter_json_strings(value):
                    if _retired_video_path(text):
                        issues.append(f"versions_derived_records_reference_retired_videos[{key}]: {text}")
        retirement = versions.get("video_retirement")
        if not isinstance(retirement, dict) or not retirement:
            issues.append("versions_video_retirement_missing")
        else:
            details["versions_declared"] = True
            archive_block = retirement
            for field in VIDEO_RETIREMENT_VERSION_REQUIRED_FIELDS:
                if field not in retirement:
                    issues.append(f"versions_video_retirement_invalid: missing {field}")
            if retirement.get("active_removed") is not True:
                issues.append("versions_video_retirement_invalid: active_removed must be true")
            _check_text_fields(
                "versions_video_retirement", retirement, ("retired_at_beijing", "reason", "schema_note"), issues
            )
            _check_archive_declaration("versions_video_retirement", retirement, issues)
            if details.get("archive_root") is None and _nonempty_str(retirement.get("archive_root")):
                details["archive_root"] = retirement["archive_root"]
            _validate_frozen_snapshot_refs(root, retirement.get("legacy_frozen_snapshot_refs"), issues, details)
            archived_paths = retirement.get("archived_paths")
            if not isinstance(archived_paths, dict) or not archived_paths:
                issues.append("versions_video_retirement_invalid: archived_paths")
            else:
                archive_root = retirement.get("archive_root")
                for key, value in archived_paths.items():
                    if (
                        not isinstance(value, str)
                        or not _safe_rel_path(value)
                        or not isinstance(archive_root, str)
                        or not value.startswith(archive_root.rstrip("/") + "/")
                    ):
                        issues.append(f"versions_video_retirement_invalid: archived_paths.{key}")

    if isinstance(statistics, dict) and statistics:
        target_tree = statistics.get("target_tree")
        if isinstance(target_tree, dict):
            root_entries = target_tree.get("root_entries")
            if isinstance(root_entries, list) and RETIRED_VIDEOS_ROOT_NAME in root_entries:
                issues.append("statistics_root_entries_include_retired_videos")
            for key in ("planned_ops_by_category", "planned_ops_by_top_dir"):
                mapping = target_tree.get(key)
                if isinstance(mapping, dict) and RETIRED_VIDEOS_ROOT_NAME in mapping:
                    issues.append(f"statistics_{key}_include_retired_videos")
        if RETIRED_VIDEOS_ROOT_NAME in statistics:
            issues.append("statistics_active_videos_section_present")
        retired = statistics.get("retired_videos")
        if not isinstance(retired, dict) or not retired:
            issues.append("statistics_retired_videos_missing")
        else:
            details["statistics_declared"] = True
            for field in VIDEO_RETIREMENT_STATISTICS_REQUIRED_FIELDS:
                if field not in retired:
                    issues.append(f"statistics_retired_videos_invalid: missing {field}")
            if retired.get("active") is not False:
                issues.append("statistics_retired_videos_invalid: active must be false")
            _check_text_fields("statistics_retired_videos", retired, ("retired_at_beijing", "reason"), issues)
            if retired.get("active_path") != "dataset/videos":
                issues.append("statistics_retired_videos_invalid: active_path")
            for field in ("active_files", "active_bytes"):
                value = retired.get(field)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    issues.append(f"statistics_retired_videos_invalid: {field}")
            _check_archive_declaration("statistics_retired_videos", retired, issues)
            cache_info = retired.get("challenge_videos_cache")
            if not isinstance(cache_info, dict) or not cache_info:
                issues.append("statistics_retired_videos_invalid: challenge_videos_cache")
            frozen_refs = retired.get("frozen_snapshot_refs_preserved")
            if not isinstance(frozen_refs, (list, dict)) or not frozen_refs:
                issues.append("statistics_retired_videos_invalid: frozen_snapshot_refs_preserved")
            if archive_block is None:
                archive_block = retired

    if isinstance(checksums, dict):
        retirement = checksums.get("video_retirement")
        if not isinstance(retirement, dict) or not retirement:
            issues.append("checksums_video_retirement_missing")
        else:
            details["checksums_declared"] = True
            for field in VIDEO_RETIREMENT_CHECKSUMS_REQUIRED_FIELDS:
                if field not in retirement:
                    issues.append(f"checksums_video_retirement_invalid: missing {field}")
            if retirement.get("active_removed") is not True:
                issues.append("checksums_video_retirement_invalid: active_removed must be true")
            _check_text_fields(
                "checksums_video_retirement", retirement, ("retired_at_beijing", "reason", "schema_note"), issues
            )
            _check_archive_declaration("checksums_video_retirement", retirement, issues)
            for field in ("removed_from_active", "retired_cache", "frozen_snapshot_files_preserved"):
                value = retirement.get(field)
                if not isinstance(value, dict) or not value:
                    issues.append(f"checksums_video_retirement_invalid: {field}")
            frozen_refs = retirement.get("frozen_snapshot_refs_preserved")
            if not isinstance(frozen_refs, (list, dict)) or not frozen_refs:
                issues.append("checksums_video_retirement_invalid: frozen_snapshot_refs_preserved")
            if archive_block is None:
                archive_block = retirement
        tree_digests = checksums.get("tree_digests")
        if isinstance(tree_digests, dict) and RETIRED_VIDEOS_ROOT_NAME in tree_digests:
            issues.append("checksums_tree_digests_include_retired_videos")

    if archive_block is not None:
        _check_archive_files(root, archive_block, issues, details)
    details["ok"] = len(issues) == issue_start
    return details


def verify_new_metadata(root: Path) -> dict[str, Any]:
    """Validate new-layout metadata, supporting files and checksum self-checks."""
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    dataset = root / DATASET_REL
    metadata = dataset / "metadata"
    details: dict[str, Any] = {"metadata_dir": "dataset/metadata"}

    versions = _load_json_file(metadata / "versions.json", "metadata/versions.json", issues)
    statistics = _load_json_file(metadata / "statistics.json", "metadata/statistics.json", issues)
    checksums = _load_json_file(metadata / "checksums.json", "metadata/checksums.json", issues)
    exclusions_ok = _check_csv_header(metadata / "exclusions.csv", "metadata/exclusions.csv", issues)
    sources_ok = _check_csv_header(dataset / "originals/sources.csv", "originals/sources.csv", issues)
    details["exclusions_csv_ok"] = exclusions_ok
    details["sources_csv_ok"] = sources_ok

    versions_issue_start = len(issues)
    versions_ok = False
    if isinstance(versions, dict):
        schema = versions.get("schema_version", versions.get("schema"))
        if not isinstance(schema, str) or not schema.strip():
            issues.append("versions_schema_missing")
        serialized = json.dumps(versions, ensure_ascii=False).lower()
        for marker in ("course1000", "challenge200"):
            if marker not in serialized:
                issues.append(f"versions_missing_expected_edition_marker: {marker}")
        indexed = any(
            isinstance(value, (dict, list)) and value
            for key, value in versions.items()
            if key not in {"schema", "schema_version", "generated_at_beijing", "notes", "note"}
        )
        if not indexed:
            issues.append("versions_missing_index_entries")
        if versions.get("draft") is True:
            issues.append("versions_is_draft_not_final")
        status = versions.get("status")
        if isinstance(status, str) and ("draft" in status.lower() or "pending" in status.lower()):
            issues.append(f"versions_status_not_final: {status!r}")
        versions_ok = len(issues) == versions_issue_start
        details["versions_schema"] = schema
    else:
        details["versions_schema"] = None
    details["versions_ok"] = versions_ok

    if isinstance(statistics, dict) and statistics:
        details["statistics_keys"] = sorted(statistics.keys())[:30]
        if statistics.get("draft") is True:
            issues.append("statistics_is_draft_not_final")
        status = statistics.get("status")
        if isinstance(status, str) and ("draft" in status.lower() or "pending" in status.lower()):
            issues.append(f"statistics_status_not_final: {status!r}")
    elif statistics is not None:
        issues.append("statistics_not_nonempty_object")

    if isinstance(checksums, dict):
        if checksums.get("draft") is True:
            issues.append("checksums_is_draft_not_final")
        status = checksums.get("status")
        if isinstance(status, str) and ("draft" in status.lower() or "pending" in status.lower()):
            issues.append(f"checksums_status_not_final: {status!r}")
        target_files = checksums.get("target_files")
        if isinstance(target_files, list):
            for position, item in enumerate(target_files):
                if not isinstance(item, dict):
                    issues.append(f"checksums_target_file_not_object: index={position}")
                    continue
                item_path = item.get("target_path") or item.get("path")
                item_status = str(item.get("status", ""))
                is_self = (
                    item_status == "self_reference_excluded"
                    and isinstance(item_path, str)
                    and item_path.endswith("metadata/checksums.json")
                )
                if is_self:
                    continue
                if item.get("required") is False:
                    continue
                item_sha = item.get("sha256")
                item_bytes = item.get("bytes")
                if not isinstance(item_sha, str) or not SHA256_RE.fullmatch(item_sha.lower()):
                    issues.append(f"checksums_target_sha_missing_or_pending: {item_path!r}")
                if not isinstance(item_bytes, int) or isinstance(item_bytes, bool) or item_bytes < 0:
                    issues.append(f"checksums_target_bytes_invalid: {item_path!r}")
                if item_status and item_status != "generated_verified":
                    issues.append(f"checksums_target_status_not_verified: {item_path!r} status={item_status!r}")

    licenses = _load_json_file(dataset / "originals/licenses.json", "originals/licenses.json", issues)
    if licenses is not None and not isinstance(licenses, (dict, list)):
        issues.append("licenses_json_must_be_object_or_list")

    faces_yaml = dataset / "faces/data.yaml"
    if faces_yaml.is_file():
        try:
            faces_cfg = _load_yaml_mapping(faces_yaml)
        except Exception as error:  # noqa: BLE001
            issues.append(f"faces_data_yaml_invalid: {error}")
        else:
            names = faces_cfg.get("names")
            if not isinstance(names, (list, dict)) or not names:
                issues.append("faces_data_yaml_names_missing")
            path_value = faces_cfg.get("path", ".")
            if not isinstance(path_value, str) or not path_value.strip():
                issues.append("faces_data_yaml_path_invalid")
            else:
                faces_base = (faces_yaml.parent / path_value).resolve()
                if not faces_base.is_dir():
                    repo_relative_base = (root / path_value).resolve()
                    if repo_relative_base.is_dir():
                        faces_base = repo_relative_base
                try:
                    faces_base.relative_to(dataset.resolve())
                except ValueError:
                    issues.append("faces_data_yaml_path_escapes_dataset")
                else:
                    for split in ("train", "val", "test"):
                        split_value = faces_cfg.get(split)
                        if split_value is None and split == "test":
                            # Optional partition: unused splits must not create empty shells.
                            continue
                        if not isinstance(split_value, str) or not split_value.strip():
                            issues.append(f"faces_data_yaml_split_missing: {split}")
                            continue
                        split_dir = (faces_base / split_value).resolve()
                        if not split_dir.exists():
                            split_dir = (root / split_value).resolve()
                        try:
                            split_dir.relative_to(dataset.resolve())
                        except ValueError:
                            issues.append(f"faces_data_yaml_split_escapes_dataset: {split}")
                            continue
                        if not split_dir.is_dir():
                            issues.append(f"faces_data_yaml_split_dir_missing: {split}: {split_value}")
            details["faces_data_yaml"] = {"names_count": len(names) if isinstance(names, (list, dict)) else None}

    checksum_entries = _extract_checksum_entries(checksums) if checksums is not None else []
    if checksums is not None and not checksum_entries:
        issues.append("checksums_no_entries")
    if isinstance(checksums, dict):
        algorithm = checksums.get("algorithm", checksums.get("hash_algorithm"))
        if algorithm is not None and str(algorithm).lower() not in {"sha256", "sha-256"}:
            issues.append(f"checksums_unsupported_algorithm: {algorithm!r}")
    verified_files: list[dict[str, Any]] = []
    checksum_missing: list[dict[str, Any]] = []
    checksum_mismatch: list[dict[str, Any]] = []
    checksum_unsafe: list[dict[str, Any]] = []
    for entry in checksum_entries:
        raw_path = entry.get("path")
        if _retired_video_path(raw_path):
            issues.append(f"checksums_retired_videos_entry_present: {raw_path}")
            continue
        declared_sha = entry.get("sha256")
        if not isinstance(declared_sha, str) or not SHA256_RE.fullmatch(declared_sha):
            issues.append(f"checksum_sha_invalid: {raw_path!r} -> {declared_sha!r}")
            continue
        try:
            target, normalized = _resolve_new_dataset_target(root, raw_path)
        except VerificationError as error:
            checksum_unsafe.append({"path": raw_path, "error": str(error)})
            issues.append(f"checksum_path_unsafe: {raw_path!r}: {error}")
            continue
        if not target.is_file():
            checksum_missing.append({"path": raw_path, "resolved": normalized})
            issues.append(f"checksum_file_missing: {raw_path}")
            continue
        actual_sha = sha256_file(target)
        actual_size = target.stat().st_size
        if actual_sha != declared_sha:
            checksum_mismatch.append(
                {"path": raw_path, "expected_sha256": declared_sha, "actual_sha256": actual_sha}
            )
            issues.append(f"checksum_sha_mismatch: {raw_path} actual={actual_sha} expected={declared_sha}")
        declared_bytes = entry.get("bytes")
        if isinstance(declared_bytes, int) and not isinstance(declared_bytes, bool) and actual_size != declared_bytes:
            checksum_mismatch.append(
                {"path": raw_path, "expected_bytes": declared_bytes, "actual_bytes": actual_size}
            )
            issues.append(f"checksum_size_mismatch: {raw_path} actual={actual_size} expected={declared_bytes}")
        if actual_sha == declared_sha and not (
            isinstance(declared_bytes, int) and not isinstance(declared_bytes, bool) and actual_size != declared_bytes
        ):
            verified_files.append({"path": raw_path, "sha256": actual_sha, "bytes": actual_size})

    if isinstance(checksums, dict) and isinstance(checksums.get("files"), dict):
        counts = checksums.get("counts")
        if isinstance(counts, dict) and "files" in counts:
            declared_files_count = counts.get("files")
            if (
                not isinstance(declared_files_count, int)
                or isinstance(declared_files_count, bool)
                or declared_files_count != len(checksum_entries)
            ):
                issues.append(
                    f"checksums_counts_files_mismatch: declared={declared_files_count!r} entries={len(checksum_entries)}"
                )

    video_retirement = _validate_video_retirement(root, dataset, versions, statistics, checksums, issues)
    details.update(
        {
            "checksum_entries": len(checksum_entries),
            "checksum_verified": len(verified_files),
            "checksum_missing": checksum_missing[:30],
            "checksum_mismatch": checksum_mismatch[:30],
            "checksum_unsafe": checksum_unsafe[:30],
            "checksum_verified_samples": verified_files[:5],
            "video_retirement": video_retirement,
        }
    )
    return _result(issues, warnings, details)


def _read_csv_manifest(root: Path, rel: str) -> tuple[list[str] | None, list[dict[str, str]] | None, list[str]]:
    issues: list[str] = []
    path = root / rel
    if not path.is_file():
        issues.append(f"manifest_missing: {rel}")
        return None, None, issues
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            if not fieldnames or any(not isinstance(name, str) or not name.strip() for name in fieldnames):
                issues.append(f"manifest_header_invalid: {rel}")
                return fieldnames, None, issues
            rows: list[dict[str, str]] = []
            for line_number, row in enumerate(reader, 2):
                if None in row:
                    issues.append(f"manifest_row_extra_columns: {rel} line={line_number}")
                if not any(str(value or "").strip() for value in row.values() if value is not None):
                    continue
                rows.append({key: (value if isinstance(value, str) else "") for key, value in row.items() if isinstance(key, str)})
    except (OSError, UnicodeError, csv.Error) as error:
        issues.append(f"manifest_csv_invalid: {rel}: {error}")
        return None, None, issues
    return fieldnames, rows, issues


def _first_field(fieldnames: list[str], aliases: tuple[str, ...]) -> str | None:
    lowered = {name.strip().lower(): name for name in fieldnames}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _hash_manifest_files(
    root: Path,
    rows: list[dict[str, str]],
    *,
    path_col: str,
    sha_col: str,
    bytes_col: str | None,
    resolver_limit: int | None,
    skip_files: bool,
    label: str,
    id_col: str | None,
) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    issues: list[str] = []
    samples: list[dict[str, str]] = []
    missing: list[dict[str, Any]] = []
    total = len(rows)
    if skip_files:
        for row in rows:
            raw_path = row.get(path_col, "")
            try:
                _resolve_new_dataset_target(root, raw_path)
            except VerificationError as error:
                missing.append({"path": raw_path, "error": str(error)})
                issues.append(f"manifest_path_unsafe[{label}]: {raw_path!r}: {error}")
        return (
            issues,
            samples,
            missing,
            {
                "resolver_mode": "skipped",
                "checked_records": 0,
                "sampling_truncated": False,
                "missing_count": len(missing),
                "size_mismatch_count": 0,
                "sha_mismatch_count": 0,
            },
        )
    indices = set(_select_indices(total, resolver_limit))
    size_mismatches = 0
    sha_mismatches = 0
    for position, row in enumerate(rows):
        raw_path = row.get(path_col, "")
        record_id = str((row.get(id_col) if id_col else None) or f"#{position}")
        try:
            target, normalized = _resolve_new_dataset_target(root, raw_path)
        except VerificationError as error:
            if position in indices:
                missing.append({"id": record_id, "path": raw_path, "error": str(error)})
                issues.append(f"path_resolution_failed[{label}:{record_id}]: {error}")
            continue
        if position not in indices:
            continue
        if not target.is_file():
            missing.append({"id": record_id, "path": raw_path, "resolved": normalized})
            issues.append(f"manifest_path_missing[{label}:{record_id}]: {raw_path}")
            continue
        expected_sha = row.get(sha_col, "").strip().lower()
        expected_bytes = row.get(bytes_col, "").strip() if bytes_col else ""
        if not SHA256_RE.fullmatch(expected_sha):
            issues.append(f"manifest_sha_missing_or_invalid[{label}:{record_id}]: {expected_sha!r}")
        actual_size = target.stat().st_size
        if expected_bytes:
            try:
                expected_int = int(expected_bytes)
            except ValueError:
                issues.append(f"manifest_bytes_invalid[{label}:{record_id}]: {expected_bytes!r}")
            else:
                if actual_size != expected_int:
                    size_mismatches += 1
                    issues.append(
                        f"size_mismatch[{label}:{record_id}]: actual={actual_size} expected={expected_int}"
                    )
        actual_sha = sha256_file(target)
        if SHA256_RE.fullmatch(expected_sha) and actual_sha != expected_sha:
            sha_mismatches += 1
            issues.append(f"sha_mismatch[{label}:{record_id}]: actual={actual_sha} expected={expected_sha}")
        if len(samples) < 5:
            samples.append(
                {"id": record_id, "logical_path": raw_path, "resolved_path": normalized}
            )
    details = {
        "resolver_mode": "full" if resolver_limit is None or resolver_limit <= 0 or resolver_limit >= total else f"sample:{resolver_limit}",
        "checked_records": len(indices) if resolver_limit is None or resolver_limit <= 0 or resolver_limit >= total else len(_select_indices(total, resolver_limit)),
        "sampling_truncated": resolver_limit is not None and 0 < resolver_limit < total,
        "missing_count": len(missing),
        "size_mismatch_count": size_mismatches,
        "sha_mismatch_count": sha_mismatches,
    }
    return issues, samples, missing, details


def verify_goggles_manifest(
    root: Path,
    *,
    resolver_limit: int | None = None,
    skip_files: bool = False,
) -> dict[str, Any]:
    """Verify new-layout course1000/goggles manifest invariants and direct paths."""
    root = Path(root)
    rel = "dataset/goggles/manifest.csv"
    fieldnames, rows, issues = _read_csv_manifest(root, rel)
    warnings: list[str] = []
    details: dict[str, Any] = {"manifest_path": rel, "expected": NEW_DATASET_EXPECTED_GOGGLES}
    if fieldnames is None or rows is None:
        return _result(issues, warnings, details)
    path_col = _first_field(
        fieldnames,
        ("display_path", "goggles_path", "path", "image_path", "relative_path", "file", "image", "target_relpath", "target_path", "relpath", "original_canonical_path"),
    )
    sha_col = _first_field(
        fieldnames,
        ("display_sha256_expected", "display_sha256", "sha256", "sha", "digest", "canonical_sha", "original_sha256"),
    )
    split_col = _first_field(fieldnames, ("split", "partition"))
    label_col = _first_field(fieldnames, ("label", "class", "expected_label", "subtype"))
    group_col = _first_field(fieldnames, ("group", "group_key", "group_id", "group_name"))
    uid_col = _first_field(fieldnames, ("uid", "id", "key"))
    bytes_col = _first_field(fieldnames, ("display_bytes_expected", "display_bytes", "bytes", "size", "size_bytes"))
    for field_name, column, required in (
        ("path", path_col, True),
        ("sha256", sha_col, True),
        ("split", split_col, True),
        ("label", label_col, True),
        ("group", group_col, True),
    ):
        if required and column is None:
            issues.append(f"goggles_manifest_missing_column: {field_name}")
    details["columns"] = {
        "path": path_col,
        "sha256": sha_col,
        "split": split_col,
        "label": label_col,
        "group": group_col,
    }
    if path_col is None or sha_col is None or split_col is None or label_col is None or group_col is None:
        return _result(issues, warnings, details)

    labels: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    split_labels: Counter[str] = Counter()
    groups: dict[str, set[str]] = {}
    seen_paths: set[str] = set()
    seen_shas: set[str] = set()
    duplicate_paths = 0
    duplicate_shas = 0
    invalid_label = 0
    invalid_split = 0
    missing_group = 0
    for position, row in enumerate(rows):
        raw_path = row.get(path_col, "")
        if raw_path in seen_paths:
            duplicate_paths += 1
            issues.append(f"goggles_duplicate_path[{position}]: {raw_path}")
        else:
            seen_paths.add(raw_path)
        sha = row.get(sha_col, "").strip().lower()
        if sha in seen_shas:
            duplicate_shas += 1
            issues.append(f"goggles_duplicate_sha256[{position}]: {sha}")
        else:
            seen_shas.add(sha)
        split = row.get(split_col, "").strip()
        label = row.get(label_col, "").strip()
        group = row.get(group_col, "").strip()
        splits[split] += 1
        labels[label] += 1
        split_labels[f"{split}:{label}"] += 1
        if split not in {"train", "val", "test"}:
            invalid_split += 1
            issues.append(f"goggles_invalid_split[{position}]: {split!r}")
        if label not in {"wearing", "not_wearing"}:
            invalid_label += 1
            issues.append(f"goggles_invalid_label[{position}]: {label!r}")
        if not group:
            missing_group += 1
            issues.append(f"goggles_group_missing[{position}]")
        else:
            groups.setdefault(group, set()).add(split)
    total = len(rows)
    if total != NEW_DATASET_EXPECTED_GOGGLES["total"]:
        issues.append(f"goggles_record_count_mismatch: actual={total} expected={NEW_DATASET_EXPECTED_GOGGLES['total']}")
    if dict(labels) != NEW_DATASET_EXPECTED_GOGGLES["labels"]:
        issues.append(f"goggles_label_counts_mismatch: actual={dict(labels)} expected={NEW_DATASET_EXPECTED_GOGGLES['labels']}")
    if dict(splits) != NEW_DATASET_EXPECTED_GOGGLES["splits"]:
        issues.append(f"goggles_split_counts_mismatch: actual={dict(splits)} expected={NEW_DATASET_EXPECTED_GOGGLES['splits']}")
    if dict(split_labels) != NEW_DATASET_EXPECTED_GOGGLES["split_labels"]:
        issues.append(
            f"goggles_split_label_counts_mismatch: actual={dict(split_labels)} expected={NEW_DATASET_EXPECTED_GOGGLES['split_labels']}"
        )
    if len(groups) != NEW_DATASET_EXPECTED_GOGGLES["groups"]:
        issues.append(
            f"goggles_group_count_mismatch: actual={len(groups)} expected={NEW_DATASET_EXPECTED_GOGGLES['groups']}"
        )
    cross_split = {name: sorted(values) for name, values in groups.items() if len(values) > 1}
    if cross_split:
        issues.append(f"goggles_cross_split_groups: {len(cross_split)}")
    groups_path = root / "dataset/goggles/groups.json"
    groups_file_summary: dict[str, Any] | None = None
    if groups_path.is_file():
        try:
            groups_payload = _read_json(groups_path)
        except (OSError, ValueError) as error:
            issues.append(f"goggles_groups_json_invalid: {error}")
        else:
            if isinstance(groups_payload, dict):
                summary = groups_payload.get("summary")
                if isinstance(summary, dict):
                    groups_file_summary = {
                        key: summary.get(key)
                        for key in ("total_records", "total_groups", "cross_split_groups")
                        if key in summary
                    }
                    if "total_groups" in summary and summary.get("total_groups") != NEW_DATASET_EXPECTED_GOGGLES["groups"]:
                        issues.append(
                            f"goggles_groups_file_total_mismatch: {summary.get('total_groups')!r}"
                        )
                    if "cross_split_groups" in summary and summary.get("cross_split_groups") != 0:
                        issues.append(
                            f"goggles_groups_file_cross_split_mismatch: {summary.get('cross_split_groups')!r}"
                        )
            else:
                issues.append("goggles_groups_json_not_object")
    path_issues, samples, missing, path_details = _hash_manifest_files(
        root,
        rows,
        path_col=path_col,
        sha_col=sha_col,
        bytes_col=bytes_col,
        resolver_limit=resolver_limit,
        skip_files=skip_files,
        label="goggles",
        id_col=uid_col,
    )
    issues.extend(path_issues)
    details.update(
        {
            "total_records": total,
            "labels": dict(labels),
            "splits": dict(splits),
            "split_labels": dict(split_labels),
            "groups_count": len(groups),
            "cross_split_group_count": len(cross_split),
            "duplicate_paths": duplicate_paths,
            "duplicate_shas": duplicate_shas,
            "invalid_labels": invalid_label,
            "invalid_splits": invalid_split,
            "missing_groups": missing_group,
            "groups_file_summary": groups_file_summary,
            "resolved_samples": samples,
            "missing": missing[:30],
            **path_details,
        }
    )
    return _result(issues, warnings, details)


def verify_challenge_manifest(
    root: Path,
    *,
    resolver_limit: int | None = None,
    skip_files: bool = False,
) -> dict[str, Any]:
    """Verify new-layout challenge manifest (200 challenge + 1 fixed regression)."""
    root = Path(root)
    rel = "dataset/challenge/manifest.csv"
    fieldnames, rows, issues = _read_csv_manifest(root, rel)
    warnings: list[str] = []
    details: dict[str, Any] = {"manifest_path": rel, "expected": NEW_DATASET_EXPECTED_CHALLENGE}
    if fieldnames is None or rows is None:
        return _result(issues, warnings, details)
    path_col = _first_field(
        fieldnames,
        ("container_path", "new_path", "display_path", "path", "image_path", "relative_path", "file", "image", "target_relpath", "target_path", "relpath", "original_path"),
    )
    sha_col = _first_field(fieldnames, ("display_sha256_expected", "display_sha256", "sha256", "sha", "digest", "canonical_sha"))
    split_col = _first_field(fieldnames, ("split", "partition"))
    label_col = _first_field(fieldnames, ("expected_label", "label", "class"))
    uid_col = _first_field(fieldnames, ("uid", "id", "key"))
    role_col = _first_field(fieldnames, ("role", "record_type"))
    category_col = _first_field(fieldnames, ("challenge_category", "category", "categories"))
    fixed_col = _first_field(fieldnames, ("is_fixed_regression", "fixed_regression"))
    bytes_col = _first_field(fieldnames, ("display_bytes_expected", "display_bytes", "bytes", "size", "size_bytes"))
    for field_name, column in (
        ("path", path_col),
        ("sha256", sha_col),
        ("split", split_col),
        ("expected_label", label_col),
    ):
        if column is None:
            issues.append(f"challenge_manifest_missing_column: {field_name}")
    details["columns"] = {
        "path": path_col,
        "sha256": sha_col,
        "split": split_col,
        "expected_label": label_col,
        "role": role_col,
        "category": category_col,
    }
    if path_col is None or sha_col is None or split_col is None or label_col is None:
        return _result(issues, warnings, details)

    splits: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    challenge_count = 0
    fixed_count = 0
    seen_paths: set[str] = set()
    seen_shas: set[str] = set()
    duplicate_paths = 0
    duplicate_shas = 0
    for position, row in enumerate(rows):
        raw_path = row.get(path_col, "")
        if raw_path in seen_paths:
            duplicate_paths += 1
            issues.append(f"challenge_duplicate_path[{position}]: {raw_path}")
        else:
            seen_paths.add(raw_path)
        sha = row.get(sha_col, "").strip().lower()
        if sha in seen_shas:
            duplicate_shas += 1
            issues.append(f"challenge_duplicate_sha256[{position}]: {sha}")
        else:
            seen_shas.add(sha)
        role = str(row.get(role_col, "") if role_col else "").lower()
        category = str(row.get(category_col, "") if category_col else "").lower()
        fixed_flag = str(row.get(fixed_col, "") if fixed_col else "").strip().lower()
        uid = str(row.get(uid_col, "") if uid_col else "").upper()
        is_fixed = (
            "fixed_regression" in role
            or "fixed_regression" in category
            or fixed_flag in {"1", "true", "yes"}
            or "M2-FIXED" in uid
            or "SUNFLOWER" in uid
        )
        if is_fixed:
            fixed_count += 1
        else:
            challenge_count += 1
            splits[row.get(split_col, "").strip()] += 1
            labels[row.get(label_col, "").strip()] += 1
            if category_col is not None:
                categories[row.get(category_col, "").strip()] += 1
    total = len(rows)
    expected = NEW_DATASET_EXPECTED_CHALLENGE
    if total != expected["total"]:
        issues.append(f"challenge_record_count_mismatch: actual={total} expected={expected['total']}")
    if challenge_count != expected["challenge"]:
        issues.append(f"challenge_image_count_mismatch: actual={challenge_count} expected={expected['challenge']}")
    if fixed_count != expected["fixed_regression"]:
        issues.append(
            f"challenge_fixed_regression_count_mismatch: actual={fixed_count} expected={expected['fixed_regression']}"
        )
    if dict(splits) != expected["splits"]:
        issues.append(f"challenge_split_counts_mismatch: actual={dict(splits)} expected={expected['splits']}")
    if dict(labels) != expected["labels"]:
        issues.append(f"challenge_label_counts_mismatch: actual={dict(labels)} expected={expected['labels']}")
    path_issues, samples, missing, path_details = _hash_manifest_files(
        root,
        rows,
        path_col=path_col,
        sha_col=sha_col,
        bytes_col=bytes_col,
        resolver_limit=resolver_limit,
        skip_files=skip_files,
        label="challenge",
        id_col=uid_col,
    )
    issues.extend(path_issues)
    details.update(
        {
            "total_records": total,
            "challenge_count": challenge_count,
            "fixed_regression_count": fixed_count,
            "splits": dict(splits),
            "labels": dict(labels),
            "categories": dict(categories),
            "duplicate_paths": duplicate_paths,
            "duplicate_shas": duplicate_shas,
            "resolved_samples": samples,
            "missing": missing[:30],
            **path_details,
        }
    )
    return _result(issues, warnings, details)


# ---------------------------------------------------------------------------
# 3. Path map and resolver
# ---------------------------------------------------------------------------


def _build_resolver_index(entries: list[Any]) -> dict[str, tuple[int, dict[str, Any]]]:
    index: dict[str, tuple[int, dict[str, Any]]] = {}
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        source = entry.get("source_path")
        candidates: list[Any] = [source]
        legacy = entry.get("legacy_paths")
        if isinstance(legacy, list):
            candidates.extend(legacy)
        for candidate in candidates:
            if isinstance(candidate, str) and candidate not in index:
                index[candidate] = (position, entry)
    return index


def resolve_logical_path(
    root: Path,
    path_map: dict[str, Any],
    logical_path: str | Path,
    *,
    index: dict[str, tuple[int, dict[str, Any]]] | None = None,
) -> tuple[Path, dict[str, Any] | None]:
    """Resolve a logical path read-only through entries/prefix_maps/original."""
    relative = _normalize_logical_path(logical_path)
    entries = path_map.get("entries") if isinstance(path_map.get("entries"), list) else []
    lookup = index if index is not None else _build_resolver_index(entries)
    match = lookup.get(relative)
    if match is not None:
        _, entry = match
        candidates: list[str] = []
        for field in ("stable_path", "archive_path", "source_path"):
            candidate = entry.get(field)
            if isinstance(candidate, str) and candidate and candidate not in candidates:
                candidates.append(candidate)
        for candidate in candidates:
            resolved = _root_path(root, candidate)
            if resolved.is_file():
                return resolved, entry
        raise VerificationError(f"Path map entry has no existing target for {relative}: {candidates}")

    prefix_maps = path_map.get("prefix_maps") if isinstance(path_map.get("prefix_maps"), list) else []
    best: dict[str, Any] | None = None
    best_length = -1
    for prefix_map in prefix_maps:
        if not isinstance(prefix_map, dict):
            continue
        prefix = str(prefix_map.get("prefix", "")).replace("\\", "/").rstrip("/")
        if not prefix or not (relative == prefix or relative.startswith(prefix + "/")):
            continue
        excluded = [str(item).replace("\\", "/").rstrip("/") for item in (prefix_map.get("exclude") or [])]
        if any(item and (relative == item or relative.startswith(item + "/")) for item in excluded):
            continue
        if len(prefix) > best_length:
            best = prefix_map
            best_length = len(prefix)
    if best is not None:
        prefix = str(best["prefix"]).replace("\\", "/").rstrip("/")
        target_prefix = str(best["target_prefix"]).replace("\\", "/").rstrip("/")
        suffix = relative[len(prefix) :].lstrip("/")
        target = f"{target_prefix}/{suffix}" if suffix else target_prefix
        resolved = _root_path(root, target)
        if resolved.is_file():
            return resolved, None
        original = _root_path(root, relative)
        if original.is_file():
            return original, None
        raise VerificationError(f"Prefix map target missing for {relative}: {target}")

    original = _root_path(root, relative)
    if original.is_file():
        return original, None
    raise VerificationError(f"Path not found and no path map entry: {relative}")


def verify_path_map(
    root: Path,
    *,
    path_map_rel: str = PATH_MAP_REL,
    expected_sha: str | None = None,
    expected_counts: dict[str, Any] | None = None,
    expected_actions: dict[str, int] | None = None,
    expected_editions: dict[str, int] | None = None,
    expected_prefix_maps: int | None = None,
    expected_course_labels: dict[str, int] | None = None,
    expected_course_splits: dict[str, int] | None = None,
    expected_digest: str | None = None,
    check_prefix_targets: bool = False,
) -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    map_path = root / path_map_rel
    details: dict[str, Any] = {"path": path_map_rel, "exists": map_path.is_file()}
    if not map_path.is_file():
        issues.append(f"path_map_missing: {path_map_rel}")
        return _result(issues, warnings, details)

    actual_sha = sha256_file(map_path)
    details["sha256"] = actual_sha
    details["expected_sha256"] = expected_sha
    details["sha_matches_expected"] = expected_sha is None or actual_sha == expected_sha
    details["bytes"] = map_path.stat().st_size
    if expected_sha is not None and actual_sha != expected_sha:
        issues.append(f"path_map_sha_mismatch: actual={actual_sha} expected={expected_sha}")
    try:
        path_map = _read_json(map_path)
    except (OSError, ValueError) as error:
        issues.append(f"path_map_json_invalid: {error}")
        return _result(issues, warnings, details)
    if not isinstance(path_map, dict):
        issues.append("path_map_root_not_object")
        return _result(issues, warnings, details)

    details["schema_version"] = path_map.get("schema_version")
    details["status"] = path_map.get("status")
    details["dry_run"] = path_map.get("dry_run")
    details["not_applied"] = path_map.get("not_applied")
    details["applied_at_beijing"] = path_map.get("applied_at_beijing")
    details["updated_at_beijing"] = path_map.get("updated_at_beijing")
    if path_map.get("schema_version") not in (None, "dataset_path_map_v1"):
        issues.append(f"path_map_schema_mismatch: {path_map.get('schema_version')}")
    if path_map.get("status") != "applied":
        issues.append(f"path_map_status_not_applied: {path_map.get('status')!r}")
    if path_map.get("dry_run") is not False:
        issues.append(f"path_map_dry_run_must_be_false: {path_map.get('dry_run')!r}")
    if path_map.get("not_applied") is not False:
        issues.append(f"path_map_not_applied_must_be_false: {path_map.get('not_applied')!r}")

    entries_obj = path_map.get("entries")
    prefix_obj = path_map.get("prefix_maps")
    if not isinstance(entries_obj, list):
        issues.append("path_map_entries_not_list")
        entries: list[Any] = []
    else:
        entries = entries_obj
    if not isinstance(prefix_obj, list):
        issues.append("path_map_prefix_maps_not_list")
        prefix_maps: list[Any] = []
    else:
        prefix_maps = prefix_obj

    if "archive_root" in path_map and path_map.get("archive_root") is not None and not _safe_rel_path(path_map.get("archive_root")):
        issues.append(f"path_map_unsafe_archive_root: {path_map.get('archive_root')!r}")

    source_owners: dict[str, int] = {}
    stable_owners: dict[str, int] = {}
    id_owners: dict[str, int] = {}
    legacy_owners: dict[str, int] = {}
    action_counts: Counter[str] = Counter()
    edition_counts: Counter[str] = Counter()
    course_labels: Counter[str] = Counter()
    course_splits: Counter[str] = Counter()
    raw_move_count = 0
    raw_move_bytes = 0
    course_keep_processed = 0
    course_move_raw = 0
    challenge_move_raw = 0
    invalid_paths: list[dict[str, Any]] = []
    duplicate_sources: list[dict[str, Any]] = []
    duplicate_stables: list[dict[str, Any]] = []
    duplicate_ids: list[dict[str, Any]] = []
    legacy_collisions: list[dict[str, Any]] = []

    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            issues.append(f"path_map_entry_not_object: index={position}")
            continue
        entry_id = entry.get("id")
        label = str(entry_id if entry_id is not None else f"#{position}")
        if isinstance(entry_id, str) and entry_id:
            if entry_id in id_owners:
                duplicate_ids.append({"id": entry_id, "first": id_owners[entry_id], "second": position})
                issues.append(f"path_map_duplicate_id: {entry_id}")
            else:
                id_owners[entry_id] = position
        source = entry.get("source_path")
        stable = entry.get("stable_path")
        if not _safe_rel_path(source):
            invalid_paths.append({"id": label, "field": "source_path", "value": source})
            issues.append(f"path_map_unsafe_path[{label}].source_path: {source!r}")
        elif source in source_owners:
            duplicate_sources.append({"value": source, "first": source_owners[source], "second": position})
            issues.append(f"path_map_duplicate_source_path: {source}")
        else:
            source_owners[source] = position
        if not _safe_rel_path(stable):
            invalid_paths.append({"id": label, "field": "stable_path", "value": stable})
            issues.append(f"path_map_unsafe_path[{label}].stable_path: {stable!r}")
        elif stable in stable_owners:
            duplicate_stables.append({"value": stable, "first": stable_owners[stable], "second": position})
            issues.append(f"path_map_duplicate_stable_path: {stable}")
        else:
            stable_owners[stable] = position
        archive = entry.get("archive_path")
        if archive is not None and not _safe_rel_path(archive):
            invalid_paths.append({"id": label, "field": "archive_path", "value": archive})
            issues.append(f"path_map_unsafe_path[{label}].archive_path: {archive!r}")
        legacy = entry.get("legacy_paths")
        if legacy is not None and not isinstance(legacy, list):
            issues.append(f"path_map_legacy_paths_not_list[{label}]")
        elif isinstance(legacy, list):
            for item in legacy:
                if not _safe_rel_path(item):
                    invalid_paths.append({"id": label, "field": "legacy_paths", "value": item})
                    issues.append(f"path_map_unsafe_path[{label}].legacy_paths: {item!r}")
                elif item != source:
                    owner = legacy_owners.get(item)
                    if owner is not None and owner != position:
                        legacy_collisions.append({"path": item, "first": owner, "second": position})
                        issues.append(f"path_map_legacy_path_collision: {item}")
                    else:
                        legacy_owners[item] = position
        provenance = entry.get("provenance_refs")
        if provenance is not None and not isinstance(provenance, list):
            issues.append(f"path_map_provenance_refs_not_list[{label}]")
        elif isinstance(provenance, list):
            for item in provenance:
                if isinstance(item, str) and not _safe_rel_path(item):
                    invalid_paths.append({"id": label, "field": "provenance_refs", "value": item})
                    issues.append(f"path_map_unsafe_path[{label}].provenance_refs: {item!r}")

        action = entry.get("action")
        edition = entry.get("edition")
        role = entry.get("role")
        if isinstance(action, str):
            action_counts[action] += 1
        if isinstance(edition, str):
            edition_counts[edition] += 1
        if edition == "course1000_v1_20261219":
            if isinstance(entry.get("label"), str):
                course_labels[entry["label"]] += 1
            if isinstance(entry.get("split"), str):
                course_splits[entry["split"]] += 1
            if role == "frozen_processed_member" and action == "keep":
                course_keep_processed += 1
            if role == "raw_original" and action == "move":
                course_move_raw += 1
        if isinstance(edition, str) and edition.startswith("challenge200_m2") and role == "raw_original" and action == "move":
            challenge_move_raw += 1
        if role == "raw_original" and action == "move":
            raw_move_count += 1
            raw_bytes = entry.get("bytes")
            if isinstance(raw_bytes, int) and not isinstance(raw_bytes, bool):
                raw_move_bytes += raw_bytes

    prefix_issues: list[str] = []
    prefix_seen: set[str] = set()
    prefix_targets_checked = 0
    for position, prefix_map in enumerate(prefix_maps):
        if not isinstance(prefix_map, dict):
            prefix_issues.append(f"prefix_map_not_object: index={position}")
            issues.append(f"path_map_prefix_map_not_object: index={position}")
            continue
        prefix = prefix_map.get("prefix")
        target_prefix = prefix_map.get("target_prefix")
        if not _safe_rel_path(prefix):
            prefix_issues.append(f"prefix_map_unsafe_prefix: index={position} {prefix!r}")
            issues.append(f"path_map_prefix_map_unsafe_prefix: index={position} {prefix!r}")
        elif prefix in prefix_seen:
            prefix_issues.append(f"prefix_map_duplicate_prefix: {prefix}")
            issues.append(f"path_map_prefix_map_duplicate_prefix: {prefix}")
        else:
            prefix_seen.add(prefix)
        if not _safe_rel_path(target_prefix):
            prefix_issues.append(f"prefix_map_unsafe_target: index={position} {target_prefix!r}")
            issues.append(f"path_map_prefix_map_unsafe_target: index={position} {target_prefix!r}")
        excludes = prefix_map.get("exclude", [])
        if excludes is not None and not isinstance(excludes, list):
            prefix_issues.append(f"prefix_map_exclude_not_list: index={position}")
            issues.append(f"path_map_prefix_map_exclude_not_list: index={position}")
            excludes = []
        for item in excludes or []:
            if not _safe_rel_path(item):
                prefix_issues.append(f"prefix_map_unsafe_exclude: index={position} {item!r}")
                issues.append(f"path_map_prefix_map_unsafe_exclude: index={position} {item!r}")
        if check_prefix_targets and _safe_rel_path(prefix) and _safe_rel_path(target_prefix):
            prefix_targets_checked += 1
            try:
                target_path = _root_path(root, target_prefix)
                original_path = _root_path(root, prefix)
            except VerificationError as error:
                issues.append(f"path_map_prefix_map_escape: {prefix}: {error}")
                continue
            if not target_path.exists():
                issues.append(f"path_map_prefix_target_missing: {prefix} -> {target_prefix}")
            if prefix_map.get("mode") == "archive" and original_path.exists():
                issues.append(f"path_map_prefix_original_still_exists: {prefix}")

    computed_counts: dict[str, Any] = {
        "entries": len(entries),
        "course1000_total": edition_counts.get("course1000_v1_20261219", 0),
        "course1000_keep_processed": course_keep_processed,
        "course1000_move_to_raw_originals": course_move_raw,
        "challenge_images_move_to_raw_originals": challenge_move_raw,
        "raw_originals_files": raw_move_count,
        "raw_originals_bytes": raw_move_bytes,
        "prefix_maps_archived_subdirs": len(prefix_maps),
    }
    declared_counts = path_map.get("counts") if isinstance(path_map.get("counts"), dict) else {}
    if declared_counts:
        if "entries" in declared_counts and declared_counts.get("entries") != len(entries):
            issues.append(
                f"path_map_declared_entries_mismatch: declared={declared_counts.get('entries')} actual={len(entries)}"
            )
        if "prefix_maps_archived_subdirs" in declared_counts and declared_counts.get(
            "prefix_maps_archived_subdirs"
        ) != len(prefix_maps):
            issues.append(
                "path_map_declared_prefix_maps_mismatch: "
                f"declared={declared_counts.get('prefix_maps_archived_subdirs')} actual={len(prefix_maps)}"
            )
        declared_actions = declared_counts.get("entries_by_action")
        if isinstance(declared_actions, dict) and dict(action_counts) != declared_actions:
            issues.append(
                f"path_map_entries_by_action_mismatch: declared={declared_actions} computed={dict(action_counts)}"
            )
        declared_editions = declared_counts.get("entries_by_edition")
        if isinstance(declared_editions, dict) and dict(edition_counts) != declared_editions:
            issues.append(
                f"path_map_entries_by_edition_mismatch: declared={declared_editions} computed={dict(edition_counts)}"
            )
    if expected_actions is not None and dict(action_counts) != expected_actions:
        issues.append(f"path_map_actions_mismatch: actual={dict(action_counts)} expected={expected_actions}")
    if expected_editions is not None and dict(edition_counts) != expected_editions:
        issues.append(f"path_map_editions_mismatch: actual={dict(edition_counts)} expected={expected_editions}")
    if expected_prefix_maps is not None and len(prefix_maps) != expected_prefix_maps:
        issues.append(f"path_map_prefix_maps_count_mismatch: actual={len(prefix_maps)} expected={expected_prefix_maps}")
    if expected_counts is not None:
        for key, expected_value in expected_counts.items():
            if key in computed_counts and computed_counts[key] != expected_value:
                issues.append(
                    f"path_map_count_mismatch[{key}]: computed={computed_counts[key]} expected={expected_value}"
                )
            if declared_counts:
                if key not in declared_counts:
                    issues.append(f"path_map_count_missing_declared[{key}]")
                elif declared_counts.get(key) != expected_value:
                    issues.append(
                        f"path_map_declared_count_mismatch[{key}]: declared={declared_counts.get(key)} expected={expected_value}"
                    )
            elif key not in computed_counts:
                issues.append(f"path_map_count_not_checkable[{key}]")
    if expected_course_labels is not None and dict(course_labels) != expected_course_labels:
        issues.append(f"path_map_course_labels_mismatch: actual={dict(course_labels)} expected={expected_course_labels}")
    if expected_course_splits is not None and dict(course_splits) != expected_course_splits:
        issues.append(f"path_map_course_splits_mismatch: actual={dict(course_splits)} expected={expected_course_splits}")
    invariants = path_map.get("invariants") if isinstance(path_map.get("invariants"), dict) else {}
    if expected_digest is not None:
        before = invariants.get("logical_digest_before")
        after = invariants.get("logical_digest_after")
        if before != expected_digest or after != expected_digest:
            issues.append(
                f"path_map_logical_digest_mismatch: before={before} after={after} expected={expected_digest}"
            )
        for flag in (
            "frozen_manifest_bytes_unchanged",
            "same_sha256_implies_same_stable_path",
            "no_absolute_or_parent_paths",
            "course1000_labels_450_550",
            "course1000_splits_700_150_150",
            "course1000_groups_922_cross_split_0",
            "challenge200_201_paths_mapped_to_raw_originals",
        ):
            if invariants.get(flag) is not True:
                issues.append(f"path_map_invariant_not_true: {flag}={invariants.get(flag)!r}")

    details.update(
        {
            "entries_count": len(entries),
            "prefix_maps_count": len(prefix_maps),
            "entries_by_action": dict(action_counts),
            "entries_by_edition": dict(edition_counts),
            "computed_counts": computed_counts,
            "declared_counts": declared_counts,
            "course1000_labels": dict(course_labels),
            "course1000_splits": dict(course_splits),
            "logical_digest_before": invariants.get("logical_digest_before"),
            "logical_digest_after": invariants.get("logical_digest_after"),
            "duplicate_source_paths": duplicate_sources[:20],
            "duplicate_stable_paths": duplicate_stables[:20],
            "duplicate_ids": duplicate_ids[:20],
            "legacy_path_collisions": legacy_collisions[:20],
            "invalid_paths": invalid_paths[:20],
            "prefix_map_issues": prefix_issues[:20],
            "prefix_targets_checked": prefix_targets_checked,
        }
    )
    return _result(issues, warnings, details)


def verify_mapped_manifest(
    root: Path,
    path_map: dict[str, Any],
    *,
    manifest_rel: str,
    expected_manifest_sha: str | None = None,
    records_key: str = "records",
    extra_records_key: str | None = None,
    expected_count: int | None = None,
    resolver_limit: int | None = None,
    path_key: str = "path",
    id_key: str = "uid",
) -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    manifest_path = root / manifest_rel
    details: dict[str, Any] = {
        "manifest_path": manifest_rel,
        "exists": manifest_path.is_file(),
        "resolver_mode": "full" if resolver_limit is None else f"sample:{resolver_limit}",
    }
    if not manifest_path.is_file():
        issues.append(f"manifest_missing: {manifest_rel}")
        return _result(issues, warnings, details)
    actual_manifest_sha = sha256_file(manifest_path)
    details["manifest_sha256"] = actual_manifest_sha
    details["expected_manifest_sha256"] = expected_manifest_sha
    details["manifest_sha_matches_expected"] = (
        expected_manifest_sha is None or actual_manifest_sha == expected_manifest_sha
    )
    if expected_manifest_sha is not None and actual_manifest_sha != expected_manifest_sha:
        issues.append(
            f"manifest_sha_mismatch: {manifest_rel} actual={actual_manifest_sha} expected={expected_manifest_sha}"
        )
    try:
        payload = _read_json(manifest_path)
    except (OSError, ValueError) as error:
        issues.append(f"manifest_json_invalid: {manifest_rel}: {error}")
        return _result(issues, warnings, details)
    if not isinstance(payload, dict):
        issues.append(f"manifest_root_not_object: {manifest_rel}")
        return _result(issues, warnings, details)
    records_obj = payload.get(records_key)
    records: list[Any] = list(records_obj) if isinstance(records_obj, list) else []
    if not isinstance(records_obj, list):
        issues.append(f"manifest_records_not_list: {manifest_rel}.{records_key}")
    if extra_records_key:
        extra_obj = payload.get(extra_records_key, [])
        if not isinstance(extra_obj, list):
            issues.append(f"manifest_extra_records_not_list: {manifest_rel}.{extra_records_key}")
        else:
            records.extend(extra_obj)
    total = len(records)
    details["total_records"] = total
    if expected_count is not None and total != expected_count:
        issues.append(f"manifest_record_count_mismatch: {manifest_rel} actual={total} expected={expected_count}")

    indices = _select_indices(total, resolver_limit)
    index_set = set(indices)
    details["checked_records"] = len(indices)
    details["sampling_truncated"] = len(indices) < total
    entries = path_map.get("entries") if isinstance(path_map.get("entries"), list) else []
    index = _build_resolver_index(entries)
    missing: list[dict[str, Any]] = []
    size_mismatches: list[dict[str, Any]] = []
    sha_mismatches: list[dict[str, Any]] = []
    entry_sha_mismatches: list[dict[str, Any]] = []
    labels: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    resolved_samples: list[dict[str, str]] = []

    for position in range(total):
        record = records[position]
        if isinstance(record, dict):
            if isinstance(record.get("label"), str):
                labels[record["label"]] += 1
            if isinstance(record.get("split"), str):
                splits[record["split"]] += 1
        if position not in index_set:
            continue
        if not isinstance(record, dict):
            issues.append(f"manifest_record_not_object: {manifest_rel}[{position}]")
            continue
        record_id = str(record.get(id_key) or f"#{position}")
        logical = record.get(path_key)
        if not isinstance(logical, str) or not logical:
            issues.append(f"logical_path_missing[{record_id}]: {logical!r}")
            missing.append({"id": record_id, "path": logical})
            continue
        try:
            resolved, matched_entry = resolve_logical_path(root, path_map, logical, index=index)
        except VerificationError as error:
            message = str(error)
            issues.append(f"path_resolution_failed[{record_id}]: {message}")
            missing.append({"id": record_id, "path": logical, "error": message})
            continue
        expected_sha = record.get("sha256")
        expected_bytes = record.get("bytes")
        entry_bytes = matched_entry.get("bytes") if isinstance(matched_entry, dict) else None
        if matched_entry is not None and isinstance(matched_entry.get("sha256"), str) and isinstance(expected_sha, str):
            if matched_entry["sha256"] != expected_sha:
                entry_sha_mismatches.append(
                    {
                        "id": record_id,
                        "path": logical,
                        "entry_sha256": matched_entry["sha256"],
                        "manifest_sha256": expected_sha,
                    }
                )
                issues.append(f"path_map_entry_sha_mismatch[{record_id}]: {matched_entry['sha256']} != {expected_sha}")
        try:
            size = resolved.stat().st_size
        except OSError as error:
            issues.append(f"resolved_stat_failed[{record_id}]: {error}")
            missing.append({"id": record_id, "path": logical, "error": str(error)})
            continue
        if isinstance(expected_bytes, int) and not isinstance(expected_bytes, bool) and size != expected_bytes:
            size_mismatches.append({"id": record_id, "expected": expected_bytes, "actual": size})
            issues.append(f"size_mismatch[{record_id}]: actual={size} expected={expected_bytes}")
        if isinstance(entry_bytes, int) and not isinstance(entry_bytes, bool) and size != entry_bytes:
            size_mismatches.append({"id": record_id, "source": "path_map", "expected": entry_bytes, "actual": size})
            issues.append(f"size_mismatch[{record_id}]: path_map expects {entry_bytes} actual={size}")
        actual_sha = sha256_file(resolved)
        if not isinstance(expected_sha, str) or not expected_sha:
            issues.append(f"manifest_record_sha_missing[{record_id}]")
        elif actual_sha != expected_sha:
            sha_mismatches.append({"id": record_id, "expected": expected_sha, "actual": actual_sha})
            issues.append(f"sha_mismatch[{record_id}]: actual={actual_sha} expected={expected_sha}")
        if len(resolved_samples) < 5:
            try:
                relative_resolved = resolved.relative_to(root.resolve()).as_posix()
            except ValueError:
                relative_resolved = resolved.as_posix()
            resolved_samples.append({"id": record_id, "logical_path": logical, "resolved_path": relative_resolved})

    details.update(
        {
            "labels": dict(labels),
            "splits": dict(splits),
            "missing_count": len(missing),
            "size_mismatch_count": len(size_mismatches),
            "sha_mismatch_count": len(sha_mismatches),
            "entry_sha_mismatch_count": len(entry_sha_mismatches),
            "missing": missing[:30],
            "size_mismatches": size_mismatches[:30],
            "sha_mismatches": sha_mismatches[:30],
            "entry_sha_mismatches": entry_sha_mismatches[:30],
            "resolved_samples": resolved_samples,
        }
    )
    return _result(issues, warnings, details)


# ---------------------------------------------------------------------------
# 4. M4 candidate weight
# ---------------------------------------------------------------------------


def check_m4_candidate(
    root: Path,
    *,
    result_dir_rel: str = M4_CANDIDATE["result_dir"],
    candidate_rel: str = M4_CANDIDATE["path"],
    candidate_sha: str = M4_CANDIDATE["sha256"],
    weights_rel: str = "weights",
    active_classifier_rel: str = "weights/goggles.pt",
) -> dict[str, Any]:
    """Verify the E06 seed123 demo-selected classifier is the active standard weight.

    The candidate source in ``results/`` must exist with the expected SHA, and
    ``weights/goggles.pt`` must be the single byte-identical active copy.  Extra
    copies elsewhere under ``weights/`` fail closed so the demo directory stays
    single-model and the manifest/loader cannot silently pick another weight.
    """
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    result_dir = root / result_dir_rel
    candidate_path = root / candidate_rel
    weights_dir = root / weights_rel
    result_dir_exists = result_dir.is_dir()
    if not result_dir_exists:
        issues.append(f"m4_result_dir_missing: {result_dir_rel}")
    candidate_exists = candidate_path.is_file()
    actual_candidate_sha = sha256_file(candidate_path) if candidate_exists else None
    candidate_matches = bool(candidate_exists and actual_candidate_sha == candidate_sha)
    if not candidate_exists:
        issues.append(f"m4_candidate_missing: {candidate_rel}")
    elif not candidate_matches:
        issues.append(
            f"m4_candidate_sha_mismatch: {candidate_rel} actual={actual_candidate_sha} expected={candidate_sha}"
        )
    weights_files: list[dict[str, Any]] = []
    matches_in_weights: list[dict[str, str]] = []
    active_match = False
    if weights_dir.is_dir():
        for path in sorted(p for p in weights_dir.rglob("*") if p.is_file()):
            try:
                digest = sha256_file(path)
            except OSError as error:
                issues.append(f"weights_file_unreadable: {path}: {error}")
                continue
            relative = path.relative_to(root).as_posix()
            weights_files.append({"path": relative, "sha256": digest, "bytes": path.stat().st_size})
            if digest == candidate_sha:
                matches_in_weights.append({"path": relative, "sha256": digest})
                if relative == active_classifier_rel:
                    active_match = True
                else:
                    issues.append(
                        f"m4_candidate_duplicate_in_weights: {relative} sha256={digest} (expected only {active_classifier_rel})"
                    )
        if not active_match:
            issues.append(
                f"m4_candidate_not_active_demo_weight: {active_classifier_rel} does not match {candidate_sha}"
            )
    else:
        issues.append(f"weights_dir_missing: {weights_rel}")
    details = {
        "result_dir": result_dir_rel,
        "result_dir_exists": result_dir_exists,
        "candidate_path": candidate_rel,
        "candidate_exists": candidate_exists,
        "candidate_expected_sha256": candidate_sha,
        "candidate_actual_sha256": actual_candidate_sha,
        "candidate_matches_expected": candidate_matches,
        "weights_dir": weights_rel,
        "weights_files_scanned": len(weights_files),
        "weights_files": weights_files,
        "candidate_sha_found_in_weights": matches_in_weights,
        "active_classifier_rel": active_classifier_rel,
        "active_match": active_match,
    }
    return _result(issues, warnings, details)


# ---------------------------------------------------------------------------
# 5. Git protection / ignore rules / tracked files
# ---------------------------------------------------------------------------


def check_gitignore(root: Path, *, gitignore_rel: str = ".gitignore") -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    path = root / gitignore_rel
    patterns: list[str] = []
    if not path.is_file():
        issues.append(f"gitignore_missing: {gitignore_rel}")
        return _result(issues, warnings, {"path": gitignore_rel, "exists": False})
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(line)

    def covers(rel_dir: str) -> bool:
        for pattern in patterns:
            if pattern.startswith("!"):
                continue
            candidate = pattern.lstrip("/")
            if candidate.endswith("/**"):
                candidate = candidate[:-3]
            elif candidate.endswith("/*"):
                candidate = candidate[:-2]
            candidate = candidate.rstrip("/")
            if candidate == rel_dir:
                return True
        return False

    missing_dirs = [rel_dir for rel_dir in PROTECTED_IGNORE_DIRS if not covers(rel_dir)]
    for rel_dir in missing_dirs:
        issues.append(f"gitignore_missing_rule_for: {rel_dir}/")
    missing_negations: list[str] = []
    for rel_file in REQUIRED_IGNORE_NEGATIONS:
        found = False
        for pattern in patterns:
            if not pattern.startswith("!"):
                continue
            candidate = pattern[1:].lstrip("/")
            if candidate == rel_file:
                found = True
                break
        if not found:
            missing_negations.append(rel_file)
            warnings.append(f"gitignore_missing_negation_for: {rel_file}")
    return _result(
        issues,
        warnings,
        {
            "path": gitignore_rel,
            "exists": True,
            "pattern_count": len(patterns),
            "required_dirs": list(PROTECTED_IGNORE_DIRS),
            "missing_dirs": missing_dirs,
            "missing_negations": missing_negations,
        },
    )


def _protected_category(path: str) -> str | None:
    normalized = path.replace("\\", "/")
    if normalized in ALLOWED_TRACKED_PROTECTED:
        return None
    for prefix, category in PROTECTED_TRACKED_PREFIXES.items():
        if normalized.startswith(prefix):
            return category
    for exact, category in PROTECTED_TRACKED_EXACT.items():
        if normalized == exact:
            return category
    if normalized.endswith(".log") or normalized.endswith(".part"):
        return "runtime_artifact"
    return None


def check_tracked_files(tracked_files: list[str] | tuple[str, ...]) -> dict[str, Any]:
    issues: list[str] = []
    violations: list[dict[str, str]] = []
    allowed: list[str] = []
    normalized = sorted({str(p).replace("\\", "/") for p in tracked_files})
    for path in normalized:
        category = _protected_category(path)
        if category is None:
            if path in ALLOWED_TRACKED_PROTECTED:
                allowed.append(path)
            continue
        violations.append({"path": path, "category": category})
        issues.append(f"protected_path_tracked_in_git[{category}]: {path}")
    return _result(
        issues,
        [],
        {
            "tracked_count": len(normalized),
            "violations": violations,
            "allowed_protected": allowed,
        },
    )


def _run_git(root: Path, args: list[str]) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except (OSError, subprocess.SubprocessError) as error:
        return -1, "", str(error)


def _split_nul(output: str) -> list[str]:
    return [item for item in output.split("\0") if item]


def _parse_git_status_z(output: str) -> list[dict[str, str]]:
    parts = output.split("\0")
    entries: list[dict[str, str]] = []
    index = 0
    while index < len(parts):
        record = parts[index]
        index += 1
        if not record:
            continue
        if len(record) < 4:
            entries.append({"status": record.strip(), "path": ""})
            continue
        status = record[:2]
        path = record[3:]
        entries.append({"status": status, "path": path})
        if "R" in status or "C" in status:
            # -z rename/copy entries carry an extra original-path token.
            index += 1
    return entries


def get_git_info(root: Path) -> dict[str, Any]:
    root = Path(root)
    code, out, err = _run_git(root, ["rev-parse", "--is-inside-work-tree"])
    if code != 0 or out.strip() != "true":
        return {"available": False, "error": (err or out).strip() or f"exit={code}"}
    head_code, head_out, head_err = _run_git(root, ["rev-parse", "HEAD"])
    branch_code, branch_out, branch_err = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    status_code, status_out, status_err = _run_git(root, ["status", "--porcelain=v1", "-z", "-uall"])
    if status_code != 0:
        return {"available": False, "error": (status_err or "git status failed").strip()}
    entries = _parse_git_status_z(status_out)
    tracked_changes = [
        {"status": item["status"], "path": item["path"]} for item in entries if item["status"] != "??"
    ]
    untracked = sorted(item["path"] for item in entries if item["status"] == "??")
    staged = [item for item in tracked_changes if item["status"][:1] not in (" ", "?")]
    modified = sum(1 for item in tracked_changes if "M" in item["status"])
    deleted = sum(1 for item in tracked_changes if "D" in item["status"])
    added = sum(1 for item in tracked_changes if "A" in item["status"])
    renamed = sum(1 for item in tracked_changes if "R" in item["status"])
    inventory_sha = hashlib.sha256("\n".join(untracked).encode("utf-8")).hexdigest()
    return {
        "available": True,
        "head": head_out.strip() if head_code == 0 else None,
        "branch": branch_out.strip() if branch_code == 0 else None,
        "head_error": (head_err or "").strip() or None,
        "branch_error": (branch_err or "").strip() or None,
        "worktree_status_summary": {
            "dirty": bool(entries),
            "total_entries": len(entries),
            "tracked_change_entries": len(tracked_changes),
            "staged_entries": len(staged),
            "modified": modified,
            "deleted": deleted,
            "added": added,
            "renamed": renamed,
            "untracked": len(untracked),
        },
        "dirty_tracked_files": sorted(tracked_changes, key=lambda item: (item["status"], item["path"])),
        "staged_files": sorted(item["path"] for item in staged),
        "untracked_files": untracked,
        "untracked_inventory_sha256": inventory_sha,
        "untracked_protected_identifiers": untracked,
        "ignored_local_assets_present": {
            name: (root / name).exists()
            for name in ("dataset", "weights", "results", ".archive", ".cache", "docs/change_logs", "configs/local.yaml")
        },
    }


def verify_git_protection(
    root: Path,
    *,
    tracked_files: list[str] | tuple[str, ...] | None = None,
    skip_git: bool = False,
) -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    ignore_result = check_gitignore(root)
    issues.extend(ignore_result["issues"])
    warnings.extend(ignore_result["warnings"])
    details: dict[str, Any] = {"gitignore": ignore_result["details"]}
    if skip_git:
        warnings.append("git_checks_skipped_by_option")
        details["tracked"] = {"skipped": True}
        details["staged"] = {"skipped": True}
        details["git"] = {"available": False, "skipped": True}
        return _result(issues, warnings, details)
    if tracked_files is not None:
        tracked_result = check_tracked_files(tracked_files)
        issues.extend(tracked_result["issues"])
        details["tracked"] = tracked_result["details"]
        details["staged"] = {"files": [], "violations": [], "source": "injected tracked_files"}
        git_info = get_git_info(root)
        details["git"] = git_info
        return _result(issues, warnings, details)

    git_info = get_git_info(root)
    details["git"] = git_info
    if not git_info.get("available"):
        issues.append(f"git_unavailable: {git_info.get('error')}")
        details["tracked"] = {"checked": False}
        details["staged"] = {"checked": False}
        return _result(issues, warnings, details)

    code, out, err = _run_git(root, ["ls-files", "--cached", "-z"])
    if code != 0:
        issues.append(f"git_ls_files_failed: {(err or out).strip()}")
        details["tracked"] = {"checked": False}
        details["staged"] = {"checked": False}
        return _result(issues, warnings, details)
    tracked = sorted(_split_nul(out))
    tracked_result = check_tracked_files(tracked)
    issues.extend(tracked_result["issues"])
    details["tracked"] = tracked_result["details"]

    staged_code, staged_out, staged_err = _run_git(root, ["diff", "--cached", "--name-only", "-z"])
    if staged_code != 0:
        issues.append(f"git_staged_list_failed: {(staged_err or staged_out).strip()}")
        staged_files: list[str] = []
        staged_violations: list[dict[str, str]] = []
    else:
        staged_files = sorted(_split_nul(staged_out))
        staged_violations = []
        for path in staged_files:
            category = _protected_category(path)
            if category is not None:
                staged_violations.append({"path": path, "category": category})
                issues.append(f"protected_path_staged_in_git[{category}]: {path}")
    details["staged"] = {
        "files": staged_files,
        "violations": staged_violations,
        "checked": True,
    }
    return _result(issues, warnings, details)


# ---------------------------------------------------------------------------
# 6. Config / experiment naming
# ---------------------------------------------------------------------------


def validate_r5_experiment_name(name: object, *, allow_e08: bool = False) -> dict[str, Any]:
    """Validate the Round5 explicit experiment-name convention (aligned with R5-05)."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("Experiment name must be a non-empty string without surrounding whitespace")
    lowered = name.lower()
    if lowered in {"auto", "debug"} or "debug" in lowered:
        raise ValueError("Automatic/debug experiment names are disabled; use an explicit course1000_r5_e07..e12 name")
    match = R5_EXPERIMENT_NAME_RE.fullmatch(name)
    if not match:
        raise ValueError(
            "Experiment name must match course1000_r5_e(07|08|09|10|11|12)[a-z0-9_]*_s<seed>"
        )
    code, seed_text = match.group(1), match.group(2)
    if seed_text != str(int(seed_text)):
        raise ValueError("Seed suffix must be a canonical non-negative integer (no leading zeros)")
    if code == "08" and not allow_e08:
        raise ValueError("E08 eye-crop is explicitly not selected in Round5 (hold_do_not_run)")
    return {"experiment_name": name, "experiment_code": f"e{code}", "stage": f"E{code}", "seed_suffix": int(seed_text)}


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a YAML mapping")
    return value


def _check_name_fields(config: dict[str, Any], label: str, issues: list[str]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def inspect(field: str, value: Any) -> None:
        if value is None:
            found.append({"field": field, "value": None, "ok": True})
            return
        if not isinstance(value, str) or not value or value != value.strip():
            issues.append(f"config_name_invalid[{label}.{field}]: {value!r}")
            found.append({"field": field, "value": value, "ok": False})
            return
        lowered = value.lower()
        if "auto" in lowered or "debug" in lowered:
            issues.append(f"config_name_auto_or_debug_disabled[{label}.{field}]: {value!r}")
            found.append({"field": field, "value": value, "ok": False})
            return
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            issues.append(f"config_name_charset_invalid[{label}.{field}]: {value!r}")
            found.append({"field": field, "value": value, "ok": False})
            return
        found.append({"field": field, "value": value, "ok": True})

    if "name" in config:
        inspect("name", config.get("name"))
    if "experiment" in config:
        inspect("experiment", config.get("experiment"))
    for section in ("train", "face_train", "face_val"):
        block = config.get(section)
        if isinstance(block, dict) and "name" in block:
            inspect(f"{section}.name", block.get("name"))
    return found


def check_configs(
    root: Path,
    *,
    configs_dir_rel: str = "configs/experiments/course1000",
    required_configs: tuple[str, ...] | list[str] = REQUIRED_COURSE1000_CONFIGS,
    check_base_configs: bool = True,
) -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    configs_dir = root / configs_dir_rel
    config_entries: list[dict[str, Any]] = []
    missing_required: list[str] = []
    names_seen: dict[str, str] = {}
    r5_config_entries: list[dict[str, Any]] = []
    if not configs_dir.is_dir():
        issues.append(f"config_dir_missing: {configs_dir_rel}")
    else:
        present_names = sorted(path.name for path in configs_dir.glob("*.yaml"))
        missing_required = [name for name in required_configs if name not in present_names]
        for name in missing_required:
            issues.append(f"required_config_missing: {configs_dir_rel}/{name}")
        extra = [name for name in present_names if name not in required_configs]
        if extra:
            warnings.append(f"extra_course1000_configs_present: {extra}")
        for filename in present_names:
            path = configs_dir / filename
            info: dict[str, Any] = {"file": filename, "path": f"{configs_dir_rel}/{filename}", "ok": True}
            try:
                config = _load_yaml_mapping(path)
            except Exception as error:  # noqa: BLE001 - report parse errors as check issues
                issues.append(f"config_parse_error[{filename}]: {error}")
                info["ok"] = False
                config_entries.append(info)
                continue
            name = config.get("name")
            stage = config.get("stage")
            seed = config.get("seed")
            experiment_id = config.get("experiment_id")
            info.update({"name": name, "stage": stage, "seed": seed})
            if experiment_id is not None:
                info["experiment_id"] = experiment_id
            expected_stage: str | None = None
            is_r5_config = False
            if not isinstance(name, str) or not name or name != name.strip():
                issues.append(f"config_name_missing_or_invalid[{filename}]: {name!r}")
                info["ok"] = False
            else:
                lowered = name.lower()
                if "auto" in lowered or "debug" in lowered:
                    issues.append(f"config_name_auto_or_debug_disabled[{filename}]: {name!r}")
                    info["ok"] = False
                if "e08" in lowered:
                    issues.append(f"e08_must_not_be_selected[{filename}]: {name}")
                    info["ok"] = False
                old_match = COURSE1000_NAME_RE.fullmatch(name)
                if old_match:
                    expected_stage = f"E0{old_match.group(1)}"
                    if isinstance(stage, str) and re.fullmatch(r"E0[0-6]", stage) and int(old_match.group(1)) != int(stage[1:]):
                        issues.append(f"config_name_stage_mismatch[{filename}]: name={name!r} stage={stage!r}")
                        info["ok"] = False
                else:
                    try:
                        parsed = validate_r5_experiment_name(name)
                    except ValueError as error:
                        if "E08" in str(error) and "e08_must_not_be_selected" not in " ".join(issues):
                            issues.append(f"e08_must_not_be_selected[{filename}]: {name}")
                        else:
                            issues.append(f"config_name_pattern_invalid[{filename}]: {name!r}: {error}")
                        info["ok"] = False
                    else:
                        is_r5_config = True
                        expected_stage = parsed["stage"]
                        r5_config_entries.append(
                            {
                                "file": filename,
                                "name": name,
                                "stage": parsed["stage"],
                                "seed_suffix": parsed["seed_suffix"],
                                "seed": seed,
                                "experiment_id": experiment_id,
                            }
                        )
                        if type(seed) is not int or seed != parsed["seed_suffix"]:
                            issues.append(
                                f"r5_config_seed_suffix_mismatch[{filename}]: name={name!r} seed={seed!r}"
                            )
                            info["ok"] = False
                        if stage is not None and stage != parsed["stage"]:
                            issues.append(
                                f"r5_config_stage_mismatch[{filename}]: name={name!r} stage={stage!r}"
                            )
                            info["ok"] = False
                        if experiment_id is not None and experiment_id != parsed["stage"]:
                            issues.append(
                                f"r5_config_experiment_id_mismatch[{filename}]: name={name!r} experiment_id={experiment_id!r}"
                            )
                            info["ok"] = False
                if name in names_seen:
                    issues.append(f"config_name_duplicate[{filename}]: {name} also in {names_seen[name]}")
                    info["ok"] = False
                else:
                    names_seen[name] = filename
            if expected_stage is None:
                if not isinstance(stage, str) or not re.fullmatch(r"E0[0-6]|E(0[7-9]|1[0-2])", stage):
                    issues.append(f"config_stage_invalid_or_e08[{filename}]: {stage!r}")
                    info["ok"] = False
            else:
                if stage != expected_stage:
                    issues.append(f"config_stage_invalid_or_e08[{filename}]: {stage!r} expected={expected_stage!r}")
                    info["ok"] = False
                if not filename.lower().startswith(expected_stage.lower() + "_"):
                    issues.append(f"config_filename_stage_mismatch[{filename}]: stage={expected_stage}")
                    info["ok"] = False
                if not is_r5_config and isinstance(name, str) and not name.startswith(
                    f"course1000_{expected_stage.lower()}_"
                ):
                    issues.append(
                        f"config_name_stage_prefix_mismatch[{filename}]: name={name!r} stage={expected_stage!r}"
                    )
                    info["ok"] = False
                if expected_stage.upper() == "E06" and isinstance(name, str):
                    suffix = re.search(r"_seed([0-9]+)$", name)
                    if not suffix:
                        issues.append(f"e06_name_missing_seed_suffix[{filename}]: {name!r}")
                        info["ok"] = False
                    elif type(seed) is not int or int(suffix.group(1)) != seed:
                        issues.append(f"e06_name_seed_mismatch[{filename}]: name={name!r} seed={seed!r}")
                        info["ok"] = False
            if isinstance(stage, str) and (stage.upper() == "E08" or "e08" in filename.lower()):
                if not any(issue.startswith("e08_must_not_be_selected") for issue in issues):
                    issues.append(f"e08_must_not_be_selected[{filename}]")
                info["ok"] = False
            config_entries.append(info)
        for expected_name in ("course1000_e06_seed42", "course1000_e06_seed123", "course1000_e06_seed777"):
            if expected_name not in names_seen:
                issues.append(f"required_e06_seed_config_missing: {expected_name}")

    base_configs: list[dict[str, Any]] = []
    if check_base_configs:
        for rel in ("configs/goggles_yolo.yaml", "configs/local.example.yaml"):
            path = root / rel
            if not path.is_file():
                issues.append(f"base_config_missing: {rel}")
                continue
            try:
                config = _load_yaml_mapping(path)
            except Exception as error:  # noqa: BLE001
                issues.append(f"base_config_parse_error[{rel}]: {error}")
                continue
            fields = _check_name_fields(config, rel, issues)
            base_configs.append({"path": rel, "fields": fields})
        local_path = root / "configs/local.yaml"
        if local_path.is_file():
            try:
                config = _load_yaml_mapping(local_path)
            except Exception as error:  # noqa: BLE001
                issues.append(f"local_config_parse_error[configs/local.yaml]: {error}")
            else:
                fields = _check_name_fields(config, "configs/local.yaml", issues)
                for item in fields:
                    if item["field"] in ("train.name", "face_train.name", "face_val.name", "experiment") and item["value"] is None:
                        warnings.append(f"local_config_name_unset[configs/local.yaml.{item['field']}]")
                base_configs.append({"path": "configs/local.yaml", "fields": fields, "ignored": True})

    e07_entry = next(
        (item for item in r5_config_entries if item.get("stage") == "E07" and item.get("file") == "e07_augment_r5.yaml"),
        None,
    )
    r5_checks: dict[str, Any] = {
        "checked": True,
        "source": "configs/experiments/course1000/*.yaml",
        "r5_configs": r5_config_entries,
        "active_e07": e07_entry,
        "e08_selected": any(
            "e08_must_not_be_selected" in issue or "r5_e08_" in issue for issue in issues
        ),
    }
    details = {
        "configs_dir": configs_dir_rel,
        "required_configs": list(required_configs),
        "missing_required": missing_required,
        "configs": config_entries,
        "names": sorted(names_seen),
        "base_configs": base_configs,
        "r5_checks": r5_checks,
        "e08_selected": bool(r5_checks.get("e08_selected")),
    }
    return _result(issues, warnings, details)


# ---------------------------------------------------------------------------
# 7. Aggregate manifest and output
# ---------------------------------------------------------------------------


def verify_assets(
    root: Path,
    *,
    resolver_limit: int | None = None,
    skip_resolver: bool = False,
    skip_git: bool = False,
    check_release_docs: bool = True,
    tracked_files: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    checks: dict[str, dict[str, Any]] = {}
    checks["release_weights"] = check_release_weights(root, check_release_docs=check_release_docs)
    checks["new_structure"] = verify_physical_structure(root)
    checks["new_metadata"] = verify_new_metadata(root)
    checks["frozen_snapshots"] = check_frozen_metadata(root, expected=FROZEN_SNAPSHOT_EXPECTED)
    if skip_resolver:
        for key in ("goggles_manifest", "challenge_manifest"):
            checks[key] = {
                "ok": True,
                "status": "skipped",
                "issues": [],
                "warnings": [f"{key}_check_skipped_by_option"],
                "details": {"skipped": True},
            }
    else:
        checks["goggles_manifest"] = verify_goggles_manifest(root, resolver_limit=resolver_limit)
        checks["challenge_manifest"] = verify_challenge_manifest(root, resolver_limit=resolver_limit)
    checks["m4_candidate"] = check_m4_candidate(root)
    checks["configs"] = check_configs(root)
    checks["git_protection"] = verify_git_protection(root, tracked_files=tracked_files, skip_git=skip_git)

    failed = [name for name, result in checks.items() if not result.get("ok")]
    warned = [name for name, result in checks.items() if result.get("warnings")]
    all_issues = [f"[{name}] {issue}" for name, result in checks.items() for issue in result.get("issues", [])]
    all_warnings = [f"[{name}] {warning}" for name, result in checks.items() for warning in result.get("warnings", [])]
    overall_status = "fail" if failed else ("pass_with_warnings" if all_warnings else "pass")

    git_details = checks["git_protection"]["details"].get("git", {})
    notes = [
        "Read-only verification: no training, GPU use, inference, dataset evaluation, or writes to data/weights/results/docs/tracked files.",
        "Local ignored assets are checked in place and are never staged or committed by this script.",
        "Existing uncommitted working-tree changes and untracked files are reported, not modified.",
        "New-layout paths are resolved directly inside dataset/ without path_map, archive or cache fallbacks; old path_map checks are historical reproduction only.",
        "Report writing is disabled unless an output directory is supplied; inside the repository only the .cache/dataset_work/validation/ tree is allowed (default .cache/dataset_work/validation/verify_r5_assets/).",
    ]
    if git_details.get("available") and git_details.get("worktree_status_summary", {}).get("dirty"):
        notes.append(
            "Working tree has pre-existing changes/untracked files (preserved); see code_version.untracked_protected_identifiers."
        )

    metadata_details = checks["new_metadata"]["details"]
    structure_details = checks["new_structure"]["details"]
    manifest_inventory: dict[str, Any] = {}
    for key in ("goggles_manifest", "challenge_manifest"):
        detail = checks[key]["details"]
        manifest_inventory[key] = {
            "manifest_path": detail.get("manifest_path"),
            "total_records": detail.get("total_records"),
            "labels": detail.get("labels"),
            "splits": detail.get("splits"),
            "groups_count": detail.get("groups_count"),
            "cross_split_group_count": detail.get("cross_split_group_count"),
            "checked_records": detail.get("checked_records"),
            "resolver_mode": detail.get("resolver_mode"),
            "missing_count": detail.get("missing_count"),
            "size_mismatch_count": detail.get("size_mismatch_count"),
            "sha_mismatch_count": detail.get("sha_mismatch_count"),
            "exists": not any(
                issue.startswith(f"manifest_missing: {detail.get('manifest_path')}") for issue in checks[key].get("issues", [])
            )
            if detail.get("manifest_path")
            else None,
        }
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "generated_at_beijing": beijing_now(),
        "project_root": root.as_posix(),
        "overall_status": overall_status,
        "summary": {
            "checks_total": len(checks),
            "checks_failed": failed,
            "checks_warned": warned,
            "issues_count": len(all_issues),
            "warnings_count": len(all_warnings),
        },
        "issues": all_issues,
        "warnings": all_warnings,
        "checks": checks,
        "asset_inventory": {
            "production_and_rollback_weights": checks["release_weights"]["details"].get("weights", []),
            "new_layout": {
                "dataset_rel": DATASET_REL,
                "root_entries": structure_details.get("root_entries"),
                "files_count": structure_details.get("files_count"),
                "dirs_count": structure_details.get("dirs_count"),
                "max_directory_depth": structure_details.get("max_directory_depth"),
                "reparse_points": structure_details.get("reparse_points"),
                "empty_dirs": structure_details.get("empty_dirs"),
                "unexpected_root_entries": structure_details.get("unexpected_root_entries"),
                "issues_kind": structure_details.get("issues_kind"),
            },
            "new_metadata": {
                "versions_schema": metadata_details.get("versions_schema"),
                "versions_ok": metadata_details.get("versions_ok"),
                "checksum_entries": metadata_details.get("checksum_entries"),
                "checksum_verified": metadata_details.get("checksum_verified"),
                "checksum_mismatch": metadata_details.get("checksum_mismatch"),
                "checksum_missing": metadata_details.get("checksum_missing"),
                "video_retirement": metadata_details.get("video_retirement"),
            },
            "frozen_snapshots": checks["frozen_snapshots"]["details"].get("files", []),
            "goggles_manifest": manifest_inventory["goggles_manifest"],
            "challenge_manifest": manifest_inventory["challenge_manifest"],
            "m4_candidate": checks["m4_candidate"]["details"],
            "configs": {
                "configs_dir": "configs/experiments/course1000",
                "names": checks["configs"]["details"].get("names"),
                "r5_checks": checks["configs"]["details"].get("r5_checks"),
            },
        },
        "code_version": {
            "head": git_details.get("head"),
            "branch": git_details.get("branch"),
            "git_available": git_details.get("available"),
            "worktree_status_summary": git_details.get("worktree_status_summary"),
            "dirty_tracked_files": git_details.get("dirty_tracked_files"),
            "untracked_protected_identifiers": git_details.get("untracked_protected_identifiers"),
            "untracked_inventory_sha256": git_details.get("untracked_inventory_sha256"),
            "ignored_local_assets_present": git_details.get("ignored_local_assets_present"),
            "gitignore_ok": checks["git_protection"]["details"].get("gitignore", {}).get("exists")
            and not any(
                issue.startswith("gitignore_") for issue in checks["git_protection"].get("issues", [])
            ),
            "tracked_protected_ok": not checks["git_protection"]["details"].get("tracked", {}).get("violations"),
        },
        "notes": notes,
    }
    return manifest


def resolve_output_dir(root: Path, output_dir: str | Path) -> Path:
    """Validate and resolve an explicit report output directory."""
    root_resolved = Path(root).resolve()
    allowed_prefix = (root_resolved / ALLOWED_OUTPUT_PREFIX_REL).resolve()
    raw = Path(output_dir)
    candidate = raw if raw.is_absolute() else root_resolved / raw
    resolved = candidate.resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {resolved}")
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        # Explicit output path outside the repository is allowed.
        return resolved
    if resolved == allowed_prefix or allowed_prefix in resolved.parents:
        return resolved
    raise ValueError(
        "Refusing to write reports inside the repository outside "
        f"{ALLOWED_OUTPUT_PREFIX_REL}/ (default {DEFAULT_OUTPUT_DIR_REL}): {resolved}"
    )


def render_markdown_report(manifest: dict[str, Any]) -> str:
    checks = manifest["checks"]
    inventory = manifest["asset_inventory"]
    code = manifest["code_version"]
    lines: list[str] = [
        "# Round5 R5-08 资产/版本校验报告",
        "",
        f"- 生成时间（北京时间）：`{manifest['generated_at_beijing']}`",
        f"- 工具：`{manifest['tool']['name']}` v{manifest['tool']['version']}",
        f"- 项目根目录：`{manifest['project_root']}`",
        f"- 总体状态：**{manifest['overall_status']}**",
        "",
        "## 1. 校验项汇总",
        "",
        "| 校验项 | 状态 | 问题数 | 警告数 |",
        "| --- | --- | ---: | ---: |",
    ]
    for name, result in checks.items():
        lines.append(
            f"| `{name}` | {result.get('status')} | {len(result.get('issues', []))} | {len(result.get('warnings', []))} |"
        )
    lines += ["", "## 2. 发布/回滚权重（固定 SHA）", "", "| 用途 | 文件 | 期望 SHA-256 | 实际 SHA-256 | 结果 |", "| --- | --- | --- | --- | --- |"]
    for item in inventory.get("production_and_rollback_weights", []):
        result = "PASS" if item.get("matches_expected") else "FAIL"
        lines.append(
            f"| {item['role']} | `{item['path']}` | `{item['expected_sha256']}` | `{item.get('actual_sha256')}` | {result} |"
        )
    docs = checks["release_weights"]["details"].get("release_documents", [])
    if docs:
        lines += ["", "发布记录交叉核对："]
        for doc in docs:
            missing = doc.get("missing_hashes") or []
            lines.append(f"- `{doc['path']}`：{'PASS' if doc.get('exists') and not missing else 'FAIL'}")
    manifest_details = checks["release_weights"]["details"].get("manifest") or {}
    if manifest_details:
        lines += [
            "",
            f"- `weights/manifest.json`：存在={manifest_details.get('exists')}，"
            f"schema={manifest_details.get('schema_version')}，"
            f"校验={'PASS' if manifest_details.get('ok') else 'FAIL'}",
        ]
        for item in manifest_details.get("production", []):
            result = "PASS" if item.get("matches_expected") else "FAIL"
            lines.append(
                f"  - 标准名 `{item.get('path')}`：{result}（实际 `{item.get('actual_sha256')}`）"
            )
        for item in manifest_details.get("legacy", []):
            result = "PASS" if item.get("matches_expected") and item.get("matches_standard") else "FAIL"
            lines.append(f"  - 兼容旧名 `{item.get('path')}` → `{item.get('canonical')}`：{result}")
        rollback = manifest_details.get("rollback") or {}
        result = "PASS" if rollback.get("matches_expected") else "FAIL"
        lines.append(f"  - 回滚条目 `{rollback.get('path')}`：{result}")

    layout = inventory.get("new_layout", {})
    metadata = inventory.get("new_metadata", {})
    lines += [
        "",
        "## 3. 新物理目录布局与元数据",
        "",
        f"- 根目录条目：`{layout.get('root_entries')}`（仅允许 README.md 与 originals/goggles/faces/challenge/metadata；videos 已于 Round10 退役归档）。",
        f"- 文件数：{layout.get('files_count')}；目录数：{layout.get('dirs_count')}；最大目录深度：{layout.get('max_directory_depth')}（上限 3）。",
        f"- 重解析点（不跟随）：{len(layout.get('reparse_points') or [])}；空目录：{len(layout.get('empty_dirs') or [])}；额外根条目：{layout.get('unexpected_root_entries') or []}。",
        f"- `metadata/versions.json` schema：`{metadata.get('versions_schema')}`，结构检查：{'PASS' if metadata.get('versions_ok') else 'FAIL'}。",
        f"- `metadata/checksums.json` 自校验：声明 {metadata.get('checksum_entries')} 项，通过 {metadata.get('checksum_verified')} 项。",
    ]
    video_retirement = metadata.get("video_retirement") or {}
    if video_retirement:
        lines.append(
            f"- Round10 视频退役：活动 `dataset/videos` 不存在={video_retirement.get('active_dataset_videos_absent')}，"
            f"专属缓存不存在={video_retirement.get('active_cache_absent')}，"
            f"归档声明={'PASS' if video_retirement.get('ok') else 'FAIL'}"
            f"（归档根 `{video_retirement.get('archive_root')}`，归档清单 SHA `{video_retirement.get('archive_manifest_sha256')}`，"
            f"冻结视频快照校验 {video_retirement.get('frozen_snapshot_files_verified')} 个文件）。"
        )
    if checks["new_structure"]["details"].get("issues_kind") == "waiting_for_cutover":
        lines.append("- 说明：当前目标根尚无新 `dataset/metadata/versions.json`，属于切换前等待状态；本脚本未放宽旧树约束。")

    lines += [
        "",
        "## 4. 新结构 manifest 与路径解析",
        "",
        "| 数据集 | 记录总数 | 本次校验 | 模式 | 标签 | 分区 | 缺失 | 大小不符 | SHA 不符 | 结果 |",
        "| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for label, key in (("goggles/course1000", "goggles_manifest"), ("challenge", "challenge_manifest")):
        detail = checks[key]["details"]
        lines.append(
            f"| {label} | {detail.get('total_records', 0)} | {detail.get('checked_records', 0)} | "
            f"{detail.get('resolver_mode')} | {detail.get('labels')} | {detail.get('splits')} | "
            f"{detail.get('missing_count', 0)} | {detail.get('size_mismatch_count', 0)} | "
            f"{detail.get('sha_mismatch_count', 0)} | {'PASS' if checks[key].get('ok') else 'FAIL'} |"
        )
    lines.append("")
    lines.append("- 新布局 manifest 路径仅允许项目相对 `dataset/...`（或 dataset 内相对路径），直接解析并校验 SHA-256/大小；拒绝 processed/raw/interim、归档、缓存和旧 path_map 回退。")

    candidate = inventory.get("m4_candidate", {})
    found_paths = [item.get("path") for item in (candidate.get("candidate_sha_found_in_weights") or [])]
    lines += [
        "",
        "## 5. 演示默认分类器来源与唯一活跃副本（course1000 E06 seed123）",
        "",
        f"- 来源结果目录：`{candidate.get('result_dir')}`（存在：{candidate.get('result_dir_exists')}）",
        f"- 来源权重：`{candidate.get('candidate_path')}`",
        f"- 期望 SHA-256：`{candidate.get('candidate_expected_sha256')}`",
        f"- 实际 SHA-256：`{candidate.get('candidate_actual_sha256')}`",
        f"- 唯一活跃标准副本：`{candidate.get('active_classifier_rel', 'weights/goggles.pt')}`（匹配：{candidate.get('active_match')}）",
        f"- SHA 在 `weights/` 中出现位置：{found_paths}（只允许活跃标准路径；已扫描 {candidate.get('weights_files_scanned')} 个文件）",
        "- 说明：该来源为演示选择（非生产门槛达标）；正式生产记录与 course300 离线回滚保留，默认入口不静默回退。",
        "",
        "## 6. 配置与实验命名",
        "",
    ]
    config_details = checks["configs"]["details"]
    lines.append(f"- `configs/experiments/course1000` 配置数：{len(config_details.get('configs', []))}，缺失必需配置：{config_details.get('missing_required')}")
    lines.append(f"- 实验名：{', '.join(config_details.get('names', []))}")
    r5_checks = config_details.get("r5_checks", {})
    if r5_checks.get("checked"):
        e07 = r5_checks.get("active_e07") or {}
        lines.append(f"- R5 配置检查：E07 活动配置={e07.get('name')}（seed={e07.get('seed')}）；E08 已选={r5_checks.get('e08_selected')}。")
    else:
        lines.append("- R5 配置检查未执行。")

    git_details = checks["git_protection"]["details"].get("git", {})
    status_summary = code.get("worktree_status_summary") or {}
    lines += [
        "",
        "## 7. Git 与保护检查",
        "",
        f"- 分支 / HEAD：`{code.get('branch')}` / `{code.get('head')}`",
        f"- 工作树摘要：{status_summary}",
        f"- `.gitignore` 保护规则：{'PASS' if code.get('gitignore_ok') else 'FAIL'}",
        f"- Git 已跟踪/暂存保护路径检查：{'PASS' if code.get('tracked_protected_ok') else 'FAIL'}",
        f"- 未跟踪保护清单标识（{len(code.get('untracked_protected_identifiers') or [])} 项，"
        f"清单 SHA-256 `{code.get('untracked_inventory_sha256')}`）：",
    ]
    for path in code.get("untracked_protected_identifiers") or []:
        lines.append(f"  - `{path}`")
    if not (code.get("untracked_protected_identifiers") or []):
        lines.append("  - 无")
    lines += ["", "## 8. 问题与警告", ""]
    issues = manifest.get("issues") or []
    warnings = manifest.get("warnings") or []
    lines.append("### 问题")
    if issues:
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("### 警告")
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- 无")
    lines += ["", "## 9. 注意事项", ""]
    lines.extend(f"- {note}" for note in manifest.get("notes", []))
    lines.append("")
    return "\n".join(lines)


def write_reports(manifest: dict[str, Any], output_dir: Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "asset_version_manifest.json"
    report_path = output_dir / "asset_version_report.md"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_markdown_report(manifest), encoding="utf-8")
    return [manifest_path, report_path]


def generate_and_maybe_write(
    root: Path,
    *,
    output_dir: str | Path | None = None,
    resolver_limit: int | None = None,
    skip_resolver: bool = False,
    skip_git: bool = False,
    check_release_docs: bool = True,
    tracked_files: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    manifest = verify_assets(
        root,
        resolver_limit=resolver_limit,
        skip_resolver=skip_resolver,
        skip_git=skip_git,
        check_release_docs=check_release_docs,
        tracked_files=tracked_files,
    )
    written: list[Path] = []
    if output_dir is not None:
        resolved = resolve_output_dir(root, output_dir)
        written = write_reports(manifest, resolved)
    return manifest, written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Round5 asset/version verification (weights, new-layout dataset structure, "
            "new metadata/checksums, new manifest path resolution, M4 candidate, Git protection, "
            "experiment configs). Default is dry-run with no file writes."
        )
    )
    parser.add_argument("--root", default=None, help="Target repository/dataset root to verify read-only (default: repository containing this script)")
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Write asset_version_manifest.json and asset_version_report.md to this directory. "
            f"Inside the repo only {ALLOWED_OUTPUT_PREFIX_REL}/ (default {DEFAULT_OUTPUT_DIR_REL}) is allowed; "
            "an explicit path outside the repo is allowed."
        ),
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Resolve/hash only N deterministic samples per new manifest (default: full 1000/201)",
    )
    parser.add_argument("--skip-resolver", action="store_true", help="Skip new-layout goggles/challenge manifest path checks")
    parser.add_argument("--skip-git", action="store_true", help="Skip git tracked/staged checks (offline/synthetic use)")
    parser.add_argument("--no-release-doc-check", action="store_true", help="Skip release-record hash cross-check")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be >= 1")
    try:
        manifest, written = generate_and_maybe_write(
            root,
            output_dir=args.output_dir,
            resolver_limit=args.sample,
            skip_resolver=args.skip_resolver,
            skip_git=args.skip_git,
            check_release_docs=not args.no_release_doc_check,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    for path in written:
        print(f"wrote: {path}", file=sys.stderr)
    return 0 if manifest["overall_status"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
