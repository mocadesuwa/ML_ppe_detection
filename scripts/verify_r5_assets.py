"""Read-only Round5 asset/version verification for R5-08.

Checks:
1. Released/rollback production weights exist and match the SHA-256 values fixed
   in the production release records.
2. Frozen course1000/challenge/yolo key metadata files match fixed SHA-256 values.
3. ``dataset/path_map.v1.json`` is applied, has the expected SHA/counts and safe
   unique paths; course1000 (1000) and challenge (201) logical paths resolve
   through the map and match manifest size/SHA-256.
4. The M4 candidate weight ``d863...`` is present under ``results/`` and absent
   from ``weights/``.
5. Protected data/weights/results paths are ignored and not tracked/staged in Git.
6. Experiment configs use explicit names (no auto/debug/E08); Round5 names follow
   the ``course1000_r5_eXX..._s<seed>`` convention.
7. A machine-readable manifest/report can be generated. The default invocation is
   read-only; writing requires ``--output-dir`` and is restricted to the
   ``round5/R5_08_engineering/`` directory or an explicit path outside the repo.

This script never writes dataset/weights/results/docs/tracked files and does not
run training, GPU work, inference or dataset evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TOOL_NAME = "scripts/verify_r5_assets.py"
TOOL_VERSION = "1.0"
SCHEMA_VERSION = "r5_08_asset_version_manifest_v1"
BEIJING_TZ = timezone(timedelta(hours=8))

DEFAULT_OUTPUT_DIR_REL = "dataset/interim/codebuddy1/round5/R5_08_engineering"
DEFAULT_R5_EVIDENCE_REL = "dataset/interim/codebuddy1/round5/R5_05_06_training"

RELEASED_WEIGHTS: tuple[dict[str, str], ...] = (
    {
        "role": "face_localization",
        "path": "weights/yolov8n-face.onnx",
        "sha256": "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046",
        "release_record": "docs/releases/production-2026-12-16.md",
    },
    {
        "role": "classifier_course300",
        "path": "weights/goggles-yolo11n-cls-course300.pt",
        "sha256": "23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3",
        "release_record": "docs/releases/production-2026-12-16.md",
    },
    {
        "role": "reverse_type",
        "path": "weights/goggles-reverse-type.pt",
        "sha256": "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626",
        "release_record": "docs/releases/production-2026-12-16.md",
    },
    {
        "role": "rollback_classifier",
        "path": "weights/goggles-yolo11n-cls-reverse-v1.pt",
        "sha256": "2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645",
        "release_record": "docs/releases/production-2026-12-09.md",
    },
)

FROZEN_EXPECTED: tuple[dict[str, str], ...] = (
    {
        "name": "course1000_manifest",
        "path": "dataset/processed/course1000_v1_20261219/manifest.json",
        "sha256": "fc0593b75bf6f26d5b42e60e2c49bb7f7ed4d68e9ccc1eca63d163307e30779a",
    },
    {
        "name": "course1000_index",
        "path": "dataset/processed/course1000_v1_20261219/index.csv",
        "sha256": "ffad68a0c935f25f172a71a3b3b2288ac0963a78129f1f60fdf87ac3f295fe0c",
    },
    {
        "name": "course1000_freeze_record",
        "path": "dataset/processed/course1000_v1_20261219/freeze_record.json",
        "sha256": "f089bb3966df02454c860625de75db86b8cd32589bb934d84f685441df88018e",
    },
    {
        "name": "course1000_face_boxes",
        "path": "dataset/processed/course1000_v1_20261219/face_boxes.json",
        "sha256": "72ff9ff37ae6e15e83ee212e8be96735b0d2ad2bf488a83623a0547962b8f453",
    },
    {
        "name": "course1000_groups",
        "path": "dataset/processed/course1000_v1_20261219/groups.json",
        "sha256": "0a5e096ef2624c67daa7d072b8473a0eda8471f4d44eba97a0f14dcfb6a06c64",
    },
    {
        "name": "course1000_yolo_manifest",
        "path": "dataset/processed/course1000_v1_20261219_yolo/manifest.json",
        "sha256": "2de5b621edeabc042b7679896410f7a9e96d5263b80a5c4dac250f7849310704",
    },
    {
        "name": "course1000_yolo_holdout_manifest",
        "path": "dataset/processed/course1000_v1_20261219_yolo/holdout/manifest.json",
        "sha256": "fa0020bc56c68b2fe717a653d7abd9994726930cbc993651d86f3185b9812bf4",
    },
    {
        "name": "course1000_yolo_quality_review",
        "path": "dataset/processed/course1000_v1_20261219_yolo/quality_review.json",
        "sha256": "407152580ac56b2e8701d9d65c5a3a1ad6da0061c57b8b3fa7776b7a166e2b53",
    },
    {
        "name": "course1000_yolo_conversion_record",
        "path": "dataset/processed/course1000_v1_20261219_yolo/conversion_record.json",
        "sha256": "c52bff88fb5f96182031b5d10f1b8f8d6e04f59402ebe93b6f259339e333495b",
    },
    {
        "name": "challenge200_manifest",
        "path": "dataset/processed/challenge200_m2_20261219/manifest.json",
        "sha256": "6b425de5afb00ff0c37e25864e68a4d63d596fa40e97973e3d449795a004a7bc",
    },
    {
        "name": "challenge200_index",
        "path": "dataset/processed/challenge200_m2_20261219/index.csv",
        "sha256": "5dbe307f36ca53528542e9eb3ad10bbec58f001624b3f0c52eea0d8ce377aee9",
    },
    {
        "name": "challenge200_freeze_record",
        "path": "dataset/processed/challenge200_m2_20261219/freeze_record.json",
        "sha256": "ae0ba3dd614c449e6f62fbd7f5dd04abaf5b0c902f294f2cca6bc5fcff511f3b",
    },
    {
        "name": "raw_unified_originals_manifest",
        "path": "dataset/raw/unified_originals/manifest.json",
        "sha256": "eb9aea57a4ee81d0671f4c71c7d372a82f4e20c091cfd9b75e1902b49d6ee1ac",
    },
)

PATH_MAP_REL = "dataset/path_map.v1.json"
EXPECTED_PATH_MAP_SHA = "f5e0bf44bcebc32929e382b0f93cb74233c5447d79e0c08390fb472a3c6c4787"
PATH_MAP_EXPECTED_COUNTS: dict[str, Any] = {
    "entries": 2090,
    "course1000_total": 1000,
    "course1000_keep_processed": 300,
    "course1000_move_to_raw_originals": 700,
    "challenge_images_move_to_raw_originals": 201,
    "raw_originals_files": 901,
    "raw_originals_bytes": 454922880,
    "keep_evidence_video_rows": 927,
    "keep_evidence_video_entries": 889,
    "source_image_dependency_refs_folded": 38,
    "prefix_maps_archived_subdirs": 24,
    "legacy_alias_files_merged": 8,
}
PATH_MAP_EXPECTED_ACTIONS = {"keep": 1189, "move": 901}
PATH_MAP_EXPECTED_EDITIONS = {
    "challenge200_m2_20261219": 618,
    "challenge200_m2_20261219_workspace": 17,
    "course1000_v1_20261219": 1000,
    "m5_realvideo": 418,
    "m5b_30clip": 37,
}
PATH_MAP_EXPECTED_COURSE_LABELS = {"wearing": 450, "not_wearing": 550}
PATH_MAP_EXPECTED_COURSE_SPLITS = {"train": 700, "val": 150, "test": 150}
PATH_MAP_EXPECTED_PREFIX_MAPS = 24
PATH_MAP_EXPECTED_DIGEST = "17b4bb794615878a6cae425b5306a65a873eda4b05eef432e76563d542140a74"

COURSE1000_MANIFEST_REL = "dataset/processed/course1000_v1_20261219/manifest.json"
COURSE1000_EXPECTED_MANIFEST_SHA = FROZEN_EXPECTED[0]["sha256"]
COURSE1000_EXPECTED_COUNT = 1000
CHALLENGE_MANIFEST_REL = "dataset/processed/challenge200_m2_20261219/manifest.json"
CHALLENGE_EXPECTED_MANIFEST_SHA = FROZEN_EXPECTED[9]["sha256"]
CHALLENGE_EXPECTED_COUNT = 201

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
ALLOWED_TRACKED_PROTECTED = {"weights/.gitkeep", "results/.gitkeep", "docs/data_sources/README.md"}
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
)
COURSE1000_NAME_RE = re.compile(r"^course1000_e0([0-6])_[A-Za-z0-9][A-Za-z0-9_-]*$")
R5_EXPERIMENT_NAME_RE = re.compile(r"^course1000_r5_e(07|08|09|10|11|12)[a-z0-9_]*_s([0-9]+)$")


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
    documents: list[dict[str, Any]] = []
    if check_release_docs:
        by_doc: dict[str, list[dict[str, str]]] = {}
        for spec in expected:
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
    return _result(issues, warnings, {"weights": weights, "release_documents": documents})


# ---------------------------------------------------------------------------
# 2. Frozen metadata
# ---------------------------------------------------------------------------


def check_frozen_metadata(
    root: Path,
    *,
    expected: tuple[dict[str, str], ...] | list[dict[str, str]] = FROZEN_EXPECTED,
) -> dict[str, Any]:
    root = Path(root)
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


def check_frozen_crosslinks(root: Path) -> dict[str, Any]:
    """Verify frozen manifests point at each other's pinned SHA/counts."""
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    def load(relative: str) -> Any | None:
        path = root / relative
        if not path.is_file():
            issues.append(f"crosslink_file_missing: {relative}")
            return None
        try:
            return _read_json(path)
        except (OSError, ValueError) as error:
            issues.append(f"crosslink_json_invalid: {relative}: {error}")
            return None

    course = load(COURSE1000_MANIFEST_REL)
    if isinstance(course, dict):
        counts = course.get("counts") if isinstance(course.get("counts"), dict) else {}
        label = counts.get("label") if isinstance(counts.get("label"), dict) else {}
        split = counts.get("split") if isinstance(counts.get("split"), dict) else {}
        course_ok = (
            counts.get("total") == 1000
            and label.get("wearing") == 450
            and label.get("not_wearing") == 550
            and split.get("train") == 700
            and split.get("val") == 150
            and split.get("test") == 150
            and len(course.get("records", [])) == 1000
        )
        checks["course1000_counts"] = {
            "ok": course_ok,
            "total": counts.get("total"),
            "labels": label,
            "splits": split,
            "records": len(course.get("records", [])) if isinstance(course.get("records"), list) else None,
        }
        if not course_ok:
            issues.append("crosslink_course1000_counts_mismatch")

    yolo = load("dataset/processed/course1000_v1_20261219_yolo/manifest.json")
    if isinstance(yolo, dict):
        splits = yolo.get("splits") if isinstance(yolo.get("splits"), dict) else {}
        lengths = {key: len(value) if isinstance(value, list) else None for key, value in splits.items()}
        yolo_ok = (
            yolo.get("source") == "dataset/processed/course1000_v1_20261219"
            and yolo.get("source_manifest_sha256") == COURSE1000_EXPECTED_MANIFEST_SHA
            and lengths.get("train") == 700
            and lengths.get("val") == 150
            and lengths.get("test") == 150
        )
        checks["yolo_manifest_source"] = {
            "ok": yolo_ok,
            "source": yolo.get("source"),
            "source_manifest_sha256": yolo.get("source_manifest_sha256"),
            "split_counts": lengths,
        }
        if not yolo_ok:
            issues.append("crosslink_yolo_source_mismatch")

    holdout = load("dataset/processed/course1000_v1_20261219_yolo/holdout/manifest.json")
    if isinstance(holdout, dict):
        rows = holdout.get("rows")
        holdout_ok = (
            holdout.get("source") == "dataset/processed/course1000_v1_20261219"
            and isinstance(rows, list)
            and len(rows) == 150
        )
        checks["yolo_holdout_source"] = {
            "ok": holdout_ok,
            "source": holdout.get("source"),
            "rows": len(rows) if isinstance(rows, list) else None,
        }
        if not holdout_ok:
            issues.append("crosslink_yolo_holdout_mismatch")

    quality = load("dataset/processed/course1000_v1_20261219_yolo/quality_review.json")
    if isinstance(quality, dict):
        ok = quality.get("source_manifest_sha256") == COURSE1000_EXPECTED_MANIFEST_SHA
        checks["yolo_quality_review_source"] = {
            "ok": ok,
            "source_manifest_sha256": quality.get("source_manifest_sha256"),
        }
        if not ok:
            issues.append("crosslink_yolo_quality_review_source_mismatch")

    conversion = load("dataset/processed/course1000_v1_20261219_yolo/conversion_record.json")
    if isinstance(conversion, dict):
        ok = conversion.get("source_manifest_sha256") == COURSE1000_EXPECTED_MANIFEST_SHA
        checks["yolo_conversion_record_source"] = {
            "ok": ok,
            "source_manifest_sha256": conversion.get("source_manifest_sha256"),
        }
        if not ok:
            issues.append("crosslink_yolo_conversion_record_source_mismatch")

    challenge = load(CHALLENGE_MANIFEST_REL)
    if isinstance(challenge, dict):
        counts = challenge.get("counts") if isinstance(challenge.get("counts"), dict) else {}
        records = challenge.get("records")
        fixed = challenge.get("fixed_regression_items")
        challenge_ok = (
            counts.get("challenge_total") == 200
            and counts.get("fixed_regression_total") == 1
            and isinstance(records, list)
            and len(records) == 200
            and isinstance(fixed, list)
            and len(fixed) == 1
        )
        checks["challenge200_counts"] = {
            "ok": challenge_ok,
            "challenge_total": counts.get("challenge_total"),
            "fixed_regression_total": counts.get("fixed_regression_total"),
            "records": len(records) if isinstance(records, list) else None,
            "fixed_regression_items": len(fixed) if isinstance(fixed, list) else None,
        }
        if not challenge_ok:
            issues.append("crosslink_challenge200_counts_mismatch")

    challenge_freeze = load("dataset/processed/challenge200_m2_20261219/freeze_record.json")
    if isinstance(challenge_freeze, dict):
        ok = challenge_freeze.get("manifest_sha256") == CHALLENGE_EXPECTED_MANIFEST_SHA
        checks["challenge_freeze_manifest_sha"] = {
            "ok": ok,
            "manifest_sha256": challenge_freeze.get("manifest_sha256"),
        }
        if not ok:
            issues.append("crosslink_challenge_freeze_manifest_sha_mismatch")

    return _result(issues, warnings, {"checks": checks, "ok_count": sum(1 for c in checks.values() if c.get("ok"))})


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
) -> dict[str, Any]:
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
                issues.append(f"m4_candidate_sha_found_in_weights: {relative} sha256={digest}")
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
    r5_evidence_rel: str | None = DEFAULT_R5_EVIDENCE_REL,
    check_base_configs: bool = True,
) -> dict[str, Any]:
    root = Path(root)
    issues: list[str] = []
    warnings: list[str] = []
    configs_dir = root / configs_dir_rel
    config_entries: list[dict[str, Any]] = []
    missing_required: list[str] = []
    names_seen: dict[str, str] = {}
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
            info.update({"name": name, "stage": stage, "seed": seed})
            if not isinstance(name, str) or not name or name != name.strip():
                issues.append(f"config_name_missing_or_invalid[{filename}]: {name!r}")
                info["ok"] = False
            else:
                lowered = name.lower()
                if "auto" in lowered or "debug" in lowered:
                    issues.append(f"config_name_auto_or_debug_disabled[{filename}]: {name!r}")
                    info["ok"] = False
                match = COURSE1000_NAME_RE.fullmatch(name)
                if not match:
                    issues.append(f"config_name_pattern_invalid[{filename}]: {name!r}")
                    info["ok"] = False
                elif isinstance(stage, str) and re.fullmatch(r"E0[0-6]", stage) and int(match.group(1)) != int(stage[1:]):
                    issues.append(f"config_name_stage_mismatch[{filename}]: name={name!r} stage={stage!r}")
                    info["ok"] = False
                if name in names_seen:
                    issues.append(f"config_name_duplicate[{filename}]: {name} also in {names_seen[name]}")
                    info["ok"] = False
                else:
                    names_seen[name] = filename
                if "e08" in lowered:
                    issues.append(f"e08_must_not_be_selected[{filename}]: {name}")
                    info["ok"] = False
            if not isinstance(stage, str) or not re.fullmatch(r"E0[0-6]", stage):
                issues.append(f"config_stage_invalid_or_e08[{filename}]: {stage!r}")
                info["ok"] = False
            else:
                if not filename.lower().startswith(stage.lower() + "_"):
                    issues.append(f"config_filename_stage_mismatch[{filename}]: stage={stage}")
                    info["ok"] = False
                if isinstance(name, str) and not name.startswith(f"course1000_{stage.lower()}_"):
                    issues.append(f"config_name_stage_prefix_mismatch[{filename}]: name={name!r} stage={stage!r}")
                    info["ok"] = False
                if stage.upper() == "E08" or "e08" in filename.lower():
                    issues.append(f"e08_must_not_be_selected[{filename}]")
                    info["ok"] = False
                if stage.upper() == "E06" and isinstance(name, str):
                    suffix = re.search(r"_seed([0-9]+)$", name)
                    if not suffix:
                        issues.append(f"e06_name_missing_seed_suffix[{filename}]: {name!r}")
                        info["ok"] = False
                    elif type(seed) is not int or int(suffix.group(1)) != seed:
                        issues.append(f"e06_name_seed_mismatch[{filename}]: name={name!r} seed={seed!r}")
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

    r5_checks: dict[str, Any] = {"checked": False}
    if r5_evidence_rel:
        evidence_dir = root / r5_evidence_rel
        if evidence_dir.is_dir():
            r5_checks["checked"] = True
            draft_path = evidence_dir / "configs_drafts/e07_augment_r5.yaml"
            if draft_path.is_file():
                try:
                    draft = _load_yaml_mapping(draft_path)
                except Exception as error:  # noqa: BLE001
                    issues.append(f"r5_draft_config_parse_error: {error}")
                else:
                    draft_info: dict[str, Any] = {
                        "path": f"{r5_evidence_rel}/configs_drafts/e07_augment_r5.yaml",
                        "name": draft.get("name"),
                        "stage": draft.get("stage"),
                        "seed": draft.get("seed"),
                        "draft_only": draft.get("draft_only"),
                    }
                    name = draft.get("name")
                    try:
                        parsed = validate_r5_experiment_name(name)
                    except ValueError as error:
                        issues.append(f"r5_draft_name_invalid: {error}")
                    else:
                        if not isinstance(draft.get("seed"), int) or draft["seed"] != parsed["seed_suffix"]:
                            issues.append(
                                f"r5_draft_seed_suffix_mismatch: name={name!r} seed={draft.get('seed')!r}"
                            )
                        if draft.get("stage") != parsed["stage"]:
                            issues.append(
                                f"r5_draft_stage_mismatch: name={name!r} stage={draft.get('stage')!r}"
                            )
                        if draft.get("experiment_id") != parsed["stage"]:
                            issues.append(
                                f"r5_draft_experiment_id_mismatch: name={name!r} experiment_id={draft.get('experiment_id')!r}"
                            )
                    planned = draft.get("planned_seed_names")
                    if planned is not None:
                        if not isinstance(planned, dict) or not planned:
                            issues.append("r5_draft_planned_seed_names_invalid")
                        else:
                            for seed_key, planned_name in sorted(planned.items()):
                                try:
                                    parsed_planned = validate_r5_experiment_name(planned_name)
                                except ValueError as error:
                                    issues.append(f"r5_draft_planned_name_invalid[{seed_key}]: {error}")
                                    continue
                                if str(parsed_planned["seed_suffix"]) != str(seed_key):
                                    issues.append(
                                        f"r5_draft_planned_seed_mismatch[{seed_key}]: {planned_name!r}"
                                    )
                    if draft.get("draft_only") is not True:
                        warnings.append("r5_draft_config_not_marked_draft_only")
                    r5_checks["e07_draft"] = draft_info
            else:
                warnings.append("r5_e07_draft_config_not_present")
            progress_path = evidence_dir / "progress.json"
            if progress_path.is_file():
                try:
                    progress = _read_json(progress_path)
                except (OSError, ValueError) as error:
                    issues.append(f"r5_progress_json_invalid: {error}")
                else:
                    decisions = (
                        progress.get("confirmed_decisions_and_data_dependencies", {})
                        if isinstance(progress, dict)
                        else {}
                    )
                    e08 = decisions.get("E08") if isinstance(decisions, dict) else None
                    e08_info = e08 if isinstance(e08, dict) else {}
                    e08_selected = e08_info.get("selected")
                    e08_status = str(e08_info.get("status", ""))
                    r5_checks["e08_decision"] = {
                        "selected": e08_selected,
                        "status": e08_status,
                        "gpu_hours": e08_info.get("gpu_hours"),
                    }
                    if e08_selected is not False:
                        issues.append(f"r5_e08_not_selected_check_failed: selected={e08_selected!r}")
                    if "hold" not in e08_status.lower() and "not_selected" not in e08_status.lower():
                        issues.append(f"r5_e08_hold_status_unexpected: {e08_status!r}")
                    if e08_info.get("gpu_hours") not in (0, 0.0):
                        issues.append(f"r5_e08_gpu_hours_must_be_zero: {e08_info.get('gpu_hours')!r}")
            else:
                warnings.append("r5_progress_json_not_present")
        else:
            warnings.append(f"r5_evidence_dir_not_found: {r5_evidence_rel}")

    details = {
        "configs_dir": configs_dir_rel,
        "required_configs": list(required_configs),
        "missing_required": missing_required,
        "configs": config_entries,
        "names": sorted(names_seen),
        "base_configs": base_configs,
        "r5_checks": r5_checks,
        "e08_selected": bool(
            r5_checks.get("e08_decision", {}).get("selected") is True
            or any("e08_must_not_be_selected" in issue or "r5_e08_" in issue for issue in issues)
        ),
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
    r5_evidence_rel: str | None = DEFAULT_R5_EVIDENCE_REL,
) -> dict[str, Any]:
    root = Path(root).resolve()
    checks: dict[str, dict[str, Any]] = {}
    checks["release_weights"] = check_release_weights(root, check_release_docs=check_release_docs)
    checks["frozen_metadata"] = check_frozen_metadata(root)
    checks["frozen_crosslinks"] = check_frozen_crosslinks(root)
    path_map_result = verify_path_map(
        root,
        expected_sha=EXPECTED_PATH_MAP_SHA,
        expected_counts=PATH_MAP_EXPECTED_COUNTS,
        expected_actions=PATH_MAP_EXPECTED_ACTIONS,
        expected_editions=PATH_MAP_EXPECTED_EDITIONS,
        expected_prefix_maps=PATH_MAP_EXPECTED_PREFIX_MAPS,
        expected_course_labels=PATH_MAP_EXPECTED_COURSE_LABELS,
        expected_course_splits=PATH_MAP_EXPECTED_COURSE_SPLITS,
        expected_digest=PATH_MAP_EXPECTED_DIGEST,
        check_prefix_targets=True,
    )
    checks["path_map"] = path_map_result

    path_map_payload: dict[str, Any] | None = None
    if path_map_result["ok"]:
        try:
            loaded = _read_json(root / PATH_MAP_REL)
            if isinstance(loaded, dict):
                path_map_payload = loaded
        except (OSError, ValueError):
            path_map_payload = None

    if skip_resolver:
        checks["course1000_resolver"] = {
            "ok": True,
            "status": "skipped",
            "issues": [],
            "warnings": ["resolver_check_skipped_by_option"],
            "details": {"skipped": True},
        }
        checks["challenge200_resolver"] = {
            "ok": True,
            "status": "skipped",
            "issues": [],
            "warnings": ["resolver_check_skipped_by_option"],
            "details": {"skipped": True},
        }
    elif path_map_payload is None:
        checks["course1000_resolver"] = {
            "ok": False,
            "status": "fail",
            "issues": ["resolver_skipped_due_to_path_map_failure"],
            "warnings": [],
            "details": {"skipped": True},
        }
        checks["challenge200_resolver"] = {
            "ok": False,
            "status": "fail",
            "issues": ["resolver_skipped_due_to_path_map_failure"],
            "warnings": [],
            "details": {"skipped": True},
        }
    else:
        checks["course1000_resolver"] = verify_mapped_manifest(
            root,
            path_map_payload,
            manifest_rel=COURSE1000_MANIFEST_REL,
            expected_manifest_sha=COURSE1000_EXPECTED_MANIFEST_SHA,
            expected_count=COURSE1000_EXPECTED_COUNT,
            resolver_limit=resolver_limit,
        )
        checks["challenge200_resolver"] = verify_mapped_manifest(
            root,
            path_map_payload,
            manifest_rel=CHALLENGE_MANIFEST_REL,
            expected_manifest_sha=CHALLENGE_EXPECTED_MANIFEST_SHA,
            records_key="records",
            extra_records_key="fixed_regression_items",
            expected_count=CHALLENGE_EXPECTED_COUNT,
            resolver_limit=resolver_limit,
        )
    checks["m4_candidate"] = check_m4_candidate(root)
    checks["configs"] = check_configs(root, r5_evidence_rel=r5_evidence_rel)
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
        "Report writing is disabled unless an output directory is supplied; inside the repository only dataset/interim/codebuddy1/round5/R5_08_engineering/ is allowed.",
    ]
    if git_details.get("available") and git_details.get("worktree_status_summary", {}).get("dirty"):
        notes.append(
            "Working tree has pre-existing changes/untracked files (preserved); see code_version.untracked_protected_identifiers."
        )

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
            "frozen_metadata": checks["frozen_metadata"]["details"].get("files", []),
            "path_map": {
                "path": PATH_MAP_REL,
                "sha256": checks["path_map"]["details"].get("sha256"),
                "status": checks["path_map"]["details"].get("status"),
                "entries_count": checks["path_map"]["details"].get("entries_count"),
                "prefix_maps_count": checks["path_map"]["details"].get("prefix_maps_count"),
                "computed_counts": checks["path_map"]["details"].get("computed_counts"),
                "declared_counts": checks["path_map"]["details"].get("declared_counts"),
            },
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
    allowed = (root_resolved / DEFAULT_OUTPUT_DIR_REL).resolve()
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
    if resolved == allowed or allowed in resolved.parents:
        return resolved
    raise ValueError(
        "Refusing to write reports inside the repository outside "
        f"{DEFAULT_OUTPUT_DIR_REL}: {resolved}"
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
    lines += ["", "## 3. 冻结数据关键元数据", "", "| 名称 | 文件 | 期望 SHA-256 | 实际 SHA-256 | 结果 |", "| --- | --- | --- | --- | --- |"]
    for item in inventory.get("frozen_metadata", []):
        result = "PASS" if item.get("matches_expected") else "FAIL"
        lines.append(
            f"| {item['name']} | `{item['path']}` | `{item['expected_sha256']}` | `{item.get('actual_sha256')}` | {result} |"
        )
    cross = checks["frozen_crosslinks"]["details"].get("checks", {})
    if cross:
        lines += ["", "冻结 manifest 内部交叉引用："]
        for name, item in cross.items():
            lines.append(f"- `{name}`：{'PASS' if item.get('ok') else 'FAIL'}")

    pm = inventory["path_map"]
    pm_details = checks["path_map"]["details"]
    lines += [
        "",
        "## 4. path_map 与逻辑路径解析",
        "",
        f"- 文件：`{pm['path']}`",
        f"- SHA-256：`{pm.get('sha256')}`（匹配固定值：{pm_details.get('sha_matches_expected')}）",
        f"- 状态：`{pm.get('status')}`，entries={pm.get('entries_count')}，prefix_maps={pm.get('prefix_maps_count')}",
        f"- 去重/越界：duplicate_source={len(pm_details.get('duplicate_source_paths', []))}，"
        f"duplicate_stable={len(pm_details.get('duplicate_stable_paths', []))}，"
        f"invalid_paths={len(pm_details.get('invalid_paths', []))}",
        "",
        "| 数据集 | 记录总数 | 本次校验 | 模式 | 缺失 | 大小不符 | SHA 不符 | 结果 |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for label, key in (("course1000", "course1000_resolver"), ("challenge200", "challenge200_resolver")):
        detail = checks[key]["details"]
        lines.append(
            f"| {label} | {detail.get('total_records', 0)} | {detail.get('checked_records', 0)} | "
            f"{detail.get('resolver_mode')} | {detail.get('missing_count', 0)} | "
            f"{detail.get('size_mismatch_count', 0)} | {detail.get('sha_mismatch_count', 0)} | "
            f"{'PASS' if checks[key].get('ok') else 'FAIL'} |"
        )

    candidate = inventory.get("m4_candidate", {})
    lines += [
        "",
        "## 5. M4 候选权重",
        "",
        f"- 结果目录：`{candidate.get('result_dir')}`（存在：{candidate.get('result_dir_exists')}）",
        f"- 候选权重：`{candidate.get('candidate_path')}`",
        f"- 期望 SHA-256：`{candidate.get('candidate_expected_sha256')}`",
        f"- 实际 SHA-256：`{candidate.get('candidate_actual_sha256')}`",
        f"- 是否误入 `weights/`：{bool(candidate.get('candidate_sha_found_in_weights'))}（已扫描 {candidate.get('weights_files_scanned')} 个文件）",
        "",
        "## 6. 配置与实验命名",
        "",
    ]
    config_details = checks["configs"]["details"]
    lines.append(f"- `configs/experiments/course1000` 配置数：{len(config_details.get('configs', []))}，缺失必需配置：{config_details.get('missing_required')}")
    lines.append(f"- 实验名：{', '.join(config_details.get('names', []))}")
    r5_checks = config_details.get("r5_checks", {})
    if r5_checks.get("checked"):
        lines.append(f"- R5 证据草案检查：E07 草案={r5_checks.get('e07_draft', {}).get('name')}；E08 决策={r5_checks.get('e08_decision')}")
    else:
        lines.append("- R5 证据草案目录未找到或未检查。")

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
    r5_evidence_rel: str | None = DEFAULT_R5_EVIDENCE_REL,
) -> tuple[dict[str, Any], list[Path]]:
    manifest = verify_assets(
        root,
        resolver_limit=resolver_limit,
        skip_resolver=skip_resolver,
        skip_git=skip_git,
        check_release_docs=check_release_docs,
        tracked_files=tracked_files,
        r5_evidence_rel=r5_evidence_rel,
    )
    written: list[Path] = []
    if output_dir is not None:
        resolved = resolve_output_dir(root, output_dir)
        written = write_reports(manifest, resolved)
    return manifest, written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Round5 asset/version verification (weights, frozen metadata, path_map, "
            "M4 candidate, Git protection, experiment configs). Default is dry-run with no file writes."
        )
    )
    parser.add_argument("--root", default=None, help="Repository root (default: repository containing this script)")
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Write asset_version_manifest.json and asset_version_report.md to this directory. "
            f"Inside the repo only {DEFAULT_OUTPUT_DIR_REL} is allowed; an explicit path outside the repo is allowed."
        ),
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Resolve/hash only N deterministic samples per manifest (default: full 1000/201)",
    )
    parser.add_argument("--skip-resolver", action="store_true", help="Skip course1000/challenge resolver checks")
    parser.add_argument("--skip-git", action="store_true", help="Skip git tracked/staged checks (offline/synthetic use)")
    parser.add_argument("--no-release-doc-check", action="store_true", help="Skip release-record hash cross-check")
    parser.add_argument(
        "--no-r5-evidence",
        action="store_true",
        help="Skip R5-05/06 draft/progress evidence checks",
    )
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
            r5_evidence_rel=None if args.no_r5_evidence else DEFAULT_R5_EVIDENCE_REL,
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
