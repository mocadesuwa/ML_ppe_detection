"""Strict loader and safe lookup helpers for the published weights manifest.

The manifest (``weights/manifest.json``, schema v1) is the single entry point
for the standard release weight names.  Validation is fail-closed: malformed
JSON, schema drift, unsafe paths, missing files or mismatched SHA-256 digests
all raise ``ValueError``.  Lookup helpers only expose safe metadata fields
(version/training dataset/role), never local filesystem paths.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from src.common import ROOT, sha256

MANIFEST_REL = "weights/manifest.json"
MANIFEST_SCHEMA_VERSION = 1

# Fixed published release hashes (docs/releases/production-2026-12-16.md and
# docs/releases/production-2026-12-09.md).  The manifest must never drift from
# these values.
FACE_SHA = "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046"
CLASSIFIER_SHA = "23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3"
REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"
ROLLBACK_CLASSIFIER_SHA = "2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645"

PRODUCTION_PATHS: dict[str, str] = {
    "face": "weights/face.onnx",
    "classifier": "weights/goggles.pt",
    "reverse": "weights/reverse.pt",
}
FIXED_PRODUCTION_SHA256: dict[str, str] = {
    PRODUCTION_PATHS["face"]: FACE_SHA,
    PRODUCTION_PATHS["classifier"]: CLASSIFIER_SHA,
    PRODUCTION_PATHS["reverse"]: REVERSE_SHA,
}
COMPONENT_BY_PRODUCTION_PATH: dict[str, str] = {
    path: component for component, path in PRODUCTION_PATHS.items()
}
LEGACY_WEIGHT_ALIASES: dict[str, str] = {
    "weights/yolov8n-face.onnx": "weights/face.onnx",
    "weights/goggles-yolo11n-cls-course300.pt": "weights/goggles.pt",
    "weights/goggles-reverse-type.pt": "weights/reverse.pt",
}
LEGACY_ALIASES_BY_COMPONENT: dict[str, tuple[str, ...]] = {
    component: tuple(
        legacy
        for legacy, canonical in LEGACY_WEIGHT_ALIASES.items()
        if canonical == PRODUCTION_PATHS[component]
    )
    for component in PRODUCTION_PATHS
}
ROLLBACK_CLASSIFIER_PATH = "weights/goggles-yolo11n-cls-reverse-v1.pt"
FIXED_ROLLBACK_SHA256: dict[str, str] = {
    ROLLBACK_CLASSIFIER_PATH: ROLLBACK_CLASSIFIER_SHA,
}
UNREGISTERED = "unregistered"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RELEASE_STRING_FIELDS = ("id", "label", "status", "model_name", "architecture")


def project_root() -> Path:
    return ROOT


def manifest_path() -> Path:
    return project_root() / MANIFEST_REL


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid weights manifest field {label}: expected a non-empty string")
    return value


def _safe_weight_rel(value: object, label: str, *, prefix: str = "weights/") -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Invalid weights manifest path {label}: {value!r}")
    if "\\" in value or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"Weights manifest path {label} must be repository-relative: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe weights manifest path {label}: {value!r}")
    if not value.startswith(prefix):
        raise ValueError(f"Weights manifest path {label} must be under {prefix}: {value!r}")
    return value


def _resolve_under_root(root: Path, relative: str, label: str) -> Path:
    resolved_root = root.resolve()
    candidate = (resolved_root / relative).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(f"Weights manifest path {label} escapes repository root: {relative!r}") from error
    return candidate


def _training_dataset_id(value: object, label: str) -> str:
    if isinstance(value, str):
        return _require_nonempty_str(value, label)
    if isinstance(value, dict):
        return _require_nonempty_str(value.get("id"), f"{label}.id")
    raise ValueError(f"Invalid weights manifest field {label}: expected a string or object with id")


def _release_id(value: object, label: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return _require_nonempty_str(value, label)
    if isinstance(value, dict):
        return _require_nonempty_str(value.get("id"), f"{label}.id")
    raise ValueError(f"Invalid weights manifest field {label}: expected a string or object with id")


def _validate_release(release: object) -> None:
    if not isinstance(release, dict):
        raise ValueError("Weights manifest release must be an object")
    for field in _RELEASE_STRING_FIELDS:
        _require_nonempty_str(release.get(field), f"release.{field}")
    if "published" not in release:
        raise ValueError("Weights manifest release.published is required")
    published = release.get("published")
    if not isinstance(published, (bool, str, int)) or isinstance(published, float) or published == "":
        raise ValueError("Weights manifest release.published must be a boolean or non-empty value")
    dataset = release.get("training_dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Weights manifest release.training_dataset must be an object")
    _require_nonempty_str(dataset.get("id"), "release.training_dataset.id")
    _require_nonempty_str(dataset.get("label"), "release.training_dataset.label")
    if not isinstance(release.get("notes"), str):
        raise ValueError("Weights manifest release.notes must be a string")


def _validate_file_entry(
    root: Path,
    relative: str,
    expected_sha: str,
    expected_bytes: object,
    *,
    label: str,
    verify_files: bool,
) -> None:
    resolved = _resolve_under_root(root, relative, label)
    if not resolved.is_file():
        raise ValueError(f"Weights manifest file is missing for {label}: {relative}")
    if verify_files:
        actual_bytes = resolved.stat().st_size
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes < 0:
            raise ValueError(f"Invalid weights manifest bytes for {label}: {expected_bytes!r}")
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Weights manifest bytes mismatch for {label}: {relative} actual={actual_bytes} expected={expected_bytes}"
            )
        actual_sha = sha256(resolved)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Weights manifest SHA-256 mismatch for {label}: {relative} actual={actual_sha} expected={expected_sha}"
            )


def _validate_production_weights(
    weights: object, root: Path, *, verify_files: bool
) -> None:
    if not isinstance(weights, list) or len(weights) != 3:
        raise ValueError("Weights manifest weights must contain exactly three production entries")
    seen_paths: set[str] = set()
    seen_components: set[str] = set()
    for index, entry in enumerate(weights):
        label = f"weights[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"Weights manifest {label} must be an object")
        if entry.get("role") != "production":
            raise ValueError(f"Weights manifest {label}.role must be 'production'")
        component = _require_nonempty_str(entry.get("component"), f"{label}.component")
        if component in seen_components:
            raise ValueError(f"Duplicate weights manifest component: {component}")
        seen_components.add(component)
        path = entry.get("path")
        if not isinstance(path, str) or path not in COMPONENT_BY_PRODUCTION_PATH:
            raise ValueError(
                f"Weights manifest {label}.path must be one of {sorted(COMPONENT_BY_PRODUCTION_PATH)}: {path!r}"
            )
        _safe_weight_rel(path, f"{label}.path")
        if path in seen_paths:
            raise ValueError(f"Duplicate weights manifest production path: {path}")
        seen_paths.add(path)
        digest = entry.get("sha256")
        if not _is_sha256(digest):
            raise ValueError(f"Invalid weights manifest sha256 for {label}: {digest!r}")
        expected_sha = FIXED_PRODUCTION_SHA256.get(path)
        if expected_sha is None or digest != expected_sha:
            raise ValueError(
                f"Weights manifest SHA-256 drift for {path}: manifest={digest} published={expected_sha}"
            )
        bytes_value = entry.get("bytes")
        if not isinstance(bytes_value, int) or isinstance(bytes_value, bool) or bytes_value < 0:
            raise ValueError(f"Invalid weights manifest bytes for {label}: {bytes_value!r}")
        _require_nonempty_str(entry.get("version"), f"{label}.version")
        _training_dataset_id(entry.get("training_dataset"), f"{label}.training_dataset")
        if "release" in entry:
            _release_id(entry.get("release"), f"{label}.release")
        legacy = entry.get("legacy_paths")
        if legacy is not None:
            if not isinstance(legacy, list):
                raise ValueError(f"Weights manifest {label}.legacy_paths must be a list")
            seen_legacy: set[str] = set()
            for legacy_index, legacy_path in enumerate(legacy):
                safe = _safe_weight_rel(legacy_path, f"{label}.legacy_paths[{legacy_index}]")
                if safe in seen_legacy:
                    raise ValueError(f"Duplicate weights manifest legacy path: {safe}")
                seen_legacy.add(safe)
                canonical = LEGACY_WEIGHT_ALIASES.get(safe)
                if canonical is not None and canonical != path:
                    raise ValueError(
                        f"Weights manifest legacy path {safe} does not alias {path}"
                    )
        _validate_file_entry(
            root,
            path,
            digest,
            bytes_value,
            label=f"{label}.{path}",
            verify_files=verify_files,
        )
    if seen_paths != set(COMPONENT_BY_PRODUCTION_PATH):
        missing = sorted(set(COMPONENT_BY_PRODUCTION_PATH) - seen_paths)
        raise ValueError(f"Weights manifest is missing production paths: {missing}")


def _rollback_entries(rollback: object) -> list[dict[str, Any]]:
    if isinstance(rollback, dict):
        entries = [rollback]
    elif isinstance(rollback, list):
        entries = rollback
    else:
        raise ValueError("Weights manifest rollback must be an object or list of objects")
    if not entries:
        raise ValueError("Weights manifest rollback must not be empty")
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Weights manifest rollback[{index}] must be an object")
        normalized.append(entry)
    return normalized


def _validate_rollback(rollback: object, root: Path, *, verify_files: bool) -> None:
    entries = _rollback_entries(rollback)
    seen_paths: set[str] = set()
    for index, entry in enumerate(entries):
        label = f"rollback[{index}]"
        path = _safe_weight_rel(entry.get("path"), f"{label}.path")
        if path in seen_paths:
            raise ValueError(f"Duplicate weights manifest rollback path: {path}")
        seen_paths.add(path)
        digest = entry.get("sha256")
        if not _is_sha256(digest):
            raise ValueError(f"Invalid weights manifest sha256 for {label}: {digest!r}")
        expected_sha = FIXED_ROLLBACK_SHA256.get(path)
        if expected_sha is None or digest != expected_sha:
            raise ValueError(
                f"Weights manifest rollback SHA-256 drift for {path}: manifest={digest} published={expected_sha}"
            )
        bytes_value = entry.get("bytes")
        if not isinstance(bytes_value, int) or isinstance(bytes_value, bool) or bytes_value < 0:
            raise ValueError(f"Invalid weights manifest bytes for {label}: {bytes_value!r}")
        _require_nonempty_str(entry.get("version"), f"{label}.version")
        _training_dataset_id(entry.get("training_dataset"), f"{label}.training_dataset")
        if "release" in entry:
            _release_id(entry.get("release"), f"{label}.release")
        _validate_file_entry(
            root,
            path,
            digest,
            bytes_value,
            label=f"{label}.{path}",
            verify_files=verify_files,
        )


def _safe_repo_rel(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Invalid weights manifest path {label}: {value!r}")
    if "\\" in value or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"Weights manifest path {label} must be repository-relative: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe weights manifest path {label}: {value!r}")
    return value


def _validate_threshold_value(value: object, label: str, depth: int = 0) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"Invalid ensemble candidate threshold {label}: {value!r}")
        return
    if isinstance(value, dict):
        if depth >= 4:
            raise ValueError(f"Invalid ensemble candidate threshold {label}: {value!r}")
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"Invalid ensemble candidate threshold key {label}: {key!r}")
            _validate_threshold_value(item, f"{label}.{key}", depth + 1)
        return
    if isinstance(value, list):
        if depth >= 4:
            raise ValueError(f"Invalid ensemble candidate threshold {label}: {value!r}")
        for index, item in enumerate(value):
            _validate_threshold_value(item, f"{label}[{index}]", depth + 1)
        return
    if isinstance(value, str) and value.strip():
        return
    raise ValueError(f"Invalid ensemble candidate threshold {label}: {value!r}")


def _validate_ensemble_candidate(
    entry: dict[str, Any], index: int, root: Path, *, verify_files: bool
) -> None:
    label = f"candidates[{index}]"
    for field in (
        "id",
        "kind",
        "component",
        "eligible_default",
        "status",
        "members",
        "aggregation",
        "thresholds",
        "reverse",
        "notes",
    ):
        if field not in entry:
            raise ValueError(f"Ensemble candidate missing required field: {label}.{field}")
    _require_nonempty_str(entry.get("id"), f"{label}.id")
    if entry.get("kind") != "ensemble":
        raise ValueError(f"Ensemble candidate kind must be 'ensemble': {label}.kind")
    if entry.get("component") != "classifier":
        raise ValueError(f"Ensemble candidate component must be 'classifier': {label}.component")
    if entry.get("eligible_default") is not False:
        raise ValueError(f"Ensemble candidate eligible_default must be false: {label}.eligible_default")
    _require_nonempty_str(entry.get("status"), f"{label}.status")
    notes = entry.get("notes")
    if isinstance(notes, str):
        _require_nonempty_str(notes, f"{label}.notes")
    elif isinstance(notes, list) and notes:
        for note_index, note in enumerate(notes):
            _require_nonempty_str(note, f"{label}.notes[{note_index}]")
    else:
        raise ValueError(f"Invalid ensemble candidate notes: {label}.notes")
    members = entry.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError(f"Ensemble candidate members must be a non-empty list: {label}.members")
    seen_paths: set[str] = set()
    seen_shas: set[str] = set()
    for member_index, member in enumerate(members):
        member_label = f"{label}.members[{member_index}]"
        if not isinstance(member, dict):
            raise ValueError(f"Ensemble candidate member must be an object: {member_label}")
        for field in ("path", "sha256", "role"):
            if field not in member:
                raise ValueError(f"Ensemble candidate member missing required field: {member_label}.{field}")
        path = _safe_repo_rel(member.get("path"), f"{member_label}.path")
        if path in seen_paths:
            raise ValueError(f"Duplicate ensemble candidate member path: {path}")
        seen_paths.add(path)
        digest = member.get("sha256")
        if not _is_sha256(digest):
            raise ValueError(f"Invalid weights manifest sha256 for {member_label}: {digest!r}")
        if digest in seen_shas:
            raise ValueError(f"Duplicate ensemble candidate member sha256: {digest}")
        seen_shas.add(digest)
        _require_nonempty_str(member.get("role"), f"{member_label}.role")
        resolved = _resolve_under_root(root, path, f"{member_label}.path")
        if not resolved.is_file():
            raise ValueError(f"Ensemble candidate member file is missing: {path}")
        if "bytes" in member:
            bytes_value = member.get("bytes")
            if not isinstance(bytes_value, int) or isinstance(bytes_value, bool) or bytes_value < 0:
                raise ValueError(f"Invalid weights manifest bytes for {member_label}: {bytes_value!r}")
            if resolved.stat().st_size != bytes_value:
                raise ValueError(
                    f"Weights manifest bytes mismatch for {member_label}: {path} "
                    f"actual={resolved.stat().st_size} expected={bytes_value}"
                )
        if verify_files:
            actual_sha = sha256(resolved)
            if actual_sha != digest:
                raise ValueError(
                    f"Weights manifest SHA-256 mismatch for {member_label}: {path} "
                    f"actual={actual_sha} expected={digest}"
                )
    aggregation = entry.get("aggregation")
    if not isinstance(aggregation, dict):
        raise ValueError(f"Ensemble candidate aggregation must be an object: {label}.aggregation")
    if aggregation.get("method") != "mean_probabilities":
        raise ValueError(
            f"Ensemble candidate aggregation.method must be 'mean_probabilities': {label}.aggregation.method"
        )
    if aggregation.get("labels") != ["not_wearing", "wearing"]:
        raise ValueError(
            f"Ensemble candidate aggregation.labels must be ['not_wearing', 'wearing']: {label}.aggregation.labels"
        )
    thresholds = entry.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError(f"Ensemble candidate thresholds must be a non-empty object: {label}.thresholds")
    for key, value in thresholds.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Invalid ensemble candidate threshold key: {label}.thresholds.{key!r}")
        _validate_threshold_value(value, f"{label}.thresholds.{key}")
    reverse = entry.get("reverse")
    if not isinstance(reverse, dict):
        raise ValueError(f"Ensemble candidate reverse must be an object: {label}.reverse")
    if not isinstance(reverse.get("enabled"), bool):
        raise ValueError(f"Ensemble candidate reverse.enabled must be a boolean: {label}.reverse.enabled")
    policy = _require_nonempty_str(reverse.get("policy"), f"{label}.reverse.policy")
    if reverse["enabled"] and policy != "existing_veto":
        raise ValueError(
            f"Ensemble candidate reverse.policy must be 'existing_veto' when enabled: {label}.reverse.policy"
        )


def _validate_candidates(candidates: object, root: Path, *, verify_files: bool) -> None:
    if not isinstance(candidates, list):
        raise ValueError("Weights manifest candidates must be a list")
    for index, entry in enumerate(candidates):
        if not isinstance(entry, dict):
            raise ValueError(f"Weights manifest candidates[{index}] must be an object")
        if entry.get("kind") == "ensemble":
            _validate_ensemble_candidate(entry, index, root, verify_files=verify_files)


def _validate_manifest_payload(
    data: object, root: Path, *, verify_files: bool
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Weights manifest root must be an object")
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported weights manifest schema_version: {schema_version!r}")
    for key in ("release", "weights", "rollback", "candidates", "initialization", "compatibility"):
        if key not in data:
            raise ValueError(f"Weights manifest missing required field: {key}")
    _validate_release(data["release"])
    _validate_production_weights(data["weights"], root, verify_files=verify_files)
    _validate_rollback(data["rollback"], root, verify_files=verify_files)
    _validate_candidates(data["candidates"], root, verify_files=verify_files)
    if not isinstance(data["initialization"], (list, dict)):
        raise ValueError("Weights manifest initialization must be a list or object")
    if not isinstance(data["compatibility"], (str, list, dict)):
        raise ValueError("Weights manifest compatibility must be a string, list or object")
    return data


def load_manifest(
    path: Path | None = None,
    *,
    root: Path | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Read and strictly validate ``weights/manifest.json``.

    Raises ``ValueError`` on any missing file, malformed schema, path escape,
    published-SHA drift, missing weight file or weight SHA/size mismatch.
    """
    if path is not None:
        manifest_file = Path(path)
    else:
        base = Path(root) if root is not None else project_root()
        manifest_file = base / MANIFEST_REL
    repo_root = Path(root).resolve() if root is not None else manifest_file.resolve().parent.parent
    if not manifest_file.is_file():
        raise ValueError(f"Weights manifest not found: {manifest_file}")
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Invalid weights manifest JSON {manifest_file}: {error}") from error
    return _validate_manifest_payload(data, repo_root, verify_files=verify_files)


def production_entry(manifest: dict[str, Any], component: str) -> dict[str, Any]:
    try:
        target = PRODUCTION_PATHS[component]
    except KeyError as error:
        raise ValueError(f"Unknown weight component: {component!r}") from error
    for entry in manifest.get("weights", []):
        if isinstance(entry, dict) and entry.get("path") == target:
            return entry
    raise ValueError(f"Weights manifest missing production component: {component}")


def production_sha256(
    component: str,
    *,
    manifest: dict[str, Any] | None = None,
    path: Path | None = None,
    root: Path | None = None,
) -> str:
    if manifest is None:
        manifest = load_manifest(path, root=root, verify_files=False)
    entry = production_entry(manifest, component)
    digest = entry.get("sha256")
    if not _is_sha256(digest):
        raise ValueError(f"Invalid production sha256 for component {component}")
    return digest


def _safe_entry_info(entry: dict[str, Any], role: str) -> dict[str, str]:
    info = {
        "role": role,
        "component": entry.get("component", "classifier") if isinstance(entry.get("component"), str) else "classifier",
        "version": entry["version"],
        "training_dataset": _training_dataset_id(entry["training_dataset"], "training_dataset"),
    }
    release = _release_id(entry.get("release"), "release") if "release" in entry else None
    if release is not None:
        info["release"] = release
    if isinstance(entry.get("id"), str) and entry["id"].strip():
        info["id"] = entry["id"]
    return info


def lookup_by_digest(
    digest: str,
    manifest: dict[str, Any] | None = None,
    *,
    path: Path | None = None,
    root: Path | None = None,
) -> dict[str, str] | None:
    """Return safe metadata for the entry matching ``digest`` (or ``None``).

    Only safe fields are returned; local filesystem paths are never exposed.
    """
    if not _is_sha256(digest):
        raise ValueError(f"Invalid weight digest: {digest!r}")
    if manifest is None:
        manifest = load_manifest(path, root=root, verify_files=False)
    for entry in manifest.get("weights", []):
        if isinstance(entry, dict) and entry.get("sha256") == digest:
            return _safe_entry_info(entry, "production")
    for entry in _rollback_entries(manifest.get("rollback")):
        if entry.get("sha256") == digest:
            return _safe_entry_info(entry, "rollback")
    return None


def classifier_metadata(
    digest: str,
    *,
    manifest: dict[str, Any] | None = None,
    path: Path | None = None,
    root: Path | None = None,
) -> dict[str, str]:
    """Safe classifier metadata for runtime_info; unknown/invalid -> unregistered."""
    try:
        info = lookup_by_digest(digest, manifest, path=path, root=root)
    except (OSError, ValueError, TypeError):
        info = None
    if info is None:
        return {"model_version": UNREGISTERED, "training_dataset": UNREGISTERED}
    return {"model_version": info["version"], "training_dataset": info["training_dataset"]}


def classify_weight_path(
    value: str | Path,
    component: str,
    *,
    root: Path | None = None,
) -> str | None:
    """Map a canonical or legacy release path to its canonical relative path.

    Returns ``None`` for custom/candidate paths or a path for another component.
    """
    if component not in PRODUCTION_PATHS:
        raise ValueError(f"Unknown weight component: {component!r}")
    canonical = PRODUCTION_PATHS[component]
    allowed = {canonical, *LEGACY_ALIASES_BY_COMPONENT[component]}
    raw = Path(value)
    normalized = str(raw).replace("\\", "/")
    candidates: set[str] = set()
    if not raw.is_absolute():
        parts = [part for part in normalized.split("/") if part not in ("", ".")]
        if ".." not in parts:
            candidates.add("/".join(parts))
    else:
        base = (Path(root) if root is not None else project_root()).resolve()
        try:
            candidates.add(raw.resolve().relative_to(base).as_posix())
        except (OSError, ValueError):
            pass
    for candidate in candidates:
        if candidate in allowed:
            return canonical
    return None


def is_release_weight_path(
    value: str | Path,
    component: str,
    *,
    root: Path | None = None,
) -> bool:
    return classify_weight_path(value, component, root=root) is not None
