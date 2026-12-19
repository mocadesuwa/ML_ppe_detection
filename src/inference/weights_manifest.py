"""Strict loader and safe lookup helpers for the single-demo weights manifest.

The manifest (``weights/manifest.json``, schema v1) describes the single
resident demo pipeline: three active demo weights (face detection, goggles
classifier E06 seed123 trained on course1000 and reverse-eyewear exclusion)
under their standard paths, plus documentation-only offline evidence.
Validation is fail-closed for the three active demo weights: malformed JSON,
schema drift, unsafe paths, missing active files, fixed-SHA drift or mismatched
SHA-256/size values all raise ``ValueError``.  The default demo never silently
falls back to the previous course300 classifier: if ``weights/goggles.pt`` is
missing or does not match the E06 seed123 SHA, loading fails closed.

Offline evidence (legacy alias copies, previous course300 default / production
rollback, 2026-12-09 rollback classifier, unused base weights and historical
candidate notes) is never loaded or validated as an active weight.

Lookup helpers only expose safe metadata fields (version/training dataset/role),
never local filesystem paths.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.common import ROOT, sha256

MANIFEST_REL = "weights/manifest.json"
MANIFEST_SCHEMA_VERSION = 1

# Fixed active demo-selection hashes.  Face/reverse are unchanged from the
# 2026-12-16 production release; the classifier is the user-selected demo
# default E06 seed123 trained on course1000 (docs/releases/
# demo-2026-12-19-course1000-e06-seed123.md).  The manifest must never drift
# from these values, and the loader fails closed (no silent course300 fallback).
FACE_SHA = "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046"
CLASSIFIER_SHA = "d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff"
REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"
# Previous demo default / formal 2026-12-16 production classifier (offline
# rollback only; never loaded by the default entry point).
PREVIOUS_DEFAULT_CLASSIFIER_SHA = "23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3"
DEMO_RELEASE_ID = "course1000-e06-seed123-demo"
DEMO_TRAINING_DATASET = "course1000_v1_20261219"
ACTIVE_WEIGHT_ROLE = "demo"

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
# Documentation-only compatibility aliases for byte-identical face/reverse
# weights.  Legacy files were archived to .archive/weights/offline/; path
# resolution maps these strings to the canonical standard paths without
# requiring the old files to exist.  The old course300 classifier alias
# (weights/goggles-yolo11n-cls-course300.pt) is intentionally NOT mapped: it
# belongs to the offline course300 rollback, not to the active E06 demo
# classifier, so old paths cannot silently switch implementations.
LEGACY_WEIGHT_ALIASES: dict[str, str] = {
    "weights/yolov8n-face.onnx": "weights/face.onnx",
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
REQUIRED_MANIFEST_FIELDS = ("release", "weights", "offline_evidence", "compatibility")
REMOVED_ACTIVE_FIELDS = ("candidates", "initialization", "rollback")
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
        raise ValueError("Weights manifest weights must contain exactly three demo entries")
    seen_paths: set[str] = set()
    seen_components: set[str] = set()
    for index, entry in enumerate(weights):
        label = f"weights[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"Weights manifest {label} must be an object")
        if entry.get("role") != ACTIVE_WEIGHT_ROLE:
            raise ValueError(f"Weights manifest {label}.role must be '{ACTIVE_WEIGHT_ROLE}'")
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
            raise ValueError(f"Duplicate weights manifest active path: {path}")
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
        version = _require_nonempty_str(entry.get("version"), f"{label}.version")
        training_dataset = _training_dataset_id(entry.get("training_dataset"), f"{label}.training_dataset")
        if component == "classifier":
            # The active demo classifier metadata must never drift from the
            # user-selected E06 seed123 / course1000 identity.
            if version != DEMO_RELEASE_ID:
                raise ValueError(
                    f"Invalid weights manifest classifier version for {label}: {version!r} "
                    f"expected {DEMO_RELEASE_ID!r}"
                )
            if training_dataset != DEMO_TRAINING_DATASET:
                raise ValueError(
                    f"Invalid weights manifest classifier training_dataset for {label}: "
                    f"{training_dataset!r} expected {DEMO_TRAINING_DATASET!r}"
                )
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
                if canonical is None:
                    raise ValueError(
                        f"Weights manifest legacy path {safe} is not a registered documentation alias"
                    )
                if canonical != path:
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
        raise ValueError(f"Weights manifest is missing active demo paths: {missing}")


def _validate_offline_evidence(offline_evidence: object) -> None:
    """Validate only the documentation container; never load or hash its files."""
    if not isinstance(offline_evidence, dict) or not offline_evidence:
        raise ValueError("Weights manifest offline_evidence must be a non-empty object")
    if offline_evidence.get("loaded_as_active_weights") not in (None, False):
        raise ValueError("Weights manifest offline_evidence must not be marked as active weights")


def _validate_manifest_payload(
    data: object, root: Path, *, verify_files: bool
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Weights manifest root must be an object")
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported weights manifest schema_version: {schema_version!r}")
    for key in REQUIRED_MANIFEST_FIELDS:
        if key not in data:
            raise ValueError(f"Weights manifest missing required field: {key}")
    for key in REMOVED_ACTIVE_FIELDS:
        if key in data:
            raise ValueError(f"Weights manifest must not contain legacy active field: {key}")
    _validate_release(data["release"])
    _validate_production_weights(data["weights"], root, verify_files=verify_files)
    _validate_offline_evidence(data["offline_evidence"])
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
    published-SHA drift, missing production weight file or weight SHA/size
    mismatch.  Offline evidence is never validated as an active weight.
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
    """Return safe metadata for an active production digest (or ``None``).

    Only active production entries are returned; offline evidence and unknown
    digests return ``None``.  Only safe fields are returned; local filesystem
    paths are never exposed.
    """
    if not _is_sha256(digest):
        raise ValueError(f"Invalid weight digest: {digest!r}")
    if manifest is None:
        manifest = load_manifest(path, root=root, verify_files=False)
    for entry in manifest.get("weights", []):
        if isinstance(entry, dict) and entry.get("sha256") == digest:
            return _safe_entry_info(entry, ACTIVE_WEIGHT_ROLE)
    return None


def classifier_metadata(
    digest: str,
    *,
    manifest: dict[str, Any] | None = None,
    path: Path | None = None,
    root: Path | None = None,
) -> dict[str, str]:
    """Safe classifier metadata for runtime_info; unknown/offline/invalid -> unregistered."""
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

    Legacy aliases map to the canonical standard path even when the legacy file
    has been archived offline.  Returns ``None`` for custom/candidate/rollback
    paths or a path for another component.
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
