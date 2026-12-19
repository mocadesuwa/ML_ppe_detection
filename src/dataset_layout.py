"""New physical dataset layout helpers (DS-REF-01).

The target layout keeps all active assets under ``dataset/`` with a
``metadata/versions.json`` index and stable project-relative paths.  Formal
loaders must resolve through this new layout only; the legacy path map is an
explicit historical-reproduction fallback handled by ``src.common``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
DATASET_REL = "dataset"
VERSIONS_REL = "dataset/metadata/versions.json"
LEGACY_PREFIXES = (
    "dataset/processed/",
    "dataset/raw/",
    "dataset/interim/",
    "dataset/path_map.v1.json",
    ".cache/",
    ".archive/",
)
_ALIAS_MAP_KEYS = frozenset({"paths", "stable_paths", "aliases", "assets", "current_paths"})


class DatasetLayoutError(ValueError):
    """Raised when a path cannot be resolved safely through the new layout."""


def dataset_root(root: Path | str | None = None) -> Path:
    base = Path(root).resolve() if root is not None else ROOT.resolve()
    return base / DATASET_REL


def versions_path(root: Path | str | None = None) -> Path:
    return dataset_root(root) / "metadata" / "versions.json"


def new_layout_present(root: Path | str | None = None) -> bool:
    """Return True when the new-layout metadata index exists."""
    return versions_path(root).is_file()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_versions(root: Path | str | None = None) -> dict[str, Any]:
    """Read and shape-check ``dataset/metadata/versions.json``."""
    path = versions_path(root)
    if not path.is_file():
        raise DatasetLayoutError(f"New layout metadata is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise DatasetLayoutError(f"Cannot read dataset versions metadata {path}: {error}") from error
    if not isinstance(payload, dict) or not payload:
        raise DatasetLayoutError(f"Dataset versions metadata must be a non-empty object: {path}")
    return payload


def _project_relative(value: str | Path, root: Path) -> str:
    if not isinstance(value, (str, Path)):
        raise DatasetLayoutError(f"Dataset path must be a string or Path: {value!r}")
    raw = str(value).strip()
    if not raw:
        raise DatasetLayoutError("Empty dataset path is not allowed")
    if raw != str(value):
        # Preserve whitespace-significant safety: paths must not have surrounding spaces.
        raise DatasetLayoutError(f"Dataset path must not have surrounding whitespace: {value!r}")
    normalized = raw.replace("\\", "/")
    path = Path(normalized)
    if path.is_absolute():
        try:
            relative = path.resolve(strict=False).relative_to(root.resolve())
        except ValueError as error:
            raise DatasetLayoutError(f"Absolute path outside repository root is not allowed: {value}") from error
        normalized = relative.as_posix()
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts:
        raise DatasetLayoutError(f"Empty dataset path is not allowed: {value!r}")
    if ".." in parts:
        raise DatasetLayoutError(f"Parent directory traversal is not allowed: {value}")
    if ":" in parts[0]:
        raise DatasetLayoutError(f"Drive-qualified path is not allowed: {value}")
    return "/".join(parts)


def is_legacy_path(value: str | Path) -> bool:
    normalized = str(value).replace("\\", "/").strip()
    return any(
        normalized == prefix.rstrip("/") or normalized.startswith(prefix)
        for prefix in LEGACY_PREFIXES
    )


def is_new_stable_path(value: str | Path, *, root: Path | str | None = None) -> bool:
    try:
        base = Path(root).resolve() if root is not None else ROOT.resolve()
        relative = _project_relative(value, base)
    except DatasetLayoutError:
        return False
    if is_legacy_path(relative):
        return False
    return relative.startswith(f"{DATASET_REL}/")


def _lookup_alias(payload: Any, key: str, *, depth: int = 0) -> str | None:
    if depth > 6:
        return None
    if isinstance(payload, dict):
        for map_key in _ALIAS_MAP_KEYS:
            mapping = payload.get(map_key)
            if isinstance(mapping, dict) and isinstance(mapping.get(key), str):
                return mapping[key]
        for value in payload.values():
            found = _lookup_alias(value, key, depth=depth + 1)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _lookup_alias(item, key, depth=depth + 1)
            if found is not None:
                return found
    return None


def lookup_versions_ref(payload: dict[str, Any], key: str) -> str | None:
    """Return a path/alias string for ``key`` from metadata ``paths``-like mappings."""
    return _lookup_alias(payload, key)


def _verify_sha256(path: Path, expected_sha256: str | None) -> Path:
    if expected_sha256 is not None:
        if not path.is_file():
            raise DatasetLayoutError(f"Resolved file does not exist: {path}")
        actual = _sha256(path)
        if actual != expected_sha256:
            raise DatasetLayoutError(
                f"Resolved file SHA-256 mismatch: {path} ({actual} != {expected_sha256})"
            )
    return path


def resolve_new_data_path(
    value: str | Path,
    *,
    root: Path | str | None = None,
    versions: dict[str, Any] | None = None,
    verify_sha256: str | None = None,
    expect: str = "file",
) -> Path:
    """Resolve a project-relative new-layout path without consulting path_map.

    ``value`` may be a stable ``dataset/...`` path or a semantic alias from the
    ``paths``/``aliases``/``assets`` mappings in ``metadata/versions.json``.
    The resolved target must remain inside the repository's ``dataset/`` tree
    and must not use a legacy processed/raw/interim/cache/archive prefix.
    """
    base = Path(root).resolve() if root is not None else ROOT.resolve()
    relative = _project_relative(value, base)
    if is_legacy_path(relative):
        raise DatasetLayoutError(
            f"Legacy dataset path is not accepted by the new layout: {value}; "
            "use explicit historical reproduction for old path_map lookups"
        )
    if not relative.startswith(f"{DATASET_REL}/"):
        payload = versions if versions is not None else load_versions(base)
        alias = _lookup_alias(payload, relative)
        if alias is None:
            raise DatasetLayoutError(
                f"New-layout path must be project-relative under {DATASET_REL}/ or a known metadata alias: {value}"
            )
        relative = _project_relative(alias, base)
        if is_legacy_path(relative) or not relative.startswith(f"{DATASET_REL}/"):
            raise DatasetLayoutError(f"Metadata alias does not point to a new-layout dataset path: {alias}")
    resolved = (base / relative).resolve()
    dataset = (base / DATASET_REL).resolve()
    try:
        resolved.relative_to(dataset)
    except ValueError as error:
        raise DatasetLayoutError(f"Resolved path escapes dataset root: {value}") from error
    if expect == "file":
        if not resolved.is_file():
            raise DatasetLayoutError(f"New-layout file does not exist: {relative}")
    elif expect == "dir":
        if not resolved.is_dir():
            raise DatasetLayoutError(f"New-layout directory does not exist: {relative}")
    elif expect == "any":
        if not resolved.exists():
            raise DatasetLayoutError(f"New-layout path does not exist: {relative}")
    else:
        raise ValueError(f"Unsupported expect value: {expect}")
    return _verify_sha256(resolved, verify_sha256)


def resolve_data_path_with_layout(
    value: str | Path,
    *,
    root: Path | str | None = None,
    verify_sha256: str | None = None,
    legacy_reproduction: bool = False,
    legacy_resolver: Callable[..., Path],
) -> Path:
    """Select new-layout resolution vs explicit/temporary legacy compatibility.

    - New layout present and ``legacy_reproduction=False``: resolve only through
      the new layout; never consult path_map.
    - ``legacy_reproduction=True``: delegate to the legacy resolver (historical
      reproduction boundary).
    - New layout absent and not legacy reproduction: temporary pre-cutover
      compatibility via the legacy resolver.
    """
    base = Path(root).resolve() if root is not None else ROOT.resolve()
    if legacy_reproduction:
        return legacy_resolver(value, verify_sha256=verify_sha256)
    if new_layout_present(base):
        return resolve_new_data_path(value, root=base, verify_sha256=verify_sha256)
    return legacy_resolver(value, verify_sha256=verify_sha256)
