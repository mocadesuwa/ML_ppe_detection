"""Shared paths, configuration and experiment provenance."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from src.dataset_layout import resolve_data_path_with_layout

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def config_path(value: object, field: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path string")
    try:
        path = Path(value)
        return (base / path).resolve() if not path.is_absolute() else path.resolve()
    except (ValueError, OSError) as error:
        raise ValueError(f"Invalid {field} path: {error}") from error


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


PATH_MAP_PATH = ROOT / "dataset" / "path_map.v1.json"
_PATH_MAP_CACHE: tuple[str, int, int, dict] | None = None


class PathMappingError(ValueError):
    """Raised when a recorded dataset path cannot be resolved safely."""


def clear_path_map_cache() -> None:
    """Clear the resolver cache after an approved path map update or in tests."""
    global _PATH_MAP_CACHE
    _PATH_MAP_CACHE = None


def _load_path_map() -> dict | None:
    global _PATH_MAP_CACHE
    path = PATH_MAP_PATH
    if not path.is_file():
        _PATH_MAP_CACHE = None
        return None
    try:
        info = path.stat()
    except OSError as error:
        raise PathMappingError(f"Cannot stat path map {path}: {error}") from error
    key = (str(path.resolve()), info.st_mtime_ns, info.st_size)
    if _PATH_MAP_CACHE is not None and _PATH_MAP_CACHE[:3] == key:
        return _PATH_MAP_CACHE[3]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PathMappingError(f"Cannot read path map {path}: {error}") from error
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("entries", []), list)
        or not isinstance(data.get("prefix_maps", []), list)
    ):
        raise PathMappingError(f"Invalid path map structure: {path}")
    _PATH_MAP_CACHE = (*key, data)
    return data


def _posix_relative(value: str | Path) -> str | None:
    """Return repo-relative POSIX path, or None for an absolute path outside ROOT."""
    raw = str(value).replace("\\", "/")
    path = Path(raw)
    if path.is_absolute():
        try:
            relative = path.resolve(strict=False).relative_to(ROOT.resolve())
        except ValueError:
            return None
        return relative.as_posix()
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathMappingError(f"Parent directory traversal is not allowed: {value}")
    if not parts:
        raise PathMappingError(f"Empty dataset path is not allowed: {value!r}")
    return "/".join(parts)


def _safe_inside_root(value: str | Path) -> Path:
    candidate = Path(value)
    resolved = candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise PathMappingError(f"Resolved path escapes repository root: {value}") from error
    return resolved


def _verify_resolved(path: Path, expected_sha256: str | None) -> Path:
    if expected_sha256 is not None:
        if not path.is_file():
            raise PathMappingError(f"Resolved file does not exist: {path}")
        actual = sha256(path)
        if actual != expected_sha256:
            raise PathMappingError(
                f"Resolved file SHA-256 mismatch: {path} ({actual} != {expected_sha256})"
            )
    return path


def _resolve_legacy_data_path(value: str | Path, *, verify_sha256: str | None = None) -> Path:
    """Legacy path-map resolver (historical reproduction / pre-cutover compatibility only)."""
    path_map = _load_path_map()
    if path_map is None:
        return _verify_resolved(project_path(value), verify_sha256)
    relative = _posix_relative(value)
    if relative is None:
        # Preserve legacy absolute-path compatibility (e.g. synthetic tests/tools outside ROOT),
        # but still fail explicitly if the file does not exist.
        resolved = project_path(value)
        if not resolved.is_file():
            raise PathMappingError(f"Absolute path outside repository root does not exist: {value}")
        return _verify_resolved(resolved, verify_sha256)
    for entry in path_map.get("entries", []):
        if not isinstance(entry, dict):
            continue
        source_path = str(entry.get("source_path", "")).replace("\\", "/")
        legacy = [str(item).replace("\\", "/") for item in (entry.get("legacy_paths") or [])]
        if relative != source_path and relative not in legacy:
            continue
        candidates: list[str] = []
        for field in ("stable_path", "archive_path", "source_path"):
            candidate = entry.get(field)
            if isinstance(candidate, str) and candidate and candidate not in candidates:
                candidates.append(candidate)
        for candidate in candidates:
            resolved = _safe_inside_root(candidate)
            if resolved.is_file():
                return _verify_resolved(resolved, verify_sha256)
        raise PathMappingError(
            f"Path map entry has no existing target for {relative}: {candidates}"
        )
    best_prefix: dict | None = None
    best_prefix_length = -1
    for prefix_map in path_map.get("prefix_maps", []):
        if not isinstance(prefix_map, dict):
            continue
        prefix = str(prefix_map.get("prefix", "")).replace("\\", "/").rstrip("/")
        if not prefix or not (relative == prefix or relative.startswith(prefix + "/")):
            continue
        excluded = [
            str(item).replace("\\", "/").rstrip("/")
            for item in (prefix_map.get("exclude") or [])
        ]
        if any(item and (relative == item or relative.startswith(item + "/")) for item in excluded):
            continue
        if len(prefix) > best_prefix_length:
            best_prefix = prefix_map
            best_prefix_length = len(prefix)
    if best_prefix is not None:
        prefix = str(best_prefix["prefix"]).replace("\\", "/").rstrip("/")
        target_prefix = str(best_prefix["target_prefix"]).replace("\\", "/").rstrip("/")
        suffix = relative[len(prefix):].lstrip("/")
        target = f"{target_prefix}/{suffix}" if suffix else target_prefix
        resolved = _safe_inside_root(target)
        if resolved.is_file():
            return _verify_resolved(resolved, verify_sha256)
        original = _safe_inside_root(relative)
        if original.is_file():
            return _verify_resolved(original, verify_sha256)
        raise PathMappingError(f"Prefix map target missing for {relative}: {target}")
    original = _safe_inside_root(relative)
    if original.is_file():
        return _verify_resolved(original, verify_sha256)
    raise PathMappingError(f"Path not found and no path map entry: {relative}")


def resolve_data_path(
    value: str | Path,
    *,
    verify_sha256: str | None = None,
    legacy_reproduction: bool = False,
) -> Path:
    """Resolve a dataset path with the new layout preferred and explicit legacy boundary.

    - New layout present (``dataset/metadata/versions.json``): resolve only through
      new stable ``dataset/...`` paths or metadata aliases; old ``path_map`` is not
      consulted.
    - ``legacy_reproduction=True``: explicit historical reproduction delegates to
      the legacy path-map resolver.
    - New layout absent and not explicit reproduction: temporary pre-cutover
      compatibility via the legacy resolver.
    """
    return resolve_data_path_with_layout(
        value,
        root=ROOT,
        verify_sha256=verify_sha256,
        legacy_reproduction=legacy_reproduction,
        legacy_resolver=_resolve_legacy_data_path,
    )


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    publish_path(temporary, path, overwrite=True)


def publish_path(staged: Path, output: Path, *, overwrite: bool = False) -> None:
    """Bound Windows access/sharing retries while retaining atomic rename/replace."""
    for attempt in range(6):
        if not overwrite and (output.exists() or output.is_symlink()):
            raise FileExistsError(f"Output appeared during publication: {output}")
        try:
            if overwrite:
                staged.replace(output)
            else:
                staged.rename(output)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 5:
                raise
            time.sleep(0.05 * 2 ** attempt)


def load_yaml(path: Path) -> dict:
    import yaml

    class ConfigLoader(yaml.SafeLoader):
        def __init__(self, stream):
            super().__init__(stream)
            self.checked_mappings = set()

        def flatten_mapping(self, node):
            # Check explicit keys before flattening; YAML merge overrides remain valid.
            if id(node) not in self.checked_mappings:
                self.checked_mappings.add(id(node))
                seen = set()
                for key_node, _ in node.value:
                    if key_node.tag == "tag:yaml.org,2002:merge":
                        key = ("merge",)
                    elif key_node.tag == "tag:yaml.org,2002:value":
                        key = key_node.value
                    else:
                        key = self.construct_object(key_node)
                    try:
                        duplicate = key in seen
                        seen.add(key)
                    except TypeError as error:
                        raise yaml.constructor.ConstructorError(None, None, "Configuration keys must be hashable", key_node.start_mark) from error
                    if duplicate:
                        raise yaml.constructor.ConstructorError(None, None, f"Duplicate configuration key: {key}", key_node.start_mark)
            super().flatten_mapping(node)

    try:
        value = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=ConfigLoader)
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Cannot read YAML configuration {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML configuration {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def dataset_config(path: Path) -> dict:
    config = load_yaml(path)
    base = config_path(config.get("path", "."), "path", path.parent)
    config["path"] = str(base)
    for split in SPLITS:
        value = config.get(split)
        config[split] = str(config_path(value, split, base))
    names = config.get("names")
    if not isinstance(names, (list, dict)) or not names:
        raise ValueError("Class names must be a non-empty list or mapping")
    normalized = {}
    for key, name in (enumerate(names) if isinstance(names, list) else names.items()):
        if isinstance(key, bool) or not (isinstance(key, int) or isinstance(key, str) and re.fullmatch(r"[0-9]+", key)):
            raise ValueError(f"Class ID must be an integer or digit string: {key}")
        index = int(key)
        if index in normalized:
            raise ValueError(f"Repeated class ID after normalization: {key}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Class names must be non-empty strings")
        normalized[index] = name.strip()
    config["names"] = normalized
    if sorted(config["names"]) != list(range(len(config["names"]))):
        raise ValueError("Class IDs must be contiguous, starting at zero")
    if len(set(normalized.values())) != len(normalized):
        raise ValueError("Class names must be distinct")
    return config


def local_caches() -> None:
    for name, subdirectory in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib"), ("TORCH_HOME", "torch")):
        path = ROOT / ".cache" / subdirectory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)


def validate_run_name(name: object) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Experiment name must use letters, digits, underscores and hyphens")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name, re.IGNORECASE):
        raise ValueError("Experiment name cannot be a Windows reserved device name")


def run_directory(project: Path, name: str) -> Path:
    validate_run_name(name)
    path = project / name
    if path.exists():
        raise FileExistsError(f"Experiment already exists; choose a new name: {path}")
    path.mkdir(parents=True)
    return path


def normalize_device(requested: object) -> str:
    if isinstance(requested, int) and not isinstance(requested, bool) and requested >= 0:
        return str(requested)
    if isinstance(requested, str) and (requested in ("auto", "cpu") or re.fullmatch(r"[0-9]+", requested)):
        return requested
    raise ValueError("device must be auto, cpu, or a non-negative CUDA device index")


def select_device(requested: str) -> str | int:
    requested = normalize_device(requested)
    if requested == "cpu":
        return requested
    import torch
    if requested == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Prepare a CUDA PyTorch environment, or explicitly use --device cpu for a small check.")
        return 0
    index = int(requested)
    if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} is unavailable")
    return index


def dataset_fingerprint(config: dict) -> str:
    """Bind content, class names, frozen metadata and split membership."""
    digest = hashlib.sha256(b"ppe-dataset-fingerprint-v2")
    digest.update(json.dumps(config["names"], sort_keys=True).encode())
    base = Path(config["path"])
    for relative in ("manifest.json", *(f"splits/{split}.txt" for split in SPLITS)):
        path = base / relative
        digest.update(relative.encode())
        digest.update(sha256(path).encode() if path.is_file() else b"missing")
    for split in SPLITS:
        directory = Path(config[split])
        for image in sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
            digest.update(f"images/{split}/{image.name}".encode("utf-8"))
            digest.update(sha256(image).encode())
        label_dir = base / "labels" / split
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")
        for label in sorted(p for p in label_dir.glob("*.txt") if p.is_file()):
            digest.update(f"labels/{split}/{label.name}".encode("utf-8"))
            digest.update(sha256(label).encode())
    return digest.hexdigest()


def require_review(config: dict) -> None:
    review_path = Path(config["path"]) / "quality_review.json"
    if not review_path.is_file():
        raise RuntimeError("Inspect the label sheets and record the data review first: python -m src.data.review_dataset --help")
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise RuntimeError("Cannot read the data review record. Recheck data and record the review again.") from error
    if not isinstance(review, dict) or not isinstance(review.get("dataset_fingerprint"), str):
        raise RuntimeError("Invalid data review record. Recheck data and record the review again.")
    try:
        fingerprint = dataset_fingerprint(config)
    except OSError as error:
        raise RuntimeError("Cannot verify the reviewed dataset. Check missing or unreadable files.") from error
    if review["dataset_fingerprint"] != fingerprint:
        raise RuntimeError("The dataset changed after review. Recheck labels and update the review record.")
