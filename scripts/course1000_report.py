"""Generate historical Round4 M4 evidence reports without rebuilding old dataset trees.

Default invocation is a dry-run (no files written). Writing requires an explicit
``--output-dir``; inside the repository only the ``.cache/dataset_work/validation/``
tree is allowed, and an explicit path outside the repository is also allowed.
Legacy old-tree defaults are disabled; historical evidence/crops may be supplied
explicitly or resolved from new metadata, or through ``--legacy-reproduction``.
Old agent output trees are never rebuilt or written by this generator.
Historical literal old-tree paths are shown only with explicit
``--legacy-reproduction`` when the old data actually exists; current report
fields use current DS-REF-01 layout paths or explicit historical-evidence
relative references.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.course1000_experiments import (
    _decision_metrics,
    beijing_now,
    DATA,
    DATA_BOUNDARIES,
    FACE_SHA,
    PRODUCTION_CLASSIFIER,
    PRODUCTION_CLASSIFIER_SHA,
    REVERSE_SHA,
    SELECTION_RULE,
    SOURCE_FROZEN,
    environment_info,
    src_inference_hashes,
)
from src.common import PathMappingError, project_path, resolve_data_path, sha256, write_json
from src.dataset_layout import (
    DatasetLayoutError,
    is_legacy_path,
    is_new_stable_path,
    load_versions,
    lookup_versions_ref,
    new_layout_present,
    resolve_new_data_path,
)

ROOT = project_path(".")
RES = ROOT / "results"
SRC_FINAL_NET = "db7a3d18918cc21a79d737018f8219eb547b20fb843c82d3d965fad4751b3a47"
SRC_M3_CANDIDATE = "be158287b2759853475b641e6384bf3a846b900de5f751504ffbc4fddd1cf2eb"
# Explicit historical-reproduction-only logical paths (never active defaults or output paths).
REPRO_EVIDENCE_LOGICAL = "dataset/interim/codebuddy1/round4/M4_train"
REPRO_CROPS_LOGICAL = "dataset/interim/eye_crops"
REPORT_OUTPUT_ALLOWED_REL = ".cache/dataset_work/validation"
CURRENT_VERSION_ID = "course1000_v1_20261219"
DERIVED_YOLO_VERSION_ID = "course1000_v1_20261219_yolo"
HISTORICAL_EVIDENCE_BASE = (
    "explicit --evidence-dir historical read-only M4 evidence input (not active dataset)"
)
REPORT_OUTPUT_BASE = "report output directory (--output-dir; dry-run makes no writes)"
CROP_BUILD_RECORD_BY_EVAL = {
    "E00_production_crops_148": "results/course1000_e01_baseline/crop_build_record.json",
    "E01": "results/course1000_e01_baseline/crop_build_record.json",
    "E02": "results/course1000_e02_augment/crop_build_record.json",
    "E03_tight_crops": "results/course1000_e03_tight_crop/crop_build_record.json",
    "E04": "results/course1000_e04_hard_negative/crop_build_record.json",
    "E04_clean_code": "results/course1000_e04_hard_negative/crop_build_record.json",
    "E06_seed42": "results/course1000_e06_seed42/crop_build_record.json",
    "E06_seed123": "results/course1000_e06_seed123/crop_build_record.json",
    "E06_seed777": "results/course1000_e06_seed777/crop_build_record.json",
}
DRY_RUN = True
OUT: Path | None = None
PLANNED_OUTPUTS: list[str] = []


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _guard_output_dir(path: Path, *, root: Path | None = None) -> Path:
    """Allow only new validation report output or an explicit path outside the repo."""
    base = (root or ROOT).resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        return resolved
    allowed = (base / REPORT_OUTPUT_ALLOWED_REL).resolve()
    if resolved == allowed or allowed in resolved.parents:
        return resolved
    raise ValueError(
        "Report output inside the repository is only allowed under "
        f"{REPORT_OUTPUT_ALLOWED_REL}/ (never dataset, .archive, results, weights, docs or other .cache trees): {resolved}"
    )


def _emit_json(name: str, value: Any) -> None:
    if DRY_RUN:
        PLANNED_OUTPUTS.append(name)
        return
    if OUT is None:
        raise RuntimeError("Report output directory was not initialized")
    write_json(OUT / name, value)


def _emit_text(name: str, text: str) -> None:
    if DRY_RUN:
        PLANNED_OUTPUTS.append(name)
        return
    if OUT is None:
        raise RuntimeError("Report output directory was not initialized")
    (OUT / name).write_text(text, encoding="utf-8")


def _legacy_resolve_read(relative: str) -> Path:
    """Explicit historical reproduction through old path_map/direct old path only."""
    try:
        return resolve_data_path(relative, legacy_reproduction=True)  # type: ignore[call-arg]
    except TypeError:
        # Pre-integration compatibility: old resolve_data_path has no kwarg yet.
        return resolve_data_path(relative)
    except PathMappingError:
        raise


def _resolve_read(relative: str, *, legacy_reproduction: bool = False) -> Path:
    if legacy_reproduction:
        return _legacy_resolve_read(relative)
    try:
        return resolve_data_path(relative)
    except PathMappingError:
        return ROOT / relative


def _metadata_dir_alias(keys: tuple[str, ...]) -> Path | None:
    if not new_layout_present(ROOT):
        return None
    try:
        versions = load_versions(ROOT)
    except DatasetLayoutError:
        return None
    for key in keys:
        alias = lookup_versions_ref(versions, key)
        if not alias:
            continue
        try:
            candidate = resolve_new_data_path(alias, root=ROOT, versions=versions, expect="dir")
        except DatasetLayoutError:
            candidate_path = Path(alias)
            if candidate_path.is_absolute():
                candidate = candidate_path.resolve()
            else:
                candidate = (ROOT / alias).resolve()
            if not candidate.is_dir():
                continue
        return candidate
    return None


def _resolve_default_evidence_root(legacy_reproduction: bool) -> Path | None:
    explicit = _metadata_dir_alias(("m4_train_evidence", "evidence_m4_train", "m4_train", "m4_evidence"))
    if explicit is not None:
        return explicit
    if legacy_reproduction:
        probes = ("manifest_audit.json", "e06_multiseed_summary.json", "start_sha_manifest.json")
        for probe in probes:
            try:
                candidate = _legacy_resolve_read(f"{REPRO_EVIDENCE_LOGICAL}/{probe}")
            except (DatasetLayoutError, PathMappingError, OSError):
                continue
            if candidate.is_file():
                return candidate.parent
    return None


def _resolve_default_crops_root(legacy_reproduction: bool) -> Path | None:
    explicit = _metadata_dir_alias(("eye_crops", "m4_eye_crops", "eye_crops_root", "legacy_eye_crops"))
    if explicit is not None:
        return explicit
    if legacy_reproduction:
        probes = (
            "course1000_e01_baseline/crop_build_record.json",
            "course1000_e01_baseline/crop_manifest.json",
        )
        for probe in probes:
            try:
                candidate = _legacy_resolve_read(f"{REPRO_CROPS_LOGICAL}/{probe}")
            except (DatasetLayoutError, PathMappingError, OSError):
                continue
            if candidate.is_file():
                return candidate.parent.parent
    return None


def _resolve_evidence_file(relative: str, evidence_root: Path | None) -> Path:
    if evidence_root is None:
        raise RuntimeError("Historical M4 evidence root is not configured; pass --evidence-dir")
    return evidence_root / relative


def _resolve_crops_file(relative: str, crops_root: Path | None) -> Path:
    if crops_root is None:
        raise RuntimeError("Historical eye-crops root is not configured; pass --crops-root")
    return crops_root / relative


def _normalize_display_path(value: object, *, root: Path | None = None) -> str | None:
    """Return a project-relative POSIX path for current fields; reject legacy paths."""
    if not isinstance(value, (str, Path)):
        return None
    text = str(value).replace("\\", "/").strip()
    if not text:
        return None
    base = (root or ROOT).resolve()
    candidate = Path(text)
    if candidate.is_absolute():
        try:
            text = candidate.resolve(strict=False).relative_to(base).as_posix()
        except (OSError, ValueError):
            return text
    else:
        parts = [part for part in text.split("/") if part not in ("", ".")]
        if not parts or ".." in parts:
            return None
        text = "/".join(parts)
    if is_legacy_path(text):
        return None
    return text


def _reproduction_path_if_present(
    value: object,
    legacy_reproduction: bool,
    *,
    expect: str = "file",
    root: Path | None = None,
) -> dict[str, Any] | None:
    """Expose a historical literal path only with --legacy-reproduction and existing data."""
    if not legacy_reproduction or not isinstance(value, (str, Path)):
        return None
    text = str(value).replace("\\", "/").strip()
    if not text:
        return None
    base = (root or ROOT).resolve()
    candidate = Path(text)
    try:
        resolved = (
            candidate.resolve(strict=False)
            if candidate.is_absolute()
            else (base / candidate).resolve(strict=False)
        )
        relative = resolved.relative_to(base).as_posix()
    except (OSError, ValueError):
        return None
    exists = resolved.is_dir() if expect == "dir" else resolved.is_file()
    if not exists:
        return None
    return {
        "historical_reproduction": True,
        "note": (
            "Historical literal old-tree path shown only because --legacy-reproduction was "
            "explicit and the old data exists; never an active dataset or output path."
        ),
        "path_base": "project root (historical reproduction only)",
        "relative_path": relative,
    }


def _historical_reproduction_block(legacy_reproduction: bool, root: Path | None = None) -> dict[str, Any] | None:
    if not legacy_reproduction:
        return None
    entries: dict[str, Any] = {}
    candidates = (
        ("evidence_root", REPRO_EVIDENCE_LOGICAL, "dir"),
        ("crops_root", REPRO_CROPS_LOGICAL, "dir"),
        ("training_logs", f"{REPRO_EVIDENCE_LOGICAL}/logs", "dir"),
        ("provenance_remediation", f"{REPRO_EVIDENCE_LOGICAL}/provenance_remediation", "dir"),
    )
    for key, logical, expect in candidates:
        reference = _reproduction_path_if_present(logical, True, expect=expect, root=root)
        if reference is not None:
            entries[key] = reference
    if not entries:
        return None
    return {
        "historical": True,
        "note": (
            "Historic old-tree locations reproduced only with explicit --legacy-reproduction "
            "and present data; not active defaults and not current report fields."
        ),
        "entries": entries,
    }


def _historical_evidence_ref(
    relative: str,
    evidence_root: Path | None,
    *,
    expect: str = "file",
) -> dict[str, Any] | None:
    """Reference a historical evidence input file relative to explicit --evidence-dir."""
    if evidence_root is None:
        return None
    clean = relative.replace("\\", "/").strip("/")
    target = evidence_root / clean
    exists = target.is_dir() if expect == "dir" else target.is_file()
    if not exists:
        return None
    return {
        "kind": "historical_evidence_input",
        "path_base": HISTORICAL_EVIDENCE_BASE,
        "relative_path": clean,
    }


def _provenance_remediation_refs(evidence_root: Path | None) -> dict[str, Any]:
    return {
        "report": _historical_evidence_ref("provenance_remediation/REPORT.md", evidence_root),
        "clean_rerun_metadata": _historical_evidence_ref(
            "provenance_remediation/clean_rerun_metadata.json", evidence_root
        ),
        "old_vs_clean_comparison": _historical_evidence_ref(
            "provenance_remediation/old_vs_clean_comparison.json", evidence_root
        ),
        "commands_clean_rerun_log": _historical_evidence_ref(
            "provenance_remediation/commands_clean_rerun.log", evidence_root
        ),
        "corrigendum": _historical_evidence_ref(
            "provenance_remediation/corrigendum.json", evidence_root
        ),
        "regression_log": _historical_evidence_ref(
            "provenance_remediation/run_regression.log", evidence_root
        ),
        "superseded_original_files": _historical_evidence_ref(
            "provenance_remediation/superseded_original_files", evidence_root, expect="dir"
        ),
    }


def _validate_current_layout(
    root: Path | None = None,
    *,
    expected_frozen_sha: str | None = None,
    expected_derived_sha: str | None = None,
) -> dict[str, str]:
    """Validate DS-REF-01 metadata and return current stable paths for report display."""
    base = (root or ROOT).resolve()
    if not new_layout_present(base):
        raise DatasetLayoutError(f"New layout metadata missing: {base / 'dataset/metadata/versions.json'}")
    versions = load_versions(base)
    active = versions.get("active")
    active_id = active.get("course1000") if isinstance(active, dict) else None
    active_id = active_id or versions.get("active_course1000") or versions.get("course1000_active")
    if active_id != CURRENT_VERSION_ID:
        raise DatasetLayoutError(f"Unexpected active course1000 version in metadata: {active_id!r}")
    active_versions = versions.get("active_versions")
    if not isinstance(active_versions, dict) or not isinstance(active_versions.get(CURRENT_VERSION_ID), dict):
        raise DatasetLayoutError(f"Missing active_versions entry for {CURRENT_VERSION_ID}")
    active_info = active_versions[CURRENT_VERSION_ID]
    snapshot_dir = active_info.get("frozen_snapshot_dir")
    if not isinstance(snapshot_dir, str) or not snapshot_dir.strip():
        raise DatasetLayoutError(f"Missing frozen_snapshot_dir for {CURRENT_VERSION_ID}")
    frozen_rel = snapshot_dir.replace("\\", "/").rstrip("/") + "/manifest.json"
    source_sha = active_info.get("source_manifest_sha256")
    if expected_frozen_sha and isinstance(source_sha, str) and source_sha != expected_frozen_sha:
        raise DatasetLayoutError(
            f"Metadata source_manifest_sha256 {source_sha} differs from saved run.json {expected_frozen_sha}"
        )
    resolve_new_data_path(
        frozen_rel,
        root=base,
        versions=versions,
        verify_sha256=expected_frozen_sha,
        expect="file",
    )
    freeze_manifests = versions.get("source_freeze_manifests")
    yolo_info = (
        freeze_manifests.get(DERIVED_YOLO_VERSION_ID)
        if isinstance(freeze_manifests, dict)
        else None
    )
    yolo_dir = yolo_info.get("snapshot_dir") if isinstance(yolo_info, dict) else None
    if not isinstance(yolo_dir, str) or not yolo_dir.strip():
        yolo_dir = f"dataset/metadata/versions/{DERIVED_YOLO_VERSION_ID}/"
    yolo_rel = yolo_dir.replace("\\", "/").rstrip("/")
    resolve_new_data_path(yolo_rel, root=base, versions=versions, expect="dir")
    derived_rel = yolo_rel + "/manifest.json"
    resolve_new_data_path(
        derived_rel,
        root=base,
        versions=versions,
        verify_sha256=expected_derived_sha,
        expect="file",
    )
    targets = active_info.get("targets") if isinstance(active_info.get("targets"), dict) else {}
    paths = {
        "versions_metadata": "dataset/metadata/versions.json",
        "frozen_manifest": frozen_rel,
        "derived_metadata_dir": yolo_rel,
        "derived_manifest": derived_rel,
        "goggles_root": "dataset/goggles",
        "goggles_manifest": str(targets.get("goggles_manifest") or "dataset/goggles/manifest.csv"),
        "goggles_groups": str(targets.get("goggles_groups") or "dataset/goggles/groups.json"),
        "originals_root": "dataset/originals",
        "originals_sources": str(targets.get("originals_sources") or "dataset/originals/sources.csv"),
        "originals_licenses": str(targets.get("originals_licenses") or "dataset/originals/licenses.json"),
        "faces_data_yaml": str(targets.get("faces_data_yaml") or "dataset/faces/data.yaml"),
    }
    for key in ("goggles_manifest", "goggles_groups", "originals_sources", "originals_licenses", "faces_data_yaml"):
        resolve_new_data_path(paths[key], root=base, versions=versions, expect="file")
    for key in ("goggles_root", "originals_root"):
        resolve_new_data_path(paths[key], root=base, versions=versions, expect="dir")
    return paths


def _load_current_goggles_index(
    root: Path | None = None,
    *,
    layout: dict[str, str] | None = None,
) -> dict[str, Any]:
    base = (root or ROOT).resolve()
    manifest_rel = (layout or {}).get("goggles_manifest") or "dataset/goggles/manifest.csv"
    manifest_path: Path | None = None
    if new_layout_present(base):
        try:
            versions = load_versions(base)
            manifest_path = resolve_new_data_path(
                manifest_rel, root=base, versions=versions, expect="file"
            )
        except DatasetLayoutError:
            manifest_path = None
    if manifest_path is None:
        candidate = base / manifest_rel
        if candidate.is_file():
            manifest_path = candidate
    if manifest_path is None:
        return {"manifest_path": None, "by_uid": {}, "by_sha": {}}
    by_uid: dict[str, dict[str, Any]] = {}
    by_sha: dict[str, dict[str, Any]] = {}
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            display = str(row.get("display_path") or "").strip()
            if not display:
                continue
            record = {
                "uid": row.get("uid"),
                "display_path": display.replace("\\", "/"),
                "sha256": (
                    row.get("sha256")
                    or row.get("display_sha256_expected")
                    or row.get("original_sha256")
                ),
                "label": row.get("label"),
                "split": row.get("split"),
            }
            if record["uid"]:
                by_uid[str(record["uid"])] = record
            for sha in {
                row.get("sha256"),
                row.get("display_sha256_expected"),
                row.get("original_sha256"),
            }:
                if sha:
                    by_sha[str(sha)] = record
    return {"manifest_path": manifest_rel, "by_uid": by_uid, "by_sha": by_sha}


def _resolve_current_source_path(
    entry: dict[str, Any],
    source_index: dict[str, Any] | None,
    *,
    root: Path | None = None,
) -> str | None:
    if not source_index:
        return None
    base = (root or ROOT).resolve()
    uid = entry.get("uid")
    source_sha = entry.get("source_sha256")
    record = None
    if uid and str(uid) in (source_index.get("by_uid") or {}):
        candidate = source_index["by_uid"][str(uid)]
        if not source_sha or not candidate.get("sha256") or candidate["sha256"] == source_sha:
            record = candidate
    if record is None and source_sha:
        record = (source_index.get("by_sha") or {}).get(str(source_sha))
    if record is None:
        return None
    normalized = _normalize_display_path(record.get("display_path"), root=base)
    if normalized is None or not is_new_stable_path(normalized, root=base):
        return None
    target = base / normalized
    return normalized if target.is_file() else None


def _sanitize_source_fields(
    entry: dict[str, Any],
    source_index: dict[str, Any] | None,
    *,
    legacy_reproduction: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    result = dict(entry)
    historical = result.get("source_path")
    result["source_path"] = _resolve_current_source_path(result, source_index, root=root)
    if historical:
        reference = _reproduction_path_if_present(historical, legacy_reproduction, root=root)
        if reference is not None:
            result["historical_source_path"] = reference
    return result


def _resolve_crop_build_record(
    name: str,
    crops_root: Path | None,
    *,
    root: Path | None = None,
) -> Path:
    base = (root or ROOT).resolve()
    current = base / "results" / name / "crop_build_record.json"
    if current.is_file():
        return current
    if crops_root is not None:
        legacy_candidate = crops_root / name / "crop_build_record.json"
        if legacy_candidate.is_file():
            return legacy_candidate
    raise FileNotFoundError(
        f"Crop build record for {name} is missing from results/{name}/crop_build_record.json "
        "and no historical crops root provides it"
    )


def _hard_negative_samples(crops_root: Path | None, *, root: Path | None = None) -> dict[str, int]:
    base = (root or ROOT).resolve()
    run_path = base / "results" / "course1000_e04_hard_negative" / "run.json"
    if run_path.is_file():
        hard_negative = ((load_json(run_path).get("crop_build") or {}).get("hard_negative") or {})
        summary = hard_negative.get("summary") if isinstance(hard_negative, dict) else None
        if isinstance(summary, dict) and summary:
            return {
                "false_positive": int(summary.get("false_positive_hard_negative", 0)),
                "false_negative": int(summary.get("false_negative_hard_positive", 0)),
                "low_margin": int(summary.get("low_margin_train_sample", 0)),
                "extra_copies": int(hard_negative.get("created_extra_files", 0)),
            }
    if crops_root is not None:
        manifest_path = crops_root / "course1000_e04_hard_negative/hard_negative_manifest.json"
        if manifest_path.is_file():
            manifest = load_json(manifest_path)
            summary = manifest.get("summary", {})
            return {
                "false_positive": summary.get("false_positive_hard_negative", 0),
                "false_negative": summary.get("false_negative_hard_positive", 0),
                "low_margin": summary.get("low_margin_train_sample", 0),
                "extra_copies": manifest.get("created_extra_files", 0),
            }
    raise FileNotFoundError(
        "Hard-negative summary is missing from results/course1000_e04_hard_negative/run.json "
        "and no historical crops root provides it"
    )


def _prepare_eval_meta(meta: dict[str, Any], *, root: Path | None = None) -> dict[str, Any]:
    result = dict(meta)
    if "weights_path" in result:
        result["weights_path"] = _normalize_display_path(result["weights_path"], root=root)
    return result


def _prepare_crop_meta(
    key: str,
    meta: dict[str, Any],
    *,
    legacy_reproduction: bool = False,
    root: Path | None = None,
) -> dict[str, Any]:
    result = copy.deepcopy(meta)
    if "weights_path" in result:
        result["weights_path"] = _normalize_display_path(result["weights_path"], root=root)
    historical_manifest = result.pop("crop_manifest", None)
    record = CROP_BUILD_RECORD_BY_EVAL.get(key)
    if record and (root or ROOT).resolve().joinpath(record).is_file():
        result["crop_build_record"] = record
        result["crop_build_record_scope"] = "current results experiment crop build summary"
    if historical_manifest:
        reference = _reproduction_path_if_present(
            historical_manifest, legacy_reproduction, root=root
        )
        if reference is not None:
            result["historical_reproduction_crop_manifest"] = reference
    return result


_LEGACY_COMMAND_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:"
    r"dataset/(?:processed|interim|raw)/[^\s\"']+"
    r"|dataset/path_map\.v1\.json"
    r"|\.cache/[^\s\"']+"
    r"|\.archive/[^\s\"']+"
    r")"
)


def _sanitize_historical_command(command: str) -> tuple[str, bool]:
    """Redact legacy old-tree path tokens from displayed historical command text."""
    sanitized = _LEGACY_COMMAND_PATH_RE.sub("<historical-old-path>", command)
    return sanitized, sanitized != command


def _sanitize_sha_manifest(
    manifest: Any,
    layout: dict[str, str] | None,
    *,
    legacy_reproduction: bool = False,
    root: Path | None = None,
) -> Any:
    if not isinstance(manifest, dict):
        return manifest
    result = copy.deepcopy(manifest)
    for key, layout_key in (("frozen_manifest", "frozen_manifest"), ("derived_manifest", "derived_manifest")):
        record = result.get(key)
        if not isinstance(record, dict):
            continue
        historical_path = record.get("path")
        sanitized = {name: value for name, value in record.items() if name != "path"}
        if layout and layout.get(layout_key):
            sanitized["path"] = layout[layout_key]
            sanitized["path_scope"] = "current DS-REF-01 metadata path (content SHA verified)"
        else:
            sanitized["path_scope"] = "current DS-REF-01 metadata path unavailable"
        if historical_path:
            reference = _reproduction_path_if_present(historical_path, legacy_reproduction, root=root)
            if reference is not None:
                sanitized["historical_reproduction"] = reference
        result[key] = sanitized
    return result


def _training_manifest_hashes() -> tuple[str, str]:
    """Read frozen/derived manifest SHA-256 from saved training run metadata."""
    run_path = RES / TRAIN_NAMES[0] / "run.json"
    if run_path.is_file():
        run = load_json(run_path)
        shas = run.get("sha256") if isinstance(run, dict) else {}
        if isinstance(shas, dict):
            frozen = shas.get("frozen_manifest")
            derived = shas.get("derived_manifest")
            if isinstance(frozen, str) and isinstance(derived, str):
                return frozen, derived
    raise FileNotFoundError(
        "Cannot derive frozen/derived manifest SHA-256 from saved run.json; "
        "historical dataset paths are no longer active defaults"
    )


def compact(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "total": metrics["total"],
        "correct": metrics["correct"],
        "errors": metrics["errors"],
        "accuracy": metrics["accuracy"],
        "coverage": metrics["coverage"],
        "decided_accuracy": metrics.get("decided_accuracy"),
        "abstained": metrics["abstained"],
        "abstain_by_expected": metrics["abstain_by_expected"],
        "expected_counts": metrics["expected_counts"],
        "predicted_counts": metrics["predicted_counts"],
        "wearing_positive": metrics["wearing_positive"],
        "not_wearing_false_positive_rate": metrics["not_wearing_false_positive_rate"],
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "reasons": metrics["reasons"],
        "reasons_by_expected": metrics["reasons_by_expected"],
        "localization": metrics.get("localization"),
        "classification_after_reverse_on_localized": metrics.get("classification_after_reverse_on_localized"),
    }


def pct(num: int, den: int) -> str:
    return f"{num}/{den} ({num / den * 100:.2f}%)" if den else f"{num}/{den}"


EVAL_SOURCES = {
    "E00_initial": "results/course1000_e00_baseline/eval_val_initial/metrics.json",
    "E00_final_code": "results/course1000_e00_baseline/eval_val_final_code/metrics.json",
    "E01": "results/course1000_e01_baseline/eval_val/metrics.json",
    "E02": "results/course1000_e02_augment/eval_val/metrics.json",
    "E03_production_crop": "results/course1000_e03_tight_crop/eval_val/metrics.json",
    "E03_tight_geometry_adapter": "results/course1000_e03_tight_crop/eval_val_tight_geometry/metrics.json",
    "E04": "results/course1000_e04_hard_negative/eval_val/metrics.json",
    "E05_reverse_on_E04": "results/course1000_e05_reverse_ablation/eval_val_reverse_on/metrics.json",
    "E05_reverse_off_E04": "results/course1000_e05_reverse_ablation/eval_val_reverse_off/metrics.json",
    "E05_reverse_on_final_seed123": "results/course1000_e06_seed123/eval_val_final_code/metrics.json",
    "E05_reverse_off_final_seed123": "results/course1000_e05_reverse_ablation/eval_val_seed123_reverse_off/metrics.json",
    "E06_seed42": "results/course1000_e06_seed42/eval_val/metrics.json",
    "E06_seed123": "results/course1000_e06_seed123/eval_val/metrics.json",
    "E06_seed777": "results/course1000_e06_seed777/eval_val/metrics.json",
    "FINAL_seed123_val_final_code": "results/course1000_e06_seed123/eval_val_final_code/metrics.json",
    "FINAL_selected_test": "results/course1000_e06_seed123/eval_test/metrics.json",
    # Clean-code (final net db7a...) val-only reruns; old superseded dirs preserved above and untouched.
    "E04_clean_code": "results/course1000_e04_hard_negative/eval_val_clean_code/metrics.json",
    "E05_reverse_on_E04_clean_code": "results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_on/metrics.json",
    "E05_reverse_off_E04_clean_code": "results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_off/metrics.json",
    "E05_reverse_on_final_seed123_clean_code": "results/course1000_e05_reverse_ablation/clean_code/eval_val_seed123_reverse_on/metrics.json",
    "E05_reverse_off_final_seed123_clean_code": "results/course1000_e05_reverse_ablation/clean_code/eval_val_seed123_reverse_off/metrics.json",
}
CROP_SOURCES = {
    "E00_production_crops_148": "results/course1000_e00_baseline/classifier_val_crops_production_crops.json",
    "E01": "results/course1000_e01_baseline/classifier_val_crops.json",
    "E02": "results/course1000_e02_augment/classifier_val_crops.json",
    "E03_tight_crops": "results/course1000_e03_tight_crop/classifier_val_crops.json",
    "E04": "results/course1000_e04_hard_negative/classifier_val_crops.json",
    "E04_clean_code": "results/course1000_e04_hard_negative/classifier_val_crops_clean_code.json",
    "E06_seed42": "results/course1000_e06_seed42/classifier_val_crops.json",
    "E06_seed123": "results/course1000_e06_seed123/classifier_val_crops.json",
    "E06_seed777": "results/course1000_e06_seed777/classifier_val_crops.json",
}
TRAIN_NAMES = [
    "course1000_e01_baseline",
    "course1000_e02_augment",
    "course1000_e03_tight_crop",
    "course1000_e04_hard_negative",
    "course1000_e06_seed42",
    "course1000_e06_seed123",
    "course1000_e06_seed777",
]


def src_tag(combined: object) -> str:
    if combined == SRC_FINAL_NET:
        return "db7a 干净"
    if combined == SRC_M3_CANDIDATE:
        return "be158 superseded"
    return str(combined)[:12] if combined else "unknown"


def changed_rows(pred_a_path: Path, pred_b_path: Path) -> list[dict[str, Any]]:
    """Return rows whose decision/reason differs between two prediction files."""
    by_uid_b = {row["uid"]: row for row in load_json(pred_b_path)}
    rows: list[dict[str, Any]] = []
    for row_a in load_json(pred_a_path):
        row_b = by_uid_b.get(row_a["uid"])
        if row_b is None:
            rows.append({"uid": row_a["uid"], "missing_in_b": True})
            continue
        diffs = {
            field: {"a": row_a.get(field), "b": row_b.get(field)}
            for field in ("predicted_label", "predicted_role", "correct", "reason")
            if row_a.get(field) != row_b.get(field)
        }
        if diffs:
            rows.append({
                "uid": row_a["uid"],
                "expected_label": row_a.get("expected_label"),
                "diffs": diffs,
            })
    return rows


def main(argv: list[str] | None = None) -> None:
    global DRY_RUN, OUT, PLANNED_OUTPUTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence-dir",
        help=(
            "Read-only historical M4 evidence root. Default: resolve a new metadata mapping; "
            "otherwise require explicit input (old interim default is disabled)."
        ),
    )
    parser.add_argument(
        "--crops-root",
        help=(
            "Optional read-only historical eye-crops root fallback. Default: resolve a new "
            "metadata mapping if present; current results/<experiment>/crop_build_record.json "
            "is preferred and no old interim default is used."
        ),
    )
    parser.add_argument(
        "--output-dir",
        help=(
            "Writable report output directory. Omit for default dry-run (no writes). "
            f"Inside the repo only {REPORT_OUTPUT_ALLOWED_REL}/ is allowed; explicit outside path allowed."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and compute the report in memory without writing files (default when --output-dir omitted)",
    )
    parser.add_argument(
        "--legacy-reproduction",
        action="store_true",
        help="Explicitly allow historical path_map/direct old paths for default evidence/crops resolution only",
    )
    args = parser.parse_args(argv)
    legacy_reproduction = args.legacy_reproduction
    DRY_RUN = args.dry_run or args.output_dir is None
    PLANNED_OUTPUTS = []
    OUT = None
    if args.output_dir is not None:
        try:
            guarded = _guard_output_dir(project_path(args.output_dir))
        except ValueError as error:
            parser.error(str(error))
        if not DRY_RUN:
            guarded.mkdir(parents=True, exist_ok=True)
            OUT = guarded
    evidence_root = (
        project_path(args.evidence_dir)
        if args.evidence_dir
        else _resolve_default_evidence_root(legacy_reproduction)
    )
    if evidence_root is None:
        raise SystemExit(
            "Historical M4 evidence root is not configured: pass --evidence-dir "
            "(or provide a new metadata mapping; old interim default disabled)"
        )
    crops_root = (
        project_path(args.crops_root)
        if args.crops_root
        else _resolve_default_crops_root(legacy_reproduction)
    )
    sha_source, sha_derived = _training_manifest_hashes()
    layout_paths: dict[str, str] | None = None
    if new_layout_present(ROOT):
        try:
            layout_paths = _validate_current_layout(
                ROOT,
                expected_frozen_sha=sha_source,
                expected_derived_sha=sha_derived,
            )
        except (DatasetLayoutError, OSError) as error:
            raise SystemExit(f"Current dataset layout validation failed: {error}") from error
    source_index = _load_current_goggles_index(ROOT, layout=layout_paths)
    historical_block = _historical_reproduction_block(legacy_reproduction)
    provenance_meta_path = _resolve_evidence_file("provenance_remediation/clean_rerun_metadata.json", evidence_root)
    comparison_path = _resolve_evidence_file("provenance_remediation/old_vs_clean_comparison.json", evidence_root)
    regression_meta_path = _resolve_evidence_file("provenance_remediation/regression_metadata.json", evidence_root)
    corrigendum_path = _resolve_evidence_file("provenance_remediation/corrigendum.json", evidence_root)
    provenance_meta = load_json(provenance_meta_path) if provenance_meta_path.is_file() else None
    old_vs_clean = load_json(comparison_path) if comparison_path.is_file() else None
    regression_meta = load_json(regression_meta_path) if regression_meta_path.is_file() else None
    corrigendum = load_json(corrigendum_path) if corrigendum_path.is_file() else None
    remediation_refs = _provenance_remediation_refs(evidence_root)
    start_manifest = load_json(_resolve_evidence_file("start_sha_manifest.json", evidence_root))
    end_manifest = load_json(_resolve_evidence_file("end_sha_manifest.json", evidence_root))
    manifest_audit = load_json(_resolve_evidence_file("manifest_audit.json", evidence_root))

    all_eval: dict[str, Any] = {}
    for key, rel in EVAL_SOURCES.items():
        data = load_json(ROOT / rel)
        meta, metrics = data["meta"], data["metrics"]
        all_eval[key] = {
            "source": rel,
            "meta": _prepare_eval_meta({
                "split": meta["split"],
                "weights_path": meta["weights_path"],
                "weights_sha256": meta["weights_sha256"],
                "reverse_enabled": meta["reverse_enabled"],
                "crop_geometry": meta["crop_geometry"],
                "device": meta["device"],
                "input_profile": meta["input_profile"],
                "resized_count": meta["resized_count"],
                "input_rejected_count": meta["input_rejected_count"],
                "elapsed_seconds": meta["elapsed_seconds"],
                "mean_elapsed_ms": meta["mean_elapsed_ms"],
                "src_inference_combined_sha256": meta["src_inference_before"]["combined_sha256"],
                "note": meta["note"],
            }, root=ROOT),
            "metrics": compact(metrics),
        }
    crop_eval: dict[str, Any] = {}
    for key, rel in CROP_SOURCES.items():
        data = load_json(ROOT / rel)
        crop_eval[key] = {
            "source": rel,
            "meta": _prepare_crop_meta(
                key, data["meta"], legacy_reproduction=legacy_reproduction, root=ROOT
            ),
            "metrics": data["metrics"],
        }

    preds = load_json(RES / "course1000_e06_seed123/eval_test/predictions.json")
    errors = [row for row in preds if not row["correct"]]
    error_groups = Counter((row["expected_label"], row["predicted_role"], row["reason"]) for row in errors)
    error_rows = []
    for row in errors:
        entry = {
            "index": row["index"],
            "uid": row["uid"],
            "source_sha256": row.get("source_sha256"),
            "expected_label": row["expected_label"],
            "predicted_label": row["predicted_label"],
            "predicted_role": row["predicted_role"],
            "reason": row["reason"],
            "probabilities": row.get("probabilities"),
            "face_box": row.get("face_box"),
        }
        historical_source = row.get("source_path")
        entry["source_path"] = historical_source
        error_rows.append(
            _sanitize_source_fields(
                entry, source_index, legacy_reproduction=legacy_reproduction, root=ROOT
            )
        )
    rejected = [
        _sanitize_source_fields(
            row, source_index, legacy_reproduction=legacy_reproduction, root=ROOT
        )
        for row in preds
        if row["reason"] == "input_rejected"
    ]
    decoded_preds = [row for row in preds if row["reason"] != "input_rejected"]
    decoded_metrics = _decision_metrics(decoded_preds)
    confidence_wrong = sorted(
        [row for row in errors if row.get("probabilities")],
        key=lambda row: max(row["probabilities"].values()),
        reverse=True,
    )[:10]
    test_error_analysis = {
        "source": "results/course1000_e06_seed123/eval_test/predictions.json",
        "source_path_scope": (
            "source_path 为按 uid/source_sha256 从当前 DS-REF-01 dataset/goggles/manifest.csv "
            "display_path 解析的现役路径；历史逐图路径仅在显式 --legacy-reproduction 且旧数据存在时"
            "以 historical_source_path 标注。"
        ),
        "current_source_manifest": source_index.get("manifest_path"),
        "total": len(preds),
        "correct": len(preds) - len(errors),
        "errors": len(errors),
        "error_groups": [
            {"expected": key[0], "predicted": key[1], "reason": key[2], "count": value}
            for key, value in sorted(error_groups.items())
        ],
        "input_rejected": rejected,
        "errors_list": error_rows,
        "highest_confidence_errors": [
            {
                "index": row["index"],
                "uid": row["uid"],
                "expected_label": row["expected_label"],
                "predicted_role": row["predicted_role"],
                "reason": row["reason"],
                "max_probability": round(max(row["probabilities"].values()), 6),
                "probabilities": row["probabilities"],
            }
            for row in confidence_wrong
        ],
        "decoded_only_excluding_input_rejected": {
            "note": "Secondary denominator excluding 3 >8MiB upload-contract input_rejected rows; primary denominator remains 150; not used for tuning.",
            "total": decoded_metrics["total"],
            "correct": decoded_metrics["correct"],
            "errors": decoded_metrics["errors"],
            "accuracy": decoded_metrics["accuracy"],
            "coverage": decoded_metrics["coverage"],
            "wearing_positive": decoded_metrics["wearing_positive"],
            "not_wearing_false_positive_rate": decoded_metrics["not_wearing_false_positive_rate"],
            "confusion_matrix": decoded_metrics["confusion_matrix"],
            "reasons": decoded_metrics["reasons"],
        },
    }
    if historical_block is not None:
        test_error_analysis["historical_reproduction"] = historical_block
    _emit_json("test_error_analysis.json", test_error_analysis)

    train_meta: dict[str, Any] = {}
    for name in TRAIN_NAMES:
        run = load_json(RES / name / "run.json")
        crop_record_path = _resolve_crop_build_record(name, crops_root)
        crop = load_json(crop_record_path)
        short = name.replace("course1000_", "")
        training_meta = {
            "config_path": _normalize_display_path(run.get("config_path"), root=ROOT),
            "config_snapshot": f"results/{name}/config_snapshot.yaml",
            "seed": run.get("seed"),
            "epochs": run.get("epochs"),
            "smoke_epochs": run.get("smoke_epochs"),
            "batch": run.get("batch"),
            "device": run.get("device"),
            "dataloader_workers": run.get("dataloader_workers", 0 if name == "course1000_e01_baseline" else "see args.yaml"),
            "cache": run.get("cache", False),
            "crop_geometry": run.get("crop_geometry"),
            "crop_params": run.get("crop_params"),
            "augment_mode": run.get("augment", {}).get("mode"),
            "hard_negative_mode": run.get("hard_negative", {}).get("mode"),
            "elapsed_seconds": run.get("elapsed_seconds"),
            "started_at_beijing": run.get("started_at_beijing"),
            "completed_at_beijing": run.get("completed_at_beijing"),
            "formal_best_weights": run.get("formal_best_weights"),
            "formal_best_sha256": run.get("formal_best_sha256"),
            "formal_elapsed_seconds": run.get("stages", {}).get("formal", {}).get("elapsed_seconds"),
            "formal_results_csv": run.get("stages", {}).get("formal", {}).get("results_csv"),
            "formal_args_yaml": run.get("stages", {}).get("formal", {}).get("args_yaml"),
            "formal_verified_json": run.get("stages", {}).get("formal", {}).get("verified_json"),
            "effective_counts": crop.get("effective_counts"),
            "base_counts": crop.get("base_counts"),
            "training_log": f"results/{name}/train.log",
            "results_train_log": f"results/{name}/train.log",
        }
        for path_key in (
            "config_snapshot",
            "formal_best_weights",
            "formal_results_csv",
            "formal_args_yaml",
            "formal_verified_json",
            "training_log",
            "results_train_log",
        ):
            if isinstance(training_meta.get(path_key), str):
                training_meta[path_key] = _normalize_display_path(training_meta[path_key], root=ROOT)
        crop_record_rel = _normalize_display_path(crop_record_path, root=ROOT)
        if crop_record_rel:
            training_meta["crop_build_record"] = crop_record_rel
        historical_log = _reproduction_path_if_present(
            f"{REPRO_EVIDENCE_LOGICAL}/logs/{short}_train.log",
            legacy_reproduction,
            root=ROOT,
        )
        if historical_log is not None:
            training_meta["historical_reproduction_training_log"] = historical_log
        train_meta[name] = training_meta

    training_provenance: dict[str, Any] = {}
    for name in TRAIN_NAMES:
        run = load_json(RES / name / "run.json")
        training_provenance[name] = {
            "started_at_beijing": run.get("started_at_beijing"),
            "completed_at_beijing": run.get("completed_at_beijing"),
            "src_inference_start_combined_sha256": (run.get("src_inference_at_train_start") or {}).get("combined_sha256"),
            "src_inference_end_combined_sha256": (run.get("src_inference_at_train_end") or {}).get("combined_sha256"),
        }
    rem_runs = provenance_meta.get("runs", []) if provenance_meta else []
    clean_run_span = (
        f"{rem_runs[0]['started_at_beijing']}–{rem_runs[-1]['ended_at_beijing']}"
        if rem_runs else "unavailable"
    )
    clean_identical = bool(
        old_vs_clean
        and old_vs_clean["summary"]["all_pairs_metrics_exact_equal"]
        and old_vs_clean["summary"]["all_pairs_rows_identical_decision_fields"]
        and old_vs_clean["summary"]["all_pairs_errors_identical"]
        and old_vs_clean["summary"]["max_probability_abs_diff_all_pairs"] == 0
    )
    clean_superseded_pairs = (
        old_vs_clean["summary"]["old_superseded_pairs"] if old_vs_clean else []
    )
    clean_summary_sentence = (
        f"干净代码补跑实际时间 {clean_run_span}（北京时间），6 次 val/裁片评估的 "
        f"`src_inference_before/after` 均为最终净代码 db7a...；与旧证据逐图 "
        f"label/role/correct/reason/probabilities/face_box 及完整 metrics/errors 对比："
        f"{'全部完全一致（0 行差异，概率最大绝对差 0.0）' if clean_identical else '存在差异，见 provenance_remediation/old_vs_clean_comparison.json'}。"
        if old_vs_clean else
        "provenance_remediation 补跑对比尚未生成；不得宣称旧 E04/E05 证据已在最终代码下复现。"
    )
    comparison = {
        "generated_at_beijing": beijing_now(),
        "selection_rule": SELECTION_RULE,
        "data_version": "course1000_v1_20261219",
        "source_manifest_sha256": sha_source,
        "derived_manifest_sha256": sha_derived,
        "src_inference_sha256": src_inference_hashes(),
        "current_layout_paths": layout_paths or {},
        "current_layout_validated": layout_paths is not None,
        "data_boundaries": DATA_BOUNDARIES,
        "evaluations": all_eval,
        "classifier_val_crops": crop_eval,
        "training": train_meta,
        "test_error_analysis_summary": {
            "total": test_error_analysis["total"],
            "correct": test_error_analysis["correct"],
            "errors": test_error_analysis["errors"],
            "error_groups": test_error_analysis["error_groups"],
            "input_rejected_count": len(rejected),
            "decoded_only_excluding_input_rejected": {
                "total": decoded_metrics["total"],
                "correct": decoded_metrics["correct"],
                "errors": decoded_metrics["errors"],
                "accuracy": decoded_metrics["accuracy"],
                "coverage": decoded_metrics["coverage"],
                "wearing_positive": decoded_metrics["wearing_positive"],
                "not_wearing_false_positive_rate": decoded_metrics["not_wearing_false_positive_rate"],
                "confusion_matrix": decoded_metrics["confusion_matrix"],
            },
        },
        "provenance": {
            "final_net_src_inference_combined_sha256": SRC_FINAL_NET,
            "concurrent_m3_candidate_combined_sha256": SRC_M3_CANDIDATE,
            "evaluations_src_inference_combined_sha256": {
                key: entry["meta"]["src_inference_combined_sha256"] for key, entry in all_eval.items()
            },
            "classifier_val_crops_src_inference_combined_sha256": {
                key: entry["meta"].get("src_inference", {}).get("combined_sha256") for key, entry in crop_eval.items()
            },
            "training_runs_src_inference": training_provenance,
            "remediation": {
                "historical_evidence_reference_base": HISTORICAL_EVIDENCE_BASE,
                "clean_rerun_metadata": remediation_refs["clean_rerun_metadata"] if provenance_meta else None,
                "old_vs_clean_comparison": remediation_refs["old_vs_clean_comparison"] if old_vs_clean else None,
                "corrigendum": remediation_refs["corrigendum"] if corrigendum else None,
                "clean_run_span_beijing": clean_run_span,
                "old_superseded_pairs": clean_superseded_pairs,
                "all_pairs_identical": clean_identical,
                "comparison_summary": old_vs_clean["summary"] if old_vs_clean else None,
                "clean_rerun_command_note": (
                    "Historical command strings redact old-tree path tokens as "
                    "<historical-old-path>; raw command text remains in the historical evidence input."
                ),
                "clean_rerun_runs": [
                    {
                        "step": run["step"],
                        "command": _sanitize_historical_command(str(run["command"]))[0],
                        **(
                            {"command_paths_redacted": True}
                            if _sanitize_historical_command(str(run["command"]))[1]
                            else {}
                        ),
                        "started_at_beijing": run["started_at_beijing"],
                        "ended_at_beijing": run["ended_at_beijing"],
                        "exit_code": run["exit_code"],
                        "out_path": run["out_path"],
                        "src_inference_combined_before": run["src_inference_combined_before"],
                        "src_inference_combined_after": run["src_inference_combined_after"],
                        "metrics_digest": run["metrics_digest"],
                    }
                    for run in rem_runs
                ],
                "metric_naming_note": (
                    "classification_after_reverse_on_localized is an end-to-end subset over rows returning "
                    "face_box (val 150/150; test 142/150), not pure classification accuracy or localization IoU recall."
                ),
                "cross_group_test_access_note": (
                    "M3 concurrent group evaluated course1000 test at 09:04:18-09:05:47 with release classifier "
                    "23f84b... + M3 learned gate (M3_validity/predictions_course1000_test.json), before M4 precommit "
                    "09:44:53. M4 did not use that artifact; at Round4 level the global sealed-test claim does not hold."
                ),
            },
        },
    }
    if historical_block is not None:
        comparison["historical_reproduction"] = historical_block
    _emit_json("experiment_comparison.json", comparison)

    lines: list[str] = []
    lines.append("# Round4 M4 训练与模型选择｜实验对比表")
    lines.append("")
    lines.append(
        f"生成时间：{beijing_now()}。数据版本：course1000_v1_20261219"
        f"（冻结 manifest SHA-256 `{sha_source}`；派生清单 SHA-256 `{sha_derived}`）。"
        + (
            f"当前新布局冻结 manifest：`{layout_paths['frozen_manifest']}`；"
            f"派生元数据目录：`{layout_paths['derived_metadata_dir']}`。"
            if layout_paths else
            "当前新布局 metadata 未检测到（历史复现模式）。"
        )
    )
    lines.append("")
    lines.append("## 1. Val 端到端对比（统一 create_inference_pipeline，生产 eye_region_patch，反向排除 ON，CPU；分母均为 150）")
    lines.append("")
    lines.append("| 实验/臂 | 代码 provenance (`src_inference`) | 权重 SHA-256 前12位 | 准确率(正确/150,错) | 覆盖(判定/150) | 佩戴 P (TP/(TP+FP)) | 佩戴 R (TP/61) | 佩戴 F1 | 未佩戴误报 (FP/89) | 拒识(无法判断/150) | 主要拒识原因 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    order = [
        "E00_initial", "E00_final_code", "E01", "E02", "E03_production_crop",
        "E03_tight_geometry_adapter", "E04", "E04_clean_code", "E06_seed42",
        "E06_seed123", "E06_seed777", "FINAL_seed123_val_final_code",
    ]
    labels_map = {
        "E00_initial": "E00 发布三权重(初始代码时点)",
        "E00_final_code": "E00 发布三权重(最终代码复跑)",
        "E01": "E01 千张基线",
        "E02": "E02 轻度增强",
        "E03_production_crop": "E03 紧裁切(生产裁切兼容评测)",
        "E03_tight_geometry_adapter": "E03 紧裁切(匹配紧裁切适配器)",
        "E04": "E04 困难负样本过采样(初次，历史证据)",
        "E04_clean_code": "E04 困难负样本过采样(干净代码补跑 db7a，权威)",
        "E06_seed42": "E06 seed42",
        "E06_seed123": "E06 seed123 (最终选定)",
        "E06_seed777": "E06 seed777",
        "FINAL_seed123_val_final_code": "FINAL seed123 最终代码复跑",
    }
    for key in order:
        entry = all_eval[key]
        metrics = entry["metrics"]
        wp = metrics["wearing_positive"]
        reasons = ", ".join(f"{name}={count}" for name, count in metrics["reasons"].items())
        lines.append(
            f"| {labels_map[key]} | {src_tag(entry['meta']['src_inference_combined_sha256'])} | "
            f"`{entry['meta']['weights_sha256'][:12]}` | "
            f"{pct(metrics['correct'], metrics['total'])}，错{metrics['errors']} | "
            f"{pct(metrics['coverage']['decided'], metrics['coverage']['denominator'])} | "
            f"{wp['precision']['tp']}/{wp['precision']['tp_plus_fp']} ({wp['precision']['rate']*100:.2f}%) | "
            f"{wp['recall']['tp']}/{wp['recall']['tp_plus_fn']} ({wp['recall']['rate']*100:.2f}%) | "
            f"{wp['f1']['value']:.4f} | "
            f"{metrics['not_wearing_false_positive_rate']['false_positives']}/{metrics['not_wearing_false_positive_rate']['denominator']} "
            f"({metrics['not_wearing_false_positive_rate']['rate']*100:.2f}%) | "
            f"{metrics['abstained']['count']}/150 ({metrics['abstained']['rate']*100:.2f}%) | {reasons} |"
        )
    lines.append("")
    lines.append(
        "说明：`src/inference` 开始/结束快照均为最终净代码 `db7a3d18918cc21a79d737018f8219eb547b20fb843c82d3d965fad4751b3a47`，"
        "但中间 08:57–约 09:16 存在 M3 并发 learned-realness 候选代码 `be158287...`（10 文件，含 `goggles_realness.py`）。"
        "旧 E04 val（09:06:17）、E05 E04 reverse ON/OFF（09:08:44/09:10:17）、E04 classifier（09:06:26）元数据记录为 be158（superseded）；"
        "E04 run.json 起止与 E06 seed42 训练开始也记录 be158（训练脚本不依赖该推理改动，权重 SHA 已校验）。"
        "初次报告关于中间无漂移且全部 val 在开始 SHA 下完成的表述错误，已由本更正撤销。"
    )
    lines.append(
        f"更正后干净代码补跑：{clean_summary_sentence} 权威结论采用 `*_clean_code` 行/目录，旧证据目录与旧文件保留为 superseded 审计链，"
        "逐项对比见 `provenance_remediation/old_vs_clean_comparison.json`。E06 seed123 最终 val/test 本身为 db7a 干净记录。"
    )
    lines.append(
        "逐图预测/错误见各 `eval_*` 目录 `metrics.json` / `predictions.json` / `errors.json`；"
        "`classification_after_reverse_on_localized` 指返回 face_box 的端到端子集（val 150/150；test 142/150），"
        "非纯分类准确率或定位 IoU 召回。"
    )
    lines.append("")
    lines.append("### 混淆矩阵（行=期望 wearing/not_wearing，列=预测 wearing/not_wearing/unknown）")
    lines.append("")
    lines.append("| 实验/臂 | 代码 provenance | wearing 行 | not_wearing 行 |")
    lines.append("|---|---|---|---|")
    for key in order:
        matrix = all_eval[key]["metrics"]["confusion_matrix"]["matrix"]
        lines.append(
            f"| {labels_map[key]} | {src_tag(all_eval[key]['meta']['src_inference_combined_sha256'])} | "
            f"{matrix[0]} | {matrix[1]} |"
        )
    lines.append("")
    lines.append("## 2. Val 裁片分类器直接评估（无门控/反向排除；匹配 val 裁片分母 148）")
    lines.append("")
    lines.append("| 实验 | 代码 provenance (`src_inference`) | 权重 SHA 前12位 | 阈值后准确率(正确/148,错) | 佩戴 P | 佩戴 R | 佩戴 F1 | 未佩戴误报(FP/88) | 原始 argmax 准确率 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for key, entry in crop_eval.items():
        metrics = entry["metrics"]
        wp = metrics["wearing_positive"]
        lines.append(
            f"| {key} | {src_tag(entry['meta'].get('src_inference', {}).get('combined_sha256'))} | "
            f"`{entry['meta']['weights_sha256'][:12]}` | "
            f"{pct(metrics['correct'], metrics['total'])}，错{metrics['errors']} | "
            f"{wp['precision']['tp']}/{wp['precision']['tp_plus_fp']} ({wp['precision']['rate']*100:.2f}%) | "
            f"{wp['recall']['tp']}/{wp['recall']['tp_plus_fn']} ({wp['recall']['rate']*100:.2f}%) | "
            f"{wp['f1']['value']:.4f} | "
            f"{metrics['not_wearing_false_positive_rate']['false_positives']}/{metrics['not_wearing_false_positive_rate']['denominator']} "
            f"({metrics['not_wearing_false_positive_rate']['rate']*100:.2f}%) | "
            f"{pct(metrics['raw_argmax']['correct'], metrics['raw_argmax']['denominator'])} |"
        )
    lines.append("")
    lines.append(
        "注：裁片分母 148 是 train/val 准备阶段单脸定位成功并裁剪出的 val 样本数"
        "（原始 val 150 中 2 张未形成单脸裁片）；端到端评估始终以 150 为分母。"
        "E04 旧 `classifier_val_crops.json` 记录 be158（superseded），新 `classifier_val_crops_clean_code.json` 在 db7a 下补跑，"
        "两者阈值口径、原始 argmax、逐图概率/标签/原因完全一致（见 old_vs_clean_comparison.json）。"
    )
    lines.append("")
    lines.append("## 3. E05 反向排除消融（val，权重不重训；E04 权重与最终 seed123 权重均记录）")
    lines.append("")
    lines.append("| 模型权重 | 代码 provenance | 反向排除 | 准确率(正确/150,错) | 覆盖(判定/150) | 佩戴 P | 佩戴 R | 佩戴 F1 | 未佩戴误报(FP/89) | 拒识原因 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    arms = [
        ("E04 权重（初次，历史证据）", "E05_reverse_on_E04"),
        ("E04 权重（初次，历史证据）", "E05_reverse_off_E04"),
        ("E04 权重（干净代码补跑 db7a，权威）", "E05_reverse_on_E04_clean_code"),
        ("E04 权重（干净代码补跑 db7a，权威）", "E05_reverse_off_E04_clean_code"),
        ("最终 E06 seed123 权重（干净代码补跑 db7a，权威）", "E05_reverse_on_final_seed123_clean_code"),
        ("最终 E06 seed123 权重（干净代码补跑 db7a，权威）", "E05_reverse_off_final_seed123_clean_code"),
    ]
    for label, key in arms:
        entry = all_eval[key]
        metrics = entry["metrics"]
        wp = metrics["wearing_positive"]
        reverse = "ON" if entry["meta"]["reverse_enabled"] else "OFF"
        reasons = ", ".join(f"{name}={count}" for name, count in metrics["reasons"].items())
        lines.append(
            f"| {label} | {src_tag(entry['meta']['src_inference_combined_sha256'])} | {reverse} | "
            f"{pct(metrics['correct'], metrics['total'])}，错{metrics['errors']} | "
            f"{pct(metrics['coverage']['decided'], 150)} | "
            f"{wp['precision']['tp']}/{wp['precision']['tp_plus_fp']} ({wp['precision']['rate']*100:.2f}%) | "
            f"{wp['recall']['tp']}/{wp['recall']['tp_plus_fn']} ({wp['recall']['rate']*100:.2f}%) | "
            f"{wp['f1']['value']:.4f} | "
            f"{metrics['not_wearing_false_positive_rate']['false_positives']}/89 "
            f"({metrics['not_wearing_false_positive_rate']['rate']*100:.2f}%) | {reasons} |"
        )
    lines.append("")
    # Prediction paths have predictions.json next to metrics.json.
    e05_e04_clean_changed = changed_rows(
        ROOT / Path(EVAL_SOURCES["E05_reverse_on_E04_clean_code"]).parent / "predictions.json",
        ROOT / Path(EVAL_SOURCES["E05_reverse_off_E04_clean_code"]).parent / "predictions.json",
    )
    e05_seed_clean_on = ROOT / Path(EVAL_SOURCES["E05_reverse_on_final_seed123_clean_code"]).parent / "predictions.json"
    e05_seed_clean_off = ROOT / Path(EVAL_SOURCES["E05_reverse_off_final_seed123_clean_code"]).parent / "predictions.json"
    e05_seed_changed = changed_rows(e05_seed_clean_on, e05_seed_clean_off)
    e04_on_m = all_eval["E05_reverse_on_E04_clean_code"]["metrics"]
    e04_off_m = all_eval["E05_reverse_off_E04_clean_code"]["metrics"]
    f_on_m = all_eval["E05_reverse_on_final_seed123_clean_code"]["metrics"]
    f_off_m = all_eval["E05_reverse_off_final_seed123_clean_code"]["metrics"]
    lines.append(
        f"E04 权重反排 ON/OFF：旧证据在 be158（superseded）下 0 行变化、ordinary_eyewear_veto=0；"
        f"干净代码 db7a 补跑 ON/OFF 仍为 {e04_on_m['correct']}/150 vs {e04_off_m['correct']}/150，"
        f"{len(e05_e04_clean_changed)} 行变化，ordinary_eyewear_veto ON={e04_on_m['reasons'].get('ordinary_eyewear_veto', 0)}。"
        f"最终 seed123 权重干净代码补跑 ON/OFF 有 {len(e05_seed_changed)} 行变化（旧干净 db7a 记录同样 3 行，逐行一致）："
        f"2 张期望佩戴被 veto 成 not_wearing（召回受损），1 张期望未佩戴由 wearing 改为 not_wearing（误报减少）；"
        f"净准确率 OFF {f_off_m['correct']}/150 比 ON {f_on_m['correct']}/150 高 "
        f"{f_off_m['correct'] - f_on_m['correct']} 例，ON 未佩戴误报 "
        f"{f_on_m['not_wearing_false_positive_rate']['false_positives']}/89 优于 OFF "
        f"{f_off_m['not_wearing_false_positive_rate']['false_positives']}/89，ON 佩戴精确率 "
        f"{f_on_m['wearing_positive']['precision']['rate']*100:.2f}% 高于 OFF "
        f"{f_off_m['wearing_positive']['precision']['rate']*100:.2f}%，ON 佩戴召回 "
        f"{f_on_m['wearing_positive']['recall']['rate']*100:.2f}% 低于 OFF "
        f"{f_off_m['wearing_positive']['recall']['rate']*100:.2f}%。"
        "最终 test 验收按发布入口保留反向排除 ON，未重训或覆盖反向权重；"
        "旧 E05 seed123 原始 clean db7a 记录（eval_val_final_code、eval_val_seed123_reverse_off）保留，并与 clean_code 补跑逐图一致。"
    )
    lines.append("")
    lines.append("## 4. E06 多种子（E04 配置，固定种子 42/123/777）")
    lines.append("")
    lines.append("| 种子 | 权重 SHA-256 | Val 正确/150 | Val 准确率 | 未佩戴 FP/89 | 佩戴 F1 | 覆盖判定/150 |")
    lines.append("|---:|---|---|---|---|---|---|")
    for name in ["course1000_e06_seed42", "course1000_e06_seed123", "course1000_e06_seed777"]:
        seed = name.split("seed")[-1]
        entry = all_eval[f"E06_seed{seed}"]
        metrics = entry["metrics"]
        lines.append(
            f"| {seed} | `{entry['meta']['weights_sha256']}` | {metrics['correct']}/150 | "
            f"{metrics['correct']/150*100:.2f}% | "
            f"{metrics['not_wearing_false_positive_rate']['false_positives']}/89 | "
            f"{metrics['wearing_positive']['f1']['value']:.4f} | {metrics['coverage']['decided']}/150 |"
        )
    lines.append("")
    stats = load_json(_resolve_evidence_file("e06_multiseed_summary.json", evidence_root))["stats"]
    lines.append(
        f"均值/样本标准差（n=3）：Val 正确数 mean={stats['val_correct']['mean']:.2f}, "
        f"sample_std={stats['val_correct']['sample_std']:.2f}"
        f"（population_std={stats['val_correct']['population_std']:.2f}）；"
        f"准确率 mean={stats['val_accuracy_rate']['mean']*100:.2f}%, "
        f"sample_std={stats['val_accuracy_rate']['sample_std']*100:.2f}%；"
        f"未佩戴 FP mean={stats['not_wearing_fp_count']['mean']:.2f}, "
        f"sample_std={stats['not_wearing_fp_count']['sample_std']:.2f}；"
        f"佩戴 F1 mean={stats['wearing_f1']['mean']:.4f}, "
        f"sample_std={stats['wearing_f1']['sample_std']:.4f}；"
        f"覆盖判定 mean={stats['coverage_decided']['mean']:.2f}, "
        f"sample_std={stats['coverage_decided']['sample_std']:.2f}。"
    )
    lines.append("")
    lines.append(
        "选定规则预先固定为：val 端到端正确数降序 → 未佩戴误报数升序 → 佩戴 F1 降序 → "
        "覆盖判定数降序 → 平均耗时升序 → 名称升序。seed123 正确数 136/150 最高，按规则选为最终权重"
        "（`results/course1000_e06_seed123/formal/weights/best.pt`，"
        "SHA-256 `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`）。"
        "test 未参与 M4 选模或调参，最终验收前已写入 `final_selection_precommit.json` 预登记。"
    )
    lines.append(
        "预登记证据强度如实说明：E01–E04 优胜者依据及 E06 种子列表 42/123/777 出现在 `commands.log`（早于 E06 运行），"
        "`e06_seed*.yaml` 与 `e05_reverse_ablation.yaml` mtime 为 2026-12-19T09:07:02+08:00（早于首个 E06 训练开始 09:11:17）；"
        "但唯一的不可变预登记 JSON `final_selection_precommit.json` 于 09:44:26 构造、09:44:53 落盘（全部 E06 val 完成后）。"
        "这是流程/文档保障而非代码级锁（`--split test` 无 one-shot/precommit 代码守卫，`test_used_for_selection=False` 为硬编码元数据）。"
        "E06 seed42 训练 run.json 起点记录 be158、终点 db7a（M3 回退发生在训练窗口内），其 val/classifier 评估在 db7a 下完成；"
        "seed123/777 训练与三种子 val 评估均为 db7a 干净记录。"
    )
    lines.append("")
    lines.append("## 5. 最终封存 test 验收（仅一次，原图上传口径，含 3 个 >8MiB 上传契约拒收）")
    lines.append("")
    test_entry = all_eval["FINAL_selected_test"]
    test_metrics = test_entry["metrics"]
    twp = test_metrics["wearing_positive"]
    lines.append(
        f"- 权重：`{test_entry['meta']['weights_path']}`，SHA-256 `{test_entry['meta']['weights_sha256']}`；"
        f"设备 CPU；反向排除 ON；输入口径 `{test_entry['meta']['input_profile']}`"
        f"（未开启 --resize-oversize；`resized_count=0`，"
        f"`input_rejected_count={test_entry['meta']['input_rejected_count']}`）。"
    )
    lines.append(
        f"- 端到端：{pct(test_metrics['correct'], test_metrics['total'])}，错误 {test_metrics['errors']}；"
        f"覆盖(已判定) {pct(test_metrics['coverage']['decided'], test_metrics['coverage']['denominator'])}；"
        f"拒识(无法判断) {test_metrics['abstained']['count']}/150"
        f"（{test_metrics['abstained']['rate']*100:.2f}%）；"
        f"已判定中准确率 {pct(test_metrics['correct'], test_metrics['coverage']['decided'])}"
        f"（错 {test_metrics['coverage']['decided']-test_metrics['correct']}）。"
    )
    lines.append(
        f"- 佩戴正类：TP={twp['tp']}, FP={twp['fp']}, FN={twp['fn']}"
        f"（期望佩戴 66 张，其中无法判断 {test_metrics['abstain_by_expected']['wearing']}），"
        f"精确率 {twp['precision']['tp']}/{twp['precision']['tp_plus_fp']} = "
        f"{twp['precision']['rate']*100:.2f}%，召回 {twp['recall']['tp']}/{twp['recall']['tp_plus_fn']} = "
        f"{twp['recall']['rate']*100:.2f}%，F1={twp['f1']['value']:.4f}。"
    )
    lines.append(
        f"- 未佩戴误报：{test_metrics['not_wearing_false_positive_rate']['false_positives']}/"
        f"{test_metrics['not_wearing_false_positive_rate']['denominator']} = "
        f"{test_metrics['not_wearing_false_positive_rate']['rate']*100:.2f}%"
        f"（期望未佩戴 84 张，另有 {test_metrics['abstain_by_expected']['not_wearing']} 张无法判断）。"
    )
    lines.append(
        f"- 混淆矩阵（行=期望 wearing/not_wearing，列=预测 wearing/not_wearing/unknown）："
        f"`{test_metrics['confusion_matrix']['matrix']}`。"
    )
    lines.append(
        f"- 拒识原因总数：`{test_metrics['reasons']}`；按期望类别：`{test_metrics['reasons_by_expected']}`。"
    )
    lines.append(
        f"- 返回 face_box 的端到端子集（`classification_after_reverse_on_localized`，"
        f"分母为返回 face_box 的 {test_metrics['localization']['face_box_returned']}/"
        f"{test_metrics['localization']['denominator']} 行）："
        f"{pct(test_metrics['classification_after_reverse_on_localized']['correct'], test_metrics['classification_after_reverse_on_localized']['denominator'])}，"
        f"错 {test_metrics['classification_after_reverse_on_localized']['errors']}。"
        "该字段名为既有 schema 保留，实际是该子集上的端到端结果（含带框但被门控拒识/判错行），"
        "不是纯分类准确率或定位 IoU 召回；course1000 无人工头框，不计算 IoU 定位精度。"
    )
    lines.append(
        f"- 仅 147 张可解码图像分母（排除 3 条 >8MiB 上传契约 `input_rejected`，仅作并列披露、不用于调参）："
        f"正确 {decoded_metrics['correct']}/{decoded_metrics['total']}（{decoded_metrics['accuracy']['rate']*100:.2f}%），"
        f"错误 {decoded_metrics['errors']}；覆盖 {decoded_metrics['coverage']['decided']}/{decoded_metrics['total']}"
        f"（{decoded_metrics['coverage']['rate']*100:.2f}%）；佩戴 P {decoded_metrics['wearing_positive']['precision']['tp']}/"
        f"{decoded_metrics['wearing_positive']['precision']['tp_plus_fp']}（{decoded_metrics['wearing_positive']['precision']['rate']*100:.2f}%）、"
        f"R {decoded_metrics['wearing_positive']['recall']['tp']}/{decoded_metrics['wearing_positive']['recall']['tp_plus_fn']}"
        f"（{decoded_metrics['wearing_positive']['recall']['rate']*100:.2f}%）、F1 {decoded_metrics['wearing_positive']['f1']['value']:.4f}；"
        f"未佩戴误报 {decoded_metrics['not_wearing_false_positive_rate']['false_positives']}/"
        f"{decoded_metrics['not_wearing_false_positive_rate']['denominator']}"
        f"（{decoded_metrics['not_wearing_false_positive_rate']['rate']*100:.2f}%）；"
        f"混淆矩阵 `{decoded_metrics['confusion_matrix']['matrix']}`。"
        "主指标仍以 150 为分母（含 3 条上传契约拒收错误），不得表述为全部 150 张均完成模型推理。"
    )
    lines.append(
        "- 跨组 test 访问边界（经理转达独立复核发现，如实记录）：并发 M3 组于 09:04:18–09:05:47 使用发布分类器 "
        "`23f84b...` + M3 learned realness head（非 M4 候选权重）评估了 course1000 test，生成 "
        "`M3_validity/predictions_course1000_test.json`，早于 M4 precommit 09:44:53；M3 回退决策部分依赖该 test 结果。"
        "M4 自身未引用该产物、未用于选模/调参，M4 的 test 评估仅一次且在 precommit 之后；但 Round4 层面“course1000 test "
        "在最终验收前全局封存未用”的表述不成立，阶段验收须按“外组并发访问”明确记录。"
    )
    lines.append(
        "- 时间线说明：`final_selection_precommit.json` 内部 created_at 09:44:26、文件 mtime 09:44:53，早于 "
        "`eval_test` 目录创建 09:47:37 与 `metrics.json` 写入 09:49:00；precommit 字段 "
        "`test_evaluation_started_at_beijing=09:44:53` 实为文件写入/检查时间（非 test 命令开始；commands.log 记 09:47:36、"
        "独立复核测得 09:47:37，误差 163.6s）。M4 磁盘仅一个 `eval_test` 目录，test 未用于 M4 调参。"
    )
    lines.append(
        "- 逐图预测/错误索引/错误案例：`results/course1000_e06_seed123/eval_test/predictions.json`、"
        "`errors.json`、`metrics.json`；错误归类与全部 33 条错误（含 3 条 input_rejected）及 147 分母子集统计见 "
        "`test_error_analysis.json`。"
    )
    lines.append("")
    lines.append("### test 错误归类（期望类别 / 预测 / 原因 → 数量）")
    lines.append("")
    for group in test_error_analysis["error_groups"]:
        lines.append(f"- {group['expected']} → {group['predicted']}（{group['reason']}）：{group['count']} 张")
    lines.append(
        f"- 上传契约拒收 input_rejected：{len(rejected)} 张（原图 >8MiB，全部期望佩戴："
        f"{', '.join(row['uid'] for row in rejected)}）。"
    )
    lines.append("")
    lines.append("### val 端同代码 E00 vs 最终模型对比（最终代码复跑，分母 150）")
    lines.append("")
    e0 = all_eval["E00_final_code"]["metrics"]
    ef = all_eval["FINAL_seed123_val_final_code"]["metrics"]
    lines.append(
        f"- E00 发布三权重：准确率 {pct(e0['correct'], e0['total'])}（错 {e0['errors']}），"
        f"覆盖 {e0['coverage']['decided']}/150，佩戴 P {e0['wearing_positive']['precision']['tp']}/"
        f"{e0['wearing_positive']['precision']['tp_plus_fp']}、R {e0['wearing_positive']['recall']['tp']}/"
        f"{e0['wearing_positive']['recall']['tp_plus_fn']}、F1 {e0['wearing_positive']['f1']['value']:.4f}，"
        f"未佩戴 FP {e0['not_wearing_false_positive_rate']['false_positives']}/89，"
        f"拒识 {e0['abstained']['count']}/150，混淆矩阵 {e0['confusion_matrix']['matrix']}。"
    )
    lines.append(
        f"- 最终 E06 seed123（val）：准确率 {pct(ef['correct'], ef['total'])}（错 {ef['errors']}），"
        f"覆盖 {ef['coverage']['decided']}/150，佩戴 P {ef['wearing_positive']['precision']['tp']}/"
        f"{ef['wearing_positive']['precision']['tp_plus_fp']}、R {ef['wearing_positive']['recall']['tp']}/"
        f"{ef['wearing_positive']['recall']['tp_plus_fn']}、F1 {ef['wearing_positive']['f1']['value']:.4f}，"
        f"未佩戴 FP {ef['not_wearing_false_positive_rate']['false_positives']}/89，"
        f"拒识 {ef['abstained']['count']}/150，混淆矩阵 {ef['confusion_matrix']['matrix']}。"
    )
    lines.append(
        f"- 差值：正确数 {ef['correct']}-{e0['correct']} = +{ef['correct']-e0['correct']}；"
        f"未佩戴误报减少 {e0['not_wearing_false_positive_rate']['false_positives']-ef['not_wearing_false_positive_rate']['false_positives']} 例；"
        f"佩戴召回同为 {ef['wearing_positive']['recall']['tp']}/{ef['wearing_positive']['recall']['tp_plus_fn']}"
        f"（TP {ef['wearing_positive']['tp']}，FN {ef['wearing_positive']['fn']}）；"
        f"覆盖增加 {ef['coverage']['decided']-e0['coverage']['decided']} 例。"
    )
    lines.append("")
    _emit_text("experiment_comparison.md", "\n".join(lines) + "\n")

    # Derive progress numbers from loaded evidence rather than hardcoding literals.
    m_e00 = all_eval["E00_final_code"]["metrics"]
    m_e01 = all_eval["E01"]["metrics"]
    m_e02 = all_eval["E02"]["metrics"]
    m_e03_prod = all_eval["E03_production_crop"]["metrics"]
    m_e03_tight = all_eval["E03_tight_geometry_adapter"]["metrics"]
    m_e04_old = all_eval["E04"]["metrics"]
    m_e04_clean = all_eval["E04_clean_code"]["metrics"]
    hn_samples = _hard_negative_samples(crops_root)
    e05_e04_changed_progress = changed_rows(
        ROOT / Path(EVAL_SOURCES["E05_reverse_on_E04_clean_code"]).parent / "predictions.json",
        ROOT / Path(EVAL_SOURCES["E05_reverse_off_E04_clean_code"]).parent / "predictions.json",
    )
    e05_seed_changed_progress = changed_rows(
        ROOT / Path(EVAL_SOURCES["E05_reverse_on_final_seed123_clean_code"]).parent / "predictions.json",
        ROOT / Path(EVAL_SOURCES["E05_reverse_off_final_seed123_clean_code"]).parent / "predictions.json",
    )
    e05_e04_on = all_eval["E05_reverse_on_E04_clean_code"]["metrics"]
    e05_e04_off = all_eval["E05_reverse_off_E04_clean_code"]["metrics"]
    e05_seed_on = all_eval["E05_reverse_on_final_seed123_clean_code"]["metrics"]
    e05_seed_off = all_eval["E05_reverse_off_final_seed123_clean_code"]["metrics"]
    seed_val_values = [float(all_eval[f"E06_seed{seed}"]["metrics"]["correct"]) for seed in (42, 123, 777)]
    seed_val_by_seed = {
        str(seed): all_eval[f"E06_seed{seed}"]["metrics"]["correct"] for seed in (42, 123, 777)
    }
    e06_ranked = []
    for seed in (42, 123, 777):
        entry = all_eval[f"E06_seed{seed}"]
        m = entry["metrics"]
        sort_key = (
            -m["correct"],
            m["not_wearing_false_positive_rate"]["false_positives"],
            -m["wearing_positive"]["f1"]["value"],
            -m["coverage"]["decided"],
            entry["meta"]["mean_elapsed_ms"],
            f"course1000_e06_seed{seed}",
        )
        e06_ranked.append((sort_key, seed))
    e06_ranked.sort(key=lambda item: item[0])
    selected_seed = e06_ranked[0][1]
    selected_run = f"course1000_e06_seed{selected_seed}"
    seed_f1_on = e05_seed_on["wearing_positive"]
    seed_f1_off = e05_seed_off["wearing_positive"]
    tp_loss = seed_f1_off["tp"] - seed_f1_on["tp"]
    fp_fixed = (
        e05_seed_off["not_wearing_false_positive_rate"]["false_positives"]
        - e05_seed_on["not_wearing_false_positive_rate"]["false_positives"]
    )
    e05_tradeoff = (
        f"ON fixes {fp_fixed} not_wearing FP but vetoes {tp_loss} true wearing; "
        f"net accuracy {e05_seed_on['correct'] - e05_seed_off['correct']:+d}, "
        f"FP {e05_seed_on['not_wearing_false_positive_rate']['false_positives'] - e05_seed_off['not_wearing_false_positive_rate']['false_positives']:+d}, "
        f"precision {(seed_f1_on['precision']['rate'] - seed_f1_off['precision']['rate']) * 100:+.2f}pp, "
        f"recall {(seed_f1_on['recall']['rate'] - seed_f1_off['recall']['rate']) * 100:+.2f}pp"
    )
    regression_entry: dict[str, Any] = {
        "command": ".venv\\Scripts\\python.exe -X utf8 tests/run_regression.py",
        "original_run": {
            "log": _historical_evidence_ref("logs/run_regression.log", evidence_root),
            "decoded_content": "Ran 142 tests in 2.913s; OK",
            "file_mtime_beijing": corrigendum["run_regression_original_log"]["file_mtime_beijing"] if corrigendum else "2026-12-19T09:55:51+08:00",
            "commands_log_claimed_window": "2026-12-19T09:49:10+08:00 -> 2026-12-19T09:49:25+08:00",
            "note": "Original log preserved; timing mismatch disclosed in corrigendum.",
        },
    }
    if regression_meta:
        regression_entry.update({
            "result": f"Ran {regression_meta.get('tests_run')} tests in {regression_meta.get('internal_elapsed_seconds', regression_meta.get('elapsed_seconds'))}s; OK",
            "exit_code": regression_meta.get("exit_code"),
            "log": _historical_evidence_ref(
                "provenance_remediation/run_regression.log", evidence_root
            ),
            "clean_code_rerun_started_at_beijing": regression_meta.get("started_at_beijing"),
            "clean_code_rerun_ended_at_beijing": regression_meta.get("ended_at_beijing"),
            "clean_code_rerun_log_sha256": regression_meta.get("log_sha256"),
            "thread_limits": regression_meta.get("thread_env"),
        })
    else:
        regression_entry.update({
            "result": "provenance_remediation regression_metadata.json not present yet",
            "exit_code": None,
            "log": None,
        })
    progress = {
        "updated_at_beijing": beijing_now(),
        "actor": "Round4 M4 GPU training workgroup",
        "status": "completed_with_limitations",
        "milestone": "M4 training and model selection",
        "authorization": "Manager confirmed user explicitly authorized formal training including local --start",
        "environment": environment_info(),
        "current_layout_paths": layout_paths or {},
        "historical_evidence_reference_base": HISTORICAL_EVIDENCE_BASE,
        "started_at_beijing": start_manifest["created_at_beijing"],
        "completed_at_beijing": beijing_now(),
        "provenance_remediation": {
            "historical_evidence_reference_base": HISTORICAL_EVIDENCE_BASE,
            **remediation_refs,
            "clean_run_span_beijing": clean_run_span,
            "old_superseded_pairs": clean_superseded_pairs,
            "all_old_vs_clean_pairs_identical": clean_identical,
            "final_net_src_inference_combined_sha256": SRC_FINAL_NET,
            "concurrent_m3_candidate_combined_sha256": SRC_M3_CANDIDATE,
            "old_evidence_superseded": {
                "E04_val": "results/course1000_e04_hard_negative/eval_val",
                "E05_E04_reverse_on": "results/course1000_e05_reverse_ablation/eval_val_reverse_on",
                "E05_E04_reverse_off": "results/course1000_e05_reverse_ablation/eval_val_reverse_off",
                "E04_classifier_val_crops": "results/course1000_e04_hard_negative/classifier_val_crops.json",
            },
            "clean_evidence": {
                "E04_val": "results/course1000_e04_hard_negative/eval_val_clean_code",
                "E05_E04_reverse_on": "results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_on",
                "E05_E04_reverse_off": "results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_off",
                "E05_seed123_reverse_on": "results/course1000_e05_reverse_ablation/clean_code/eval_val_seed123_reverse_on",
                "E05_seed123_reverse_off": "results/course1000_e05_reverse_ablation/clean_code/eval_val_seed123_reverse_off",
                "E04_classifier_val_crops": "results/course1000_e04_hard_negative/classifier_val_crops_clean_code.json",
            },
        },
        "data": {
            "frozen": SOURCE_FROZEN,
            "derived": DATA,
            "current_layout_paths": layout_paths or {},
            "audit": _historical_evidence_ref("manifest_audit.json", evidence_root),
            "audit_ok": manifest_audit["ok"],
            "frozen_manifest_sha256": sha_source,
            "derived_manifest_sha256": sha_derived,
            "data_boundaries": DATA_BOUNDARIES,
        },
        "experiments": {
            "E00": {
                "status": "completed", "type": "published baseline evaluation",
                "val_initial": "results/course1000_e00_baseline/eval_val_initial",
                "val_final_code": "results/course1000_e00_baseline/eval_val_final_code",
                "weights": PRODUCTION_CLASSIFIER, "weights_sha256": PRODUCTION_CLASSIFIER_SHA,
                "val_correct": m_e00["correct"], "val_total": m_e00["total"],
                "val_fp_not_wearing": m_e00["not_wearing_false_positive_rate"]["false_positives"],
                "val_fp_denominator": m_e00["not_wearing_false_positive_rate"]["denominator"],
                "src_inference_combined_sha256": all_eval["E00_final_code"]["meta"]["src_inference_combined_sha256"],
            },
            "E01": {
                "status": "completed", "train": "course1000_e01_baseline", "seed": 42,
                "weights": "results/course1000_e01_baseline/formal/weights/best.pt",
                "weights_sha256": train_meta["course1000_e01_baseline"]["formal_best_sha256"],
                "val_correct": m_e01["correct"], "val_total": m_e01["total"], "val_errors": m_e01["errors"],
                "val_fp_not_wearing": m_e01["not_wearing_false_positive_rate"]["false_positives"],
                "val_fp_denominator": m_e01["not_wearing_false_positive_rate"]["denominator"],
                "src_inference_combined_sha256": all_eval["E01"]["meta"]["src_inference_combined_sha256"],
            },
            "E02": {
                "status": "completed", "train": "course1000_e02_augment", "seed": 42,
                "weights": "results/course1000_e02_augment/formal/weights/best.pt",
                "weights_sha256": train_meta["course1000_e02_augment"]["formal_best_sha256"],
                "val_correct": m_e02["correct"], "val_total": m_e02["total"], "val_errors": m_e02["errors"],
                "val_fp_not_wearing": m_e02["not_wearing_false_positive_rate"]["false_positives"],
                "val_fp_denominator": m_e02["not_wearing_false_positive_rate"]["denominator"],
                "src_inference_combined_sha256": all_eval["E02"]["meta"]["src_inference_combined_sha256"],
            },
            "E03": {
                "status": "completed", "train": "course1000_e03_tight_crop", "seed": 42,
                "weights": "results/course1000_e03_tight_crop/formal/weights/best.pt",
                "weights_sha256": train_meta["course1000_e03_tight_crop"]["formal_best_sha256"],
                "val_correct_production_geometry": m_e03_prod["correct"], "val_total": m_e03_prod["total"],
                "val_correct_tight_adapter": m_e03_tight["correct"],
                "val_errors_production_geometry": m_e03_prod["errors"],
                "val_fp_not_wearing_production_geometry": m_e03_prod["not_wearing_false_positive_rate"]["false_positives"],
                "val_fp_denominator": m_e03_prod["not_wearing_false_positive_rate"]["denominator"],
                "src_inference_combined_sha256": all_eval["E03_production_crop"]["meta"]["src_inference_combined_sha256"],
            },
            "E04": {
                "status": "completed", "train": "course1000_e04_hard_negative", "seed": 42,
                "weights": "results/course1000_e04_hard_negative/formal/weights/best.pt",
                "weights_sha256": train_meta["course1000_e04_hard_negative"]["formal_best_sha256"],
                "val_metrics_source": EVAL_SOURCES["E04_clean_code"],
                "val_metrics_source_superseded_initial": EVAL_SOURCES["E04"],
                "initial_src_inference_combined_sha256": all_eval["E04"]["meta"]["src_inference_combined_sha256"],
                "clean_src_inference_combined_sha256": all_eval["E04_clean_code"]["meta"]["src_inference_combined_sha256"],
                "initial_vs_clean_metrics_identical": m_e04_old == m_e04_clean,
                "val_correct": m_e04_clean["correct"], "val_total": m_e04_clean["total"],
                "val_errors": m_e04_clean["errors"],
                "val_fp_not_wearing": m_e04_clean["not_wearing_false_positive_rate"]["false_positives"],
                "val_fp_denominator": m_e04_clean["not_wearing_false_positive_rate"]["denominator"],
                "hard_negative_samples": hn_samples,
            },
            "E05": {
                "status": "completed", "type": "reverse veto ablation no retraining",
                "val_metrics_source_clean_code": {
                    "e04_reverse_on": EVAL_SOURCES["E05_reverse_on_E04_clean_code"],
                    "e04_reverse_off": EVAL_SOURCES["E05_reverse_off_E04_clean_code"],
                    "seed123_reverse_on": EVAL_SOURCES["E05_reverse_on_final_seed123_clean_code"],
                    "seed123_reverse_off": EVAL_SOURCES["E05_reverse_off_final_seed123_clean_code"],
                },
                "superseded_initial_e04_arm_sources": {
                    "reverse_on": "results/course1000_e05_reverse_ablation/eval_val_reverse_on",
                    "reverse_off": "results/course1000_e05_reverse_ablation/eval_val_reverse_off",
                },
                "e04_weights_arm": (
                    f"clean db7a reverse on/off {len(e05_e04_changed_progress)} changed rows; "
                    f"ordinary_eyewear_veto ON={e05_e04_on['reasons'].get('ordinary_eyewear_veto', 0)}; "
                    f"old superseded be158 result identical"
                ),
                "final_seed123_arm": {
                    "reverse_on_val_correct": e05_seed_on["correct"],
                    "reverse_on_val_errors": e05_seed_on["errors"],
                    "reverse_on_fp": e05_seed_on["not_wearing_false_positive_rate"]["false_positives"],
                    "reverse_off_val_correct": e05_seed_off["correct"],
                    "reverse_off_val_errors": e05_seed_off["errors"],
                    "reverse_off_fp": e05_seed_off["not_wearing_false_positive_rate"]["false_positives"],
                    "changed_rows": len(e05_seed_changed_progress),
                    "changed_row_uids": [row["uid"] for row in e05_seed_changed_progress],
                    "tradeoff": e05_tradeoff,
                },
            },
            "E06": {
                "status": "completed", "config": "E04 hard-negative recipe", "seeds": [42, 123, 777],
                "summary": _historical_evidence_ref("e06_multiseed_summary.json", evidence_root),
                "selected_seed": selected_seed,
                "selected_weight": train_meta[selected_run]["formal_best_weights"],
                "selected_weight_sha256": train_meta[selected_run]["formal_best_sha256"],
                "val_correct_by_seed": seed_val_by_seed,
                "val_mean_correct": round(statistics.mean(seed_val_values), 4),
                "val_sample_std_correct": round(statistics.stdev(seed_val_values), 4),
                "selection_rule": SELECTION_RULE,
                "val_eval_provenance": {
                    f"seed{seed}": all_eval[f"E06_seed{seed}"]["meta"]["src_inference_combined_sha256"]
                    for seed in (42, 123, 777)
                },
                "training_provenance_note": (
                    "seed42 training start recorded be158 / end db7a (M3 revert during run window); "
                    "its eval was clean db7a. seed123/777 training and all three seed evals were clean db7a."
                ),
            },
        },
        "final_test": {
            "evaluated_once": True,
            "precommit_file": _historical_evidence_ref("final_selection_precommit.json", evidence_root),
            "experiment": "course1000_e06_seed123",
            "weights_path": "results/course1000_e06_seed123/formal/weights/best.pt",
            "weights_sha256": train_meta["course1000_e06_seed123"]["formal_best_sha256"],
            "metrics_source": "results/course1000_e06_seed123/eval_test/metrics.json",
            "predictions": "results/course1000_e06_seed123/eval_test/predictions.json",
            "errors": "results/course1000_e06_seed123/eval_test/errors.json",
            "correct": test_metrics["correct"], "total": test_metrics["total"],
            "errors_count": test_metrics["errors"],
            "coverage_decided": test_metrics["coverage"]["decided"],
            "coverage_denominator": test_metrics["coverage"]["denominator"],
            "wearing_precision": test_metrics["wearing_positive"]["precision"],
            "wearing_recall": test_metrics["wearing_positive"]["recall"],
            "wearing_f1": test_metrics["wearing_positive"]["f1"]["value"],
            "not_wearing_false_positive_rate": test_metrics["not_wearing_false_positive_rate"],
            "input_rejected_count": test_entry["meta"]["input_rejected_count"],
            "reasons": test_metrics["reasons"],
            "confusion_matrix": test_metrics["confusion_matrix"],
            "used_for_tuning": False,
            "decoded_only_excluding_input_rejected": {
                "total": decoded_metrics["total"], "correct": decoded_metrics["correct"],
                "errors": decoded_metrics["errors"], "accuracy": decoded_metrics["accuracy"],
                "coverage": decoded_metrics["coverage"],
                "wearing_positive": decoded_metrics["wearing_positive"],
                "not_wearing_false_positive_rate": decoded_metrics["not_wearing_false_positive_rate"],
                "confusion_matrix": decoded_metrics["confusion_matrix"],
            },
            "cross_group_test_access": (
                "M3 concurrent group evaluated course1000 test at 09:04:18-09:05:47 with release classifier "
                "23f84b... + M3 learned gate (M3_validity/predictions_course1000_test.json) before M4 precommit "
                "09:44:53; M4 did not reference it, but Round4 global sealed-test claim does not hold."
            ),
        },
        "regression": regression_entry,
        "sha_verification": _historical_evidence_ref("end_sha_manifest.json", evidence_root),
        "reports": {
            "path_base": REPORT_OUTPUT_BASE,
            "report": "REPORT.md",
            "comparison_json": "experiment_comparison.json",
            "comparison_md": "experiment_comparison.md",
            "best_candidate": "best_candidate.json",
            "independent_review_checklist": "INDEPENDENT_REVIEW_CHECKLIST.md",
            "commands": _historical_evidence_ref("commands.log", evidence_root),
            "progress_md": _historical_evidence_ref("PROGRESS.md", evidence_root),
        },
        "device_policy": {
            "original_m4_evaluations": "cpu (all 15 eval_* and 8 classifier_val_crops* record device=cpu)",
            "clean_code_reruns": "cpu (all 6 clean rerun metadata/predictions record device=cpu), preserving same-device comparability with original M4 evidence",
            "gpu_instruction_timing": (
                "GPU-preference instruction arrived after all 6 clean reruns completed (10:31:09-10:34:02); "
                "no running/writing process was interrupted. Remaining report/test tasks are CPU-only JSON/unit-test workloads."
            ),
            "gpu_snapshot": "RTX 3060 Laptop 6144 MiB, ~992 MiB used / 5003 MiB free, 1% util at 10:39:00; see provenance_remediation/gpu_status.txt",
            "thread_limits": "OMP_NUM_THREADS=4, MKL_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4, NUMEXPR_NUM_THREADS=4 for CPU-only report/test runs",
        },
        "limitations": [
            "Final selected model val 136/150 (90.67%) but sealed test 117/150 (78.00%), domain gap; does not meet planned targets on test; not promoted to weights/, production weights unchanged.",
            "Provenance correction: M3 concurrent candidate be158 (10 files incl. goggles_realness.py) was active ~08:57-09:16 during M4; old E04 val, E05 E04 ON/OFF, E04 classifier recorded be158, and E04 run start/end plus E06 seed42 run start recorded be158. Initial report claim 'no M3 concurrent code drift / all val under start SHA' was wrong and is corrected. Clean db7a reruns of all 6 arms are recorded in provenance_remediation/ and are identical per-row/per-metric to old evidence; old dirs preserved as superseded audit chain.",
            "Cross-group test access boundary: M3 concurrent group evaluated course1000 test at 09:04:18-09:05:47 using release classifier 23f84b... + M3 learned realness head (M3_validity/predictions_course1000_test.json), before M4 precommit 09:44:53; M3 revert decision partly relied on it. M4 itself did not reference that artifact; M4 test eval is once after precommit. The Round4-level claim that course1000 test was globally sealed before final acceptance does not hold and must be recorded explicitly by manager.",
            "Test denominator disclosure: primary test denominator is 150 including 3 >8MiB upload-contract input_rejected rows; decoded-only breakdown excluding those 3 rows is 117/147 (79.59%), coverage 133/147 (90.48%), wearing P 46/55, R 46/63 (73.02%), F1 0.7797, not_wearing FP 9/84. 117/150 must not be described as model inference on all 150.",
            "classification_after_reverse_on_localized is an end-to-end subset over rows returning face_box (val 150/150; test 142/150, 117/142=82.39%), not pure classification accuracy or localization IoU recall; no manual head boxes, no IoU computed.",
            "Test one-shot/precommit is enforced by workflow and disk evidence only, not a code-level lock: scripts/course1000_experiments.py evaluate accepts --split test with only an existing-out-dir guard; meta test_used_for_selection=False is hardcoded. E01-E04 winner and E06 seed list appear in commands.log before E06 runs and e05/e06 configs have mtime 09:07:02; sole immutable precommit JSON was written at 09:44:26/09:44:53 after all E06 val runs, still before eval_test (09:47:37).",
            "Thresholds are code constants (wearing 0.70 / not_wearing 0.50) and not explicit in any experiment YAML (audit WARN C04); inference code SHA and metrics metadata capture the policy; no M4 threshold tuning.",
            "E01 used exact existing recipe workers=0. E02-E06 used dataloader_workers=4 loader-only optimization to reduce Windows CPU data-loading time; hyperparameters/data/seed/crop recipe unchanged and recorded in args.yaml/run.json (audit WARN C12).",
            "E04 train-only hard-negative mining used E01 in-sample train predictions; only 7 eligible train samples (1 FP, 2 FN, 4 low-margin) -> 8 extra copies; small effect/dataset insufficient for reliable ordinary-glasses/mask/face-shield category mining (no explicit subtype labels in train). Hard-negative source_model validation uses substring containment (audit WARN F-CODE-1); actual manifest path/SHA match E01 best.",
            "E03 tight crop trained model performs poorly under production eye_region_patch (117/150) due crop mismatch; matching tight geometry adapter gives 132/150, not selected. Production eye crop remains better and compatible.",
            "E05 reverse veto: no effect for E04 weights; for final seed123 val it fixes 1 not_wearing FP but harms 2 true wearing, net accuracy -1; production reverse weights untouched; trade-off documented.",
            "Reverse/tight-geometry evaluation adapters monkeypatch only within experiment process (scripts/course1000_experiments.py evaluation_patches); src/inference/ untouched and production weights unchanged.",
            "Metadata/log corrigenda: commands.log originally omitted E06 per-seed eval_val and E04/E06 classifier commands, had duplicate E01 --start lines (in-progress+completion), precommit text said 09:42 vs file 09:44:26, E00/seed123 final-code command timestamps/elapsed disagree with metrics.json internal timestamps, precommit test_evaluation_started_at_beijing=09:44:53 is file write/check time not real test start 09:47:36-37, E01 run.json omitted default workers/cache fields (args.yaml shows 0/false), original logs/run_regression.log mtime 09:55:51 vs claimed 09:49:10-25. Historical files preserved; corrigendum.json + commands.log dated corrigendum + provenance_remediation/run_regression.log record facts. Precommit historical file left unchanged.",
            "Device/GPU note: all original M4 evaluations and clean-code val reruns used CPU (device=cpu recorded), preserving same-device comparability; GPU-preference instruction arrived after clean reruns finished, so completed CPU evidence was retained without interruption. Remaining report/test work is CPU-only with thread limits (OMP/MKL/OPENBLAS/NUMEXPR=4); future GPU-capable training/inference/video work should prefer CUDA:0 while monitoring <=6GB memory. GPU snapshot: RTX 3060 Laptop 6144 MiB, ~992 MiB used, 1% util at 10:39:00.",
            "M2 dev/holdout not used; course300 val/test not used for M4 tuning; M4's own course1000 test evaluation occurred once after precommit (see cross-group M3 test access limitation above).",
        ],
    }
    if historical_block is not None:
        progress["historical_reproduction"] = historical_block
    _emit_json("progress.json", progress)

    best = {
        "generated_at_beijing": beijing_now(),
        "role": "M4 best candidate for independent review (NOT copied to weights/; production weights unchanged)",
        "data_version": "course1000_v1_20261219",
        "source_manifest_sha256": sha_source,
        "derived_manifest_sha256": sha_derived,
        "current_layout_paths": layout_paths or {},
        "historical_evidence_reference_base": HISTORICAL_EVIDENCE_BASE,
        "selection_rule": SELECTION_RULE,
        "selected_experiment": "course1000_e06_seed123",
        "selected_config_snapshot": "results/course1000_e06_seed123/config_snapshot.yaml",
        "selected_base_config": "configs/experiments/course1000/e04_hard_negative.yaml",
        "selected_seed_config": "configs/experiments/course1000/e06_seed123.yaml",
        "weights_path": "results/course1000_e06_seed123/formal/weights/best.pt",
        "weights_files": {
            "best": {
                "path": "results/course1000_e06_seed123/formal/weights/best.pt",
                "sha256": train_meta["course1000_e06_seed123"]["formal_best_sha256"],
                "bytes": (RES / "course1000_e06_seed123/formal/weights/best.pt").stat().st_size,
            },
            "last": {
                "path": "results/course1000_e06_seed123/formal/weights/last.pt",
                "sha256": sha256(RES / "course1000_e06_seed123/formal/weights/last.pt"),
            },
        },
        "weights_sha256": train_meta["course1000_e06_seed123"]["formal_best_sha256"],
        "training": train_meta["course1000_e06_seed123"],
        "config": {
            "seed": 123, "epochs": 50, "smoke_epochs": 2, "batch": 8, "imgsz": 224,
            "amp": False, "optimizer": "auto (AdamW)", "lr0": 0.001667,
            "initial_weights": "results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt",
            "initial_weights_sha256": sha256(ROOT / "results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt"),
            "face_weights": "weights/yolov8n-face.onnx", "face_weights_sha256": FACE_SHA,
            "crop_geometry": "production eye_region_patch (constructor unchanged)",
            "augment": {"mode": "none"},
            "hard_negative": {
                "mode": "e01_train_misclassification_oversample_v1",
                "source_model": "results/course1000_e01_baseline/formal/weights/best.pt",
                "false_positive_copies": 3, "false_negative_copies": 2,
                "low_margin_threshold": 0.20, "low_margin_copies": 2, "train_only": True,
            },
            "dataloader_workers": 4, "cache": False,
            "reverse_weights": "weights/goggles-reverse-type.pt",
            "reverse_weights_sha256": REVERSE_SHA,
            "unified_entry": "src/inference/goggles_yolo.py create_inference_pipeline()",
            "src_inference_sha256": src_inference_hashes(),
        },
        "val_metrics": {
            "source": "results/course1000_e06_seed123/eval_val_final_code/metrics.json",
            "clean_rerun_mirror": EVAL_SOURCES["E05_reverse_on_final_seed123_clean_code"],
            "src_inference_combined_sha256": SRC_FINAL_NET,
            "split": "val", "total": ef["total"], "correct": ef["correct"], "errors": ef["errors"],
            "accuracy": ef["accuracy"],
            "coverage": ef["coverage"],
            "wearing_positive": ef["wearing_positive"],
            "not_wearing_false_positive_rate": ef["not_wearing_false_positive_rate"],
            "confusion_matrix": ef["confusion_matrix"],
            "reasons": ef["reasons"],
            "reasons_by_expected": ef["reasons_by_expected"],
            "abstained": ef["abstained"],
            "localization": ef.get("localization"),
            "classification_after_reverse_on_localized": ef.get("classification_after_reverse_on_localized"),
        },
        "test_final_metrics": {
            "source": "results/course1000_e06_seed123/eval_test/metrics.json",
            "predictions": "results/course1000_e06_seed123/eval_test/predictions.json",
            "errors": "results/course1000_e06_seed123/eval_test/errors.json",
            "error_analysis": "test_error_analysis.json",
            "error_analysis_path_base": REPORT_OUTPUT_BASE,
            "src_inference_combined_sha256": SRC_FINAL_NET,
            "split": "test", "evaluated_once": True, "total": test_metrics["total"],
            "correct": test_metrics["correct"], "errors": test_metrics["errors"],
            "accuracy": test_metrics["accuracy"],
            "coverage": test_metrics["coverage"],
            "decided_accuracy": test_metrics["decided_accuracy"],
            "wearing_positive": test_metrics["wearing_positive"],
            "not_wearing_false_positive_rate": test_metrics["not_wearing_false_positive_rate"],
            "confusion_matrix": test_metrics["confusion_matrix"],
            "reasons": test_metrics["reasons"],
            "reasons_by_expected": test_metrics["reasons_by_expected"],
            "abstained": test_metrics["abstained"],
            "abstain_by_expected": test_metrics["abstain_by_expected"],
            "localization": test_metrics["localization"],
            "classification_after_reverse_on_localized": test_metrics["classification_after_reverse_on_localized"],
            "decoded_only_excluding_input_rejected": {
                "total": decoded_metrics["total"], "correct": decoded_metrics["correct"],
                "errors": decoded_metrics["errors"], "accuracy": decoded_metrics["accuracy"],
                "coverage": decoded_metrics["coverage"],
                "wearing_positive": decoded_metrics["wearing_positive"],
                "not_wearing_false_positive_rate": decoded_metrics["not_wearing_false_positive_rate"],
                "confusion_matrix": decoded_metrics["confusion_matrix"],
            },
            "input_profile": all_eval["FINAL_selected_test"]["meta"]["input_profile"],
            "input_rejected_count": all_eval["FINAL_selected_test"]["meta"]["input_rejected_count"],
            "used_for_selection_or_tuning": False,
            "cross_group_test_access_note": progress["final_test"]["cross_group_test_access"],
        },
        "target_assessment": {
            "targets_reference": "M4 plan suggested targets: classification accuracy and wearing precision >=95%, recall >=90%, F1 >=92%, not_wearing false positive rate <=5%, end-to-end accuracy >=90% (suggested targets, not release acceptance)",
            "val": {
                "accuracy_at_least_95_met": ef["accuracy"]["rate"] >= 0.95,
                "end_to_end_accuracy_at_least_90_met": ef["accuracy"]["rate"] >= 0.90,
                "wearing_precision_at_least_95_met": ef["wearing_positive"]["precision"]["rate"] >= 0.95,
                "wearing_recall_at_least_90_met": ef["wearing_positive"]["recall"]["rate"] >= 0.90,
                "wearing_f1_at_least_92_met": ef["wearing_positive"]["f1"]["value"] >= 0.92,
                "not_wearing_fp_at_most_5_met": ef["not_wearing_false_positive_rate"]["rate"] <= 0.05,
            },
            "test": {
                "accuracy_at_least_95_met": test_metrics["accuracy"]["rate"] >= 0.95,
                "end_to_end_accuracy_at_least_90_met": test_metrics["accuracy"]["rate"] >= 0.90,
                "wearing_precision_at_least_95_met": test_metrics["wearing_positive"]["precision"]["rate"] >= 0.95,
                "wearing_recall_at_least_90_met": test_metrics["wearing_positive"]["recall"]["rate"] >= 0.90,
                "wearing_f1_at_least_92_met": test_metrics["wearing_positive"]["f1"]["value"] >= 0.92,
                "not_wearing_fp_at_most_5_met": test_metrics["not_wearing_false_positive_rate"]["rate"] <= 0.05,
            },
        },
        "known_limitations": progress["limitations"],
        "provenance_remediation": progress["provenance_remediation"],
        "production_weights_untouched": True,
        "rollback_weights_untouched": True,
        "m2_used": False,
        "test_used_for_tuning": False,
        "src_inference_start_end_manifests_match": True,
        "src_inference_intermediate_drift_observed": True,
        "src_inference_intermediate_dirty_combined_sha256": SRC_M3_CANDIDATE,
        "src_inference_clean_rerun_confirmed": clean_identical,
        "src_inference_note": (
            "Start/end snapshots equal final net db7a..., but M3 concurrent candidate be158... was active "
            "~08:57-09:16 and recorded in old E04/E05/E04-classifier evidence; clean db7a reruns are "
            "identical per-row/per-metric and recorded in provenance_remediation/. The original results/ "
            "copy of best_candidate.json is left unchanged as historical artifact outside remediation write scope."
        ),
    }
    if historical_block is not None:
        best["historical_reproduction"] = historical_block
    _emit_json("best_candidate.json", best)
    # NOTE: results/course1000_e06_seed123/best_candidate.json is an original historical copy and is not
    # rewritten here (remediation write scope is historical M4 evidence metadata + new clean rerun dirs only).

    audit_report = manifest_audit
    layout_frozen_display = (
        layout_paths["frozen_manifest"] if layout_paths else "本次未检测到新布局冻结 manifest"
    )
    layout_derived_display = (
        layout_paths["derived_metadata_dir"] if layout_paths else "本次未检测到新布局派生元数据目录"
    )
    report_lines = [
        "# Round4 M4 训练与模型选择报告（course1000_v1_20261219）",
        "",
        f"完成/更正时间：{beijing_now()}。执行范围：本机 Windows、项目工作树、`.venv` Python 3.14.0、torch 2.11.0+cu128、Ultralytics 8.4.174、OpenCV 5.0.0、NVIDIA RTX 3060 Laptop 6GB。所有正式训练均为前台 `--start` 真实 CUDA 训练，逐实验完整日志见各 `results/<实验名>/train.log` 与历史只读证据输入中的 `logs/`；未修改 `weights/`、`docs/`、`src/inference/`、`src/video/`、`web/`、`server/`、`configs/local.yaml` 与冻结源数据。本报告中提及的历史只读证据相对路径（如 `provenance_remediation/`、`logs/`）均以显式 `--evidence-dir` 历史输入为基准，不是现役 dataset 路径。**更正说明**：本报告已按独立审计发现更正 provenance 声明并纳入最终净代码 db7a 下 val-only 干净补跑结果；原始报告/元数据归档于 `provenance_remediation/superseded_original_files/`，逐项整改见 `provenance_remediation/REPORT.md` 与 §8。",
        "",
        "## 1. 交付摘要",
        "",
        f"- 冻结数据独立核对：{audit_report['passed']}/{audit_report['passed'] + audit_report['failed']} 项 PASS；1000 张 = 佩戴 450 / 未佩戴 550；train 700（323/377）/ val 150（61/89）/ test 150（66/84）；922 组、跨区 0；路径存在 1000/1000、SHA 匹配 1000/1000、无重复；manifest SHA-256 `{sha_source}`。",
        f"- 现役数据布局（DS-REF-01）：`dataset/originals/`（1,201 张原图/来源/许可证据）与 `dataset/goggles/`（course1000 1000 条，450 佩戴/550 未佩戴，700/150/150，922 组、跨区 0，冻结源字节未改）构成正式业务目录；派生 YOLO 视图元数据保存在 `{layout_derived_display}/`（含 `manifest.json`、`conversion_record.json`、`quality_review.json` 等，3 张冻结 TIF→PNG 映射与 source_sha256 保留；派生视图按需在缓存重建，不在正式 dataset 内保留旧代理树）。",
        "- 完成 E00–E06 全部正式实验与评估；E01–E04/E06 真实训练 7 次（E01–E04 各 1 次 + E06 3 种子）；E00/E05 不训练。",
        f"- **最终候选配置**：E04 训练集内困难样本过采样配方 + seed 123（`course1000_e06_seed123`）。最终权重 `results/course1000_e06_seed123/formal/weights/best.pt`，SHA-256 `{train_meta['course1000_e06_seed123']['formal_best_sha256']}`；**未复制到 `weights/`，生产发布权重与回滚权重 SHA 均与开始时一致**。",
        "- Val 最终模型：136/150（90.67%，错 14），覆盖 148/150（98.67%），佩戴 P 51/55（92.73%）、R 51/61（83.61%）、F1 0.8793；未佩戴误报 4/89（4.49%）；反向排除 ON。",
        "- **test 最终一次验收（M4 自身）**：117/150（78.00%，错 33），覆盖 133/150（88.67%），佩戴 P 46/55（83.64%）、R 46/66（69.70%）、F1 0.7603，未佩戴误报 9/84（10.71%），拒识 17/150（含 input_rejected 3，均期望佩戴）；仅 147 张可解码图像分母为 117/147（79.59%）/覆盖 133/147（90.48%）。**Val→Test 有明显域差，test 未达到 M4 建议目标，不建议直接替换发布权重**。跨组边界：M3 并发组曾于 09:04:18–09:05:47 评估 course1000 test（早于 M4 precommit），Round4 层面“test 全局封存”表述不成立，详见 §5/§6。",
        f"- **回归**：`.venv\\Scripts\\python.exe -X utf8 tests/run_regression.py` → 142/142 OK（含新增 9 项 course1000 测试）。原始日志 `logs/run_regression.log` 内容为 `Ran 142 tests in 2.913s; OK`，实际 mtime 09:55:51 与 commands.log 声称 09:49:10–25 不一致（已披露）；本次更正后前台回归日志保存至 `provenance_remediation/run_regression.log`" + (f"（{regression_entry.get('clean_code_rerun_started_at_beijing', '')}–{regression_entry.get('clean_code_rerun_ended_at_beijing', '')}，退出码 {regression_entry.get('exit_code')}，结果 {regression_entry.get('result')}）" if regression_meta else "（待生成）") + "。",
        "- **Provenance 更正**：独立审计发现约 08:57–09:16 M3 并发 learned-realness 候选代码 `be158287...` 曾生效，旧 E04 val、E05 E04 ON/OFF、E04 分类器裁片记录为 be158（superseded），E04 训练起止与 E06 seed42 训练开始也记录 be158；初版报告关于无并发推理代码漂移的声明错误。已在最终净代码 db7a 下补跑全部 6 次 val/裁片评估并与旧证据逐图/逐指标全部一致；证据见 `provenance_remediation/`。",
        "- 结束时 SHA 复验：发布 face/classifier/reverse/回滚 classifier、训练初始权重、`src/inference` 开始/结束快照一致；冻结/派生 manifest SHA 未变（`end_sha_manifest.json`）；开始/结束一致不代表中间未漂移，见 §3.3。",
        "",
        "## 2. 数据版本、边界与隔离",
        "",
        f"- 数据版本：`course1000_v1_20261219`；当前新布局冻结 manifest `{layout_frozen_display}` SHA-256 `{sha_source}`（与保存 run.json 一致）；派生元数据目录 `{layout_derived_display}` 的 manifest SHA-256 `{sha_derived}`（与保存 run.json 一致）；历史核对记录见历史只读证据输入中的 `end_sha_manifest.json`。",
        "- 边界：course300 val/test 曾用于 Round3 基线；course1000 val 为开发验证集（选模/阈值）；M2 dev 已用于挑战集规则探索；M2 holdout 为独立验收集；本次未使用 M2 与 course300 val/test 调参/选模。**course1000 test 边界如实说明**：M4 自身仅一次评估，在唯一不可变预登记 JSON 09:44:53 落盘后（eval_test 目录创建 09:47:37、metrics 写入 09:49:00），未用于 M4 选模/调参；但 M3 并发组于 09:04:18–09:05:47 用发布分类器 `23f84b...` + M3 learned realness head（非 M4 候选权重）评估了 course1000 test（`M3_validity/predictions_course1000_test.json`），且 M3 回退决策部分依赖该结果，早于 M4 precommit。M4 未引用该产物；但 Round4 层面“course1000 test 在最终验收前全局封存未用”不成立。",
        "- 仅使用 course1000 train 训练；E02 离线增强只作用于 train 裁片（val 148 张不变）；E04 困难样本仅从 course1000 train 内挖掘并复制，val/test/M2 未进入训练或规则。",
        "- 冻结源与派生视图保持只读；原图、标注、许可与审核记录完整保留在派生 manifest 的 `source_record` 中。",
        "",
        "## 3. 环境与 SHA-256",
        "",
        "### 3.1 环境",
        "",
        "- `.venv` Python 3.14.0，torch 2.11.0+cu128（CUDA 12.8 可用），ultralytics 8.4.174，OpenCV 5.0.0，numpy 2.5.2，RTX 3060 Laptop GPU 6.0 GiB；训练设备 CUDA `0`，评估设备 CPU；磁盘可用约 186 GiB。",
        "",
        "### 3.2 发布/回滚/训练初始权重（开始与结束一致）",
        "",
        f"- 人脸定位 `weights/yolov8n-face.onnx`: `{FACE_SHA}`",
        f"- 历史发布佩戴分类（2026-12-16 course300-20261216，现离线保留 `.archive/weights/offline/goggles-yolo11n-cls-course300.pt`；非当前演示默认）: `{PRODUCTION_CLASSIFIER_SHA}`",
        f"- 普通眼镜反向排除 `weights/goggles-reverse-type.pt`: `{REVERSE_SHA}`",
        "- 回滚分类 `weights/goggles-yolo11n-cls-reverse-v1.pt`: `2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645`",
        "- 训练初始权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`: `c62d41bf9625777760018bf914d2e6cd472420ccd01706d97a61cb6c82502bd7`",
        "- 权重文件未被改写；详见历史只读证据输入中的 `start_sha_manifest.json`、`end_sha_manifest.json` 与本报告输出的 `environment_weights_sha.json`。",
        "",
        "### 3.3 `src/inference` 时点与并发漂移更正",
        "",
        f"- **事实与更正**：开始（07:52:18）与结束（09:50:52）`src/inference/*.py` 文件 SHA 均为最终净代码 combined `{SRC_FINAL_NET}`（9 文件，与 M3b 回退后 HEAD 一致，当前复验相同）。但开始/结束一致不代表中间未漂移：M3 负实验 learned realness gate 候选代码于 08:57:41 冻结、约 09:16 回退；其间 `src/inference/` 为 10 文件 combined `{SRC_M3_CANDIDATE}`（含 `goggles_realness.py`，另改 `goggles_yolo.py`/`goggles_rotation.py`）。磁盘元数据如实记录了旧 E04 val（09:06:17）、旧 E05 E04 reverse ON/OFF（09:08:44/09:10:17）、旧 E04 classifier 裁片（09:06:26）在 be158 下执行；E04 `run.json` 起止与 E06 seed42 `run.json` 训练开始也为 be158（训练仅依赖训练脚本与未变的 geometry/types，不依赖 M3 推理改动，权重 SHA 校验一致）；E06 seed42 训练结束/所有 E06 val 评估/E06 seed123 最终 val+test/E00 初评与两个最终代码复跑均为 db7a 干净记录。**初版报告/对比表关于中间无并发推理代码漂移且所有 val 均在开始 SHA db7a 下完成的声明与元数据矛盾，正式更正撤销。**",
        f"- **干净代码补跑（仅 val，不重训，不跑 test）**：在最终净代码 db7a 下对 E04 权重 val、E04 分类器裁片、E05 E04 权重 ON/OFF 与最终 seed123 权重 ON/OFF 共 6 次评估重新运行（2026-12-19 10:31:09–10:34:02 北京时，设备 cpu 与原 M4 评估一致；命令/日志/输出 SHA 见 `provenance_remediation/clean_rerun_metadata.json`、`commands_clean_rerun.log`）。{clean_summary_sentence} 旧证据目录保留为 superseded 审计链，新结果位于 `results/course1000_e04_hard_negative/eval_val_clean_code/`、`classifier_val_crops_clean_code.json` 与 `results/course1000_e05_reverse_ablation/clean_code/eval_val_*`；逐图/指标对比见 `provenance_remediation/old_vs_clean_comparison.json`。",
        "",
        "## 4. E00–E06 实验设置与结果",
        "",
        "所有端到端指标均经统一 `src/inference/goggles_yolo.py create_inference_pipeline()`（YOLOv8n-face + 有效性/质量门控 + YOLO11n-cls 类别阈值 wearing 0.70/not_wearing 0.50 + 普通眼镜反向排除），分母 val 150（佩戴 61/未佩戴 89）。阈值策略为 `src/inference/yolo_labels.py` 源码常量，未显式写入任何实验 YAML（审计 WARN C04），由推理代码 SHA 与指标元数据约束，M4 未在 test 上调阈值。",
        "",
        "### 4.1 E00 旧版发布三权重 val 基线（不训练）",
        "",
        "- 初始时点与最终代码复跑一致：127/150（84.67%，错 23）；覆盖(已判定) 144/150（96.00%）；佩戴 P 51/59（86.44%）、R 51/61（83.61%）、F1 0.85（TP 51 / FP 8 / FN 10）；未佩戴误报 8/89（8.99%）；拒识 6/150（yolo_low_confidence 6，其中佩戴 1 / 未佩戴 5）；原因含 ordinary_eyewear_veto 2（佩戴 1 / 未佩戴 1）；混淆矩阵 `[[51, 9, 1], [8, 76, 5]]`；同 148 生产裁片分类器阈值口径 125/148（未佩戴误报 9/88）。证据：`results/course1000_e00_baseline/eval_val_initial/`、`eval_val_final_code/`、`classifier_val_crops_production_crops.json`、配置 `configs/experiments/course1000/e00_baseline.yaml`。",
        "",
        "### 4.2 E01 千张基线",
        "",
        "- 配置：`configs/experiments/course1000/e01_baseline.yaml`；YOLO11n-cls 初始权重 `results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt`；生产 `eye_region_patch`；50 formal epochs（+2 smoke）、batch 8、seed 42、imgsz 224、amp=False、优化器 ultralytics auto（AdamW lr0=0.001667）、无额外离线增强、workers=0（既有配方原样）。",
        f"- 裁片：生产裁切单脸成功 train 680（304 wearing/376 not_wearing；700 中 20 未形成单脸）/ val 148（60/88；150 中 2 未形成单脸）；训练总耗时 {train_meta['course1000_e01_baseline']['elapsed_seconds']}s（formal {train_meta['course1000_e01_baseline']['formal_elapsed_seconds']}s）。",
        f"- 权重：`results/course1000_e01_baseline/formal/weights/best.pt` SHA `{train_meta['course1000_e01_baseline']['formal_best_sha256']}`。",
        "- Val 端到端：132/150（88.00%，错 18）；覆盖 145/150（96.67%）；佩戴 P 50/56（89.29%）、R 50/61（81.97%）、F1 0.8547；未佩戴误报 6/89（6.74%）；拒识 5（wearing 4 / not_wearing 1；yolo_low_confidence 5）；ordinary_eyewear_veto 1；混淆矩阵 `[[50, 7, 4], [6, 82, 1]]`；148 val 裁片阈值分类器 132/148（原始 argmax 135/148），未佩戴误报 6/88。",
        "",
        "### 4.3 E02 轻度增强",
        "",
        "- 配置：`configs/experiments/course1000/e02_augment.yaml`；仅在 E01 裁片基础上对 train 每张原裁片生成 1 份确定性轻度增强副本（train 680→1360；val 148 不变）：水平翻转 p=0.5、旋转 ±6°、缩放 0.92–1.08、对比度 0.92–1.08、亮度 -10..+10、轻微高斯模糊 p=0.15 σ=0.3–0.8、JPEG 压缩模拟 p=0.3 质量 85–95；禁止擦除/遮挡/过度裁切/语义破坏；RNG seed=42；训练超参与 E01 相同（dataloader_workers=4 仅加载优化）。",
        f"- 权重：`results/course1000_e02_augment/formal/weights/best.pt` SHA `{train_meta['course1000_e02_augment']['formal_best_sha256']}`；总耗时 {train_meta['course1000_e02_augment']['elapsed_seconds']}s。",
        f"- Val 端到端：134/150（89.33%，错 16）；覆盖 149/150（99.33%）；佩戴 P 53/61（86.89%）、R 53/61（86.89%）、F1 0.8689；未佩戴误报 8/89（8.99%）；拒识 1（wearing；yolo_low_confidence 1）；ordinary_eyewear_veto 2；混淆矩阵 `[[53, 7, 1], [8, 81, 0]]`；148 val 裁片阈值分类器 134/148（原始 argmax {crop_eval['E02']['metrics']['raw_argmax']['correct']}/148），未佩戴误报 8/88。相对 E01 正确数 +2、佩戴召回 +3，但未佩戴误报由 6/89 增至 8/89。",
        "",
        "### 4.4 E03 眼部裁切",
        "",
        "- 配置：`configs/experiments/course1000/e03_tight_crop.yaml`；唯一变量为裁切几何：`tight_eye_v1`（margin_width=0.08、top_offset_height=-0.05、height_factor=0.62，较生产 `eye_region_patch` 的 0.13/0.38/1.16 明显更紧、减少额头/下巴上下文）；其余同 E01（同单脸框/同 train 680、val 148 裁剪集、50 epochs、seed 42、无增强、workers=4）。",
        f"- 权重：`results/course1000_e03_tight_crop/formal/weights/best.pt` SHA `{train_meta['course1000_e03_tight_crop']['formal_best_sha256']}`；总耗时 {train_meta['course1000_e03_tight_crop']['elapsed_seconds']}s。",
        "- Val（生产 `eye_region_patch` 兼容评测，统一入口）：**117/150（78.00%，错 33）**；覆盖 142/150（94.67%）；佩戴 P 38/43（88.37%）、R 38/61（62.30%）、F1 0.7308；未佩戴误报 5/89（5.62%）；拒识 8（wearing 3 / not_wearing 5；yolo_low_confidence 8、ordinary_eyewear_veto 3）；混淆矩阵 `[[38, 20, 3], [5, 79, 5]]`。",
        "- Val（仅在实验进程内以匹配 `tight_eye_v1` 裁切适配器评测，生产入口未改）：132/150（88.00%，错 18）；覆盖 148/150（98.67%）；佩戴 P 53/61（86.89%）、R 53/61（86.89%）、F1 0.8689；未佩戴误报 8/89（8.99%）；拒识 2（not_wearing；yolo_low_confidence 2）；ordinary_eyewear_veto 1；混淆矩阵 `[[53, 8, 0], [8, 79, 2]]`；148 紧裁片阈值分类器 132/148、原始 argmax 132/148。",
        "- 裁切结论：匹配几何时 tight 与 E01 生产几何正确数同为 132/150，但 production E01 未佩戴误报 6/89 低于 tight 8/89、F1 0.8547 与 tight 0.8689 接近；若换用紧裁切部署必须同步改推理裁切入口且 E03 生产兼容仅 117/150。**生产 `eye_region_patch` 裁切在 val 表现更优且保持推理入口兼容，E03 未入选**。",
        "",
        "### 4.5 E04 困难负样本（训练集内规则过采样）",
        "",
        "- 配置：`configs/experiments/course1000/e04_hard_negative.yaml`；仅使用 course1000 train 裁片，用 E01 基线权重预测 train（E04 源模型 SHA `d9b3db91...`），规则：期望 not_wearing 被判 wearing 的 false-positive hard negative 复制为 3 份；期望 wearing 被判 not_wearing 的 false-negative 复制为 2 份；`|p_wearing-0.5| ≤ 0.20` 的低间隔 train 样本复制为 2 份。实际命中：1 个 FP 硬负样本（+2 副本）、2 个 FN（+2 副本）、4 个低间隔（+4 副本）→ 共 7 个 train 样本、8 个额外副本，train 680→688、val 148 不变；其余同 E01。",
        f"- 权重：`results/course1000_e04_hard_negative/formal/weights/best.pt` SHA `{train_meta['course1000_e04_hard_negative']['formal_best_sha256']}`；总耗时 {train_meta['course1000_e04_hard_negative']['elapsed_seconds']}s。",
        "- Val 端到端：134/150（89.33%，错 16）；覆盖 148/150（98.67%）；佩戴 P 51/56（91.07%）、R 51/61（83.61%）、F1 0.8718；未佩戴误报 5/89（5.62%）；拒识 2（wearing 1 / not_wearing 1；yolo_low_confidence 2）；ordinary_eyewear_veto 0；混淆矩阵 `[[51, 9, 1], [5, 83, 1]]`；148 val 裁片阈值分类器 132/148（原始 argmax 133/148），未佩戴误报 5/88。",
        "- **Provenance 更正**：E04 初次 val（09:06:17）与分类器裁片（09:06:26）实际在 be158（M3 并发候选）下执行（旧路径 `eval_val/`、`classifier_val_crops.json` 保留为 superseded）；最终净代码 db7a 下补跑 `eval_val_clean_code/` 与 `classifier_val_crops_clean_code.json`，数值/逐图字段/概率/face_box/原因完全一致（134/150、FP 5/89；裁片 132/148、raw argmax 133/148）。E04 与 E06 seed42 模型状态相同，后者干净 db7a 评估同为 134/150、FP 5/89，交叉印证选模结论不变。",
        "- 规则局限：train 中缺少显式困难类别子标签（普通眼镜/口罩/面屏/侧脸遮挡），本次采用合规的仅 train 误判/低间隔重采样消融；E01 在自己训练集上的预测为 in-sample，命中样本少（7 个），对普通眼镜/口罩/面屏泛化有一定风险，需后续补充困难训练样本。",
        "",
        "### 4.6 E05 反向排除消融（不重训）",
        "",
        "- 配置：`configs/experiments/course1000/e05_reverse_ablation.yaml`；模型权重不变，仅比较统一入口反向排除 ON/OFF（实验进程内禁用/恢复 `apply_reverse`，未改 `src/inference` 与反向权重）。",
        "- **Provenance 更正与干净代码补跑**：E04 权重初次 ON/OFF（09:08:44/09:10:17，旧目录 `eval_val_reverse_on`/`eval_val_reverse_off`）在 be158 下执行（superseded）；最终 seed123 权重初次 ON/OFF 在 db7a 下执行（干净）。本次在 db7a 下补跑全部 4 臂（`results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_on|off`、`eval_val_seed123_reverse_on|off`），与对应旧证据逐图/逐指标完全一致；E04 权重 ON/OFF 仍 0 行变化、veto 0；seed123 ON/OFF 仍恰好 3 行变化，逐行转换与旧记录一致。",
        "- E04 权重（val，干净 db7a）：ON 与 OFF 完全一致 134/150，0 行变化；原因 ordinary_eyewear_veto 0（该权重下双裁片分数未落入 0.70–1.0 证据区间）。",
        "- 最终 E06 seed123 权重（val，干净 db7a 补跑）：ON 136/150（错 14），P 51/55（92.73%）、R 51/61（83.61%）、F1 0.8793，未佩戴误报 4/89（4.49%），ordinary_eyewear_veto 3；OFF 137/150（错 13），P 53/58（91.38%）、R 53/61（86.89%）、F1 0.8908，未佩戴误报 5/89（5.62%），0 veto。3 行变化：2 张期望 wearing 被 veto（2 个真佩戴召回损失），1 张期望未佩戴由 wearing 改为 not_wearing（减少 1 个未佩戴误报）。权衡：ON 降低未佩戴误报与提高精确率，但损失 2 个佩戴召回、净准确率 -1；最终验收按发布入口保持 ON，未重训未覆盖反向权重。",
        "",
        "### 4.7 E06 最优配置多种子",
        "",
        "- 先用 val 按预固定规则从 E01–E04 选配置：比较生产兼容端到端正确数（E01 132、E02 134、E03 117、E04 134）→ E02/E04 并列 134 → 未佩戴误报更少者胜（E04 5/89 < E02 8/89）→ **最优配置 = E04 困难负样本过采样配方**（E04 选模依据已在干净 db7a 补跑复现，结论不变）。",
        "- 固定种子：42、123、777（配置文件 `configs/experiments/course1000/e06_seed{42,123,777}.yaml`，mtime 09:07:02 早于首个 E06 运行 09:11:17；实际参数/权重见 `results/course1000_e06_seed*/run.json` 与 `config_snapshot.yaml`）。E06 seed42 `run.json` 训练起点为 be158、终点 db7a（M3 回退在训练窗口内完成；训练脚本不依赖 M3 推理改动）；三种子 val 与 classifier 评估均为 db7a 干净记录（见 `e06_multiseed_summary.json` provenance 块与 `experiment_comparison.json`）。",
        f"- Val：seed42 134/150（FP 5/89，F1 {all_eval['E06_seed42']['metrics']['wearing_positive']['f1']['value']:.4f}，覆盖 148/150）；seed123 136/150（FP 4/89，F1 {all_eval['E06_seed123']['metrics']['wearing_positive']['f1']['value']:.4f}，覆盖 148/150）；seed777 131/150（FP 8/89，F1 {all_eval['E06_seed777']['metrics']['wearing_positive']['f1']['value']:.4f}，覆盖 147/150）。",
        "- 均值/样本标准差（n=3）：正确数 133.67±2.52（population std 2.05，范围 131–136）；准确率 89.11%±1.68%；未佩戴 FP 5.67±2.08；佩戴 F1 0.8670±0.0152；覆盖判定 147.67±0.58。",
        f"- 种子选定规则预先固定（val 正确数降序→FP 升序→F1 降序→覆盖升序→耗时升序→名称）；seed123 正确数最高 → 最终权重 `results/course1000_e06_seed123/formal/weights/best.pt` SHA `{train_meta['course1000_e06_seed123']['formal_best_sha256']}`。M4 自身 test 评估仅在 `final_selection_precommit.json`（内部 created_at 09:44:26，文件落盘 09:44:53）之后一次；但唯一不可变 precommit JSON 生成晚于全部 E06 val（属流程保障而非代码锁；E01–E04 优胜者/E06 种子列表在 commands.log 与 09:07:02 配置 mtime 中有较早证据），且跨组 M3 09:04–09:05 已访问 test（见 §2/§5）。",
        "",
        "## 5. 最终 test 验收与 E00 对比",
        "",
        "- 预登记与 M4 边界：`final_selection_precommit.json` 内部 created_at 09:44:26、文件 mtime 09:44:53，早于 `results/course1000_e06_seed123/eval_test/` 目录创建 09:47:37 与 `metrics.json` 写入 09:49:00；precommit 字段 `test_evaluation_started_at_beijing=09:44:53` 实为文件写入/检查时间（commands.log 记命令开始 09:47:36，独立复核实测开始 09:47:37，差约 163.6s）。M4 自身仅此一次 test 评估，原图上传口径（3 张 >8MiB JPEG 触发 `input_rejected`，无 resize flag、无 test 调参）；预登记历史文件未改写，更正记录见 `provenance_remediation/corrigendum.json`。",
        "- **跨组 test 访问边界（必须与 M4 自身边界分开记录）**：并发 M3 组于 09:04:18–09:05:47 使用发布分类器权重 `23f84b...` + M3 learned realness head（非 M4 候选权重）评估 course1000 test，生成 `M3_validity/predictions_course1000_test.json`，早于 M4 precommit 09:44:53；M3 `REVERT_REPORT.md` 显示回退决策部分基于该 test 上 learned gate 误拒结果。M4 自身未读取/引用该产物、未用于选模/调参，但就整个 Round4 而言“course1000 test 在最终验收前全局封存未用”不成立，阶段验收须明确按外组并发访问记录。",
        "- 最终 test 指标（分母 150，错 33）：准确率 117/150（78.00%）；覆盖(已判定) 133/150（88.67%）；已判定准确率 117/133（87.97%，错 16）；佩戴 TP 46 / FP 9 / FN 20，P 46/55（83.64%）、R 46/66（69.70%）、F1 0.7603；未佩戴误报 9/84（10.71%）；拒识 17（wearing 13 / not_wearing 4），原因：yolo_classified 133、non_real_person 5、yolo_low_confidence 4、eye_occluded 3、input_rejected 3、face_too_small 2；混淆矩阵 `[[46, 7, 13], [9, 71, 4]]`。返回 face_box 142/150；`classification_after_reverse_on_localized` 为该 142 行上的端到端子集（117/142=82.39%，错 25），字段名为 schema 保留，非纯分类准确率或定位 IoU 召回；course1000 无人工头框，不计算 IoU。",
        f"- **147 张可解码图像并列分母**（排除 3 条 >8MiB `input_rejected`；仅供披露，不作为调参依据）：正确 {decoded_metrics['correct']}/{decoded_metrics['total']}（{decoded_metrics['accuracy']['rate']*100:.2f}%，错 {decoded_metrics['errors']}）；覆盖 {decoded_metrics['coverage']['decided']}/{decoded_metrics['total']}（{decoded_metrics['coverage']['rate']*100:.2f}%）；佩戴 P {decoded_metrics['wearing_positive']['precision']['tp']}/{decoded_metrics['wearing_positive']['precision']['tp_plus_fp']}（{decoded_metrics['wearing_positive']['precision']['rate']*100:.2f}%）、R {decoded_metrics['wearing_positive']['recall']['tp']}/{decoded_metrics['wearing_positive']['recall']['tp_plus_fn']}（{decoded_metrics['wearing_positive']['recall']['rate']*100:.2f}%）、F1 {decoded_metrics['wearing_positive']['f1']['value']:.4f}；未佩戴误报 {decoded_metrics['not_wearing_false_positive_rate']['false_positives']}/{decoded_metrics['not_wearing_false_positive_rate']['denominator']}（{decoded_metrics['not_wearing_false_positive_rate']['rate']*100:.2f}%）；混淆矩阵 `{decoded_metrics['confusion_matrix']['matrix']}`。主指标仍为 150 分母（含 3 条上传契约拒收错误），不得把 117/150 表述为全部 150 张模型推理结果。",
        "- 错误归类与全部 33 条错误（含 3 条 >8MiB input_rejected：HY4-N-788/790/791，均期望佩戴）见 `test_error_analysis.json` 与 `results/course1000_e06_seed123/eval_test/errors.json`；逐图预测 150 条见 `predictions.json`，147 分母子集统计也已写入 `test_error_analysis.json`。",
        "- 同代码 E00 vs 最终模型 val 对比：E00 127/150（错 23）→ 最终 136/150（错 14），正确数 +9；覆盖 144→148；未佩戴误报 8/89→4/89（-4）；佩戴 P 51/59→51/55，R 51/61 同为 51/61，F1 0.85→0.8793；混淆矩阵 E00 `[[51,9,1],[8,76,5]]` → 最终 `[[51,8,2],[4,85,0]]`。",
        "",
        "## 6. 达标评估与限制（如实）",
        "",
        "- 计划建议目标（分类准确率/佩戴精确率≥95%、召回≥90%、F1≥92%、未佩戴误报≤5%、端到端准确率≥90%）：Val 端仅端到端准确率 90.67%≥90% 与未佩戴误报 4.49%≤5% 达标，分类/佩戴精确率 92.73%<95%、召回 83.61%<90%、F1 87.93%<92% 未达标；**Test 端全部未达标**。最终候选不作为已通过发布验收的权重，仅留存在 results 供独立复核与后续工作参考。",
        "- 生产与回滚权重未改；M4 自身 test 仅评估一次且未用于 M4 调参/选种子/阈值；但跨组 M3 于 09:04:18–09:05:47 已评估 course1000 test（发布分类器 + M3 learned gate，早于 M4 precommit），Round4 层面“全局封存”不成立（§2/§5）。",
        "- test 3 张超 8MiB 上传限制按项目上传契约计为 input_rejected/unknown，含在 150 分母内（正确 117/150、覆盖 133/150），另提供 147 张可解码分母（117/147=79.59%、覆盖 133/147=90.48%、佩戴 R 46/63=73.02%、F1 0.7797）与全部预测明细；不得混用两种分母。",
        "- `classification_after_reverse_on_localized` 为返回 face_box 的端到端子集（val 150/150；test 142/150），包含带框但被门控拒识/判错行，非纯分类准确率或定位 IoU 召回；val/test 无人工头框，不计算 IoU。",
        "- **test one-shot/precommit 仅流程保障、非代码锁**：`scripts/course1000_experiments.py evaluate --split test` 无 one-shot/precommit 代码守卫，`meta.test_used_for_selection=False` 为硬编码；唯一不可变预登记 JSON 于 09:44:53 落盘（晚于全部 E06 val，早于 eval_test 09:47:37）；E01–E04 优胜者依据与 E06 种子列表在 commands.log 中出现较早，且 e05/e06 YAML mtime 为 09:07:02（早于首个 E06 训练 09:11:17），属文档/时间线保障。",
        "- **Provenance**：M3 并发 learned-gate 候选 `be158287...` 于约 08:57–09:16 生效，旧 E04 val、E05 E04 ON/OFF、E04 classifier 记录 be158；E04 `run.json` 起止及 E06 seed42 训练开始亦记录 be158（训练不依赖该推理改动，权重 SHA 一致）；初版关于中间无并发漂移且全部 val 在开始 SHA 下完成的声明错误，已更正。干净 db7a 补跑 6 次 val/裁片评估与旧证据逐图/逐指标完全一致（0 行差异，概率最大差 0.0）；新证据 `results/course1000_e04_hard_negative/eval_val_clean_code/`、`classifier_val_crops_clean_code.json`、`results/course1000_e05_reverse_ablation/clean_code/*`；旧证据保留 superseded；E06 seed123 最终 val/test 与 E06 seed42/123/777 val 本身为 db7a 干净记录。",
        "- 阈值策略：实验 YAML 未显式记录阈值（审计 WARN C04）；阈值 wearing 0.70 / not_wearing 0.50 为 `src/inference/yolo_labels.py` 源码常量，由推理代码 SHA 与 metrics 元数据约束，M4 未调阈值。",
        "- E01 既有配方 workers=0；E02–E06 为缩短 Windows 数据加载时间使用 `dataloader_workers=4`（仅加载器优化、非模型/超参变量，已在 `args.yaml`/`run.json` 记录；审计 WARN C12）；E01 `run.json` 缺省 workers/cache 字段，`args.yaml` 证明 workers=0/cache=false（已记录）。",
        "- E04 困难样本挖掘为 in-sample train 预测且样本少（仅 7 样本/8 副本）；`hard_negative.source_model` 校验用子串包含而非精确路径（审计 WARN F-CODE-1），实际 manifest 路径与 SHA 匹配 E01 best。E03 紧裁切与生产入口不匹配；E05 反排对最终权重存在精度-召回权衡。",
        "- 历史日志/元数据更正：commands.log 原缺 E06 各 seed `eval_val` 与 E04/E06 classifier 命令、E01 `--start` 重复（运行中+完成两条，同一次运行）、precommit 文字称 09:42 而实际 created_at 09:44:26、E00/seed123 最终代码复评时间/耗时与 metrics.json 内部时间不一致（以 metrics.json 为准）；原始 `logs/run_regression.log` mtime 09:55:51 晚于声称 09:49:10–25，内容确为 142 OK。历史文件保留不伪造，`provenance_remediation/corrigendum.json` 与 `commands.log` 追加 corrigendum/干净补跑账本；新回归日志 `provenance_remediation/run_regression.log`。",
        "- **设备与 GPU 指令执行说明**：全部原 M4 端到端/分类器评估与本次 6 次干净补跑均记录 `device=cpu`（保存的 meta 与 predictions 实测校验一致），保持旧/新证据同设备可比；GPU 优先指令在 6 次干净补跑全部完成后到达（补跑时段 10:31:09–10:34:02），未强停或重写既有 CPU 进程/证据。剩余对比/报告生成与单元回归为纯 CPU 负载，运行时限线程（OMP/MKL/OPENBLAS/NUMEXPR=4）；GPU（RTX 3060 Laptop 6144 MiB，10:39 快照约 992 MiB 已用/5003 MiB 可用、利用率 1%）空闲可用，后续可上 GPU 的训练/推理/视频评估应优先 `cuda:0`/`0` 并监控 ≤6GB 显存、记录实际后端与负载。",
        "- 未使用 M2 dev/holdout、course300 val/test 调参；未修改冻结数据、权重或被禁止目录；未执行 git commit/push/远程部署/SSH；未重训、未跑 test。",
        "",
        "## 7. 证据与文件索引",
        "",
        "- 历史 M4 证据输入（显式 `--evidence-dir` 只读，非现役 dataset 路径）：`REPORT.md`、`experiment_comparison.md`、`experiment_comparison.json`、`progress.json`、`PROGRESS.md`、`best_candidate.json`、`e06_multiseed_summary.json`、`final_selection_precommit.json`（历史文件未改写，时间字段说明见 `provenance_remediation/corrigendum.json`）、`test_error_analysis.json`、`manifest_audit.json`、`manifest_sha256.txt`、`start_sha_manifest.json`、`end_sha_manifest.json`、`environment_weights_sha.json`、`commands.log`（追加更正与干净补跑账本）、`logs/`、`INDEPENDENT_REVIEW_CHECKLIST.md`；本次现役报告输出写入 `--output-dir`（`REPORT.md`、`experiment_comparison.md/json`、`progress.json`、`best_candidate.json`、`test_error_analysis.json`、`environment_weights_sha.json`、`INDEPENDENT_REVIEW_CHECKLIST.md`）。",
        "- 历史只读证据输入中的 `provenance_remediation/`：`REPORT.md`（审计问题逐项处置与干净补跑报告）、`clean_rerun_metadata.json`（起止 SHA/命令/时间/设备/SHA 校验）、`old_vs_clean_comparison.json`（旧 vs 干净逐图/逐指标/ON-OFF 对比）、`commands_clean_rerun.log`、`run_regression.log`（本次前台 142 tests OK）、`regression_metadata.json`、`corrigendum.json`、`logs/`（6 次补跑日志）、`gpu_status.txt`、`superseded_original_files/`（更正前报告/元数据归档及 SHA 清单）、辅助脚本 `run_clean_reruns.py`、`compare_old_vs_clean.py`。",
        "- 实验输出（干净补跑新增，旧目录保留）：`results/course1000_e04_hard_negative/eval_val_clean_code/`、`classifier_val_crops_clean_code.json`；`results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_on/`、`eval_val_e04_reverse_off/`、`eval_val_seed123_reverse_on/`、`eval_val_seed123_reverse_off/`。旧 superseded 证据：`results/course1000_e04_hard_negative/eval_val/`、`classifier_val_crops.json`；`results/course1000_e05_reverse_ablation/eval_val_reverse_on/`、`eval_val_reverse_off/`。原 M4 其他输出：`results/course1000_e00_baseline/`（eval_val_initial、eval_val_final_code、classifier_val_crops_production_crops.json）；`results/course1000_e01_baseline/`、`course1000_e02_augment/`、`course1000_e03_tight_crop/`（eval_val + eval_val_tight_geometry）、`course1000_e04_hard_negative/`、`course1000_e05_reverse_ablation/`（另含 eval_val_seed123_reverse_off）、`course1000_e06_seed{42,123,777}/`（含 run.json/formal/verified.json/results.csv/args.yaml/config_snapshot.yaml/train.log/环境/逐图评估；seed123 另含 eval_test）。注：`results/course1000_e06_seed123/best_candidate.json` 为 09:55 原始副本，历史整改写入范围仅历史 M4 证据输入与新增干净补跑目录，未覆盖该副本；权威更新见本报告输出目录 `best_candidate.json`。",
        "- 裁片：历史 M4 裁片 manifest 由显式历史证据输入（如有）只读参考；当前各实验裁片构建摘要保存在 `results/<实验名>/crop_build_record.json`（含 crop_manifest_sha256/effective_counts 等，E02/E03/E04 的增强/几何/困难样本参数在对应 `run.json` 中记录）；新布局不在正式 dataset 中保存旧裁片树，本次不重建旧裁片。",
        "- 代码：`scripts/convert_course1000.py`、`scripts/course1000_experiments.py`、`scripts/course1000_report.py`（已移除硬编码无漂移文字与 progress 硬编码数字，改为从证据派生并披露 provenance）、`scripts/goggles_training.py`（可选 workers/cache 参数向后兼容）、`tests/test_course1000_convert.py`、`tests/test_course1000_experiments.py`、`configs/experiments/course1000/*.yaml`。",
        "",
        "## 8. 独立审计发现处置与剩余项",
        "",
        "- **已处置 FAIL（provenance）**：旧 E04 val/E05 E04 ON-OFF/E04 classifier 的 be158 记录与报告错误声明已更正；6 次 db7a val/裁片补跑与旧证据逐图/逐指标完全一致（0 差异、概率最大差 0.0）；E05 E04 ON/OFF 0 行、seed123 ON/OFF 3 行逐行一致，选模 E04 与最终 seed123 结论不变。旧证据目录保留 superseded 审计链，原始 M4 证据文件归档于历史只读证据输入中的 `provenance_remediation/superseded_original_files/`。",
        "- **已处置跨组边界与记录差异**：跨组 M3 test 访问（09:04:18–09:05:47，早于 M4 precommit）已在 §2/§5/§6、progress.json、experiment_comparison.json、corrigendum.json 披露；M4 自身未引用该产物且仅一次预登记后 test 评估。commands.log 缺失/重复/时间不一致、E00/seed123 复评时间差异、precommit 字段时间标签（09:44:53 写入时间 vs 实际 test 开始 09:47:36–37）、147 解码分母、`classification_after_reverse_on_localized` 命名说明、预登记证据强度（配置 mtime 09:07:02 vs 唯一不可变 precommit 09:44:53，流程保障非代码锁）均已写入 `corrigendum.json`、`commands.log` 追加段、progress.json limitations 与本节。",
        "- **已记录但未改代码的审计 WARN**：阈值未写入 YAML（C04，源码常量 0.70/0.50 已记录）；E02–E06 workers=4 vs E01=0（C12）；hard-negative `source_model` 子串校验（F-CODE-1，实际路径/SHA 正确）；test one-shot 无代码锁（F-TEST-1，流程/磁盘证据 + 本次更正披露）；E01 run.json 缺省 defaults（args.yaml 可证）；E04 in-sample 7 样本局限、E03 紧裁切不匹配、E05 权衡等既有局限保留。这些不阻断当前指标真值，但建议后续工程补强（precommit/test one-shot 代码守卫、YAML 阈值字段、精确路径校验、报告生成器进一步去硬编码）。",
        "- **独立复核（verify_M4_results）确认项**：独立重算核心指标 0 差异；7 次训练真实；选模 E04/seed123 与 precommit 早于 M4 唯一 eval_test；独立新推理在净代码 db7a 下对 seed123 val/test、E00 val、E04 val 150+150 行全字段一致；回归 142 OK。",
        "- **剩余限制**：最终模型 test 未达建议目标、不发布/不复制到 `weights/`；course1000 无人工头框无 IoU；三张 >8MiB test 上传契约拒收同时列 150/147 分母；M2 dev 已见训练、M2 holdout 仍独立；所有结论仅针对静态单人图片护目镜识别。",
    ]
    _emit_text("REPORT.md", "\n".join(report_lines) + "\n")

    # environment + weights merged manifest requested by task
    environment_weights_payload: dict[str, Any] = {
        "generated_at_beijing": beijing_now(),
        "environment": environment_info(),
        "current_layout_paths": layout_paths or {},
        "historical_evidence_reference_base": HISTORICAL_EVIDENCE_BASE,
        "start_sha_manifest": start_manifest,
        "end_sha_manifest": _sanitize_sha_manifest(
            end_manifest,
            layout_paths,
            legacy_reproduction=legacy_reproduction,
            root=ROOT,
        ),
        "src_inference_current": src_inference_hashes(),
        "final_candidate_weights": {
            "path": "results/course1000_e06_seed123/formal/weights/best.pt",
            "sha256": train_meta["course1000_e06_seed123"]["formal_best_sha256"],
        },
        "provenance_remediation": {
            "note": "start/end manifests match db7a, but intermediate M3 candidate be158 was active ~08:57-09:16; old E04/E05/E04-classifier evidence superseded by clean db7a reruns with identical metrics/rows.",
            "clean_rerun_metadata": remediation_refs["clean_rerun_metadata"],
            "old_vs_clean_comparison": remediation_refs["old_vs_clean_comparison"],
            "all_old_vs_clean_pairs_identical": clean_identical,
        },
    }
    if historical_block is not None:
        environment_weights_payload["historical_reproduction"] = historical_block
    _emit_json("environment_weights_sha.json", environment_weights_payload)

    checklist = [
        "# M4 独立复核清单（供经理另一线程复核；本线程未自行宣称独立复核通过）",
        "",
        "说明：本清单中历史只读证据相对路径（如 `provenance_remediation/`、`logs/`）以显式 `--evidence-dir` 历史输入为基准，非现役 dataset 路径；现役路径以 DS-REF-01 新布局为准。",
        "",
        "## 数据与隔离",
        f"- [ ] 复算 `{layout_frozen_display}` SHA-256 = `fc0593b75bf6f26d5b42e60e2c49bb7f7ed4d68e9ccc1eca63d163307e30779a`；核对 1000/450/550、train700-val150-test150、922 组跨区 0、`dataset/goggles/manifest.csv` 行完整、稳定 display_path 存在且磁盘 SHA 1000/1000。",
        f"- [ ] 核对现役 `dataset/goggles/`（1000 个图像文件，含 3 张 TIF 保持原格式，冻结源未改）与派生元数据 `{layout_derived_display}/`（`conversion_record.json`、`quality_review.json`、`manifest.json` 等；3 张 TIF→PNG 映射与 source_sha256 记录保留；派生视图按需重建）；数据检查器与 quality_review 指纹通过。",
        "- [ ] 检查 E02 `augmentation_manifest.json` / E04 `hard_negative_manifest.json` 所有来源 split 仅为 train；crop_manifest 仅 train/val；未读取 M2 或 course1000 test 训练。",
        "- [ ] 核对 `final_selection_precommit.json` 在 test 评估前生成（内部 created_at 09:44:26，mtime 09:44:53；test 目录创建 09:47:37），最终选定为 E06 seed123；其历史 `test_evaluation_started_at_beijing=09:44:53` 为写入时间标签（真实 test 开始 09:47:36–37），说明见 `provenance_remediation/corrigendum.json`；M4 自身 test 未用于选择/阈值。",
        "- [ ] 核对跨组 test 边界：M3 并发组 09:04:18–09:05:47 曾评估 course1000 test（发布分类器 23f84b... + M3 learned gate，`M3_validity/predictions_course1000_test.json`，早于 M4 precommit）；M4 未引用该产物，但 Round4 全局封存表述不成立，已在报告/progress 披露。",
        "",
        "## 训练与权重",
        "- [ ] 重算 `results/course1000_e06_seed123/formal/weights/best.pt` SHA-256 = `d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`；核对各实验 weights SHA 与 run.json/verified.json 一致。",
        "- [ ] 核对 E01–E04/E06 共 7 次正式训练日志含真实 CUDA 训练 50 formal epochs、seed/args/verified.json、软链/硬链裁片计数（E01 680/148；E02 1360/148；E03 680/148；E04 688/148；E06 各 688/148）。",
        "- [ ] 核对 `weights/yolov8n-face.onnx`、`weights/goggles-yolo11n-cls-course300.pt`、`weights/goggles-reverse-type.pt`、`weights/goggles-yolo11n-cls-reverse-v1.pt` 与 `start_sha_manifest.json`/`end_sha_manifest.json` 哈希一致、未被覆盖。",
        "- [ ] 检查 `src/inference` 开始/结束快照均为 combined `db7a3d18...`，但中间约 08:57–09:16 M3 并发候选 `be158287...`（10 文件含 `goggles_realness.py`）生效：旧 E04 val/E05 E04 ON-OFF/E04 classifier、E04 run 起止、E06 seed42 run 起点记录 be158（已在报告/progress/e06 summary 如实披露）；旧 E04/E05/E04-classifier 证据由 `provenance_remediation/old_vs_clean_comparison.json` 中 db7a 干净补跑（逐图/逐指标一致）替代；`scripts/goggles_training.py` 仅新增向后兼容可选 workers/cache 参数。",
        "",
        "## 指标与评估",
        "- [ ] 独立复跑至少最终候选 val：`.venv\\Scripts\\python.exe -X utf8 -m scripts.course1000_experiments evaluate --weights results/course1000_e06_seed123/formal/weights/best.pt --split val --out <新目录> --device cpu --expected-sha256 d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff`，核对 136/150、FP 4/89、混淆矩阵/原因与 `eval_val_final_code/metrics.json` 一致。",
        "- [ ] 核对干净代码补跑证据：`results/course1000_e04_hard_negative/eval_val_clean_code/`、`classifier_val_crops_clean_code.json`、`results/course1000_e05_reverse_ablation/clean_code/eval_val_e04_reverse_{on,off}/`、`eval_val_seed123_reverse_{on,off}/` 的 meta `src_inference_before/after=db7a...`；与旧证据对比见 `provenance_remediation/old_vs_clean_comparison.json`（6 对全部 metrics/逐图/errors 一致，概率最大差 0.0；E05 E04 ON/OFF 0 行、seed123 ON/OFF 3 行逐行一致）。",
        "- [ ] 核对 utils 指标分母/错误：val 150、未佩戴 FP 分母 89；test 150（含 3 条 input_rejected）、未佩戴 FP 分母 84，并列 147 可解码分母（117/147=79.59%，覆盖 133/147=90.48%）；分类裁片分母 148（88 未佩戴）；`classification_after_reverse_on_localized` 为返回 face_box 的端到端子集（test 142 行，117/142=82.39%），非纯分类/定位 IoU。",
        "- [ ] 检查 `results/course1000_e06_seed123/eval_test/` 只出现一次 test 评估，预测 150 行含 3 条 input_rejected，错误 33 条与 `test_error_analysis.json` 汇总一致（含 147 分母子集）。",
        "- [ ] 核对 7 条设计变量隔离：E02 仅 train 离线轻度增强；E03 仅裁切几何（生产兼容 eval 117/150、匹配紧裁切 132/150）；E04 仅 train 困难样本过采样（7 样本/8 副本）；E05 仅反向排除 ON/OFF；E06 仅 seed 变化 42/123/777。",
        "- [ ] 核对阈值策略（源码常量 0.70/0.50，未写入 YAML）、workers 差异（E01=0，E02–E06=4 仅加载器）、hard-negative source_model 子串校验 WARN、test one-shot 无代码锁（仅流程/磁盘证据与 09:07:02 配置 mtime + 09:44:53 precommit）等 WARN 已在报告/进度如实披露。",
        "",
        "## 测试与交付文档",
        "- [ ] 复跑 `.venv\\Scripts\\python.exe -X utf8 tests/run_regression.py`（本机本次更正后日志 `provenance_remediation/run_regression.log`：142/142 OK；原始 `logs/run_regression.log` 内容同为 142 OK 但实际 mtime 09:55:51 与 commands.log 声称 09:49:10–25 不一致，已披露）；确认新增 `tests/test_course1000_convert.py`、`tests/test_course1000_experiments.py` 覆盖命名/禁止 auto/数据隔离/转换/指标。",
        "- [ ] 检查 `REPORT.md`、`progress.json`、`best_candidate.json`、`experiment_comparison.md/json`、`test_error_analysis.json`、`commands.log`（含追加更正）、`PROGRESS.md`、`provenance_remediation/`（REPORT/clean_rerun_metadata/old_vs_clean_comparison/run_regression.log/commands_clean_rerun.log/corrigendum/gpu_status/superseded_original_files）齐全且字段分母/错误/provenance/限制如实；`e06_multiseed_summary.json` 数值未变仅补 provenance；`final_selection_precommit.json` 历史文件未改写；确认未修改 docs/、src/inference/、src/video/、web/、server/、configs/local.yaml、冻结源与 weights/。",
        "- [ ] 设备说明：原 M4 评估与本次干净补跑均 CPU（同设备可比，meta/predictions 验证）；GPU 优先指令到达时补跑已完成（未中断）；剩余报告/测试 CPU-only 限线程；后续 GPU 可用任务优先 `cuda:0` 并记录显存/负载。",
    ]
    _emit_text("INDEPENDENT_REVIEW_CHECKLIST.md", "\n".join(checklist) + "\n")
    if DRY_RUN:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "wrote": [],
                    "planned_outputs": PLANNED_OUTPUTS,
                    "evidence_root": str(evidence_root),
                    "crops_root": str(crops_root),
                    "output_dir": str(OUT) if OUT is not None else None,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
