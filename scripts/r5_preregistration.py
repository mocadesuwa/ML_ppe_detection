"""Round5 preregistration and one-shot test-evaluation guard.

This module is standalone (it does not modify frozen data, weights, inference
code or the Round4 M4 runner).  It provides:

* strict Round5 experiment-name validation (``course1000_r5_e(07..12)..._s<seed>``);
* immutable preregistration JSON creation/validation with config/data/weights
  SHA-256 bindings, fixed thresholds, selected criteria, Beijing timestamp and
  test-split policy;
* split-boundary guards separating train/val/dev from test/holdout;
* an append-only JSONL ledger and a ``claim_test_evaluation`` guard that
  refuses a second test evaluation for the same experiment, preregistration,
  evaluation directory or ledger entry.

The guard only *reserves* the one-shot test evaluation in the ledger before the
caller runs evaluation; it never runs inference or reads test/holdout images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

from scripts import ds_training_io as ds_io

SCHEMA_VERSION = "r5_preregistration_v1"
LEDGER_SCHEMA_VERSION = "r5_test_eval_ledger_v1"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_PATH = "results/r5_test_evaluation_ledger.jsonl"

EXPERIMENT_NAME_RE = re.compile(r"^course1000_r5_e(07|08|09|10|11|12)[a-z0-9_]*_s([0-9]+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
BEIJING_TZ = timezone(timedelta(hours=8))

# Production thresholds (source constants in src/inference/yolo_labels.py).
WEARING_CONFIDENCE = 0.70
NOT_WEARING_CONFIDENCE = 0.50

# Split groups: training/development data can never be mixed with acceptance data.
DEV_SPLITS = frozenset({"train", "val", "dev"})
TEST_SPLITS = frozenset({"test", "holdout"})
ALL_SPLITS = DEV_SPLITS | TEST_SPLITS
SPLIT_USAGE_ALLOWED: dict[str, frozenset[str]] = {
    "train_only": frozenset({"train"}),
    "val_only": frozenset({"val"}),
    "dev_only": frozenset({"dev"}),
    "val_or_dev": frozenset({"val", "dev"}),
    "train_val_dev": DEV_SPLITS,
    "test_only": frozenset({"test"}),
    "holdout_only": frozenset({"holdout"}),
    "test_acceptance": TEST_SPLITS,
}
EXCLUDED_EXPERIMENTS = {
    "e08": "E08 eye-crop is explicitly not selected in Round5 (hold_do_not_run); keep production eye_region_patch",
}
HISTORICAL_ACCESSED_SETS = [
    "course1000_v1_test",
    "m2_dev",
    "m2_holdout",
    "course300_val_test",
    "m5_real_video",
]
CRITERIA_OPERATORS = frozenset({">=", "<=", "==", ">", "<"})


class PreregistrationError(ValueError):
    """Raised when a preregistration record or bound artifact is invalid."""


def beijing_now() -> str:
    return datetime.now(BEIJING_TZ).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str | Path, base: Path | None = None) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value.resolve()
    return ((base or DEFAULT_ROOT) / value).resolve()


def _display_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise PreregistrationError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def _require_sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise PreregistrationError(f"{field} must be a lowercase 64-character SHA-256 hex string")
    return value


def _require_int(value: object, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise PreregistrationError(f"{field} must be an integer >= {minimum}")
    return value


def _require_number(value: object, field: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PreregistrationError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise PreregistrationError(f"{field} must be a finite number")
    if minimum is not None and number < minimum:
        raise PreregistrationError(f"{field} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise PreregistrationError(f"{field} must be <= {maximum}")
    return number


# ----------------------------- experiment naming -----------------------------


def parse_experiment_name(name: object, *, allow_e08: bool = False) -> dict[str, Any]:
    """Parse an explicit Round5 experiment name and its mandatory seed suffix."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise PreregistrationError("Experiment name must be a non-empty string without surrounding whitespace")
    lowered = name.lower()
    if lowered in {"auto", "debug"} or "debug" in lowered:
        raise PreregistrationError("Automatic/debug experiment names are disabled; use an explicit course1000_r5_e07..e12 name")
    match = EXPERIMENT_NAME_RE.fullmatch(name)
    if not match:
        raise PreregistrationError(
            "Experiment name must match course1000_r5_e(07|08|09|10|11|12)[a-z0-9_]*_s<seed> "
            "(for example course1000_r5_e07_augment_v1_s42)"
        )
    code, seed_text = match.group(1), match.group(2)
    if seed_text != str(int(seed_text)):
        raise PreregistrationError("Seed suffix must be a canonical non-negative integer (no leading zeros)")
    if code == "08" and not allow_e08:
        raise PreregistrationError(EXCLUDED_EXPERIMENTS["e08"])
    return {
        "experiment_name": name,
        "experiment_code": f"e{code}",
        "stage": f"E{code}",
        "seed_suffix": int(seed_text),
    }


def validate_experiment_name(name: object, *, allow_e08: bool = False) -> str:
    """Return ``name`` if it is an explicit allowed Round5 experiment name."""
    return cast(str, parse_experiment_name(name, allow_e08=allow_e08)["experiment_name"])


def validate_seed_suffix(name: object, seed: object, *, allow_e08: bool = False) -> dict[str, Any]:
    parsed = parse_experiment_name(name, allow_e08=allow_e08)
    seed_value = _require_int(seed, "seed", minimum=0)
    if parsed["seed_suffix"] != seed_value:
        raise PreregistrationError(
            f"Experiment name seed suffix _s{parsed['seed_suffix']} does not match seed {seed_value}"
        )
    return parsed


# ----------------------------- split boundary guards -----------------------------


def split_group(split: object) -> str:
    if not isinstance(split, str) or split not in ALL_SPLITS:
        raise PreregistrationError(f"Unknown split {split!r}; expected one of {sorted(ALL_SPLITS)}")
    return "test_holdout" if split in TEST_SPLITS else "train_val_dev"


def validate_split_boundary(split: object, *, usage: str) -> str:
    """Refuse mixing train/val/dev data with test/holdout acceptance data."""
    if usage not in SPLIT_USAGE_ALLOWED:
        raise PreregistrationError(f"Unknown split usage {usage!r}; expected one of {sorted(SPLIT_USAGE_ALLOWED)}")
    if not isinstance(split, str) or split not in ALL_SPLITS:
        raise PreregistrationError(f"Unknown split {split!r}; expected one of {sorted(ALL_SPLITS)}")
    allowed = SPLIT_USAGE_ALLOWED[usage]
    if split not in allowed:
        raise PreregistrationError(
            f"Split boundary violation: split {split!r} is not allowed for usage {usage!r} "
            f"(allowed: {sorted(allowed)}); train/val/dev and test/holdout must stay separate"
        )
    return split


def assert_manifest_split_boundary(
    rows: object,
    *,
    usage: str,
    split_key: str = "split",
    require_nonempty: bool = True,
) -> dict[str, int]:
    """Validate every manifest row against a split-boundary usage."""
    if not isinstance(rows, list):
        raise PreregistrationError("Manifest rows must be a list")
    if require_nonempty and not rows:
        raise PreregistrationError("Manifest rows must not be empty")
    counts: dict[str, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise PreregistrationError(f"Manifest row {index} must be a mapping")
        split = cast(Mapping[str, Any], row).get(split_key)
        validate_split_boundary(split, usage=usage)
        split_text = cast(str, split)
        counts[split_text] = counts.get(split_text, 0) + 1
    return counts


# ----------------------------- schema field validators -----------------------------


def validate_beijing_timestamp(value: object, field: str = "created_at_beijing") -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreregistrationError(f"{field} must be a non-empty ISO-8601 timestamp string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise PreregistrationError(f"{field} is not a valid ISO-8601 timestamp: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(hours=8):
        raise PreregistrationError(f"{field} must carry the Beijing timezone offset +08:00")
    return value


def default_thresholds() -> dict[str, float]:
    return {
        "wearing_confidence": WEARING_CONFIDENCE,
        "not_wearing_confidence": NOT_WEARING_CONFIDENCE,
    }


def validate_thresholds(thresholds: object, *, enforce_production: bool = True) -> dict[str, float]:
    if not isinstance(thresholds, Mapping):
        raise PreregistrationError("thresholds must be a mapping")
    values = cast(Mapping[str, Any], thresholds)
    expected_keys = {"wearing_confidence", "not_wearing_confidence"}
    if set(values) != expected_keys:
        raise PreregistrationError(
            "thresholds must contain exactly wearing_confidence and not_wearing_confidence; "
            "candidate policy thresholds belong in the explicit candidate policy record"
        )
    wearing = _require_number(values["wearing_confidence"], "thresholds.wearing_confidence", minimum=0.0, maximum=1.0)
    not_wearing = _require_number(
        values["not_wearing_confidence"], "thresholds.not_wearing_confidence", minimum=0.0, maximum=1.0
    )
    if enforce_production and (
        abs(wearing - WEARING_CONFIDENCE) > 1e-12 or abs(not_wearing - NOT_WEARING_CONFIDENCE) > 1e-12
    ):
        raise PreregistrationError(
            "thresholds must keep production constants wearing_confidence=0.70 / not_wearing_confidence=0.50; "
            "threshold tuning on test is forbidden"
        )
    return {"wearing_confidence": wearing, "not_wearing_confidence": not_wearing}


def validate_selected_criteria(criteria: object) -> list[dict[str, Any]]:
    if not isinstance(criteria, list) or not criteria:
        raise PreregistrationError("selected_criteria must be a non-empty list of criterion mappings")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(criteria):
        if not isinstance(item, Mapping):
            raise PreregistrationError(f"selected_criteria[{index}] must be a mapping")
        entry = dict(cast(Mapping[str, Any], item))
        _require_str(entry.get("metric"), f"selected_criteria[{index}].metric")
        operator = entry.get("operator")
        if operator not in CRITERIA_OPERATORS:
            raise PreregistrationError(
                f"selected_criteria[{index}].operator must be one of {sorted(CRITERIA_OPERATORS)}"
            )
        _require_number(entry.get("value"), f"selected_criteria[{index}].value")
        if "split" in entry:
            _require_str(entry["split"], f"selected_criteria[{index}].split")
        if "denominator" in entry:
            _require_int(entry["denominator"], f"selected_criteria[{index}].denominator", minimum=1)
        if "description" in entry and not isinstance(entry["description"], str):
            raise PreregistrationError(f"selected_criteria[{index}].description must be a string")
        normalized.append(entry)
    return normalized


def make_weight_record(path: str | Path, *, sha256_value: str | None = None, base: Path | None = None) -> dict[str, str]:
    """Build a pinned {path, sha256} weight record, hashing the file when needed."""
    text = str(path)
    if not text.strip():
        raise PreregistrationError("Weight path must be a non-empty string")
    if sha256_value is not None:
        digest = _require_sha256(sha256_value, f"weight sha256 for {text}")
        return {"path": text, "sha256": digest}
    resolved = _resolve(path, base)
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing weight file: {resolved}")
    return {"path": text, "sha256": sha256_file(resolved)}


def _validate_weight_record(record: object, field: str) -> dict[str, str]:
    if not isinstance(record, Mapping):
        raise PreregistrationError(f"{field} must be a mapping with path and sha256")
    values = cast(Mapping[str, Any], record)
    path = _require_str(values.get("path"), f"{field}.path")
    digest = _require_sha256(values.get("sha256"), f"{field}.sha256")
    return {"path": path, "sha256": digest}


def validate_weights(
    weights: object,
    *,
    require_candidate_weights: bool = False,
) -> dict[str, Any]:
    if not isinstance(weights, Mapping):
        raise PreregistrationError("weights must be a mapping with initial_weights and optional candidate_weights")
    values = cast(Mapping[str, Any], weights)
    initial = _validate_weight_record(values.get("initial_weights"), "weights.initial_weights")
    candidate_raw = values.get("candidate_weights")
    candidate: dict[str, str] | None = None
    if candidate_raw is not None:
        candidate = _validate_weight_record(candidate_raw, "weights.candidate_weights")
    if require_candidate_weights and candidate is None:
        raise PreregistrationError(
            "weights.candidate_weights with path and sha256 is required before a test evaluation can be claimed"
        )
    normalized: dict[str, Any] = {"initial_weights": initial, "candidate_weights": candidate}
    auxiliary_raw = values.get("auxiliary_weights")
    if auxiliary_raw is not None:
        if not isinstance(auxiliary_raw, Mapping):
            raise PreregistrationError("weights.auxiliary_weights must be a mapping of name -> {path, sha256}")
        auxiliary: dict[str, dict[str, str]] = {}
        for name, record in cast(Mapping[str, Any], auxiliary_raw).items():
            key = _require_str(name, "weights.auxiliary_weights key")
            auxiliary[key] = _validate_weight_record(record, f"weights.auxiliary_weights.{key}")
        normalized["auxiliary_weights"] = auxiliary
    return normalized


def default_test_split_policy(evaluation_split: str = "test") -> dict[str, Any]:
    validate_split_boundary(evaluation_split, usage="test_acceptance")
    return {
        "policy": "new_independent_grouped_sealed_once_not_historical_v1",
        "one_shot": True,
        "allow_test_tuning": False,
        "allow_test_seed_selection": False,
        "allow_retry_after_failure": False,
        "evaluation_split": evaluation_split,
        "historical_accessed_sets_forbidden_for_tuning": list(HISTORICAL_ACCESSED_SETS),
        "note": (
            "Only a new group-isolated independent sealed set is evaluated once after precommit; "
            "course1000_v1 test and other historical accessed sets are never reused for tuning or selection."
        ),
    }


def validate_test_split_policy(policy: object) -> dict[str, Any]:
    if not isinstance(policy, Mapping):
        raise PreregistrationError("test_split_policy must be a mapping")
    values = cast(Mapping[str, Any], policy)
    _require_str(values.get("policy"), "test_split_policy.policy")
    if values.get("one_shot") is not True:
        raise PreregistrationError("test_split_policy.one_shot must be true")
    if values.get("allow_test_tuning") is not False:
        raise PreregistrationError("test_split_policy.allow_test_tuning must be false")
    if values.get("allow_test_seed_selection") is not False:
        raise PreregistrationError("test_split_policy.allow_test_seed_selection must be false")
    if "allow_retry_after_failure" in values and values.get("allow_retry_after_failure") is not False:
        raise PreregistrationError("test_split_policy.allow_retry_after_failure must be false when present")
    split = values.get("evaluation_split")
    validate_split_boundary(split, usage="test_acceptance")
    forbidden = values.get("historical_accessed_sets_forbidden_for_tuning")
    if forbidden is not None:
        if not isinstance(forbidden, list) or not forbidden or not all(
            isinstance(item, str) and item.strip() for item in forbidden
        ):
            raise PreregistrationError(
                "test_split_policy.historical_accessed_sets_forbidden_for_tuning must be a non-empty string list"
            )
    return dict(values)


# ----------------------------- preregistration lifecycle -----------------------------


def validate_preregistration(
    record: object,
    *,
    require_candidate_weights: bool = False,
    require_final: bool = False,
    allow_e08: bool = False,
) -> dict[str, Any]:
    """Validate a preregistration record without touching the filesystem."""
    if not isinstance(record, Mapping):
        raise PreregistrationError("Preregistration must be a JSON object")
    values = cast(Mapping[str, Any], record)
    if values.get("schema_version") != SCHEMA_VERSION:
        raise PreregistrationError(f"Preregistration schema_version must be {SCHEMA_VERSION!r}")
    parsed = validate_seed_suffix(values.get("experiment_name"), values.get("seed"), allow_e08=allow_e08)
    experiment_id = values.get("experiment_id")
    if experiment_id is not None and experiment_id != parsed["stage"]:
        raise PreregistrationError(
            f"experiment_id {experiment_id!r} does not match experiment name stage {parsed['stage']!r}"
        )
    if require_final:
        if values.get("draft_only") is True:
            raise PreregistrationError("Draft preregistration (draft_only=true) cannot be used to claim a test evaluation")
        status = values.get("preregistration_status")
        if isinstance(status, str) and status.strip().lower().startswith("draft"):
            raise PreregistrationError(
                f"Preregistration status {status!r} is a draft; finalize it before claiming a test evaluation"
            )
    _require_sha256(values.get("config_snapshot_sha256"), "config_snapshot_sha256")
    _require_str(values.get("data_version"), "data_version")
    _require_sha256(values.get("data_manifest_sha256"), "data_manifest_sha256")
    for optional_sha in (
        "derived_training_manifest_sha256",
        "source_frozen_manifest_sha256",
        "goggles_groups_sha256",
        "metadata_versions_sha256",
        "structure_sha256",
    ):
        if optional_sha in values and values.get(optional_sha) is not None:
            _require_sha256(values.get(optional_sha), optional_sha)
    validate_thresholds(values.get("thresholds"))
    validate_selected_criteria(values.get("selected_criteria"))
    validate_weights(values.get("weights"), require_candidate_weights=require_candidate_weights)
    validate_beijing_timestamp(values.get("created_at_beijing"))
    validate_test_split_policy(values.get("test_split_policy"))
    if "notes" in values and not isinstance(values["notes"], str):
        raise PreregistrationError("notes must be a string")
    return dict(values)


def build_preregistration(
    *,
    experiment_name: str,
    data_version: str,
    selected_criteria: list[dict[str, Any]],
    seed: int | None = None,
    config_path: str | Path | None = None,
    config_snapshot_sha256: str | None = None,
    data_manifest_path: str | Path | None = None,
    data_manifest_sha256: str | None = None,
    derived_training_manifest_path: str | Path | None = None,
    derived_training_manifest_sha256: str | None = None,
    source_frozen_manifest_sha256: str | None = None,
    thresholds: Mapping[str, Any] | None = None,
    initial_weights_path: str | Path | None = None,
    initial_weights: Mapping[str, Any] | None = None,
    candidate_weights_path: str | Path | None = None,
    candidate_weights: Mapping[str, Any] | None = None,
    created_at_beijing: str | None = None,
    test_split_policy: Mapping[str, Any] | None = None,
    notes: str = "",
    extra_fields: Mapping[str, Any] | None = None,
    base: Path | None = None,
    allow_e08: bool = False,
) -> dict[str, Any]:
    """Build and validate a preregistration dict (does not write any file)."""
    parsed = parse_experiment_name(experiment_name, allow_e08=allow_e08)
    resolved_seed = parsed["seed_suffix"] if seed is None else _require_int(seed, "seed", minimum=0)
    if resolved_seed != parsed["seed_suffix"]:
        raise PreregistrationError(
            f"Experiment name seed suffix _s{parsed['seed_suffix']} does not match seed {resolved_seed}"
        )
    base_dir = (base or DEFAULT_ROOT).resolve()

    if config_path is not None:
        config_resolved = _resolve(config_path, base_dir)
        if not config_resolved.is_file():
            raise FileNotFoundError(f"Missing config snapshot source: {config_resolved}")
        computed_config_sha = sha256_file(config_resolved)
        if config_snapshot_sha256 is not None and config_snapshot_sha256 != computed_config_sha:
            raise PreregistrationError("config_snapshot_sha256 does not match the provided config file")
        config_sha = computed_config_sha
    elif config_snapshot_sha256 is not None:
        config_sha = _require_sha256(config_snapshot_sha256, "config_snapshot_sha256")
    else:
        raise PreregistrationError("Provide config_path or config_snapshot_sha256")

    if data_manifest_path is not None:
        manifest_resolved = _resolve(data_manifest_path, base_dir)
        if not manifest_resolved.is_file():
            raise FileNotFoundError(f"Missing data manifest: {manifest_resolved}")
        computed_manifest_sha = sha256_file(manifest_resolved)
        if data_manifest_sha256 is not None and data_manifest_sha256 != computed_manifest_sha:
            raise PreregistrationError("data_manifest_sha256 does not match the provided manifest file")
        manifest_sha = computed_manifest_sha
    elif data_manifest_sha256 is not None:
        manifest_sha = _require_sha256(data_manifest_sha256, "data_manifest_sha256")
    else:
        raise PreregistrationError("Provide data_manifest_path or data_manifest_sha256")

    derived_sha: str | None = None
    if derived_training_manifest_path is not None:
        derived_resolved = _resolve(derived_training_manifest_path, base_dir)
        if not derived_resolved.is_file():
            raise FileNotFoundError(f"Missing derived training manifest: {derived_resolved}")
        derived_sha = sha256_file(derived_resolved)
        if derived_training_manifest_sha256 is not None and derived_training_manifest_sha256 != derived_sha:
            raise PreregistrationError("derived_training_manifest_sha256 does not match the provided file")
    elif derived_training_manifest_sha256 is not None:
        derived_sha = _require_sha256(derived_training_manifest_sha256, "derived_training_manifest_sha256")

    if initial_weights is not None and initial_weights_path is not None:
        path_digest = make_weight_record(initial_weights_path, base=base_dir)["sha256"]
        if path_digest != initial_weights.get("sha256"):
            raise PreregistrationError("initial_weights sha256 does not match initial_weights_path")
        initial_record = _validate_weight_record(initial_weights, "weights.initial_weights")
    elif initial_weights_path is not None:
        initial_record = make_weight_record(initial_weights_path, base=base_dir)
    elif initial_weights is not None:
        initial_record = _validate_weight_record(initial_weights, "weights.initial_weights")
    else:
        raise PreregistrationError("Provide initial_weights_path or initial_weights")

    candidate_record: dict[str, str] | None = None
    if candidate_weights is not None and candidate_weights_path is not None:
        path_digest = make_weight_record(candidate_weights_path, base=base_dir)["sha256"]
        if path_digest != candidate_weights.get("sha256"):
            raise PreregistrationError("candidate_weights sha256 does not match candidate_weights_path")
        candidate_record = _validate_weight_record(candidate_weights, "weights.candidate_weights")
    elif candidate_weights_path is not None:
        candidate_record = make_weight_record(candidate_weights_path, base=base_dir)
    elif candidate_weights is not None:
        candidate_record = _validate_weight_record(candidate_weights, "weights.candidate_weights")

    policy = (
        default_test_split_policy()
        if test_split_policy is None
        else dict(cast(Mapping[str, Any], test_split_policy))
    )
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_name": parsed["experiment_name"],
        "experiment_id": parsed["stage"],
        "seed": resolved_seed,
        "config_snapshot_sha256": config_sha,
        "data_version": _require_str(data_version, "data_version"),
        "data_manifest_sha256": manifest_sha,
        "thresholds": default_thresholds() if thresholds is None else dict(thresholds),
        "selected_criteria": selected_criteria,
        "weights": {"initial_weights": initial_record, "candidate_weights": candidate_record},
        "created_at_beijing": created_at_beijing or beijing_now(),
        "test_split_policy": policy,
        "notes": notes,
    }
    if derived_sha is not None:
        record["derived_training_manifest_sha256"] = derived_sha
    if source_frozen_manifest_sha256 is not None:
        record["source_frozen_manifest_sha256"] = _require_sha256(
            source_frozen_manifest_sha256, "source_frozen_manifest_sha256"
        )
    if extra_fields:
        for key, value in cast(Mapping[str, Any], extra_fields).items():
            if key in record:
                raise PreregistrationError(f"extra_fields cannot overwrite core preregistration field: {key}")
            record[key] = value
    validate_preregistration(record, allow_e08=allow_e08)
    return record


def write_preregistration(
    path: str | Path,
    record: Mapping[str, Any],
    *,
    base: Path | None = None,
    allow_e08: bool = False,
) -> Path:
    """Write a validated preregistration JSON once; existing files are never overwritten."""
    validate_preregistration(record, allow_e08=allow_e08)
    destination = _resolve(path, base)
    ds_io.assert_writable_output(
        destination, base=base or DEFAULT_ROOT, label="preregistration output"
    )
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Preregistration already exists and is immutable: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        raise FileExistsError(f"Temporary preregistration path already exists: {temporary}")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        temporary.rename(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def create_preregistration(
    path: str | Path,
    *,
    base: Path | None = None,
    allow_e08: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    record = build_preregistration(base=base, allow_e08=allow_e08, **kwargs)
    write_preregistration(path, record, base=base, allow_e08=allow_e08)
    return record


def load_preregistration(
    path: str | Path,
    *,
    base: Path | None = None,
    require_candidate_weights: bool = False,
    require_final: bool = False,
    allow_e08: bool = False,
) -> dict[str, Any]:
    resolved = _resolve(path, base)
    if not resolved.is_file():
        raise FileNotFoundError(f"Preregistration file not found: {resolved}")
    try:
        record = read_json(resolved)
    except (OSError, json.JSONDecodeError) as error:
        raise PreregistrationError(f"Cannot parse preregistration JSON {resolved}: {error}") from error
    return validate_preregistration(
        record,
        require_candidate_weights=require_candidate_weights,
        require_final=require_final,
        allow_e08=allow_e08,
    )


def verify_preregistration_match(
    record: Mapping[str, Any],
    *,
    config_snapshot_path: str | Path | None = None,
    data_manifest_path: str | Path | None = None,
    candidate_weights_path: str | Path | None = None,
    expected_config_sha256: str | None = None,
    expected_data_manifest_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
    base: Path | None = None,
) -> dict[str, str]:
    """Compare bound artifact files/explicit hashes against the preregistration record."""
    validate_preregistration(record)
    computed: dict[str, str] = {}
    if expected_config_sha256 is not None:
        _require_sha256(expected_config_sha256, "expected_config_sha256")
        if expected_config_sha256 != record.get("config_snapshot_sha256"):
            raise PreregistrationError("Expected config SHA-256 does not match preregistration config_snapshot_sha256")
    if config_snapshot_path is not None:
        path = _resolve(config_snapshot_path, base)
        if not path.is_file():
            raise FileNotFoundError(f"Missing config snapshot file: {path}")
        digest = sha256_file(path)
        computed["config_snapshot_sha256"] = digest
        if digest != record.get("config_snapshot_sha256"):
            raise PreregistrationError(
                f"Config snapshot SHA mismatch: preregistration {record.get('config_snapshot_sha256')}, got {digest}"
            )
    if expected_data_manifest_sha256 is not None:
        _require_sha256(expected_data_manifest_sha256, "expected_data_manifest_sha256")
        if expected_data_manifest_sha256 != record.get("data_manifest_sha256"):
            raise PreregistrationError("Expected data manifest SHA-256 does not match preregistration data_manifest_sha256")
    if data_manifest_path is not None:
        path = _resolve(data_manifest_path, base)
        if not path.is_file():
            raise FileNotFoundError(f"Missing data manifest file: {path}")
        digest = sha256_file(path)
        computed["data_manifest_sha256"] = digest
        if digest != record.get("data_manifest_sha256"):
            raise PreregistrationError(
                f"Data manifest SHA mismatch: preregistration {record.get('data_manifest_sha256')}, got {digest}"
            )
    if expected_weights_sha256 is not None:
        _require_sha256(expected_weights_sha256, "expected_weights_sha256")
    if candidate_weights_path is not None or expected_weights_sha256 is not None:
        weights = cast(Mapping[str, Any], record.get("weights", {}))
        candidate = weights.get("candidate_weights")
        if not isinstance(candidate, Mapping):
            raise PreregistrationError("Preregistration does not pin candidate_weights SHA-256")
        expected_candidate_sha = cast(Mapping[str, Any], candidate)["sha256"]
        computed_weights_sha = expected_candidate_sha
        if candidate_weights_path is not None:
            path = _resolve(candidate_weights_path, base)
            if not path.is_file():
                raise FileNotFoundError(f"Missing candidate weights file: {path}")
            computed_weights_sha = sha256_file(path)
            computed["candidate_weights_sha256"] = computed_weights_sha
            if computed_weights_sha != expected_candidate_sha:
                raise PreregistrationError(
                    f"Candidate weights SHA mismatch: preregistration {expected_candidate_sha}, got {computed_weights_sha}"
                )
        if expected_weights_sha256 is not None and expected_weights_sha256 != computed_weights_sha:
            raise PreregistrationError(
                f"Expected weights SHA-256 {expected_weights_sha256} does not match candidate weights {computed_weights_sha}"
            )
    return computed


# ----------------------------- append-only ledger & one-shot guard -----------------------------


def _validate_ledger_entry(entry: object, *, line_number: int | None = None) -> dict[str, Any]:
    where = f"ledger line {line_number}" if line_number is not None else "ledger entry"
    if not isinstance(entry, Mapping):
        raise PreregistrationError(f"{where} must be a JSON object")
    values = cast(Mapping[str, Any], entry)
    if values.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise PreregistrationError(f"{where} schema_version must be {LEDGER_SCHEMA_VERSION!r}")
    _require_str(values.get("experiment_name"), f"{where}.experiment_name")
    _require_str(values.get("event"), f"{where}.event")
    _require_str(values.get("eval_dir"), f"{where}.eval_dir")
    _require_str(values.get("preregistration_sha256"), f"{where}.preregistration_sha256")
    _require_sha256(values.get("preregistration_sha256"), f"{where}.preregistration_sha256")
    validate_beijing_timestamp(values.get("recorded_at_beijing"), f"{where}.recorded_at_beijing")
    return dict(values)


def load_ledger(ledger_path: str | Path, *, base: Path | None = None) -> list[dict[str, Any]]:
    resolved = _resolve(ledger_path, base)
    if not resolved.exists():
        return []
    if not resolved.is_file():
        raise PreregistrationError(f"Ledger path is not a file: {resolved}")
    raw = resolved.read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    seen_experiments: set[str] = set()
    seen_eval_dirs: set[str] = set()
    seen_prereg: set[str] = set()
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            raise PreregistrationError(f"Ledger contains a blank line at line {line_number}: {resolved}")
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as error:
            raise PreregistrationError(f"Ledger line {line_number} is not valid JSON: {error}") from error
        entry = _validate_ledger_entry(parsed, line_number=line_number)
        experiment = cast(str, entry["experiment_name"])
        eval_dir = cast(str, entry["eval_dir"])
        prereg_sha = cast(str, entry.get("preregistration_sha256", ""))
        if experiment in seen_experiments:
            raise PreregistrationError(f"Ledger already records experiment {experiment!r}; duplicate one-shot entry")
        if eval_dir in seen_eval_dirs:
            raise PreregistrationError(f"Ledger already records evaluation directory {eval_dir!r}; result reuse refused")
        seen_experiments.add(experiment)
        seen_eval_dirs.add(eval_dir)
        if prereg_sha:
            seen_prereg.add(prereg_sha)
        entries.append(entry)
    return entries


def append_ledger_record(ledger_path: str | Path, entry: Mapping[str, Any], *, base: Path | None = None) -> dict[str, Any]:
    """Append exactly one JSON line to the ledger (never rewrites earlier lines)."""
    normalized = _validate_ledger_entry(dict(entry))
    resolved = _resolve(ledger_path, base)
    ds_io.assert_writable_output(resolved, base=base or DEFAULT_ROOT, label="test evaluation ledger")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists():
        if not resolved.is_file():
            raise PreregistrationError(f"Ledger path is not a file: {resolved}")
        existing = resolved.read_bytes()
        if existing and not existing.endswith(b"\n"):
            raise PreregistrationError(f"Refusing to append to ledger without trailing newline: {resolved}")
        load_ledger(resolved)
    line = json.dumps(normalized, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with resolved.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return dict(normalized)


def _looks_like_test_eval_dir_name(name: str) -> bool:
    lowered = name.lower()
    if lowered in {"test", "eval_test", "test_eval"}:
        return True
    if "holdout" in lowered or "sealed" in lowered:
        return True
    return "test" in lowered and ("eval" in lowered or "result" in lowered or "accept" in lowered)


def _assert_eval_output_location(eval_dir: Path, *, root: Path) -> None:
    try:
        ds_io.assert_writable_output(eval_dir, base=root, label="test evaluation output")
    except ValueError as error:
        raise PreregistrationError(str(error)) from error


def claim_test_evaluation(
    prereg_path: str | Path,
    *,
    eval_dir: str | Path,
    split: str,
    config_snapshot_path: str | Path,
    data_manifest_path: str | Path,
    weights_path: str | Path,
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    expected_weights_sha256: str | None = None,
    results_root: str | Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    """Validate a preregistration and claim the single allowed test evaluation.

    The ledger entry is appended before returning; the caller must then run the
    evaluation into ``eval_dir`` (which must not already exist).  Any existing
    ledger record, existing test evaluation directory, or matched-artifact
    conflict raises and leaves the ledger unchanged.
    """
    root = (base or DEFAULT_ROOT).resolve()
    prereg_resolved = _resolve(prereg_path, root)
    if not prereg_resolved.is_file():
        raise FileNotFoundError(f"Test evaluation requires an existing preregistration file: {prereg_resolved}")
    record = load_preregistration(
        prereg_resolved, base=root, require_candidate_weights=True, require_final=True
    )
    validate_split_boundary(split, usage="test_acceptance")
    policy = cast(Mapping[str, Any], record["test_split_policy"])
    if split != policy.get("evaluation_split"):
        raise PreregistrationError(
            f"Evaluation split {split!r} does not match preregistered test_split_policy.evaluation_split "
            f"{policy.get('evaluation_split')!r}"
        )
    verified = verify_preregistration_match(
        record,
        config_snapshot_path=config_snapshot_path,
        data_manifest_path=data_manifest_path,
        candidate_weights_path=weights_path,
        expected_weights_sha256=expected_weights_sha256,
        base=root,
    )

    experiment_name = cast(str, record["experiment_name"])
    eval_resolved = _resolve(eval_dir, root)
    _assert_eval_output_location(eval_resolved, root=root)
    if eval_resolved.exists() or eval_resolved.is_symlink():
        raise FileExistsError(f"Test evaluation output already exists: {eval_resolved}")

    results_root_resolved = _resolve(results_root or "results", root)
    try:
        ds_io.assert_writable_output(results_root_resolved, base=root, label="results root")
    except ValueError as error:
        raise PreregistrationError(str(error)) from error
    experiment_results = results_root_resolved / experiment_name
    if experiment_results.is_dir():
        for path in experiment_results.rglob("*"):
            if path.is_dir() and _looks_like_test_eval_dir_name(path.name):
                raise FileExistsError(f"Existing test evaluation directory for {experiment_name}: {path}")
    if results_root_resolved.is_dir():
        for child in results_root_resolved.iterdir():
            if child.name.startswith(experiment_name) and _looks_like_test_eval_dir_name(child.name):
                raise FileExistsError(f"Existing test evaluation output for {experiment_name}: {child}")

    ledger_resolved = _resolve(ledger_path, root)
    ledger_entries = load_ledger(ledger_resolved)
    eval_display = _display_path(eval_resolved, root)
    prereg_sha = sha256_file(prereg_resolved)
    for existing in ledger_entries:
        if existing["experiment_name"] == experiment_name:
            raise PreregistrationError(
                f"Test evaluation already recorded once for experiment {experiment_name!r}; "
                "a new explicit experiment and new preregistration are required"
            )
        if existing["eval_dir"] == eval_display:
            raise PreregistrationError(
                f"Test evaluation directory already recorded in ledger: {eval_display}; result reuse is refused"
            )
        if existing.get("preregistration_sha256") == prereg_sha:
            raise PreregistrationError("This preregistration SHA-256 already claimed a test evaluation")

    entry: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "event": "test_evaluation_claimed",
        "status": "reserved_once_before_evaluation",
        "recorded_at_beijing": beijing_now(),
        "experiment_name": experiment_name,
        "experiment_id": record.get("experiment_id"),
        "seed": record["seed"],
        "split": split,
        "eval_dir": eval_display,
        "preregistration_path": _display_path(prereg_resolved, root),
        "preregistration_sha256": prereg_sha,
        "config_snapshot_sha256": record["config_snapshot_sha256"],
        "data_version": record["data_version"],
        "data_manifest_sha256": record["data_manifest_sha256"],
        "candidate_weights_path": cast(Mapping[str, Any], cast(Mapping[str, Any], record["weights"])["candidate_weights"])["path"],
        "candidate_weights_sha256": verified.get(
            "candidate_weights_sha256",
            cast(Mapping[str, Any], cast(Mapping[str, Any], record["weights"])["candidate_weights"])["sha256"],
        ),
        "one_shot": True,
        "test_used_for_selection": False,
    }
    return append_ledger_record(ledger_resolved, entry)


# ----------------------------- CLI -----------------------------


def _read_json_argument(path: str, *, base: Path) -> Any:
    resolved = _resolve(path, base)
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing input JSON file: {resolved}")
    return read_json(resolved)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    create_parser = sub.add_parser("create", help="Create an immutable preregistration JSON (no overwrite)")
    create_parser.add_argument(
        "--out",
        required=True,
        help="Writable output under results/ or .cache/dataset_work/ (never dataset/, .archive/, weights/)",
    )
    create_parser.add_argument("--name", required=True)
    create_parser.add_argument("--seed", type=int)
    create_parser.add_argument("--config", required=True, help="Config snapshot source file")
    create_parser.add_argument("--data-version", required=True)
    create_parser.add_argument("--data-manifest", required=True, help="Read-only frozen/derived manifest JSON")
    create_parser.add_argument("--derived-manifest", help="Optional derived training manifest JSON")
    create_parser.add_argument("--source-frozen-manifest-sha256")
    create_parser.add_argument("--criteria", required=True, help="JSON file with selected criteria list")
    create_parser.add_argument("--thresholds-json", help="JSON object overriding default production thresholds")
    create_parser.add_argument("--initial-weights", required=True)
    create_parser.add_argument("--candidate-weights", help="Optional candidate weights file; required before test claim")
    create_parser.add_argument("--test-policy", help="Optional JSON file with custom test_split_policy")
    create_parser.add_argument("--notes", default="")
    create_parser.add_argument("--allow-e08", action="store_true", help=argparse.SUPPRESS)

    validate_parser = sub.add_parser("validate", help="Validate a preregistration JSON and optional bound files")
    validate_parser.add_argument("--prereg", required=True)
    validate_parser.add_argument("--config", help="Config snapshot file to hash and compare")
    validate_parser.add_argument("--data-manifest", help="Data manifest file to hash and compare")
    validate_parser.add_argument("--candidate-weights", help="Candidate weights file to hash and compare")
    validate_parser.add_argument("--require-candidate-weights", action="store_true")
    validate_parser.add_argument("--require-final", action="store_true")

    claim_parser = sub.add_parser("claim-test", help="Validate preregistration and append one-shot test reservation")
    claim_parser.add_argument("--prereg", required=True)
    claim_parser.add_argument("--eval-dir", required=True)
    claim_parser.add_argument("--split", default="test", choices=sorted(TEST_SPLITS))
    claim_parser.add_argument("--config-snapshot", required=True)
    claim_parser.add_argument("--data-manifest", required=True)
    claim_parser.add_argument("--weights", required=True)
    claim_parser.add_argument("--expected-weights-sha256")
    claim_parser.add_argument(
        "--ledger",
        default=DEFAULT_LEDGER_PATH,
        help="Append-only ledger under results/ or .cache/dataset_work/ (default: results/r5_test_evaluation_ledger.jsonl)",
    )
    claim_parser.add_argument("--results-root", help="Existing results root to check (default: results/)")

    ledger_parser = sub.add_parser("ledger", help="Load and verify the append-only test evaluation ledger")
    ledger_parser.add_argument("--ledger", default=DEFAULT_LEDGER_PATH)

    args = parser.parse_args(argv)
    try:
        root = DEFAULT_ROOT
        if args.command == "create":
            criteria = _read_json_argument(args.criteria, base=root)
            thresholds = json.loads(args.thresholds_json) if args.thresholds_json else None
            policy = _read_json_argument(args.test_policy, base=root) if args.test_policy else None
            record = create_preregistration(
                args.out,
                base=root,
                allow_e08=bool(args.allow_e08),
                experiment_name=args.name,
                seed=args.seed,
                config_path=args.config,
                data_version=args.data_version,
                data_manifest_path=args.data_manifest,
                derived_training_manifest_path=args.derived_manifest,
                source_frozen_manifest_sha256=args.source_frozen_manifest_sha256,
                thresholds=thresholds,
                selected_criteria=criteria,
                initial_weights_path=args.initial_weights,
                candidate_weights_path=args.candidate_weights,
                test_split_policy=policy,
                notes=args.notes,
            )
            out = _resolve(args.out, root)
            print(json.dumps({
                "created": _display_path(out, root),
                "sha256": sha256_file(out),
                "preregistration": record,
            }, ensure_ascii=False, indent=2), flush=True)
        elif args.command == "validate":
            prereg_resolved = _resolve(args.prereg, root)
            record = load_preregistration(
                prereg_resolved,
                base=root,
                require_candidate_weights=bool(args.require_candidate_weights),
                require_final=bool(args.require_final),
            )
            verified = verify_preregistration_match(
                record,
                config_snapshot_path=args.config,
                data_manifest_path=args.data_manifest,
                candidate_weights_path=args.candidate_weights,
                base=root,
            )
            print(json.dumps({
                "valid": True,
                "preregistration_sha256": sha256_file(prereg_resolved),
                "experiment_name": record["experiment_name"],
                "seed": record["seed"],
                "draft_only": record.get("draft_only") is True,
                "verified": verified,
            }, ensure_ascii=False, indent=2), flush=True)
        elif args.command == "claim-test":
            entry = claim_test_evaluation(
                args.prereg,
                eval_dir=args.eval_dir,
                split=args.split,
                config_snapshot_path=args.config_snapshot,
                data_manifest_path=args.data_manifest,
                weights_path=args.weights,
                ledger_path=args.ledger,
                expected_weights_sha256=args.expected_weights_sha256,
                results_root=args.results_root,
                base=root,
            )
            print(json.dumps(entry, ensure_ascii=False, indent=2), flush=True)
        elif args.command == "ledger":
            entries = load_ledger(args.ledger, base=root)
            print(json.dumps({"count": len(entries), "records": entries}, ensure_ascii=False, indent=2), flush=True)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
