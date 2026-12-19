"""Minimal testable CPU-only helpers for Round5 E09/E10/E11/E12 interfaces.

These helpers are pure data-plane specifications (no model inference, no GPU,
no changes to ``src/inference`` defaults, production weights or frozen data):

* E09: deterministic train-only group-OOF folds, explicit-subtype group
  support checks and capped group/subtype-aware oversampling selection.
* E10: production-read-only reverse sandbox record validation, policy
  validation, three-arm (OFF/legacy/candidate) evaluation and dev gate.
* E11: train pass-through audit for validity gates and a non-real 0-verdict
  assertion helper.
* E12: preregistered multi-seed candidate summary, mean/worst-seed checks and
  preregistered single-candidate selection (development sets only).

Shared runner integration points are listed in the R5_05_06_training report;
this module itself does not modify shared inference/runner files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from scripts.r5_preregistration import (
    validate_experiment_name,
    validate_seed_suffix,
    validate_split_boundary,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("wearing", "not_wearing")
DECISION_LABELS = ("wearing", "not_wearing", "unknown")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
UNKNOWN_LABELS = frozenset({"unknown", "unable_to_determine", "unable", "unable_to_decide"})
VERDICT_LABELS = frozenset({"wearing", "not_wearing", "wearing_goggles", "not_wearing_goggles"})


def _read_json(path: str | Path) -> Any:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = (DEFAULT_ROOT / resolved).resolve()
    return json.loads(resolved.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _number(value: object, field: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if not _is_number(value):
        raise ValueError(f"{field} must be a finite number")
    number = float(cast(float, value))
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{field} must be <= {maximum}")
    return number


def _integer(value: object, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _nonempty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return dict(cast(Mapping[str, Any], value))


# ----------------------------- E09 group-OOF / subtype oversampling -----------------------------

E09_DEFAULT_CONFIG: dict[str, Any] = {
    "n_folds": 5,
    "false_positive_copies": 3,
    "false_negative_copies": 2,
    "low_margin_threshold": 0.20,
    "low_margin_copies": 2,
    "max_extra_copies_per_source_group": 2,
    "max_extra_copies_fraction_of_train": 0.15,
    "min_independent_groups_per_subtype": 3,
    "require_explicit_subtype": True,
}
E09_KIND_PRIORITY = {
    "false_positive_hard_negative": 0,
    "false_negative_hard_positive": 1,
    "low_margin_train_sample": 2,
}


def validate_e09_config(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    supplied = {} if config is None else _mapping(config, "e09 config")
    unknown = set(supplied) - set(E09_DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown E09 config keys: {sorted(unknown)}")
    merged = {**E09_DEFAULT_CONFIG, **supplied}
    merged["n_folds"] = _integer(merged["n_folds"], "n_folds", minimum=2)
    if merged["n_folds"] > 50:
        raise ValueError("n_folds must be <= 50")
    for key in ("false_positive_copies", "false_negative_copies", "low_margin_copies"):
        merged[key] = _integer(merged[key], key, minimum=1)
        if merged[key] > 10:
            raise ValueError(f"{key} must be <= 10")
    merged["low_margin_threshold"] = _number(
        merged["low_margin_threshold"], "low_margin_threshold", minimum=0.0, maximum=1.0
    )
    merged["max_extra_copies_per_source_group"] = _integer(
        merged["max_extra_copies_per_source_group"], "max_extra_copies_per_source_group", minimum=0
    )
    merged["max_extra_copies_fraction_of_train"] = _number(
        merged["max_extra_copies_fraction_of_train"], "max_extra_copies_fraction_of_train", minimum=0.0, maximum=1.0
    )
    merged["min_independent_groups_per_subtype"] = _integer(
        merged["min_independent_groups_per_subtype"], "min_independent_groups_per_subtype", minimum=1
    )
    if not isinstance(merged["require_explicit_subtype"], bool):
        raise ValueError("require_explicit_subtype must be a boolean")
    return merged


def _train_row_key(row: Mapping[str, Any], index: int) -> str:
    for key in ("key", "crop", "source"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Train row {index} needs a non-empty key/crop/source identifier")


def _validate_train_rows(rows: object) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("train_rows must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        entry = _mapping(row, f"train_rows[{index}]")
        validate_split_boundary(entry.get("split"), usage="train_only")
        label = entry.get("label")
        if label not in CLASSES:
            raise ValueError(f"train_rows[{index}].label must be one of {CLASSES}")
        group = entry.get("group")
        if isinstance(group, bool) or not isinstance(group, (str, int)) or not str(group).strip():
            raise ValueError(f"train_rows[{index}].group must be a non-empty string or integer")
        key = _train_row_key(entry, index)
        if key in seen:
            raise ValueError(f"Duplicate train row key: {key!r}")
        seen.add(key)
        entry["_key"] = key
        entry["_group"] = str(group).strip()
        normalized.append(entry)
    return normalized


def assign_group_oof_folds(
    train_rows: object, *, n_folds: int = 5, group_key: str = "group"
) -> dict[str, Any]:
    """Deterministically assign whole groups to group-disjoint train-only folds."""
    _integer(n_folds, "n_folds", minimum=2)
    if group_key != "group":
        raise ValueError("Only the canonical 'group' key is supported for group-OOF isolation")
    rows = _validate_train_rows(train_rows)
    groups = sorted({row["_group"] for row in rows})
    if len(groups) < n_folds:
        raise ValueError(f"Group-OOF requires at least {n_folds} independent groups; found {len(groups)}")
    counts = Counter(row["_group"] for row in rows)
    fold_sizes = [0] * n_folds
    group_to_fold: dict[str, int] = {}
    for group in sorted(groups, key=lambda name: (-counts[name], name)):
        fold = min(range(n_folds), key=lambda index: (fold_sizes[index], index))
        group_to_fold[group] = fold
        fold_sizes[fold] += counts[group]
    folds: list[dict[str, Any]] = []
    for fold in range(n_folds):
        held_out = sorted(group for group, assigned in group_to_fold.items() if assigned == fold)
        train_groups = sorted(group for group, assigned in group_to_fold.items() if assigned != fold)
        folds.append({
            "fold": fold,
            "held_out_groups": held_out,
            "train_groups": train_groups,
            "held_out_rows": sum(counts[group] for group in held_out),
            "train_rows": sum(counts[group] for group in train_groups),
        })
    return {
        "schema_version": "r5_e09_group_oof_folds_v1",
        "n_folds": n_folds,
        "split": "train_only",
        "group_to_fold": group_to_fold,
        "folds": folds,
        "invariants": {"groups_never_split": True, "train_only": True, "deterministic": True},
    }


def validate_subtype_group_support(
    train_rows: object,
    *,
    min_independent_groups: int = 3,
    require_explicit_subtype: bool = True,
) -> dict[str, Any]:
    """Refuse subtypes with too few independent train-only groups."""
    _integer(min_independent_groups, "min_independent_groups", minimum=1)
    rows = _validate_train_rows(train_rows)
    subtypes: dict[str, dict[str, Any]] = {}
    for row in rows:
        subtype = row.get("subtype")
        if require_explicit_subtype:
            subtype_text = _nonempty_str(subtype, f"train row {row['_key']} subtype")
        elif isinstance(subtype, str) and subtype.strip():
            subtype_text = subtype.strip()
        else:
            subtype_text = "unspecified"
        entry = subtypes.setdefault(subtype_text, {"rows": 0, "groups": set()})
        entry["rows"] += 1
        entry["groups"].add(row["_group"])
    insufficient = []
    report: dict[str, Any] = {}
    for subtype in sorted(subtypes):
        groups = sorted(cast(set[str], subtypes[subtype]["groups"]))
        rows_count = cast(int, subtypes[subtype]["rows"])
        report[subtype] = {"rows": rows_count, "groups": groups, "group_count": len(groups)}
        if len(groups) < min_independent_groups:
            insufficient.append({"subtype": subtype, "group_count": len(groups)})
    if insufficient:
        raise ValueError(
            f"Subtype group support too small (min_independent_groups={min_independent_groups}): {insufficient}; "
            "do not mine/oversample insufficient subtypes"
        )
    return {
        "schema_version": "r5_e09_subtype_support_v1",
        "min_independent_groups": min_independent_groups,
        "subtypes": report,
    }


def classify_oof_sample(
    expected: str, predicted: str, p_wearing: float, config: Mapping[str, Any]
) -> tuple[str | None, int]:
    """Pure deterministic OOF oversampling rule (copies_totals include the original)."""
    if expected not in CLASSES or predicted not in CLASSES:
        raise ValueError("Unexpected class label in OOF prediction rule")
    probability = _number(p_wearing, "p_wearing", minimum=0.0, maximum=1.0)
    if expected == "not_wearing" and predicted == "wearing":
        return "false_positive_hard_negative", _integer(config["false_positive_copies"], "false_positive_copies", minimum=1)
    if expected == "wearing" and predicted == "not_wearing":
        return "false_negative_hard_positive", _integer(config["false_negative_copies"], "false_negative_copies", minimum=1)
    threshold = _number(config["low_margin_threshold"], "low_margin_threshold", minimum=0.0, maximum=1.0)
    if abs(probability - 0.5) <= threshold:
        return "low_margin_train_sample", _integer(config["low_margin_copies"], "low_margin_copies", minimum=1)
    return None, 1


def select_group_oof_oversample(
    train_rows: object,
    oof_predictions: object,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select capped group-OOF hard-sample copies using train-only predictions only."""
    cfg = validate_e09_config(config)
    rows = _validate_train_rows(train_rows)
    support = validate_subtype_group_support(
        rows,
        min_independent_groups=cfg["min_independent_groups_per_subtype"],
        require_explicit_subtype=cfg["require_explicit_subtype"],
    )
    folds = assign_group_oof_folds(rows, n_folds=cfg["n_folds"])
    group_to_fold = cast(dict[str, int], folds["group_to_fold"])
    if not isinstance(oof_predictions, list) or not oof_predictions:
        raise ValueError("oof_predictions must be a non-empty list")
    row_by_key = {row["_key"]: row for row in rows}
    predictions: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(oof_predictions):
        prediction = _mapping(raw, f"oof_predictions[{index}]")
        key = None
        for candidate_key in ("key", "crop", "source"):
            value = prediction.get(candidate_key)
            if isinstance(value, str) and value.strip():
                key = value.strip()
                break
        if key is None:
            raise ValueError(f"oof_predictions[{index}] needs key/crop/source matching a train row")
        if key in predictions:
            raise ValueError(f"Duplicate OOF prediction for row {key!r}")
        if key not in row_by_key:
            raise ValueError(f"OOF prediction references unknown/non-train row {key!r}")
        if prediction.get("split") is not None:
            validate_split_boundary(prediction["split"], usage="train_only")
        if prediction.get("in_sample") is True or prediction.get("trained_on_sample_group") is True:
            raise ValueError(f"In-sample mining is forbidden for row {key!r}; use held-out group-OOF predictions only")
        if prediction.get("oof") is False:
            raise ValueError(f"Prediction for row {key!r} is explicitly not OOF")
        row = row_by_key[key]
        expected_fold = group_to_fold[row["_group"]]
        fold = prediction.get("fold")
        if type(fold) is not int or fold != expected_fold:
            raise ValueError(
                f"OOF prediction for row {key!r} must come from held-out fold {expected_fold} of its group "
                f"{row['_group']!r}; got fold {fold!r} (single-model in-sample predictions are refused)"
            )
        if "trained_groups" in prediction:
            trained = prediction["trained_groups"]
            if not isinstance(trained, list):
                raise ValueError(f"OOF prediction trained_groups for row {key!r} must be a list")
            if row["_group"] in {str(group) for group in trained}:
                raise ValueError(f"Group isolation violation: fold model for row {key!r} saw its own group")
        if "held_out_groups" in prediction:
            held_out = prediction["held_out_groups"]
            if not isinstance(held_out, list) or row["_group"] not in {str(group) for group in held_out}:
                raise ValueError(f"Group isolation violation: held-out groups for row {key!r} do not include its group")
        predicted_label = prediction.get("predicted_label", prediction.get("top1"))
        if predicted_label not in CLASSES:
            raise ValueError(f"OOF prediction for row {key!r} has invalid predicted label {predicted_label!r}")
        p_wearing = _number(prediction.get("p_wearing"), f"oof_predictions[{index}].p_wearing", minimum=0.0, maximum=1.0)
        kind, total_copies = classify_oof_sample(cast(str, row["label"]), cast(str, predicted_label), p_wearing, cfg)
        predictions[key] = {
            "predicted_label": predicted_label,
            "p_wearing": p_wearing,
            "fold": fold,
            "kind": kind,
            "total_copies": total_copies,
            "extra_requested": total_copies - 1,
        }
    missing = sorted(set(row_by_key) - set(predictions))
    if missing:
        raise ValueError(f"Missing OOF predictions for train rows: {missing}")

    candidates: list[dict[str, Any]] = []
    kind_hits: Counter[str] = Counter()
    for row in rows:
        prediction = predictions[row["_key"]]
        kind = cast(str | None, prediction["kind"])
        if kind is None:
            continue
        kind_hits[kind] += 1
        subtype_value = row.get("subtype")
        subtype_text = subtype_value.strip() if isinstance(subtype_value, str) and subtype_value.strip() else "unspecified"
        candidates.append({
            "split": "train",
            "key": row["_key"],
            "label": cast(str, row["label"]),
            "predicted_label": prediction["predicted_label"],
            "p_wearing": prediction["p_wearing"],
            "fold": prediction["fold"],
            "group": row["_group"],
            "subtype": subtype_text,
            "kind": kind,
            "priority": E09_KIND_PRIORITY[kind],
            "requested_extra": int(prediction["extra_requested"]),
        })
    group_cap = int(cfg["max_extra_copies_per_source_group"])
    total_cap = int(math.floor(float(cfg["max_extra_copies_fraction_of_train"]) * len(rows) + 1e-9))
    group_used: Counter[str] = Counter()
    total_used = 0
    selection: list[dict[str, Any]] = []
    skipped_or_capped: list[dict[str, Any]] = []
    extras_by_kind: Counter[str] = Counter()
    extras_by_subtype: Counter[str] = Counter()
    for candidate in sorted(candidates, key=lambda item: (item["priority"], item["key"])):
        group = cast(str, candidate["group"])
        requested = cast(int, candidate["requested_extra"])
        allowed = min(requested, group_cap - group_used[group], total_cap - total_used)
        allowed = max(0, allowed)
        if allowed > 0:
            record = {**{k: v for k, v in candidate.items() if k != "priority"}, "extra_copies": allowed}
            selection.append(record)
            group_used[group] += allowed
            total_used += allowed
            extras_by_kind[cast(str, candidate["kind"])] += allowed
            extras_by_subtype[cast(str, candidate["subtype"])] += allowed
            if allowed < requested:
                skipped_or_capped.append({
                    "key": candidate["key"],
                    "group": group,
                    "kind": candidate["kind"],
                    "requested_extra": requested,
                    "extra_copies": allowed,
                    "reason": "capped_by_group_or_total_limit",
                })
        else:
            skipped_or_capped.append({
                "key": candidate["key"],
                "group": group,
                "kind": candidate["kind"],
                "requested_extra": requested,
                "extra_copies": 0,
                "reason": "capped_by_group_or_total_limit",
            })
    subtypes_out: dict[str, dict[str, Any]] = {}
    for subtype, info in cast(dict[str, dict[str, Any]], support["subtypes"]).items():
        subtypes_out[subtype] = {
            "base_rows": info["rows"],
            "groups": info["groups"],
            "group_count": info["group_count"],
            "selected_rows": 0,
            "extra_copies": 0,
        }
    for record in selection:
        subtype = cast(str, record["subtype"])
        subtypes_out.setdefault(subtype, {
            "base_rows": 0, "groups": [], "group_count": 0, "selected_rows": 0, "extra_copies": 0,
        })
        subtypes_out[subtype]["selected_rows"] += 1
        subtypes_out[subtype]["extra_copies"] += int(record["extra_copies"])
    return {
        "schema_version": "r5_e09_oversample_selection_v1",
        "mode": "r5_group_oof_subtype_oversample_v1",
        "split": "train_only",
        "in_sample_mining_used": False,
        "config": cfg,
        "folds": folds,
        "subtype_support": support,
        "base_train_count": len(rows),
        "total_extra_copies": total_used,
        "caps": {
            "max_extra_copies_per_source_group": group_cap,
            "max_extra_copies_fraction_of_train": cfg["max_extra_copies_fraction_of_train"],
            "total_extra_copies_max": total_cap,
            "total_extra_copies_used": total_used,
        },
        "selection": selection,
        "skipped_or_capped": skipped_or_capped,
        "summary": {
            "kind_hits": dict(sorted(kind_hits.items())),
            "extras_by_kind": dict(sorted(extras_by_kind.items())),
            "extras_by_group": dict(sorted(group_used.items())),
            "extras_by_subtype": dict(sorted(extras_by_subtype.items())),
            "subtype_distribution": {key: subtypes_out[key] for key in sorted(subtypes_out)},
            "selected_rows": len(selection),
            "capped_rows": len(skipped_or_capped),
        },
        "invariants": {
            "train_only": True,
            "group_oof_fold_required": True,
            "in_sample_mining_forbidden": True,
            "caps_enforced": True,
        },
    }


# ----------------------------- E10 reverse three-arm sandbox spec -----------------------------

PRODUCTION_REVERSE_WEIGHTS = "weights/goggles-reverse-type.pt"
PRODUCTION_REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"
E10_ARMS = ("reverse_off", "reverse_on_legacy", "reverse_on_candidate")
LEGACY_REVERSE_POLICY: dict[str, Any] = {
    "score_mode": "dual",
    "score_range": [0.70, 1.00],
    "protective_wearing_guard": 0.995,
}


def validate_reverse_policy(policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate the conservative veto policy (veto can only demote to not_wearing)."""
    supplied = dict(LEGACY_REVERSE_POLICY) if policy is None else _mapping(policy, "reverse policy")
    allowed = {"score_mode", "score_range", "protective_wearing_guard", "name"}
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError(
            f"Unknown/forbidden reverse policy keys: {sorted(unknown)}; veto may only demote to not_wearing"
        )
    score_mode = supplied.get("score_mode")
    if score_mode not in {"dual", "single"}:
        raise ValueError("reverse policy score_mode must be 'dual' or 'single'")
    score_range = supplied.get("score_range")
    if not isinstance(score_range, (list, tuple)) or len(score_range) != 2:
        raise ValueError("reverse policy score_range must be a two-number range")
    low = _number(score_range[0], "score_range[0]", minimum=0.0, maximum=1.0)
    high = _number(score_range[1], "score_range[1]", minimum=0.0, maximum=1.0)
    if low > high:
        raise ValueError("reverse policy score_range lower bound exceeds upper bound")
    guard = _number(
        supplied.get("protective_wearing_guard"), "protective_wearing_guard", minimum=0.0, maximum=1.0
    )
    normalized: dict[str, Any] = {
        "score_mode": score_mode,
        "score_range": [low, high],
        "protective_wearing_guard": guard,
    }
    if "name" in supplied:
        normalized["name"] = _nonempty_str(supplied["name"], "reverse policy name")
    return normalized


def _policy_core(policy: Mapping[str, Any]) -> tuple[str, float, float, float]:
    return (
        cast(str, policy["score_mode"]),
        float(policy["score_range"][0]),
        float(policy["score_range"][1]),
        float(policy["protective_wearing_guard"]),
    )


def reverse_sandbox_record(
    weights_path: str | Path,
    *,
    role: str = "candidate",
    sha256_value: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Validate a reverse weight record without touching production defaults."""
    if role not in {"candidate", "legacy"}:
        raise ValueError("role must be 'candidate' or 'legacy'")
    root_dir = (root or DEFAULT_ROOT).resolve()
    path = Path(weights_path)
    resolved = path.resolve() if path.is_absolute() else (root_dir / path).resolve()
    production_path = (root_dir / PRODUCTION_REVERSE_WEIGHTS).resolve()
    if role == "legacy":
        if resolved != production_path:
            raise ValueError(f"Legacy arm must use the fixed production reverse weights path {production_path}")
        expected_sha = PRODUCTION_REVERSE_SHA
        if sha256_value is not None and sha256_value != expected_sha:
            raise ValueError("Legacy reverse SHA must equal the production REVERSE_SHA constant")
        if resolved.is_file() and _sha256_file(resolved) != expected_sha:
            raise ValueError("Production reverse weights file does not match published REVERSE_SHA")
        return {
            "role": "legacy",
            "path": PRODUCTION_REVERSE_WEIGHTS,
            "sha256": expected_sha,
            "production_release": True,
            "production_default_untouched": True,
        }
    weights_dir = (root_dir / "weights").resolve()
    try:
        inside_weights = resolved.is_relative_to(weights_dir)
    except ValueError:
        inside_weights = False
    if inside_weights or resolved == production_path:
        raise ValueError("Candidate reverse weights must stay under a results/evidence sandbox; weights/ is read-only")
    if sha256_value is None:
        if not resolved.is_file():
            raise FileNotFoundError(f"Candidate reverse weights file not found: {resolved}")
        digest = _sha256_file(resolved)
    else:
        if not isinstance(sha256_value, str) or not SHA256_RE.fullmatch(sha256_value):
            raise ValueError("Candidate reverse weights SHA must be lowercase 64-hex")
        digest = sha256_value
        if resolved.is_file() and _sha256_file(resolved) != digest:
            raise ValueError("Candidate reverse weights file content does not match declared SHA-256")
    return {
        "role": "candidate",
        "path": str(weights_path).replace("\\", "/"),
        "sha256": digest,
        "production_release": False,
        "production_default_untouched": True,
        "production_reverse_sha256": PRODUCTION_REVERSE_SHA,
    }


def production_reverse_record(*, root: Path | None = None) -> dict[str, Any]:
    return reverse_sandbox_record(PRODUCTION_REVERSE_WEIGHTS, role="legacy", root=root)


def _validate_reverse_rows(rows: object) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Reverse arm rows must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"reverse_rows[{index}]")
        if "split" in row and row.get("split") is not None:
            if row["split"] not in {"val", "dev"}:
                raise ValueError(
                    f"reverse_rows[{index}].split {row['split']!r} refused; reverse policy evaluation is dev-only "
                    "(val/dev rows only, never test/holdout)"
                )
        expected = row.get("expected_label")
        if expected not in CLASSES:
            raise ValueError(f"reverse_rows[{index}].expected_label must be one of {CLASSES}")
        primary = row.get("primary_label")
        if primary not in DECISION_LABELS:
            raise ValueError(f"reverse_rows[{index}].primary_label must be one of {DECISION_LABELS}")
        p_wearing = _number(row.get("primary_p_wearing"), f"reverse_rows[{index}].primary_p_wearing", minimum=0.0, maximum=1.0)
        scores_raw = row.get("reverse_scores", [])
        if not isinstance(scores_raw, (list, tuple)) or len(scores_raw) > 2:
            raise ValueError(f"reverse_rows[{index}].reverse_scores must have 0..2 scores")
        scores = [_number(score, f"reverse_rows[{index}].reverse_scores", minimum=0.0, maximum=1.0) for score in scores_raw]
        entry = dict(row)
        entry["_scores"] = scores
        entry["_p_wearing"] = p_wearing
        normalized.append(entry)
    return normalized


def evaluate_reverse_rows(
    rows: object, arm: str, *, policy: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Apply one reverse arm to precomputed per-row probabilities (CPU-only, never promotes)."""
    if arm not in E10_ARMS:
        raise ValueError(f"arm must be one of {E10_ARMS}")
    normalized_rows = _validate_reverse_rows(rows)
    if arm == "reverse_off":
        if policy is not None:
            raise ValueError("reverse_off arm does not accept a reverse policy")
        normalized_policy: dict[str, Any] | None = None
    else:
        candidate_policy = None if policy is None else validate_reverse_policy(policy)
        if arm == "reverse_on_legacy":
            if candidate_policy is not None and _policy_core(candidate_policy) != _policy_core(LEGACY_REVERSE_POLICY):
                raise ValueError("reverse_on_legacy must use the fixed legacy policy; use reverse_on_candidate to vary policy")
            normalized_policy = validate_reverse_policy(LEGACY_REVERSE_POLICY)
        else:
            if candidate_policy is None:
                raise ValueError("reverse_on_candidate requires an explicit candidate policy")
            normalized_policy = candidate_policy

    matrix = {expected: {predicted: 0 for predicted in DECISION_LABELS} for expected in CLASSES}
    reasons: Counter[str] = Counter()
    changed_rows: list[dict[str, Any]] = []
    veto_tp_loss = 0
    not_wearing_fp_fixed = 0
    veto_evidence_rows = 0
    veto_applied_rows = 0
    protected_wearing_rows = 0
    unknown_veto_rows = 0
    primary_correct = 0
    for row in normalized_rows:
        expected = cast(str, row["expected_label"])
        primary = cast(str, row["primary_label"])
        p_wearing = cast(float, row["_p_wearing"])
        scores = cast(list[float], row["_scores"])
        result = primary
        evidence = False
        applied = False
        protected = False
        reason = "primary"
        if primary == expected:
            primary_correct += 1
        if normalized_policy is not None and primary != "not_wearing":
            low, high = normalized_policy["score_range"]
            if normalized_policy["score_mode"] == "dual":
                evidence = len(scores) == 2 and all(low <= score <= high for score in scores)
            else:
                evidence = len(scores) >= 1 and low <= scores[0] <= high
            if evidence:
                if primary == "wearing" and p_wearing >= normalized_policy["protective_wearing_guard"]:
                    protected = True
                    reason = "protected_wearing_guard"
                else:
                    result = "not_wearing"
                    applied = True
                    reason = "ordinary_eyewear_veto"
        if primary == "not_wearing" and result != "not_wearing":
            raise RuntimeError("Reverse policy promoted a not_wearing verdict; forbidden invariant broken")
        if evidence:
            veto_evidence_rows += 1
            changed_rows.append({
                "key": row.get("key"),
                "subtype": row.get("subtype"),
                "expected_label": expected,
                "primary_label": primary,
                "primary_p_wearing": p_wearing,
                "reverse_scores": scores,
                "result_label": result,
                "veto_evidence": True,
                "veto_applied": applied,
                "protected_wearing_guard": protected,
                "reason": reason,
            })
        if applied:
            veto_applied_rows += 1
            if expected == "wearing" and primary == "wearing":
                veto_tp_loss += 1
            if expected == "not_wearing" and primary == "wearing":
                not_wearing_fp_fixed += 1
            if primary == "unknown":
                unknown_veto_rows += 1
        if protected:
            protected_wearing_rows += 1
        matrix[expected][result] += 1
        reasons[reason] += 1
    total = len(normalized_rows)
    correct = sum(1 for row in normalized_rows if _row_result_label(row, normalized_policy) == row["expected_label"])
    expected_wearing = sum(matrix["wearing"].values())
    expected_not = sum(matrix["not_wearing"].values())
    tp = matrix["wearing"]["wearing"]
    fp = matrix["not_wearing"]["wearing"]
    fn = expected_wearing - tp
    decided = sum(
        1 for row in normalized_rows if _row_result_label(row, normalized_policy) != "unknown"
    )
    predicted_wearing = tp + fp
    precision = tp / predicted_wearing if predicted_wearing else 0.0
    recall = tp / expected_wearing if expected_wearing else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "schema_version": "r5_e10_reverse_arm_v1",
        "arm": arm,
        "policy": normalized_policy,
        "split_policy": "dev_only",
        "total": total,
        "correct": correct,
        "errors": total - correct,
        "primary_correct": primary_correct,
        "net_correct_vs_primary": correct - primary_correct,
        "decided": decided,
        "coverage_rate": round(decided / total, 6) if total else 0.0,
        "expected_counts": {"wearing": expected_wearing, "not_wearing": expected_not},
        "confusion_matrix": {
            "expected_order": list(CLASSES),
            "predicted_order": list(DECISION_LABELS),
            "matrix": [[matrix[expected][predicted] for predicted in DECISION_LABELS] for expected in CLASSES],
        },
        "wearing_tp": tp,
        "wearing_fn": fn,
        "not_wearing_fp": fp,
        "wearing_recall_rate": round(recall, 6) if expected_wearing else None,
        "not_wearing_fp_rate": round(fp / expected_not, 6) if expected_not else None,
        "wearing_precision_rate": round(precision, 6) if predicted_wearing else None,
        "wearing_f1": round(f1, 6) if (predicted_wearing and expected_wearing) else None,
        "veto_evidence_rows": veto_evidence_rows,
        "veto_applied_rows": veto_applied_rows,
        "wearing_tp_loss": veto_tp_loss,
        "not_wearing_fp_fixed": not_wearing_fp_fixed,
        "unknown_veto_rows": unknown_veto_rows,
        "protected_wearing_rows": protected_wearing_rows,
        "reasons": dict(sorted(reasons.items())),
        "changed_or_evidenced_rows": changed_rows,
        "never_promotes": True,
    }


def _row_result_label(row: Mapping[str, Any], policy: Mapping[str, Any] | None) -> str:
    primary = cast(str, row["primary_label"])
    if policy is None or primary == "not_wearing":
        return primary
    scores = cast(list[float], row["_scores"])
    low, high = policy["score_range"]
    if policy["score_mode"] == "dual":
        evidence = len(scores) == 2 and all(low <= score <= high for score in scores)
    else:
        evidence = len(scores) >= 1 and low <= scores[0] <= high
    if not evidence:
        return primary
    if primary == "wearing" and cast(float, row["_p_wearing"]) >= policy["protective_wearing_guard"]:
        return primary
    return "not_wearing"


def evaluate_three_arms(
    rows: object, *, candidate_policy: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    if candidate_policy is None:
        raise ValueError("evaluate_three_arms requires an explicit candidate_policy")
    off = evaluate_reverse_rows(rows, "reverse_off")
    legacy = evaluate_reverse_rows(rows, "reverse_on_legacy")
    candidate = evaluate_reverse_rows(rows, "reverse_on_candidate", policy=candidate_policy)
    checks = {
        "candidate_tp_loss_le_legacy": candidate["wearing_tp_loss"] <= legacy["wearing_tp_loss"],
        "candidate_not_wearing_fp_le_legacy": candidate["not_wearing_fp"] <= legacy["not_wearing_fp"],
        "candidate_not_wearing_fp_lt_off": candidate["not_wearing_fp"] < off["not_wearing_fp"],
        "candidate_correct_ge_legacy": candidate["correct"] >= legacy["correct"],
        "candidate_correct_ge_off": candidate["correct"] >= off["correct"],
        "candidate_net_benefit_vs_off": (
            candidate["correct"] > off["correct"] or candidate["not_wearing_fp"] < off["not_wearing_fp"]
        ),
        "candidate_never_promotes": candidate["never_promotes"] is True,
    }
    return {
        "schema_version": "r5_e10_three_arm_v1",
        "split_policy": "dev_only",
        "production_reverse_weights_read_only": True,
        "production_reverse_sha256": PRODUCTION_REVERSE_SHA,
        "arms": {"reverse_off": off, "reverse_on_legacy": legacy, "reverse_on_candidate": candidate},
        "candidate_policy": validate_reverse_policy(candidate_policy),
        "legacy_policy": validate_reverse_policy(LEGACY_REVERSE_POLICY),
        "development_gate": {"checks": checks, "passes_dev_gate": all(checks.values())},
    }


def assert_reverse_dev_gate(report: Mapping[str, Any]) -> None:
    gate = report.get("development_gate")
    if not isinstance(gate, Mapping) or cast(Mapping[str, Any], gate).get("passes_dev_gate") is not True:
        checks = cast(Mapping[str, Any], gate).get("checks") if isinstance(gate, Mapping) else None
        failed = sorted(key for key, value in (checks or {}).items() if value is not True)
        raise ValueError(f"Candidate reverse arm failed dev gate; failed checks: {failed or ['unknown']}")


# ----------------------------- E11 validity gate pass-through audit -----------------------------


def audit_train_pass_through(
    rows: object,
    *,
    max_rejected_rate: float = 0.02,
    min_domain_coverage: float = 0.90,
    current_head_m3b_reference_rate: float = 0.03365,
) -> dict[str, Any]:
    """Audit validity-gate false rejects on train-only real humans with per-domain floors."""
    max_rate = _number(max_rejected_rate, "max_rejected_rate", minimum=0.0, maximum=1.0)
    min_coverage = _number(min_domain_coverage, "min_domain_coverage", minimum=0.0, maximum=1.0)
    reference_rate = _number(current_head_m3b_reference_rate, "current_head_m3b_reference_rate", minimum=0.0, maximum=1.0)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Pass-through audit rows must be a non-empty list")
    reasons: Counter[str] = Counter()
    domain_stats: dict[str, dict[str, int]] = {}
    rejected_total = 0
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"pass_through_rows[{index}]")
        split_value = row.get("split", "train")
        if split_value != "train":
            raise ValueError(
                f"pass_through_rows[{index}].split {split_value!r} refused; train pass-through audit accepts train rows only"
            )
        if row.get("is_real") is not True:
            raise ValueError(f"pass_through_rows[{index}] must be a real-human row (is_real=true); non-real rows are separate")
        domain_value = row.get("domain") or row.get("subtype") or "unspecified"
        domain = _nonempty_str(domain_value, f"pass_through_rows[{index}].domain")
        if "reason" in row:
            reason_value = row.get("reason")
            if reason_value is not None and not isinstance(reason_value, str):
                raise ValueError(f"pass_through_rows[{index}].reason must be a string or null")
            reason: str | None = reason_value.strip() if isinstance(reason_value, str) and reason_value.strip() else None
        elif "features" in row:
            from src.inference.goggles_validity import assess_features

            features = _mapping(row.get("features"), f"pass_through_rows[{index}].features")
            reason = assess_features(cast(Any, features), retried=bool(row.get("retried", False)))
        else:
            raise ValueError(f"pass_through_rows[{index}] must provide precomputed reason or features")
        if reason is not None and reason in VERDICT_LABELS:
            raise ValueError(f"pass_through_rows[{index}] reason {reason!r} must never be a wearing/not_wearing verdict")
        stats = domain_stats.setdefault(domain, {"total": 0, "rejected": 0})
        stats["total"] += 1
        if reason is not None:
            rejected_total += 1
            stats["rejected"] += 1
            reasons[reason] += 1
    total = len(rows)
    rejection_rate = rejected_total / total
    passes_rejection_guard = rejection_rate <= max_rate + 1e-12
    per_domain: dict[str, dict[str, Any]] = {}
    passes_domain_guard = True
    for domain in sorted(domain_stats):
        stats = domain_stats[domain]
        coverage = (stats["total"] - stats["rejected"]) / stats["total"]
        domain_passes = coverage >= min_coverage - 1e-12
        passes_domain_guard = passes_domain_guard and domain_passes
        per_domain[domain] = {
            "total": stats["total"],
            "rejected": stats["rejected"],
            "coverage_rate": round(coverage, 6),
            "passes_domain_floor": domain_passes,
        }
    return {
        "schema_version": "r5_e11_pass_through_audit_v1",
        "split": "train_only",
        "total": total,
        "rejected": rejected_total,
        "rejection_rate": round(rejection_rate, 6),
        "max_rejected_rate": max_rate,
        "passes_rejection_guard": passes_rejection_guard,
        "min_domain_coverage": min_coverage,
        "passes_domain_guard": passes_domain_guard,
        "passes_guard": passes_rejection_guard and passes_domain_guard,
        "reasons": dict(sorted(reasons.items())),
        "per_domain": per_domain,
        "current_head_m3b_reference_rate": reference_rate,
        "non_real_verdicts": 0,
        "train_only_enforced": True,
        "thresholds_unchanged": True,
    }


def assert_pass_through_guard(report: Mapping[str, Any]) -> None:
    if report.get("passes_guard") is not True:
        raise ValueError(
            "Validity gate train pass-through audit failed: "
            f"rejection_rate={report.get('rejection_rate')} max={report.get('max_rejected_rate')}, "
            f"passes_domain_guard={report.get('passes_domain_guard')}"
        )


def validate_non_real_rejection_outputs(rows: object) -> dict[str, Any]:
    """Assert every non-real row is unable_to_determine with face_box=None and 0 verdicts."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Non-real output rows must be a non-empty list")
    for index, raw in enumerate(rows):
        row = _mapping(raw, f"non_real_rows[{index}]")
        if row.get("is_real") is not False:
            raise ValueError(f"non_real_rows[{index}] must have is_real=false (keep non-real separate from real humans)")
        label = row.get("predicted_label", row.get("label"))
        if label in VERDICT_LABELS:
            raise ValueError(f"non_real_rows[{index}] produced forbidden verdict {label!r}; non-real must be unable only")
        if label not in UNKNOWN_LABELS:
            raise ValueError(f"non_real_rows[{index}] label {label!r} must be unable_to_determine/unknown")
        if row.get("face_box") is not None:
            raise ValueError(f"non_real_rows[{index}] face_box must be None for non-real rejection")
    total = len(rows)
    return {
        "schema_version": "r5_e11_non_real_verdict_check_v1",
        "total": total,
        "unable": total,
        "verdicts": 0,
        "rejection_rate": 1.0,
        "face_box_none": True,
        "non_real_verdicts": 0,
        "passes": True,
    }


# ----------------------------- E12 multi-seed candidate summary / selection -----------------------------

E12_SEEDS = (42, 123, 777)
E12_TARGETS: dict[str, float] = {
    "end_to_end_accuracy_min": 0.90,
    "wearing_recall_min": 0.90,
    "not_wearing_fp_max": 0.05,
    "real_human_coverage_min": 0.95,
    "non_real_rejection_min": 0.95,
    "non_real_verdicts_max": 0,
}
E12_WORST_SEED_GUARD: dict[str, float] = {
    "end_to_end_accuracy_min": 0.88,
    "not_wearing_fp_max": 8 / 89,
}


def _normalize_metrics(metrics: object) -> dict[str, Any]:
    values = _mapping(metrics, "run metrics")
    required_counts = (
        "correct",
        "total",
        "wearing_tp",
        "wearing_fn",
        "not_wearing_fp",
        "not_wearing_total",
        "decided",
    )
    counts: dict[str, int] = {}
    for key in required_counts:
        counts[key] = _integer(values.get(key), f"metrics.{key}", minimum=0)
    if counts["total"] < 1:
        raise ValueError("metrics.total must be >= 1")
    if counts["not_wearing_total"] < 1:
        raise ValueError("metrics.not_wearing_total must be >= 1")
    if counts["wearing_tp"] + counts["wearing_fn"] < 1:
        raise ValueError("metrics expected wearing denominator must be >= 1")
    if counts["wearing_tp"] + counts["wearing_fn"] > counts["total"]:
        raise ValueError("metrics expected wearing count exceeds total")
    if counts["not_wearing_total"] > counts["total"]:
        raise ValueError("metrics.not_wearing_total exceeds total")
    if counts["not_wearing_fp"] > counts["not_wearing_total"]:
        raise ValueError("metrics.not_wearing_fp exceeds not_wearing_total")
    if counts["correct"] > counts["total"] or counts["correct"] > counts["decided"]:
        raise ValueError("metrics.correct must be <= total and <= decided")
    if counts["decided"] > counts["total"]:
        raise ValueError("metrics.decided must be <= total")
    predicted_wearing = counts["wearing_tp"] + counts["not_wearing_fp"]
    if predicted_wearing > counts["total"]:
        raise ValueError("metrics predicted wearing count exceeds total")
    wearing_total = counts["wearing_tp"] + counts["wearing_fn"]
    precision = counts["wearing_tp"] / predicted_wearing if predicted_wearing else 0.0
    recall = counts["wearing_tp"] / wearing_total
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    normalized: dict[str, Any] = {**counts}
    non_real_keys = ("non_real_rejected", "non_real_total", "non_real_verdicts")
    present = [key for key in non_real_keys if key in values]
    if present:
        if len(present) != len(non_real_keys):
            raise ValueError("Provide all of non_real_rejected/non_real_total/non_real_verdicts or none")
        non_real_total = _integer(values.get("non_real_total"), "metrics.non_real_total", minimum=1)
        non_real_rejected = _integer(values.get("non_real_rejected"), "metrics.non_real_rejected", minimum=0)
        non_real_verdicts = _integer(values.get("non_real_verdicts"), "metrics.non_real_verdicts", minimum=0)
        if non_real_rejected > non_real_total:
            raise ValueError("metrics.non_real_rejected exceeds non_real_total")
        if non_real_verdicts > non_real_total - non_real_rejected:
            raise ValueError("metrics.non_real_verdicts exceeds non-rejected non-real rows")
        normalized.update({
            "non_real_total": non_real_total,
            "non_real_rejected": non_real_rejected,
            "non_real_verdicts": non_real_verdicts,
        })
    normalized["non_real_present"] = bool(present)
    rates = {
        "end_to_end_rate": counts["correct"] / counts["total"],
        "wearing_recall_rate": recall,
        "not_wearing_fp_rate": counts["not_wearing_fp"] / counts["not_wearing_total"],
        "coverage_rate": counts["decided"] / counts["total"],
        "wearing_precision_rate": precision,
        "wearing_f1": f1,
    }
    if present:
        rates["non_real_rejection_rate"] = normalized["non_real_rejected"] / normalized["non_real_total"]
        rates["non_real_verdict_rate"] = normalized["non_real_verdicts"] / normalized["non_real_total"]
    normalized["rates"] = {key: round(value, 6) for key, value in rates.items()}
    normalized["_rates_raw"] = rates
    return normalized


def summarize_candidate_runs(
    runs: object,
    *,
    preregistered_seeds: Sequence[int] | None = None,
    targets: Mapping[str, Any] | None = None,
    worst_seed_guard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize per-seed dev runs and evaluate preregistered mean/worst-seed gates."""
    seeds = tuple(E12_SEEDS if preregistered_seeds is None else preregistered_seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("preregistered_seeds must be unique non-negative integers")
    target_values = {**E12_TARGETS, **(dict(targets) if targets else {})}
    unknown_targets = set(target_values) - set(E12_TARGETS)
    if unknown_targets:
        raise ValueError(f"Unknown E12 target keys: {sorted(unknown_targets)}")
    guard_values = {**E12_WORST_SEED_GUARD, **(dict(worst_seed_guard) if worst_seed_guard else {})}
    unknown_guard = set(guard_values) - set(E12_WORST_SEED_GUARD)
    if unknown_guard:
        raise ValueError(f"Unknown worst-seed guard keys: {sorted(unknown_guard)}")
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be a non-empty list")
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    seen_experiments: set[str] = set()
    for index, raw in enumerate(runs):
        run = _mapping(raw, f"runs[{index}]")
        model_id = run.get("model_id", run.get("candidate_id"))
        model = _nonempty_str(model_id, f"runs[{index}].model_id")
        experiment_name = validate_experiment_name(run.get("experiment_name"))
        validate_seed_suffix(experiment_name, run.get("seed"))
        seed = _integer(run.get("seed"), f"runs[{index}].seed", minimum=0)
        if experiment_name in seen_experiments:
            raise ValueError(f"Duplicate run experiment_name: {experiment_name}")
        seen_experiments.add(experiment_name)
        if seed not in seeds:
            raise ValueError(f"Run seed {seed} is not in preregistered seeds {list(seeds)}")
        if "split" in run and run.get("split") is not None:
            validate_split_boundary(run["split"], usage="val_or_dev")
        if model not in grouped:
            grouped[model] = {}
        if seed in grouped[model]:
            raise ValueError(f"Duplicate seed {seed} for model {model}")
        grouped[model][seed] = {
            "experiment_name": experiment_name,
            "seed": seed,
            "split": run.get("split"),
            "metrics": _normalize_metrics(run.get("metrics")),
        }
    summary_fields = (
        "correct",
        "end_to_end_rate",
        "wearing_recall_rate",
        "not_wearing_fp",
        "not_wearing_fp_rate",
        "coverage_rate",
        "wearing_precision_rate",
        "wearing_f1",
    )
    candidates: list[dict[str, Any]] = []
    for model in sorted(grouped):
        by_seed = grouped[model]
        missing = sorted(set(seeds) - set(by_seed))
        extra = sorted(set(by_seed) - set(seeds))
        if missing or extra:
            raise ValueError(f"Model {model} seed set mismatch: missing={missing}, extra={extra}")
        per_seed: dict[str, Any] = {}
        series: dict[str, list[float]] = {field: [] for field in summary_fields}
        raw_rates_by_seed: dict[int, dict[str, float]] = {}
        non_real_rates: list[float] = []
        non_real_verdicts: list[int] = []
        non_real_all_present = True
        for seed in seeds:
            item = by_seed[seed]
            metrics = item["metrics"]
            raw_rates = cast(dict[str, float], metrics["_rates_raw"])
            raw_rates_by_seed[seed] = raw_rates
            per_seed[str(seed)] = {
                "experiment_name": item["experiment_name"],
                "seed": seed,
                "split": item["split"],
                "metrics": {
                    key: value for key, value in metrics.items()
                    if key not in {"_rates_raw"}
                },
            }
            for field in summary_fields:
                if field in raw_rates:
                    series[field].append(float(raw_rates[field]))
                else:
                    series[field].append(float(metrics[field]))
            if metrics["non_real_present"]:
                non_real_rates.append(float(raw_rates["non_real_rejection_rate"]))
                non_real_verdicts.append(int(metrics["non_real_verdicts"]))
            else:
                non_real_all_present = False
        mean: dict[str, float] = {}
        sample_std: dict[str, float] = {}
        minimum: dict[str, float] = {}
        maximum: dict[str, float] = {}
        for field in summary_fields:
            values = series[field]
            mean[field] = round(statistics.mean(values), 6)
            sample_std[field] = round(statistics.stdev(values), 6) if len(values) > 1 else 0.0
            minimum[field] = round(min(values), 6)
            maximum[field] = round(max(values), 6)
        worst_e2e_seed = min(seeds, key=lambda seed: (raw_rates_by_seed[seed]["end_to_end_rate"], seed))
        worst_fp_seed = max(
            seeds,
            key=lambda seed: (raw_rates_by_seed[seed]["not_wearing_fp_rate"], -seed),
        )
        worst_seed = {
            "min_end_to_end_seed": worst_e2e_seed,
            "min_end_to_end_rate": minimum["end_to_end_rate"],
            "max_not_wearing_fp_seed": worst_fp_seed,
            "max_not_wearing_fp": int(maximum["not_wearing_fp"]),
            "max_not_wearing_fp_rate": maximum["not_wearing_fp_rate"],
        }
        checks: dict[str, bool | None] = {
            "end_to_end_accuracy_min": mean["end_to_end_rate"] >= float(target_values["end_to_end_accuracy_min"]) - 1e-9,
            "wearing_recall_min": mean["wearing_recall_rate"] >= float(target_values["wearing_recall_min"]) - 1e-9,
            "not_wearing_fp_max": mean["not_wearing_fp_rate"] <= float(target_values["not_wearing_fp_max"]) + 1e-9,
            "real_human_coverage_min": mean["coverage_rate"] >= float(target_values["real_human_coverage_min"]) - 1e-9,
            "non_real_rejection_min": (
                statistics.mean(non_real_rates) >= float(target_values["non_real_rejection_min"]) - 1e-9
                if non_real_all_present else None
            ),
            "non_real_verdicts_max": (
                max(non_real_verdicts) <= int(target_values["non_real_verdicts_max"])
                if non_real_all_present else None
            ),
        }
        missing_target_metrics = [key for key, value in checks.items() if value is None]
        passes_mean_targets = all(value is True for value in checks.values())
        guard_checks = {
            "end_to_end_min": worst_seed["min_end_to_end_rate"] >= float(guard_values["end_to_end_accuracy_min"]) - 1e-9,
            "not_wearing_fp_max": worst_seed["max_not_wearing_fp_rate"] <= float(guard_values["not_wearing_fp_max"]) + 1e-9,
        }
        passes_worst_guard = all(guard_checks.values())
        candidates.append({
            "model_id": model,
            "seeds": list(seeds),
            "per_seed": per_seed,
            "mean": mean,
            "sample_std": sample_std,
            "min": minimum,
            "max": maximum,
            "worst_seed": worst_seed,
            "non_real_metrics_present": non_real_all_present,
            "mean_target_checks": checks,
            "missing_target_metrics": missing_target_metrics,
            "passes_mean_targets": passes_mean_targets,
            "worst_seed_guard_checks": guard_checks,
            "passes_worst_seed_guard": passes_worst_guard,
            "eligible": passes_mean_targets and passes_worst_guard,
        })
    return {
        "schema_version": "r5_e12_candidate_summary_v1",
        "preregistered_seeds": list(seeds),
        "split_policy": "development_val_dev_only; sealed acceptance set untouched",
        "targets": target_values,
        "worst_seed_guard": guard_values,
        "selection_rule": (
            "development mean end-to-end correct desc, worst-seed end-to-end desc, mean not_wearing FP asc, "
            "mean wearing F1 desc, end-to-end sample std asc, model_id asc; sealed set never used for seed selection"
        ),
        "candidates": candidates,
    }


def select_final_candidate(summary: Mapping[str, Any]) -> dict[str, Any]:
    candidates = summary.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("summary must contain a non-empty candidates list")
    eligible = [cast(Mapping[str, Any], candidate) for candidate in candidates if cast(Mapping[str, Any], candidate).get("eligible") is True]
    if not eligible:
        return {
            "schema_version": "r5_e12_selection_v1",
            "selected_model_id": None,
            "selected": None,
            "eligible_model_ids": [],
            "reason": "No candidate passed preregistered mean targets and worst-seed guard; do not consume sealed set",
            "sealed_set_untouched": True,
        }
    def sort_key(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        mean = cast(Mapping[str, Any], candidate["mean"])
        worst = cast(Mapping[str, Any], candidate["worst_seed"])
        sample_std = cast(Mapping[str, Any], candidate["sample_std"])
        return (
            -float(mean["correct"]),
            -float(worst["min_end_to_end_rate"]),
            float(mean["not_wearing_fp_rate"]),
            -float(mean["wearing_f1"]),
            float(sample_std["end_to_end_rate"]),
            str(candidate["model_id"]),
        )
    ordered = sorted(eligible, key=sort_key)
    selected = ordered[0]
    return {
        "schema_version": "r5_e12_selection_v1",
        "selected_model_id": selected["model_id"],
        "selected": selected,
        "eligible_model_ids": [candidate["model_id"] for candidate in ordered],
        "reason": "Selected single candidate by preregistered development mean/worst/FP/F1/std/name rule; sealed set untouched",
        "sealed_set_untouched": True,
    }


# ----------------------------- CLI sketch -----------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    e09 = sub.add_parser("e09-select", help="Deterministic group-OOF subtype oversampling selection")
    e09.add_argument("--rows", required=True)
    e09.add_argument("--predictions", required=True)
    e09.add_argument("--config")

    e10 = sub.add_parser("e10-evaluate", help="CPU three-arm reverse policy evaluation on dev rows")
    e10.add_argument("--rows", required=True)
    e10.add_argument("--candidate-policy", required=True)

    e11 = sub.add_parser("e11-audit", help="Train pass-through audit")
    e11.add_argument("--rows", required=True)

    e12 = sub.add_parser("e12-summarize", help="Summarize preregistered multi-seed candidate runs")
    e12.add_argument("--runs", required=True)
    e12.add_argument("--seeds", help="Comma-separated preregistered seeds (default 42,123,777)")

    args = parser.parse_args(argv)
    try:
        if args.command == "e09-select":
            config = _read_json(args.config) if args.config else None
            result = select_group_oof_oversample(_read_json(args.rows), _read_json(args.predictions), config=config)
        elif args.command == "e10-evaluate":
            result = evaluate_three_arms(_read_json(args.rows), candidate_policy=_read_json(args.candidate_policy))
        elif args.command == "e11-audit":
            result = audit_train_pass_through(_read_json(args.rows))
        else:
            seeds = tuple(int(part) for part in args.seeds.split(",")) if args.seeds else None
            result = summarize_candidate_runs(_read_json(args.runs), preregistered_seeds=seeds)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
