"""Round5 R5-05/06 candidate conversion preparation (draft only).

Read R5-04 shard candidate manifests (JSON or JSONL), normalize and validate
metadata, run cross-shard/reference SHA-256 and dHash dedup, and propose a
group-isolated split draft.  This module never trains, never runs inference,
never writes formal/frozen datasets, and never opens old reference image paths:
reference manifests are read as metadata only.

Typical CLI use (default is a no-write dry-run):

    python -m scripts.r5_candidate_convert --write

Outputs are written only to an explicit evidence/draft directory under
.cache/dataset_work/ or results/; the module refuses to write into R5-04
candidates, any dataset/ path (old or new layout), weights, or .archive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from scripts import ds_training_io as ds_io

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CANDIDATES_ROOT = ".cache/dataset_work/collection/R5_04_candidates"
DEFAULT_OUTPUT_DIR = ".cache/dataset_work/conversion/r5_05_06_data_prep"
DEFAULT_REFERENCE_MANIFESTS: tuple[dict[str, Any], ...] = (
    {
        "name": "course1000_v1_20261219",
        "path": "dataset/goggles/manifest.csv",
        "expected_records": 1000,
    },
    {
        "name": "challenge200_m2_20261219",
        "path": "dataset/challenge/manifest.csv",
        "expected_records": 201,
    },
)

ALLOWED_LABELS = ("wearing", "not_wearing", "unable_to_determine")
SPLITS = ("train", "dev", "val", "sealed_test")
DEFAULT_RATIOS: dict[str, float] = {
    "train": 0.48,
    "dev": 0.10,
    "val": 0.12,
    "sealed_test": 0.30,
}
DEFAULT_DHASH_THRESHOLD = 6
DEFAULT_SEED = 42

EXPECTED_SHARD_FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("A", "core", "shardA core real candidates (transparent goggles / side shield / angles)"),
    ("A2", "helper", "shardA2 side-shield helper"),
    ("A3", "helper", "shardA3 angles helper"),
    ("A4", "helper", "shardA4 transparent-goggles extra helper"),
    ("B", "core", "shardB core real candidates (mask / related strata)"),
    ("B2", "helper", "shardB2 forehead / face-shield helper"),
    ("B3", "helper", "shardB3 ordinary glasses helper"),
    ("C", "core", "shardC non-real-person track"),
    ("D", "core", "shardD supplement core (ordinary glasses / sunglasses / mask)"),
    ("D1", "helper", "shardD1 sunglasses / mask helper"),
    ("E", "core", "shardE non-human supplement"),
    ("E1", "helper", "shardE1 non-human art helper"),
)
CORE_FAMILIES = tuple(code for code, role, _ in EXPECTED_SHARD_FAMILIES if role == "core")
HELPER_FAMILIES = tuple(code for code, role, _ in EXPECTED_SHARD_FAMILIES if role == "helper")

OUTPUT_FILENAMES = (
    "normalized_candidates.jsonl",
    "merge_summary.json",
    "duplicate_report.json",
    "schema_errors.json",
    "errors.json",
    "split_proposal_draft.json",
    "dry_run_report.json",
    "candidate_readiness_report.md",
    "progress.json",
)

BJT = timezone(timedelta(hours=8))
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{16}$")
_HTTP_RE = re.compile(r"^https?://", re.IGNORECASE)
_MISSING = object()

CPU_ONLY_REASON = (
    "本任务是候选清单的只读元数据适配、schema/许可证据校验、SHA-256/dHash 去重、"
    "分组划分草案与临时目录单元测试；不加载模型、不解码/推理 GPU、不训练、不评估封存集，"
    "仅需 CPU 轻量读写，且任务明确禁止训练/GPU/新推理/封存集评估。"
)


def beijing_now() -> str:
    return datetime.now(BJT).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-r5convert")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    lines = [
        json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for row in rows
    ]
    _atomic_write_text(path, "".join(line + "\n" for line in lines))


def _resolve_input_path(value: str | Path, base: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _display_path(path: Path | None, base: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _is_nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def _coerce_display(value: Any) -> Any:
    """Make an error value safe/compact for JSON reporting."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str) and len(value) > 300:
            return value[:300] + f"...<truncated {len(value)} chars>"
        return value
    try:
        rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        rendered = repr(value)
    return rendered[:300]


def _pick_text(
    record: Mapping[str, Any],
    keys: Sequence[str],
    *,
    allow_empty: bool = False,
) -> tuple[str | None, str | None, str]:
    """Return (value, source_key, status) where status is ok/missing/invalid."""
    invalid_key: str | None = None
    for key in keys:
        if key not in record:
            continue
        value = record.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            stripped = value.strip()
            if stripped or allow_empty:
                return stripped, key, "ok"
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value), key, "ok"
        return None, key, "invalid"
    if invalid_key is not None:
        return None, invalid_key, "invalid"
    return None, None, "missing"


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _candidate_paths(
    raw_entries: Sequence[tuple[str, str]],
    shard_dir: Path,
    base: Path,
) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    for raw, kind in raw_entries:
        text = str(raw).strip().replace("\\", "/")
        if not text:
            continue
        candidate = Path(text)
        if candidate.is_absolute():
            options = [candidate]
        elif kind == "shard_relative":
            options = [shard_dir / text]
        else:
            options = [base / text, shard_dir / text]
        for option in options:
            key = str(option)
            if key not in seen:
                seen.add(key)
                paths.append(option)
    return paths


def _resolve_path_field(
    record: Mapping[str, Any],
    direct_keys: Sequence[str],
    hint_keys: Sequence[str],
    shard_dir: Path,
    base: Path,
) -> dict[str, Any]:
    raw, raw_key, raw_status = _pick_text(record, direct_keys, allow_empty=False)
    hints: list[str] = []
    for key in hint_keys:
        if key in record:
            hint_value, _, hint_status = _pick_text(record, (key,), allow_empty=False)
            if hint_status == "ok" and hint_value:
                hints.append(hint_value)
    entries: list[tuple[str, str]] = []
    if raw:
        entries.append((raw, "direct"))
    for hint in hints:
        entries.append((hint, "shard_relative"))
    paths = _candidate_paths(entries, shard_dir, base)
    found = next((path for path in paths if path.is_file()), None)
    if found is not None:
        display = _display_path(found, base)
    elif raw:
        display = raw.replace("\\", "/")
    elif hints:
        display = hints[0].replace("\\", "/")
    else:
        display = None
    return {
        "raw": raw,
        "raw_key": raw_key,
        "raw_status": raw_status,
        "hints": hints,
        "paths": paths,
        "found": found,
        "display": display,
        "exists": bool(found is not None and found.is_file()),
    }


def _parse_bool(value: Any) -> tuple[bool | None, bool]:
    if isinstance(value, bool):
        return value, True
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "1"}:
            return True, True
        if text in {"false", "no", "0"}:
            return False, True
    return None, False


def _parse_positive_int(value: Any) -> tuple[int | None, str]:
    if value is None:
        return None, "missing"
    if isinstance(value, bool):
        return None, "invalid"
    if isinstance(value, int):
        return (value, "ok") if value > 0 else (None, "invalid")
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and value > 0:
            return int(value), "ok"
        return None, "invalid"
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None, "missing"
        if re.fullmatch(r"[0-9]+", text):
            number = int(text)
            return (number, "ok") if number > 0 else (None, "invalid")
    return None, "invalid"


def _parse_sha256(value: Any) -> tuple[str | None, str]:
    if value is None:
        return None, "missing"
    if not isinstance(value, str):
        return None, "invalid"
    text = value.strip().lower()
    if not text:
        return None, "missing"
    if _SHA256_RE.fullmatch(text):
        return text, "ok"
    return None, "invalid"


def _dhash_string_possibilities(text: str, *, prefer_hex: bool = False) -> set[int]:
    cleaned = text.strip().lower()
    if not cleaned:
        return set()
    possibilities: set[int] = set()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
        if re.fullmatch(r"[0-9a-f]+", cleaned):
            try:
                possibilities.add(int(cleaned, 16))
            except ValueError:
                pass
        return {value for value in possibilities if 0 <= value < (1 << 64)}
    if cleaned.isdigit():
        # Decimal strings (e.g. uint64 as text) are decimal; a 16-digit string
        # is ambiguous with 16 hex digits, so keep both and let other fields resolve.
        possibilities.add(int(cleaned, 10))
        if len(cleaned) == 16:
            possibilities.add(int(cleaned, 16))
    elif re.fullmatch(r"[0-9a-f]{16}", cleaned):
        possibilities.add(int(cleaned, 16))
    elif re.fullmatch(r"[0-9a-f]+", cleaned) and len(cleaned) <= 16 and (prefer_hex or re.search(r"[a-f]", cleaned)):
        possibilities.add(int(cleaned, 16))
    else:
        return set()
    return {value for value in possibilities if 0 <= value < (1 << 64)}


def _normalize_dhash(record: Mapping[str, Any]) -> tuple[str | None, int | None, str | None]:
    """Return (hex16, uint64, error_code) for dHash64 representations."""
    constraints: list[tuple[str, set[int]]] = []
    invalid = False
    keys = (
        ("dhash_hex", "hex"),
        ("dhash64_hex", "hex"),
        ("dhash64_int", "int_string"),
        ("dhash", "int"),
        ("dhash64", "auto"),
    )
    for key, kind in keys:
        if key not in record:
            continue
        value = record.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if kind == "hex":
            if isinstance(value, str):
                cleaned = value.strip().lower()
                if cleaned.startswith("0x"):
                    cleaned = cleaned[2:]
                if re.fullmatch(r"[0-9a-f]{1,16}", cleaned):
                    number = int(cleaned, 16)
                    if 0 <= number < (1 << 64):
                        constraints.append((key, {number}))
                        continue
            invalid = True
            continue
        if kind == "int_string":
            if isinstance(value, int) and not isinstance(value, bool):
                if 0 <= value < (1 << 64):
                    constraints.append((key, {value}))
                else:
                    invalid = True
            elif isinstance(value, str) and value.strip().isdigit():
                number = int(value.strip(), 10)
                if 0 <= number < (1 << 64):
                    constraints.append((key, {number}))
                else:
                    invalid = True
            else:
                invalid = True
            continue
        if key == "dhash":
            if isinstance(value, int) and not isinstance(value, bool):
                if 0 <= value < (1 << 64):
                    constraints.append((key, {value}))
                else:
                    invalid = True
            elif isinstance(value, str):
                possibilities = _dhash_string_possibilities(value, prefer_hex=False)
                if possibilities:
                    constraints.append((key, possibilities))
                else:
                    invalid = True
            else:
                invalid = True
            continue
        # dhash64 auto
        if isinstance(value, int) and not isinstance(value, bool):
            if 0 <= value < (1 << 64):
                constraints.append((key, {value}))
            else:
                invalid = True
        elif isinstance(value, str):
            possibilities = _dhash_string_possibilities(value, prefer_hex=False)
            if not possibilities:
                invalid = True
            else:
                constraints.append((key, possibilities))
        else:
            invalid = True
    if not constraints:
        return None, None, "missing" if not invalid else "invalid"
    common = set(constraints[0][1])
    for _, possibilities in constraints[1:]:
        common &= possibilities
    if not common:
        return None, None, "invalid" if invalid else "conflict"
    if invalid and len(common) == 0:
        return None, None, "invalid"
    # If several values remain possible (only arises for bare 16-digit dhash64),
    # prefer a field that identifies the encoding; otherwise prefer decimal.
    keys_in_constraints = [key for key, _ in constraints]
    value: int
    if len(common) > 1:
        if "dhash_hex" in keys_in_constraints or "dhash64_hex" in keys_in_constraints:
            hex_values = [next(iter(p)) for k, p in constraints if k in {"dhash_hex", "dhash64_hex"} and len(p) == 1]
            value = hex_values[0] if hex_values else sorted(common)[0]
        elif "dhash" in keys_in_constraints:
            value = next(iter(dict(constraints)["dhash"]))
        else:
            raw = record.get("dhash64")
            if isinstance(raw, str) and raw.strip().isdigit() and len(raw.strip()) == 16:
                value = int(raw.strip(), 10)
            else:
                value = sorted(common)[0]
    else:
        value = next(iter(common))
    if invalid:
        # A malformed extra dHash representation must not be accepted silently.
        return None, None, "invalid"
    return f"{value:016x}", value, None


def _normalize_label(value: str | None) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    cleaned = value.strip().lower()
    if cleaned in ALLOWED_LABELS:
        return cleaned, None
    return None, value


def _classify_license(value: str | None) -> tuple[str | None, str]:
    if not value or not value.strip():
        return None, "missing"
    text = re.sub(r"\s+", " ", value.strip().lower())
    if re.search(r"\bnc\b|non[ -]?commercial", text):
        return None, "disallowed"
    if re.search(r"\bnd\b|no[ -]?deriv", text):
        return None, "disallowed"
    if "fair use" in text or "fair-use" in text:
        return None, "disallowed"
    if "gfdl" in text and not re.search(r"cc[ -]?by|cc0|public domain|\bpd\b|\bpdm\b", text):
        return None, "disallowed"
    allowed = (
        text in {"cc0", "public domain", "pd", "pdm", "no restrictions"}
        or text.startswith("public domain")
        or re.match(r"^(pd|pdm)\b", text) is not None
        or "cc0" in text
        or re.search(r"\bcc[ -]?by\b", text) is not None
        or text.startswith("no restrictions")
    )
    if not allowed:
        return None, "unrecognized"
    if "cc0" in text or text.startswith("public domain") or re.match(r"^(pd|pdm)\b", text) or text.startswith("no restrictions"):
        return "public_domain_or_cc0", "allowed"
    if "by-sa" in text or "by sa" in text or re.search(r"\bcc[ -]?by[ -]?sa\b", text):
        return "cc_by_sa", "allowed"
    if re.search(r"\bcc[ -]?by\b", text):
        return "cc_by", "allowed"
    return "other_allowed", "allowed"


_NONREAL_CATEGORY_TOKENS = (
    "non_real", "nonreal", "non_human", "nonhuman",
    "cartoon", "dolls_sculptures", "sculpture", "anthropomorphic",
    "robot_face", "mannequin", "no_face_patterns", "artwork_with_eyewear", "mask_face",
)


def _resolve_realness(
    raw: Mapping[str, Any],
    category_values: Sequence[str],
    add_error: Any,
) -> dict[str, Any]:
    signals: set[str] = set()
    explicit_conflict = False
    invalid_explicit = False
    if "realness" in raw and raw.get("realness") not in (None, ""):
        value = raw.get("realness")
        if not isinstance(value, str):
            invalid_explicit = True
            add_error("invalid_realness", "realness", "realness 必须为字符串", value=value)
        else:
            key = re.sub(r"[\s-]+", "_", value.strip().lower())
            if key in {"real_human", "real", "human", "真人"}:
                signals.add("real_human")
            elif key in {"non_real", "non_real_person", "nonreal", "non_human", "nonhuman", "非真人"} or key.startswith("non_real"):
                signals.add("non_real")
            elif key in {"undetermined", "unknown", "不确定", "无法判断"}:
                signals.add("undetermined")
            else:
                invalid_explicit = True
                add_error("invalid_realness", "realness", f"未知 realness 值: {value}", value=value)
    for key in ("is_non_real_person", "is_non_real", "non_real_person", "is_nonreal"):
        if key in raw and raw.get(key) is not None:
            parsed, ok = _parse_bool(raw.get(key))
            if ok and parsed is not None:
                signals.add("non_real" if parsed else "real_human")
            else:
                invalid_explicit = True
                add_error("invalid_realness_flag", key, f"{key} 不是布尔值", value=raw.get(key))
    if "is_real" in raw and raw.get("is_real") is not None:
        parsed, ok = _parse_bool(raw.get("is_real"))
        if ok and parsed is not None:
            signals.add("real_human" if parsed else "non_real")
        else:
            invalid_explicit = True
            add_error("invalid_realness_flag", "is_real", "is_real 不是布尔值", value=raw.get("is_real"))
    category_signals = False
    for value in category_values:
        normalized = re.sub(r"[\s-]+", "_", value.strip().lower()) if isinstance(value, str) else ""
        if any(token in normalized for token in _NONREAL_CATEGORY_TOKENS):
            signals.add("non_real")
            category_signals = True
    behavior = ""
    if "expected_behavior" in raw:
        behavior = _stringify(raw.get("expected_behavior")).strip().lower()
    if behavior in {"reject_non_real", "reject_nonreal", "reject_non_human", "reject_nonhuman"} or "reject_non_real" in behavior:
        signals.add("non_real")
    if _is_nonempty(raw.get("non_real_evidence")):
        signals.add("non_real")
    positive = signals & {"real_human", "non_real"}
    source = "explicit"
    if len(positive) > 1:
        explicit_conflict = True
        add_error(
            "conflicting_realness_signals",
            "realness",
            "记录同时出现 real_human 与 non_real 信号",
            value=sorted(signals),
        )
        realness = "conflicting"
        is_non_real: bool | None = None
        source = "conflicting"
    elif len(positive) == 1:
        realness = next(iter(positive))
        is_non_real = realness == "non_real"
    elif "undetermined" in signals:
        realness = "undetermined"
        is_non_real = None
        source = "explicit_undetermined"
        add_error("realness_undetermined", "realness", "realness 明确为 undetermined，不能进入训练/划分")
    elif not invalid_explicit and category_values:
        # Schema variant (e.g. shardB): no explicit realness flag, but a concrete
        # real-world category/subtype and no non-real signal -> normalize to
        # real_human with a non-blocking warning; non-real markers always override.
        realness = "real_human"
        is_non_real = False
        source = "inferred_absent_non_real_signal"
        add_error(
            "realness_inferred_as_real_human",
            "realness",
            "记录缺少显式 realness/is_non_real 标志；在存在具体类别且无任何非真人信号时规范化为 real_human（非阻塞警告，独立复核时需确认）",
            severity="warning",
        )
    else:
        realness = "undetermined"
        is_non_real = None
        source = "missing"
        add_error("missing_realness", "realness", "缺少可判定的 realness 标记（real_human/non_real）")
    return {
        "realness": realness,
        "track": realness if realness in {"real_human", "non_real"} else "undetermined",
        "is_non_real": is_non_real,
        "realness_signals": sorted(signals),
        "realness_conflict": explicit_conflict,
        "realness_source": source,
    }


def _extract_evidence_license(evidence: Mapping[str, Any]) -> tuple[str | None, str | None]:
    candidate: Any = evidence.get("license")
    if isinstance(candidate, Mapping):
        short_name = candidate.get("short_name") or candidate.get("license") or candidate.get("name")
        if isinstance(short_name, str) and short_name.strip():
            return short_name.strip(), "license.short_name"
    elif isinstance(candidate, str) and candidate.strip():
        return candidate.strip(), "license"
    for key in ("license_short_name", "short_name"):
        value = evidence.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), key
    return None, None


def normalize_record(
    raw: Mapping[str, Any],
    *,
    source_shard: str,
    shard_dir: Path,
    manifest_path: str | None,
    manifest_format: str | None,
    record_index: int,
    base: Path,
) -> dict[str, Any]:
    """Normalize one raw candidate record, retaining blocking schema errors."""
    errors: list[dict[str, Any]] = []

    def add_error(
        code: str,
        field: str | None = None,
        message: str = "",
        *,
        severity: str = "blocking",
        value: Any = _MISSING,
    ) -> None:
        entry: dict[str, Any] = {
            "code": code,
            "field": field,
            "message": message or code,
            "severity": severity,
        }
        if value is not _MISSING:
            entry["value"] = _coerce_display(value)
        errors.append(entry)

    # Identity: preserve original values, record shard + manifest index.
    raw_uid, uid_key, uid_status = _pick_text(raw, ("uid",), allow_empty=False)
    raw_cid, cid_key, cid_status = _pick_text(raw, ("candidate_id",), allow_empty=False)
    if uid_status == "invalid":
        add_error("invalid_uid", "uid", "uid 类型非法", value=raw.get("uid"))
    if cid_status == "invalid":
        add_error("invalid_candidate_id", "candidate_id", "candidate_id 类型非法", value=raw.get("candidate_id"))
    if raw_uid is None and raw_cid is None:
        if uid_status != "invalid" and cid_status != "invalid":
            add_error("missing_uid", "uid/candidate_id", "缺少 uid 与 candidate_id")
        uid: str | None = None
        uid_source = None
    elif raw_uid is not None:
        uid = raw_uid
        uid_source = uid_key or "uid"
    else:
        uid = raw_cid
        uid_source = "candidate_id_fallback"
    if raw_cid is None:
        candidate_id = uid
        candidate_id_source = "uid_fallback" if uid is not None else None
    else:
        candidate_id = raw_cid
        candidate_id_source = cid_key or "candidate_id"
    if raw_uid is not None and raw_cid is not None and raw_uid != raw_cid:
        add_error(
            "candidate_id_differs_from_uid",
            "candidate_id",
            "candidate_id 与 uid 不同；两者均保留并在标准化记录中区分来源",
            severity="warning",
            value={"uid": raw_uid, "candidate_id": raw_cid},
        )
    record_id = f"{source_shard}::{uid}" if uid else f"{source_shard}::row{record_index}"

    # Label. R5-04 variants may keep Chinese proposed_label plus canonical proposed_label_code.
    label_raw, label_key, label_status = _pick_text(raw, ("proposed_label", "label"), allow_empty=False)
    label_code_raw, label_code_key, label_code_status = _pick_text(raw, ("proposed_label_code", "label_code"), allow_empty=False)
    zh_label_map = {
        "佩戴": "wearing",
        "未佩戴": "not_wearing",
        "无法判断": "unable_to_determine",
        "无法确定": "unable_to_determine",
        "不确定": "unable_to_determine",
    }
    raw_label_norm: str | None = None
    raw_label_invalid: str | None = None
    if label_status == "ok" and label_raw is not None:
        candidate = label_raw.strip()
        if candidate.lower() in ALLOWED_LABELS:
            raw_label_norm = candidate.lower()
        elif candidate in zh_label_map:
            raw_label_norm = zh_label_map[candidate]
        else:
            raw_label_invalid = candidate
    code_label_norm: str | None = None
    code_label_invalid: str | None = None
    if label_code_status == "ok" and label_code_raw is not None:
        candidate = label_code_raw.strip().lower()
        if candidate in ALLOWED_LABELS:
            code_label_norm = candidate
        elif candidate in {"unable", "unable_to_determine"}:
            code_label_norm = "unable_to_determine"
        else:
            code_label_invalid = label_code_raw
    proposed_label: str | None = None
    label_source: str | None = None
    if label_status == "missing" and label_code_status == "missing":
        add_error("missing_proposed_label", "proposed_label", "缺少 proposed_label/label 与 proposed_label_code")
    elif label_status == "invalid" and label_code_status in {"missing", "ok"}:
        add_error("invalid_proposed_label", "proposed_label", "proposed_label 类型非法", value=raw.get("proposed_label"))
    elif label_code_status == "invalid" and label_status in {"missing", "ok"}:
        add_error("invalid_proposed_label", "proposed_label_code", "proposed_label_code 类型非法", value=raw.get("proposed_label_code"))
    else:
        if raw_label_invalid is not None and code_label_norm is None:
            add_error("invalid_proposed_label", "proposed_label", "proposed_label 不在规范标签集合内", value=raw_label_invalid)
        if code_label_invalid is not None and raw_label_norm is None:
            add_error("invalid_proposed_label", "proposed_label_code", "proposed_label_code 不在规范标签集合内", value=code_label_invalid)
        if raw_label_norm is not None and code_label_norm is not None and raw_label_norm != code_label_norm:
            add_error(
                "proposed_label_conflict",
                "proposed_label",
                "proposed_label（中文/规范映射）与 proposed_label_code 不一致",
                value={"proposed_label": label_raw, "proposed_label_normalized": raw_label_norm, "proposed_label_code": label_code_raw, "code_normalized": code_label_norm},
            )
            proposed_label = code_label_norm
            label_source = label_code_key
        elif code_label_norm is not None:
            proposed_label = code_label_norm
            label_source = label_code_key
        elif raw_label_norm is not None:
            proposed_label = raw_label_norm
            label_source = label_key
        elif raw_label_invalid is None and code_label_invalid is None and label_status == "ok":
            add_error("invalid_proposed_label", "proposed_label", "无法规范化为允许标签", value=label_raw)
        elif raw_label_invalid is None and code_label_invalid is None and label_code_status == "ok":
            add_error("invalid_proposed_label", "proposed_label_code", "无法规范化为允许标签", value=label_code_raw)
    expected_label_raw, _, _ = _pick_text(raw, ("expected_label",), allow_empty=False)
    expected_label = expected_label_raw.strip().lower() if isinstance(expected_label_raw, str) else expected_label_raw
    expected_behavior_raw, _, _ = _pick_text(raw, ("expected_behavior",), allow_empty=False)

    # Category / subtype (schema variants use category, candidate_category, subcategory, subsubcategory, subtype).
    category_raw, _, _ = _pick_text(raw, ("category",), allow_empty=False)
    subcategory_raw, _, _ = _pick_text(raw, ("subcategory", "candidate_subcategory"), allow_empty=False)
    subsubcategory_raw, _, _ = _pick_text(raw, ("subsubcategory", "subsub_category"), allow_empty=False)
    candidate_category_raw, _, _ = _pick_text(raw, ("candidate_category",), allow_empty=False)
    explicit_subtype_raw, _, _ = _pick_text(raw, ("subtype", "stratum"), allow_empty=False)
    category = category_raw or candidate_category_raw
    subcategory = subcategory_raw or candidate_category_raw
    subsubcategory = subsubcategory_raw
    subtype = explicit_subtype_raw or subsubcategory_raw or subcategory_raw or candidate_category_raw or category_raw
    if not any((category_raw, subcategory_raw, subsubcategory_raw, candidate_category_raw, explicit_subtype_raw)):
        add_error("missing_category_or_subtype", "category/subtype", "缺少 category/subcategory/subtype/candidate_category")
    category_values = [
        value
        for value in (category_raw, subcategory_raw, subsubcategory_raw, candidate_category_raw, explicit_subtype_raw)
        if isinstance(value, str)
    ]

    # Realness and non-real label invariant.
    realness_info = _resolve_realness(raw, category_values, add_error)
    non_real_hint = "non_real" in realness_info["realness_signals"] or realness_info["realness"] == "non_real"
    if non_real_hint:
        if proposed_label in {"wearing", "not_wearing"}:
            add_error(
                "non_real_label_must_be_unable",
                "proposed_label",
                "非真人候选不得标为 wearing/not_wearing，只能 unable_to_determine",
                value=proposed_label,
            )
        if expected_label in {"wearing", "not_wearing"}:
            add_error(
                "non_real_expected_label_must_be_unable",
                "expected_label",
                "非真人候选 expected_label 不得为 wearing/not_wearing",
                value=expected_label,
            )
        behavior_norm = _stringify(expected_behavior_raw).strip().lower().replace("-", "_")
        if behavior_norm in {
            "wearing", "not_wearing", "decide_wearing", "decide_not_wearing",
            "verdict_wearing", "verdict_not_wearing", "predict_wearing", "predict_not_wearing",
        } or re.match(r"^(decide|verdict|predict)_(wearing|not_wearing)$", behavior_norm):
            add_error(
                "non_real_expected_behavior_must_not_verdict",
                "expected_behavior",
                "非真人候选 expected_behavior 不得指示输出 wearing/not_wearing",
                value=_coerce_display(expected_behavior_raw),
            )
        if proposed_label == "unable_to_determine":
            pass

    # Group key.
    group_key_raw, _, group_status = _pick_text(raw, ("source_group_key", "group_key", "group"), allow_empty=False)
    if group_status == "missing":
        add_error("missing_source_group_key", "source_group_key", "缺少 source_group_key")
    elif group_status == "invalid":
        add_error("invalid_source_group_key", "source_group_key", "source_group_key 类型非法", value=raw.get("source_group_key"))

    # Source fields.
    source_id_raw, _, source_id_status = _pick_text(raw, ("source_id",), allow_empty=False)
    if source_id_status == "missing":
        add_error("missing_source_id", "source_id", "缺少 source_id")
    elif source_id_status == "invalid":
        add_error("invalid_source_id", "source_id", "source_id 类型非法", value=raw.get("source_id"))
    source_url_raw, _, source_url_status = _pick_text(
        raw,
        ("source_url", "source_page", "source_page_url", "page_url", "descriptionurl"),
        allow_empty=False,
    )
    if source_url_status == "missing":
        add_error("missing_source_url", "source_url", "缺少 source_url")
    elif source_url_status == "invalid" or not _HTTP_RE.match(source_url_raw or ""):
        add_error("invalid_source_url", "source_url", "source_url 缺失或不是 http(s) URL", value=source_url_raw)
    source_pageid_raw, _, _ = _pick_text(raw, ("source_pageid", "pageid"), allow_empty=False)
    source_title_raw, _, _ = _pick_text(raw, ("source_title", "title"), allow_empty=False)
    source_repository_raw, _, _ = _pick_text(raw, ("source_repository", "repository"), allow_empty=False)

    # Author / credit / license / attribution.
    author_raw, author_key, author_status = _pick_text(raw, ("author", "artist"), allow_empty=True)
    if author_status == "missing":
        add_error("missing_author", "author", "缺少 author（或 artist）字段")
    elif author_status == "invalid":
        add_error("invalid_author", "author", "author 类型非法", value=raw.get("author"))
        author_raw = None
    credit_raw, credit_key, credit_status = _pick_text(raw, ("credit",), allow_empty=True)
    if credit_status == "missing":
        add_error("missing_credit", "credit", "缺少 credit 字段")
    elif credit_status == "invalid":
        add_error("invalid_credit", "credit", "credit 类型非法", value=raw.get("credit"))
        credit_raw = None
    attribution_text_raw, _, _ = _pick_text(raw, ("attribution_text",), allow_empty=True)
    if attribution_text_raw == "":
        attribution_text_raw = None

    license_raw, license_key, license_status = _pick_text(raw, ("license", "license_short_name"), allow_empty=False)
    license_family: str | None = None
    license_classification = "missing"
    if license_status == "missing":
        add_error("missing_license", "license", "缺少 license")
    elif license_status == "invalid":
        add_error("invalid_license", "license", "license 类型非法", value=raw.get("license"))
    else:
        license_family, license_classification = _classify_license(license_raw)
        if license_classification != "allowed":
            code = "disallowed_license" if license_classification == "disallowed" else "unrecognized_license"
            add_error(code, "license", f"许可不在允许的开放许可范围内（{license_classification}）", value=license_raw)

    license_url_raw, _, license_url_status = _pick_text(raw, ("license_url",), allow_empty=False)
    if license_url_status == "missing":
        add_error("missing_license_url", "license_url", "缺少 license_url")
    elif license_url_status == "invalid" or not _HTTP_RE.match(license_url_raw or ""):
        add_error("invalid_license_url", "license_url", "license_url 缺失或不是 http(s) URL", value=license_url_raw)

    raw_attr = raw.get("attribution_required", _MISSING)
    attribution_required: bool | None = None
    if raw_attr is _MISSING or raw_attr is None or (isinstance(raw_attr, str) and not raw_attr.strip()):
        add_error("missing_attribution_required", "attribution_required", "缺少 attribution_required 字段")
    else:
        parsed_attr, ok_attr = _parse_bool(raw_attr)
        if not ok_attr or parsed_attr is None:
            add_error("invalid_attribution_required", "attribution_required", "attribution_required 不是布尔值", value=raw_attr)
        else:
            attribution_required = parsed_attr
    if attribution_required is True:
        if not any([(author_raw or "").strip(), (credit_raw or "").strip(), (attribution_text_raw or "").strip()]):
            add_error(
                "missing_attribution_identity_for_required",
                "attribution_required",
                "attribution_required=true 但 author/credit/attribution_text 均为空",
            )
    elif attribution_required is False and not (author_raw or "").strip() and not (credit_raw or "").strip():
        add_error(
            "empty_author_and_credit_without_attribution_required",
            "author/credit",
            "author 与 credit 均为空，且 attribution_required=false（如为 PD/CC0 可接受）",
            severity="warning",
        )
    if license_family in {"cc_by", "cc_by_sa"} and attribution_required is False:
        add_error(
            "attribution_required_license_mismatch",
            "attribution_required",
            f"许可 {license_raw} 需要署名，但 attribution_required=false",
        )

    # License evidence JSON + wikitext evidence.
    evidence_info = _resolve_path_field(
        raw,
        ("license_evidence_path", "license_evidence", "license_evidence_json"),
        ("license_evidence_shard_relative",),
        shard_dir,
        base,
    )
    evidence_data: dict[str, Any] | None = None
    if evidence_info["raw_status"] == "invalid":
        add_error("invalid_license_evidence_path", "license_evidence_path", "许可证据路径类型非法", value=raw.get("license_evidence"))
    elif not evidence_info["raw"] and not evidence_info["hints"]:
        add_error("missing_license_evidence_path", "license_evidence_path", "缺少许可证据 JSON 路径")
    elif not evidence_info["exists"]:
        add_error(
            "license_evidence_missing_file",
            "license_evidence_path",
            "许可证据 JSON 文件不存在",
            value=evidence_info["display"],
        )
    else:
        evidence_path: Path = evidence_info["found"]
        if evidence_path.stat().st_size <= 0:
            add_error("license_evidence_empty_file", "license_evidence_path", "许可证据 JSON 为空文件", value=evidence_info["display"])
        else:
            try:
                loaded = json.loads(evidence_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    add_error("license_evidence_invalid_json", "license_evidence_path", "许可证据 JSON 顶层不是对象", value=evidence_info["display"])
                else:
                    evidence_data = loaded
            except (OSError, ValueError) as error:
                add_error(
                    "license_evidence_invalid_json",
                    "license_evidence_path",
                    f"许可证据 JSON 无法解析: {error}",
                    value=evidence_info["display"],
                )
    if evidence_data is not None:
        ev_uid, _, _ = _pick_text(evidence_data, ("uid",), allow_empty=False)
        if uid and ev_uid and ev_uid != uid:
            add_error("license_evidence_uid_mismatch", "license_evidence", "许可证据 uid 与记录 uid 不一致", value={"record": uid, "evidence": ev_uid})
        ev_pageid, _, _ = _pick_text(evidence_data, ("pageid", "source_pageid"), allow_empty=False)
        if source_pageid_raw and ev_pageid and str(source_pageid_raw).strip() != str(ev_pageid).strip():
            add_error(
                "license_evidence_pageid_mismatch",
                "license_evidence",
                "许可证据 pageid 与记录 source_pageid 不一致",
                value={"record": source_pageid_raw, "evidence": ev_pageid},
            )
        if raw.get("license_gate_passed") is False:
            add_error("license_gate_failed", "license_gate_passed", "记录标记 license_gate_passed=false")
        gate = evidence_data.get("license_gate")
        if isinstance(gate, Mapping) and gate.get("passed") is False:
            add_error("license_gate_failed", "license_evidence", "许可证据 license_gate.passed=false")
        ev_license_block = evidence_data.get("license")
        if isinstance(ev_license_block, Mapping) and ev_license_block.get("open_license_allowed") is False:
            add_error("license_gate_failed", "license_evidence", "许可证据 open_license_allowed=false")
        compliance = evidence_data.get("compliance_checks")
        if not isinstance(compliance, Mapping):
            compliance = evidence_data.get("license_compliance_check")
        if isinstance(compliance, Mapping):
            if compliance.get("all_required_checks_passed") is False:
                add_error("license_evidence_compliance_failed", "license_evidence", "许可证据 compliance all_required_checks_passed=false")
            for check_key in (
                "source_page_present",
                "commons_sha1_matches_download",
                "open_license_allowed",
                "wikitext_has_allowed_license_template",
                "not_ai_generated_by_text_screen",
            ):
                if check_key in compliance and compliance.get(check_key) is False:
                    add_error(
                        "license_evidence_compliance_failed",
                        "license_evidence",
                        f"许可证据合规项 {check_key}=false",
                    )
        ai_screen = evidence_data.get("ai_generated_screen")
        if isinstance(ai_screen, Mapping) and ai_screen.get("pass") is False:
            add_error("ai_generated_screen_failed", "license_evidence", "许可证据 AI 生成筛查未通过")
        ev_license_raw, _ = _extract_evidence_license(evidence_data)
        if ev_license_raw and license_raw:
            def _norm_lic(value: str) -> str:
                return re.sub(r"\s+", " ", value.strip().lower())
            if _norm_lic(ev_license_raw) != _norm_lic(license_raw):
                add_error(
                    "license_evidence_license_mismatch",
                    "license",
                    "记录 license 与许可证据 license.short_name/license 不一致",
                    value={"record": license_raw, "evidence": ev_license_raw},
                )

    wikitext_info = _resolve_path_field(
        raw,
        ("license_wikitext_path", "license_evidence_wikitext", "wikitext_evidence", "license_wikitext"),
        ("license_wikitext_shard_relative",),
        shard_dir,
        base,
    )
    wikitext_display = wikitext_info["display"]
    wikitext_exists = wikitext_info["exists"]
    declared_wikitext = bool(wikitext_info["raw"] or wikitext_info["hints"])
    if declared_wikitext:
        if wikitext_info["raw_status"] == "invalid":
            add_error("invalid_license_wikitext_path", "license_wikitext_path", "wikitext 证据路径类型非法")
        elif not wikitext_info["exists"]:
            add_error(
                "license_wikitext_missing_file",
                "license_wikitext_path",
                "声明的许可 wikitext 证据文件不存在",
                value=wikitext_info["display"],
            )
        elif wikitext_info["found"].stat().st_size <= 0:
            add_error("license_wikitext_empty_file", "license_wikitext_path", "许可 wikitext 证据为空文件", value=wikitext_info["display"])
    elif evidence_data is not None:
        ev_wiki_raw: str | None = None
        ev_wiki_key: str | None = None
        for key in ("wikitext_path", "license_wikitext_path", "wikitext"):
            val, _, status = _pick_text(evidence_data, (key,), allow_empty=False)
            if status == "ok" and val:
                ev_wiki_raw, ev_wiki_key = val, key
                break
        if ev_wiki_raw is None and isinstance(evidence_data.get("wikitext_revision"), Mapping):
            val, _, status = _pick_text(evidence_data["wikitext_revision"], ("path",), allow_empty=False)
            if status == "ok" and val:
                ev_wiki_raw, ev_wiki_key = val, "wikitext_revision.path"
        if ev_wiki_raw is None and isinstance(evidence_data.get("wikitext"), Mapping):
            val, _, status = _pick_text(evidence_data["wikitext"], ("file", "path"), allow_empty=False)
            if status == "ok" and val:
                ev_wiki_raw, ev_wiki_key = val, "wikitext.file"
        if ev_wiki_raw:
            ev_paths = _candidate_paths([(ev_wiki_raw, "direct")], shard_dir, base)
            ev_found = next((path for path in ev_paths if path.is_file()), None)
            if ev_found is None:
                add_error(
                    "license_wikitext_missing_file",
                    "license_wikitext_path",
                    f"许可证据 {ev_wiki_key} 指向的 wikitext 文件不存在",
                    value=ev_wiki_raw.replace("\\", "/"),
                )
                wikitext_display = ev_wiki_raw.replace("\\", "/")
            else:
                wikitext_display = _display_path(ev_found, base)
                wikitext_exists = True
                if ev_found.stat().st_size <= 0:
                    add_error("license_wikitext_empty_file", "license_wikitext_path", "许可 wikitext 证据为空文件", value=wikitext_display)
        else:
            add_error(
                "license_wikitext_not_declared",
                "license_wikitext_path",
                "记录与许可证据均未声明 wikitext 证据路径（非阻塞警告，但正式冻结前需补齐）",
                severity="warning",
            )
    else:
        add_error(
            "license_wikitext_not_declared",
            "license_wikitext_path",
            "无法确认 wikitext 证据路径",
            severity="warning",
        )

    # Candidate file path and image metadata.
    image_info = _resolve_path_field(
        raw,
        ("path", "image_path", "file_path", "local_image_path"),
        ("shard_relative_path", "image_shard_relative_path"),
        shard_dir,
        base,
    )
    if image_info["raw_status"] == "invalid":
        add_error("invalid_image_path", "path", "候选图片路径类型非法", value=raw.get("path"))
    elif not image_info["raw"] and not image_info["hints"]:
        add_error("missing_image_path", "path", "缺少候选图片 path")
    elif not image_info["exists"]:
        add_error("image_file_missing", "path", "候选图片文件不存在", value=image_info["display"])

    sha_value, sha_status = _parse_sha256(raw.get("sha256"))
    if sha_status == "missing":
        add_error("missing_sha256", "sha256", "缺少 sha256")
    elif sha_status == "invalid":
        add_error("invalid_sha256", "sha256", "sha256 不是 64 位十六进制", value=raw.get("sha256"))

    def _int_field(keys: Sequence[str], name: str) -> int | None:
        found = False
        invalid_value: Any = _MISSING
        for key in keys:
            if key not in raw:
                continue
            found = True
            value = raw.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            parsed, status = _parse_positive_int(value)
            if status == "ok" and parsed is not None:
                return parsed
            invalid_value = value
        if invalid_value is not _MISSING:
            add_error(f"invalid_{name}", name, f"{name} 必须为正整数", value=invalid_value)
        else:
            add_error(f"missing_{name}", name, f"缺少 {name}")
        return None

    bytes_value = _int_field(("bytes", "size_bytes", "file_size_bytes"), "bytes")
    width_value = _int_field(("width", "image_width"), "width")
    height_value = _int_field(("height", "image_height"), "height")
    format_raw, _, format_status = _pick_text(raw, ("format", "image_format"), allow_empty=False)
    format_value: str | None = None
    if format_status == "missing":
        add_error("missing_format", "format", "缺少 format")
    elif format_status == "invalid" or not format_raw or not re.fullmatch(r"[A-Za-z0-9_+-]+", format_raw):
        add_error("invalid_format", "format", "format 类型或取值非法", value=raw.get("format"))
    else:
        format_value = format_raw.upper()
    if image_info["exists"] and bytes_value is not None and image_info["found"].stat().st_size != bytes_value:
        add_error(
            "image_bytes_mismatch",
            "bytes",
            "候选文件实际字节数与记录 bytes 不一致（未解码/未改文件）",
            value={"record": bytes_value, "actual": image_info["found"].stat().st_size},
        )

    dhash_hex, dhash_int, dhash_error = _normalize_dhash(raw)
    if dhash_error == "missing":
        add_error("missing_dhash64", "dhash64", "缺少 dhash64/dhash_hex/dhash")
    elif dhash_error == "invalid":
        add_error("invalid_dhash64", "dhash64", "dhash64 表示非法（需为 64-bit 十六进制/十进制/整数）", value=_coerce_display({k: raw.get(k) for k in ("dhash64", "dhash_hex", "dhash") if k in raw}))
    elif dhash_error == "conflict":
        add_error(
            "dhash64_conflict",
            "dhash64",
            "dhash64/dhash_hex/dhash 多种表示解析结果不一致",
            value=_coerce_display({k: raw.get(k) for k in ("dhash64", "dhash_hex", "dhash") if k in raw}),
        )

    # Self check / review status (schema variants: nested self_check, explicit
    # review_status, or top-level review_confidence/review_method/review_note/status).
    self_check_raw = raw.get("self_check")
    self_check_present = _is_nonempty(self_check_raw)
    if not isinstance(self_check_raw, (dict, str, list)) and self_check_raw is not None:
        add_error("invalid_self_check", "self_check", "self_check 类型非法", value=_coerce_display(self_check_raw))
        self_check_present = False
    review_status_raw, review_status_key, review_status_status = _pick_text(raw, ("review_status",), allow_empty=False)
    review_status_source = review_status_key if review_status_status == "ok" else None
    if review_status_status != "ok":
        fallback_status_raw, fallback_status_key, fallback_status_status = _pick_text(raw, ("status",), allow_empty=False)
        if fallback_status_status == "ok":
            review_status_raw = fallback_status_raw
            review_status_source = fallback_status_key
            review_status_status = "ok"
    review_status = review_status_raw if review_status_status == "ok" else None
    self_check_dict = self_check_raw if isinstance(self_check_raw, Mapping) else {}

    def _review_field(top_keys: Sequence[str], nested_key: str) -> str | None:
        value, _, status = _pick_text(raw, top_keys, allow_empty=False)
        if status == "ok" and value:
            return value
        if self_check_dict:
            nested_value, _, nested_status = _pick_text(self_check_dict, (nested_key,), allow_empty=False)
            if nested_status == "ok" and nested_value:
                return nested_value
        return None

    review_confidence = _review_field(("review_confidence",), "review_confidence")
    review_method = _review_field(("review_method",), "review_method")
    review_note = _review_field(("review_note", "notes"), "review_note")
    ambiguity = _review_field(("ambiguity",), "ambiguity")
    initial_summary_raw = raw.get("initial_self_check_summary")
    has_review_evidence = bool(
        self_check_present
        or review_status is not None
        or review_confidence is not None
        or review_method is not None
        or review_note is not None
    )
    if not has_review_evidence:
        if _is_nonempty(initial_summary_raw):
            add_error(
                "self_check_missing_review_summary_only",
                "self_check",
                "仅有 initial_self_check_summary，未提供 self_check/review_status（非阻塞警告）",
                severity="warning",
            )
        else:
            add_error("missing_self_check_or_review_status", "self_check", "缺少 self_check 与 review_status/审查状态")

    reviewer_raw, _, _ = _pick_text(raw, ("reviewer",), allow_empty=False)
    risk_notes_raw, _, _ = _pick_text(raw, ("risk_notes",), allow_empty=False)
    non_real_evidence_raw, _, _ = _pick_text(raw, ("non_real_evidence",), allow_empty=False)
    declared_shard_raw, _, _ = _pick_text(raw, ("shard",), allow_empty=False)
    if declared_shard_raw and declared_shard_raw != source_shard:
        add_error(
            "declared_shard_differs_from_directory",
            "shard",
            "记录内 shard 字段与所在分片目录名不一致；保留目录作为 source_shard",
            severity="warning",
            value={"declared": declared_shard_raw, "directory": source_shard},
        )

    normalized: dict[str, Any] = {
        "record_id": record_id,
        "uid": uid,
        "candidate_id": candidate_id,
        "uid_source": uid_source,
        "candidate_id_source": candidate_id_source,
        "source_shard": source_shard,
        "declared_shard": declared_shard_raw,
        "manifest_path": manifest_path,
        "manifest_format": manifest_format,
        "source_record_index": record_index,
        "proposed_label": proposed_label,
        "proposed_label_source": label_source,
        "proposed_label_original": label_raw,
        "proposed_label_code_original": label_code_raw,
        "expected_label": expected_label,
        "expected_behavior": expected_behavior_raw,
        "category": category,
        "subcategory": subcategory,
        "subsubcategory": subsubcategory,
        "subtype": subtype,
        "realness": realness_info["realness"],
        "realness_source": realness_info.get("realness_source"),
        "track": realness_info["track"],
        "is_non_real": realness_info["is_non_real"],
        "realness_signals": realness_info["realness_signals"],
        "source_group_key": group_key_raw,
        "source_group_type": _pick_text(raw, ("source_group_type",), allow_empty=False)[0],
        "source_group_note": _pick_text(raw, ("source_group_note",), allow_empty=False)[0],
        "source_id": source_id_raw,
        "source_pageid": source_pageid_raw,
        "source_title": source_title_raw,
        "source_repository": source_repository_raw,
        "source_url": source_url_raw,
        "author": author_raw,
        "credit": credit_raw,
        "artist": _pick_text(raw, ("artist",), allow_empty=True)[0],
        "author_field_key": author_key,
        "credit_field_key": credit_key,
        "attribution_required": attribution_required,
        "attribution_text": attribution_text_raw,
        "license": license_raw,
        "license_key": license_key,
        "license_family": license_family,
        "license_classification": license_classification,
        "license_url": license_url_raw,
        "license_evidence_path": evidence_info["display"],
        "license_evidence_path_raw": evidence_info["raw"],
        "license_evidence_exists": bool(evidence_info["exists"]),
        "license_wikitext_path": wikitext_display,
        "license_wikitext_path_raw": wikitext_info["raw"],
        "license_wikitext_exists": bool(wikitext_exists),
        "path": image_info["display"],
        "path_exists": bool(image_info["exists"]),
        "sha256": sha_value,
        "bytes": bytes_value,
        "format": format_value,
        "width": width_value,
        "height": height_value,
        "dhash64": dhash_hex,
        "dhash64_hex": dhash_hex,
        "dhash64_int": dhash_int,
        "self_check": self_check_raw,
        "review_status": review_status,
        "review_status_source": review_status_source,
        "review_confidence": review_confidence,
        "review_method": review_method,
        "review_note": review_note,
        "ambiguity": ambiguity,
        "reviewer": reviewer_raw,
        "initial_self_check_summary": initial_summary_raw,
        "risk_notes": risk_notes_raw,
        "non_real_evidence": non_real_evidence_raw,
        "_errors": errors,
    }
    return normalized


# ---------------------------------------------------------------------------
# Shard discovery and manifest loading
# ---------------------------------------------------------------------------


def _shard_family_code(name: str) -> str:
    match = re.match(r"^shard([A-Ea-e])(\d+)?(?:_|$)", name)
    if match:
        return match.group(1).upper() + (match.group(2) or "")
    return name


def _find_manifest(shard_dir: Path) -> tuple[Path | None, str | None, list[str]]:
    variants: list[str] = []
    for name in sorted(child.name for child in shard_dir.iterdir() if child.is_file()):
        if name.lower() in {"candidates_manifest.json", "candidates_manifest.jsonl"}:
            variants.append(name)
    if not variants:
        return None, None, []
    for preferred in ("candidates_manifest.json", "candidates_manifest.jsonl"):
        for name in variants:
            if name.lower() == preferred:
                path = shard_dir / name
                return path, path.suffix.lower().lstrip("."), variants
    path = shard_dir / variants[0]
    return path, path.suffix.lower().lstrip("."), variants


def _build_progress_snapshot(
    shard_dir: Path,
    base: Path,
    manifest_status: str | None,
    manifest_meta: Mapping[str, Any] | None,
    loaded_count: int,
) -> dict[str, Any]:
    progress_path = shard_dir / "progress.json"
    progress: dict[str, Any] = {}
    progress_display: str | None = None
    progress_error: str | None = None
    if progress_path.is_file():
        progress_display = _display_path(progress_path, base)
        try:
            loaded = json.loads(progress_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                progress = loaded
            else:
                progress_error = "progress.json 顶层不是对象"
        except (OSError, ValueError) as error:
            progress_error = f"progress.json 无法解析: {error}"

    target_total: int | None = None
    claimed_actual: int | None = None
    targets_met: dict[str, bool] | None = None
    targets_detail: dict[str, Any] | None = None
    progress_status = ""
    progress_stage = ""
    updated: str | None = None
    if progress:
        raw_target = progress.get("target_total")
        if isinstance(raw_target, (int, float)) and not isinstance(raw_target, bool):
            target_total = int(raw_target)
        target_vs_actual = progress.get("target_vs_actual")
        if target_total is None and isinstance(target_vs_actual, Mapping):
            value = target_vs_actual.get("target_total")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                target_total = int(value)
        current_counts = progress.get("current_counts")
        if isinstance(current_counts, Mapping):
            value = current_counts.get("total")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                claimed_actual = int(value)
            tm = current_counts.get("targets_met")
            if isinstance(tm, Mapping) and tm:
                targets_met = {str(k): bool(v) for k, v in tm.items()}
        if claimed_actual is None and isinstance(target_vs_actual, Mapping):
            value = target_vs_actual.get("actual_total")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                claimed_actual = int(value)
        progress_targets = progress.get("targets")
        if isinstance(progress_targets, Mapping) and progress_targets:
            numeric_targets = {
                str(k): int(v)
                for k, v in progress_targets.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if numeric_targets and target_total is None:
                target_total = sum(numeric_targets.values())
            if isinstance(progress_targets, Mapping):
                detail: dict[str, Any] = {}
                for key, item in progress_targets.items():
                    if isinstance(item, Mapping) and "target" in item:
                        tgt = item.get("target")
                        act = item.get("actual")
                        if isinstance(tgt, (int, float)) and not isinstance(tgt, bool):
                            entry: dict[str, Any] = {"target": int(tgt)}
                            if isinstance(act, (int, float)) and not isinstance(act, bool):
                                entry["actual"] = int(act)
                            detail[str(key)] = entry
                if detail and targets_detail is None:
                    targets_detail = detail
        value = progress.get("status")
        if isinstance(value, str):
            progress_status = value
        value = progress.get("stage")
        if isinstance(value, str):
            progress_stage = value
        for key in ("updated_beijing", "updated_bj", "last_updated_beijing", "completed_bjt", "generated_bjt"):
            value = progress.get(key)
            if isinstance(value, str) and value:
                updated = value
                break
    meta = manifest_meta or {}
    inner_meta = meta.get("meta") if isinstance(meta.get("meta"), Mapping) else {}
    effective_meta: dict[str, Any] = {**inner_meta, **{key: value for key, value in meta.items() if key != "meta"}}
    # Manifest-level target metadata variants (shardB targets dict, shardA/C target_counts/meta).
    meta_targets = effective_meta.get("targets")
    if isinstance(meta_targets, Mapping):
        detail = {}
        numeric_sum = 0
        numeric_any = False
        actual_sum = 0
        actual_any = False
        computed_met: dict[str, bool] = {}
        for key, item in meta_targets.items():
            if isinstance(item, Mapping) and "target" in item:
                tgt = item.get("target")
                act = item.get("actual")
                if isinstance(tgt, (int, float)) and not isinstance(tgt, bool):
                    target_int = int(tgt)
                    entry = {"target": target_int}
                    numeric_sum += target_int
                    numeric_any = True
                    if isinstance(act, (int, float)) and not isinstance(act, bool):
                        actual_int = int(act)
                        entry["actual"] = actual_int
                        actual_sum += actual_int
                        actual_any = True
                        computed_met[str(key)] = actual_int >= target_int
                    detail[str(key)] = entry
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                target_int = int(item)
                detail[str(key)] = {"target": target_int}
                numeric_sum += target_int
                numeric_any = True
        if numeric_any and target_total is None:
            target_total = numeric_sum
        if actual_any and claimed_actual is None:
            claimed_actual = actual_sum
        if detail and targets_detail is None:
            targets_detail = detail
        if computed_met and targets_met is None:
            targets_met = computed_met
    meta_target_counts = effective_meta.get("target_counts") if isinstance(effective_meta.get("target_counts"), Mapping) else None
    if target_total is None:
        value = effective_meta.get("target_total")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            target_total = int(value)
        elif isinstance(meta_target_counts, Mapping) and isinstance(meta_target_counts.get("total"), (int, float)):
            target_total = int(meta_target_counts["total"])
    declared_status = manifest_status or (str(meta.get("status")) if meta.get("status") is not None else "")
    status_word = (progress_status or progress_stage or declared_status or "").strip().lower()
    # Explicit "complete"/"delivered"/"final(ized)" status counts as delivered
    # even if a documented target gap exists; in-progress/pending/staged markers
    # always override.
    in_progress = any(
        token in status_word
        for token in ("in_progress", "in-progress", "incremental", "partial", "draft", "started", "pending", "staged")
    )
    delivered_complete = False
    if not in_progress and status_word:
        if status_word in {"completed", "complete", "final", "done"}:
            delivered_complete = True
        elif re.search(r"(^|[^a-z])(complete|completed|final|finalized|finalised|done|delivered)([^a-z]|$)", status_word):
            delivered_complete = True
    if targets_met and all(targets_met.values()) and targets_met:
        delivered_complete = True
    if target_total is not None and claimed_actual is not None and target_total == claimed_actual and not in_progress:
        if progress_status or declared_status:
            delivered_complete = True
    if target_total is not None and loaded_count == target_total and not in_progress:
        if progress_status or declared_status:
            delivered_complete = True
    if in_progress:
        delivered_complete = False
    target_met: bool | None = None
    if targets_met:
        target_met = all(targets_met.values())
    elif target_total is not None and claimed_actual is not None:
        target_met = claimed_actual >= target_total
    elif target_total is not None and loaded_count:
        target_met = loaded_count >= target_total
    return {
        "progress_path": progress_display,
        "progress_parse_error": progress_error,
        "progress_status": progress_status or None,
        "progress_stage": progress_stage or None,
        "manifest_status": declared_status or None,
        "target_total": target_total,
        "claimed_actual_total": claimed_actual,
        "loaded_total": loaded_count,
        "targets_met": targets_met,
        "targets_detail": targets_detail,
        "target_met": target_met,
        "updated_beijing": updated,
        "complete": delivered_complete,
    }


def load_shard_manifest(
    manifest_path: Path,
    shard_name: str,
) -> tuple[list[Any], dict[str, Any], list[dict[str, Any]], str | None]:
    """Load JSON or JSONL manifest; returns (raw records, meta, load errors, format)."""
    load_errors: list[dict[str, Any]] = []
    suffix = manifest_path.suffix.lower()
    fmt = "jsonl" if suffix == ".jsonl" else "json"
    raw_records: list[Any] = []
    meta: dict[str, Any] = {}
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        load_errors.append({
            "code": "manifest_read_error",
            "severity": "blocking",
            "source_shard": shard_name,
            "manifest_path": manifest_path.as_posix(),
            "message": f"无法读取候选清单: {error}",
        })
        return [], {}, load_errors, fmt
    if fmt == "jsonl":
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as error:
                load_errors.append({
                    "code": "manifest_jsonl_parse_error",
                    "severity": "blocking",
                    "source_shard": shard_name,
                    "manifest_path": manifest_path.as_posix(),
                    "line": line_number,
                    "message": f"JSONL 第 {line_number} 行无法解析: {error}",
                })
                continue
            if isinstance(item, dict) and isinstance(item.get("records"), list) and len(item) == 1:
                raw_records.extend(item["records"])
            else:
                raw_records.append(item)
    else:
        try:
            payload = json.loads(text)
        except ValueError as error:
            load_errors.append({
                "code": "manifest_json_parse_error",
                "severity": "blocking",
                "source_shard": shard_name,
                "manifest_path": manifest_path.as_posix(),
                "message": f"JSON 清单无法解析: {error}",
            })
            return [], {}, load_errors, fmt
        if isinstance(payload, dict):
            meta = {
                key: payload.get(key)
                for key in ("schema_version", "status", "counts", "meta", "targets")
                if key in payload
            }
            if "schema_version" not in meta and "schema" in payload:
                meta["schema_version"] = payload.get("schema")
            records_container: Any = None
            for container_key in ("records", "candidates", "items", "rows"):
                if isinstance(payload.get(container_key), list):
                    records_container = payload[container_key]
                    break
            if records_container is None:
                load_errors.append({
                    "code": "manifest_missing_records_list",
                    "severity": "blocking",
                    "source_shard": shard_name,
                    "manifest_path": manifest_path.as_posix(),
                    "message": "JSON 清单缺少 records/candidates/items/rows 列表",
                })
                return [], meta, load_errors, fmt
            raw_records = list(records_container)
        elif isinstance(payload, list):
            raw_records = list(payload)
        else:
            load_errors.append({
                "code": "manifest_invalid_top_level",
                "severity": "blocking",
                "source_shard": shard_name,
                "manifest_path": manifest_path.as_posix(),
                "message": "JSON 清单顶层必须是对象或列表",
            })
            return [], meta, load_errors, fmt
    return raw_records, meta, load_errors, fmt


def discover_and_load_shards(
    candidates_root: Path,
    base: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover shard directories and load all candidate manifests (read-only)."""
    if not candidates_root.is_dir():
        raise FileNotFoundError(f"候选根目录不存在: {candidates_root}")
    discovered_dirs: list[Path] = []
    for child in sorted(candidates_root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        has_manifest_name = any(
            file.name.lower() in {"candidates_manifest.json", "candidates_manifest.jsonl"}
            for file in child.iterdir()
            if file.is_file()
        )
        if child.name.lower().startswith("shard") or has_manifest_name:
            discovered_dirs.append(child)

    shard_infos: list[dict[str, Any]] = []
    all_raw: list[tuple[dict[str, Any], dict[str, Any]]] = []  # (raw, context)
    load_errors: list[dict[str, Any]] = []
    family_to_infos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    expected_codes = [code for code, _, _ in EXPECTED_SHARD_FAMILIES]

    for shard_dir in discovered_dirs:
        shard_name = shard_dir.name
        family = _shard_family_code(shard_name)
        role = "core" if family in CORE_FAMILIES else "helper" if family in HELPER_FAMILIES else "unexpected"
        manifest_path, manifest_format, variants = _find_manifest(shard_dir)
        base_info: dict[str, Any] = {
            "source_shard": shard_name,
            "family": family,
            "role": role,
            "directory": _display_path(shard_dir, base),
            "directory_exists": True,
            "manifest_found": manifest_path is not None,
            "manifest_path": _display_path(manifest_path, base) if manifest_path else None,
            "manifest_format": manifest_format,
            "manifest_variants_found": variants,
            "manifest_sha256": None,
            "manifest_bytes": None,
            "manifest_schema_version": None,
            "manifest_status": None,
            "manifest_record_count_raw": 0,
            "records_normalized": 0,
            "records_schema_valid": 0,
            "records_usable": 0,
            "load_errors_count": 0,
            "notes": [],
        }
        if manifest_path is None:
            progress_snapshot = _build_progress_snapshot(shard_dir, base, None, None, 0)
            base_info["progress"] = progress_snapshot
            base_info["coverage_status"] = "directory_present_no_manifest_in_progress_or_empty"
            base_info["coverage_complete"] = False
            base_info["notes"].append("分片目录存在但未发现 candidates_manifest.json/jsonl；未编造任何记录。")
            if progress_snapshot.get("progress_path"):
                base_info["notes"].append(f"检测到 {progress_snapshot['progress_path']}，仅记录状态，不充作候选清单。")
            shard_infos.append(base_info)
            family_to_infos[family].append(base_info)
            continue
        try:
            base_info["manifest_sha256"] = _sha256_file(manifest_path)
            base_info["manifest_bytes"] = manifest_path.stat().st_size
        except OSError as error:
            load_errors.append({
                "code": "manifest_stat_error",
                "severity": "blocking",
                "source_shard": shard_name,
                "manifest_path": _display_path(manifest_path, base),
                "message": f"无法读取清单文件元数据: {error}",
            })
        raw_records, manifest_meta, shard_load_errors, detected_format = load_shard_manifest(manifest_path, shard_name)
        base_info["manifest_format"] = detected_format
        base_info["manifest_schema_version"] = manifest_meta.get("schema_version")
        base_info["manifest_status"] = manifest_meta.get("status")
        base_info["manifest_record_count_raw"] = len(raw_records)
        base_info["load_errors_count"] = len(shard_load_errors)
        if len(variants) > 1:
            base_info["notes"].append(f"同时发现多个清单文件 {variants}；仅加载 {manifest_path.name} 并在报告中记录，未合并潜在重复。")
        for error in shard_load_errors:
            enriched = dict(error)
            enriched["manifest_path"] = _display_path(manifest_path, base)
            enriched["source_shard"] = shard_name
            load_errors.append(enriched)
        valid_raw_index = 0
        for index, raw_item in enumerate(raw_records):
            if not isinstance(raw_item, dict):
                load_errors.append({
                    "code": "manifest_invalid_record_type",
                    "severity": "blocking",
                    "source_shard": shard_name,
                    "manifest_path": _display_path(manifest_path, base),
                    "manifest_path_format": detected_format,
                    "record_index": index,
                    "message": f"清单第 {index} 条记录不是对象，无法标准化；已作为阻塞错误保留，不静默丢弃。",
                    "value": _coerce_display(raw_item),
                })
                continue
            context = {
                "source_shard": shard_name,
                "shard_dir": shard_dir,
                "manifest_path": _display_path(manifest_path, base),
                "manifest_format": detected_format,
                "record_index": index,
            }
            all_raw.append((raw_item, context))
            valid_raw_index += 1
        progress_snapshot = _build_progress_snapshot(shard_dir, base, manifest_meta.get("status"), manifest_meta if isinstance(manifest_meta, dict) else None, valid_raw_index)
        base_info["progress"] = progress_snapshot
        base_info["manifest_target_total_from_meta"] = progress_snapshot.get("target_total")
        complete = bool(progress_snapshot.get("complete"))
        target_met = progress_snapshot.get("target_met")
        if load_errors and any(e.get("source_shard") == shard_name and e.get("severity") == "blocking" for e in load_errors):
            coverage_status = "manifest_present_with_load_errors"
            complete = False
        elif complete:
            if target_met is False:
                coverage_status = "manifest_loaded_delivered_with_target_gap"
            else:
                coverage_status = "manifest_loaded_target_met_or_final"
        elif progress_snapshot.get("target_total") is not None:
            coverage_status = "partial_or_in_progress_manifest_loaded"
        else:
            coverage_status = "manifest_loaded_completion_unverified"
        base_info["coverage_status"] = coverage_status
        base_info["coverage_complete"] = complete
        base_info["target_met"] = target_met
        if target_met is False:
            failed_targets = [
                key for key, met in (progress_snapshot.get("targets_met") or {}).items() if not met
            ]
            current_for_note = progress_snapshot.get("claimed_actual_total")
            if current_for_note is None:
                current_for_note = valid_raw_index
            if failed_targets:
                base_info["notes"].append(
                    "目标数量缺口（已交付分片如实记录）："
                    + "，".join(failed_targets)
                    + f"；目标 {progress_snapshot.get('target_total')}，当前 {current_for_note}。"
                )
            elif progress_snapshot.get("target_total") is not None:
                base_info["notes"].append(
                    f"目标数量缺口（已交付分片如实记录）：目标 {progress_snapshot.get('target_total')}，当前 {current_for_note}。"
                )
        if progress_snapshot.get("claimed_actual_total") is not None and progress_snapshot["claimed_actual_total"] != valid_raw_index:
            base_info["notes"].append(
                f"progress.json/目标声明声称 {progress_snapshot['claimed_actual_total']} 条，当前清单实际载入 {valid_raw_index} 条；按实际只读快照记录。"
            )
        if progress_snapshot.get("progress_parse_error"):
            base_info["notes"].append(progress_snapshot["progress_parse_error"])
        shard_infos.append(base_info)
        family_to_infos[family].append(base_info)

    # Expected family coverage (including missing directories / helpers).
    family_coverage: list[dict[str, Any]] = []
    for code, role, description in EXPECTED_SHARD_FAMILIES:
        entries = family_to_infos.get(code, [])
        directories = [entry["source_shard"] for entry in entries]
        manifests = [entry for entry in entries if entry.get("manifest_found")]
        if not entries:
            status = "missing_directory"
        elif manifests:
            if any(entry.get("coverage_status") == "manifest_present_with_load_errors" for entry in manifests):
                status = "manifest_present_with_load_errors"
            elif any(entry.get("coverage_complete") for entry in manifests):
                if any(entry.get("coverage_status") == "manifest_loaded_delivered_with_target_gap" for entry in manifests):
                    status = "manifest_loaded_delivered_with_target_gap"
                else:
                    status = "manifest_loaded_complete_or_final"
            else:
                status = "manifest_loaded_partial_or_unverified"
        else:
            status = "directory_present_no_manifest"
        family_coverage.append({
            "family": code,
            "role": role,
            "description": description,
            "directories": directories,
            "directory_exists": bool(entries),
            "manifest_found": bool(manifests),
            "manifest_paths": [entry.get("manifest_path") for entry in manifests],
            "status": status,
            "records_loaded": sum(int(entry.get("manifest_record_count_raw") or 0) for entry in manifests),
            "coverage_complete": bool(manifests and all(entry.get("coverage_complete") for entry in manifests)),
        })
    unexpected_families = sorted(code for code in family_to_infos if code not in expected_codes)
    for code in unexpected_families:
        entries = family_to_infos[code]
        family_coverage.append({
            "family": code,
            "role": "unexpected",
            "description": "未列入预期分片族的 discovered shard 目录",
            "directories": [entry["source_shard"] for entry in entries],
            "directory_exists": True,
            "manifest_found": any(entry.get("manifest_found") for entry in entries),
            "manifest_paths": [entry.get("manifest_path") for entry in entries if entry.get("manifest_found")],
            "status": "unexpected_shard_family_present",
            "records_loaded": sum(int(entry.get("manifest_record_count_raw") or 0) for entry in entries),
            "coverage_complete": False,
        })
    helper_cov = [row for row in family_coverage if row["family"] in HELPER_FAMILIES]
    coverage = {
        "family_coverage": family_coverage,
        "unexpected_families": unexpected_families,
        "missing_directories": [row["family"] for row in family_coverage if not row["directory_exists"]],
        "missing_manifest_families": [
            row["family"] for row in family_coverage if row["directory_exists"] and not row["manifest_found"]
        ],
        "helper_families_missing_directory": [row["family"] for row in helper_cov if not row["directory_exists"]],
        "helper_families_missing_manifest": [row["family"] for row in helper_cov if row["directory_exists"] and not row["manifest_found"]],
        "helper_families_with_manifest": [row["family"] for row in helper_cov if row["manifest_found"]],
        "shards_with_manifest": [entry["source_shard"] for entry in shard_infos if entry.get("manifest_found")],
        "shards_without_manifest": [entry["source_shard"] for entry in shard_infos if not entry.get("manifest_found")],
        "shards_complete_or_final": [entry["source_shard"] for entry in shard_infos if entry.get("coverage_complete")],
        "shards_partial_or_unverified": [
            entry["source_shard"] for entry in shard_infos if entry.get("manifest_found") and not entry.get("coverage_complete")
        ],
        "records_loaded_raw": sum(int(entry.get("manifest_record_count_raw") or 0) for entry in shard_infos if entry.get("manifest_found")),
        "all_expected_families_have_manifest": all(row["manifest_found"] for row in family_coverage if row["family"] in expected_codes),
        "all_expected_families_complete": all(row["coverage_complete"] for row in family_coverage if row["family"] in expected_codes),
    }
    coverage["snapshot_status"] = (
        "all_expected_families_complete_draft_snapshot" if coverage["all_expected_families_complete"] else "partial_snapshot"
    )
    return shard_infos, {
        "all_raw": all_raw,
        "load_errors": load_errors,
        "coverage": coverage,
    }


def _load_all_records(
    candidates_root: Path,
    base: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    shard_infos, discovered = discover_and_load_shards(candidates_root, base)
    records: list[dict[str, Any]] = []
    for raw, context in discovered["all_raw"]:
        normalized = normalize_record(
            raw,
            source_shard=context["source_shard"],
            shard_dir=context["shard_dir"],
            manifest_path=context["manifest_path"],
            manifest_format=context["manifest_format"],
            record_index=context["record_index"],
            base=base,
        )
        records.append(normalized)
    # Update per-shard counts after normalization is done (still read-only).
    by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_shard[record["source_shard"]].append(record)
    for info in shard_infos:
        shard_records = by_shard.get(info["source_shard"], [])
        info["records_normalized"] = len(shard_records)
        info["records_schema_valid"] = sum(1 for r in shard_records if not any(e["severity"] == "blocking" for e in r["_errors"]))
    return records, shard_infos, discovered["load_errors"], discovered["coverage"], discovered["all_raw"]


# ---------------------------------------------------------------------------
# Post-normalization checks + schema errors report
# ---------------------------------------------------------------------------


def _add_post_error(record: dict[str, Any], code: str, field: str | None, message: str, value: Any = _MISSING) -> None:
    entry: dict[str, Any] = {"code": code, "field": field, "message": message, "severity": "blocking"}
    if value is not _MISSING:
        entry["value"] = _coerce_display(value)
    record["_errors"].append(entry)


def _post_validate_records(records: list[dict[str, Any]]) -> None:
    # Guarantee unique internal record_id values without altering original uid.
    id_counts = Counter(record["record_id"] for record in records)
    for record in records:
        if id_counts[record["record_id"]] > 1:
            record["record_id"] = f"{record['record_id']}#{record['source_record_index']}"
    # Duplicate uid across rows/shards is blocking for affected rows.
    by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["uid"]:
            by_uid[str(record["uid"])].append(record)
    for uid, members in by_uid.items():
        if len(members) > 1:
            for member in members:
                _add_post_error(
                    member,
                    "duplicate_uid",
                    "uid",
                    f"uid {uid} 在输入候选中出现 {len(members)} 次（含跨分片/同分片）；保留原记录但禁止静默去重",
                    value=[f"{m['source_shard']}::{m['record_id']}" for m in members],
                )
    # source_group_key completeness + non-real track separation invariant.
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if isinstance(record.get("source_group_key"), str) and record["source_group_key"].strip():
            by_group[record["source_group_key"]].append(record)
    for group_key, members in by_group.items():
        tracks = {member["realness"] for member in members if member["realness"] in {"real_human", "non_real"}}
        if "non_real" in tracks and "real_human" in tracks:
            for member in members:
                _add_post_error(
                    member,
                    "group_mixed_realness_tracks",
                    "source_group_key",
                    f"source_group_key {group_key} 同时包含 non_real 与 real_human；非真人独立 track 不得与真人混组",
                    value=sorted(tracks),
                )
    # Finalize schema status fields.
    for record in records:
        blocking_codes = sorted({e["code"] for e in record["_errors"] if e.get("severity") == "blocking"})
        warning_codes = sorted({e["code"] for e in record["_errors"] if e.get("severity") != "blocking"})
        record["blocking_errors"] = blocking_codes
        record["warnings"] = warning_codes
        record["schema_valid"] = not blocking_codes


def _build_error_report(
    records: list[dict[str, Any]],
    load_errors: list[dict[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    record_summaries: list[dict[str, Any]] = []
    for record in records:
        if not record["_errors"]:
            continue
        record_summaries.append({
            "record_id": record["record_id"],
            "uid": record.get("uid"),
            "source_shard": record.get("source_shard"),
            "schema_valid": record["schema_valid"],
            "blocking_errors": record["blocking_errors"],
            "warnings": record["warnings"],
        })
        for error in record["_errors"]:
            entries.append({
                "record_id": record["record_id"],
                "uid": record.get("uid"),
                "source_shard": record.get("source_shard"),
                **error,
            })
    for error in load_errors:
        entries.append(dict(error))
    entries.sort(
        key=lambda item: (
            str(item.get("source_shard") or ""),
            str(item.get("record_id") or ""),
            str(item.get("code") or ""),
            str(item.get("field") or ""),
            str(item.get("message") or ""),
        )
    )
    by_code = Counter(str(entry["code"]) for entry in entries)
    by_severity = Counter(str(entry.get("severity", "blocking")) for entry in entries)
    blocking_records = sum(1 for record in records if record["blocking_errors"])
    warning_records = sum(1 for record in records if record["warnings"])
    return {
        "schema": "r5_candidate_schema_errors_v1",
        "generated_at_beijing": generated_at,
        "summary": {
            "total_error_entries": len(entries),
            "blocking_error_entries": by_severity.get("blocking", 0),
            "warning_entries": by_severity.get("warning", 0),
            "records_with_blocking_errors": blocking_records,
            "records_with_warnings": warning_records,
            "records_total": len(records),
            "errors_by_code": dict(sorted(by_code.items())),
            "errors_by_severity": dict(sorted(by_severity.items())),
        },
        "shard_load_errors": list(load_errors),
        "record_summaries": record_summaries,
        "errors": entries,
    }


# ---------------------------------------------------------------------------
# Reference metadata (manifest only; never open old original image paths)
# ---------------------------------------------------------------------------


def _normalize_ref_record(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    uid, _, uid_status = _pick_text(row, ("uid", "key", "id"), allow_empty=False)
    if uid_status != "ok" or not uid:
        uid = f"row{index}"
    sha_value, sha_status = _parse_sha256(row.get("sha256"))
    dhash_hex, dhash_int, _ = _normalize_dhash(row)
    pageid, _, _ = _pick_text(row, ("source_pageid", "pageid"), allow_empty=False)
    title, _, _ = _pick_text(row, ("source_title", "title"), allow_empty=False)
    url, _, _ = _pick_text(row, ("source_url", "source_page"), allow_empty=False)
    return {
        "uid": uid,
        "sha256": sha_value if sha_status == "ok" else None,
        "dhash64_hex": dhash_hex,
        "dhash64_int": dhash_int,
        "source_pageid": str(pageid).strip() if pageid is not None else None,
        "source_title": title,
        "source_url": url,
    }


def _normalize_url_key(value: str | None) -> str | None:
    if not value or not value.strip():
        return None
    text = value.strip()
    text = text.split("#", 1)[0].rstrip("/")
    return text.lower()
def _source_identity_keys(item: Mapping[str, Any]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    pageid = item.get("source_pageid")
    if pageid is not None and str(pageid).strip():
        keys.add(("pageid", str(pageid).strip()))
    title = item.get("source_title")
    if isinstance(title, str) and title.strip():
        keys.add(("title", re.sub(r"\s+", " ", title.strip().lower())))
    url = _normalize_url_key(item.get("source_url") if isinstance(item.get("source_url"), str) else None)
    if url:
        keys.add(("url", url))
    return keys


def load_reference_manifest(spec: Mapping[str, Any], base: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_path = spec.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Reference manifest spec missing path: {spec!r}")
    path = _resolve_input_path(raw_path, base)
    if not path.is_file():
        raise FileNotFoundError(f"Reference manifest not found: {path}")
    manifest_sha = _sha256_file(path)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            rows = payload.get("records")
            if not isinstance(rows, list):
                raise ValueError(f"Reference manifest missing records list: {path}")
        elif isinstance(payload, list):
            rows = payload
        else:
            raise ValueError(f"Reference manifest invalid top-level: {path}")
    refs = [_normalize_ref_record(row, index) for index, row in enumerate(rows) if isinstance(row, Mapping)]
    expected_sha = spec.get("expected_sha256")
    expected_records = spec.get("expected_records")
    meta = {
        "name": str(spec.get("name") or path.stem),
        "path": _display_path(path, base),
        "manifest_sha256": manifest_sha,
        "expected_sha256": expected_sha,
        "sha256_matches_expected": (manifest_sha == expected_sha) if expected_sha else None,
        "records_count": len(rows),
        "normalized_records_count": len(refs),
        "expected_records": expected_records,
        "records_match_expected": (len(rows) == expected_records) if expected_records is not None else None,
        "valid_sha256_records": sum(1 for item in refs if item["sha256"]),
        "valid_dhash_records": sum(1 for item in refs if item["dhash64_int"] is not None),
        "metadata_only": True,
        "old_image_paths_opened": False,
    }
    return meta, refs


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _record_brief(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "record_id": record.get("record_id"),
        "uid": record.get("uid"),
        "candidate_id": record.get("candidate_id"),
        "source_shard": record.get("source_shard"),
        "schema_valid": record.get("schema_valid"),
        "proposed_label": record.get("proposed_label"),
        "subtype": record.get("subtype"),
        "realness": record.get("realness"),
        "source_group_key": record.get("source_group_key"),
        "sha256": record.get("sha256"),
        "dhash64_hex": record.get("dhash64_hex"),
    }


def _ref_brief(ref: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "uid": ref.get("uid"),
        "sha256": ref.get("sha256"),
        "dhash64_hex": ref.get("dhash64_hex"),
    }


def deduplicate_records(
    records: list[dict[str, Any]],
    references: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    threshold: int,
    generated_at: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run exact SHA/dHash/source duplicate checks and mark exclusions without deleting files."""
    # Raw exact SHA groups among all candidate rows.
    sha_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("sha256"):
            sha_groups[record["sha256"]].append(record)
    exact_groups = [
        {
            "sha256": sha,
            "count": len(group),
            "records": [_record_brief(item) for item in sorted(group, key=lambda r: (r["source_shard"], r["record_id"]))],
        }
        for sha, group in sorted(sha_groups.items())
        if len(group) > 1
    ]

    # Raw near-duplicate pairs among candidate rows (<= threshold).
    ordered_records = sorted(
        records,
        key=lambda r: (
            not bool(r.get("schema_valid")),
            r.get("source_shard") or "",
            r.get("uid") or "",
            int(r.get("source_record_index") or 0),
        ),
    )
    near_pairs: list[dict[str, Any]] = []
    for i, first in enumerate(ordered_records):
        if first.get("dhash64_int") is None:
            continue
        for second in ordered_records[i + 1:]:
            if second.get("dhash64_int") is None:
                continue
            distance = _hamming(int(first["dhash64_int"]), int(second["dhash64_int"]))
            if distance <= threshold:
                near_pairs.append({
                    "uid_a": first.get("uid"),
                    "shard_a": first.get("source_shard"),
                    "record_id_a": first.get("record_id"),
                    "uid_b": second.get("uid"),
                    "shard_b": second.get("source_shard"),
                    "record_id_b": second.get("record_id"),
                    "hamming": distance,
                })
    near_pairs.sort(key=lambda p: (p["hamming"], str(p["shard_a"]), str(p["uid_a"]), str(p["shard_b"]), str(p["uid_b"])))

    # Reference metadata indexes.
    ref_indexes: dict[str, dict[str, Any]] = {}
    for ref_meta, ref_rows in references:
        ref_name = ref_meta["name"]
        by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
        dhash_rows: list[dict[str, Any]] = []
        source_rows: list[tuple[set[tuple[str, str]], dict[str, Any]]] = []
        for row in ref_rows:
            if row.get("sha256"):
                by_sha[row["sha256"]].append(row)
            if row.get("dhash64_int") is not None:
                dhash_rows.append(row)
            keys = _source_identity_keys(row)
            if keys:
                source_rows.append((keys, row))
        ref_indexes[ref_name] = {
            "meta": ref_meta,
            "rows": ref_rows,
            "by_sha": by_sha,
            "dhash_rows": dhash_rows,
            "source_rows": source_rows,
        }

    # Precompute reference matches per record.
    ref_section_data: dict[str, dict[str, Any]] = {}
    for ref_meta, _ in references:
        ref_name = ref_meta["name"]
        ref_section_data[ref_name] = {
            "metadata": ref_meta,
            "exact_sha256_matches": [],
            "dhash_le_threshold_matches": [],
            "source_identity_matches": [],
            "nearest": None,
            "min_hamming": None,
            "exact_match_candidate_count": 0,
            "dhash_match_candidate_count": 0,
            "source_match_candidate_count": 0,
        }
    ref_matches_by_record: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for idx, record in enumerate(records):
        source_keys = _source_identity_keys(record)
        for ref_name, index in ref_indexes.items():
            match_info: dict[str, Any] = {"exact": [], "dhash": [], "source": []}
            if record.get("sha256"):
                for ref_row in index["by_sha"].get(record["sha256"], []):
                    match_info["exact"].append(ref_row)
                    ref_section_data[ref_name]["exact_sha256_matches"].append({
                        "candidate": _record_brief(record),
                        "reference_uid": ref_row.get("uid"),
                        "reference_sha256": ref_row.get("sha256"),
                    })
            if record.get("dhash64_int") is not None:
                for ref_row in index["dhash_rows"]:
                    distance = _hamming(int(record["dhash64_int"]), int(ref_row["dhash64_int"]))
                    current_nearest = ref_section_data[ref_name]["nearest"]
                    if current_nearest is None or distance < current_nearest["hamming"]:
                        ref_section_data[ref_name]["nearest"] = {
                            "hamming": distance,
                            "uid": record.get("uid"),
                            "source_shard": record.get("source_shard"),
                            "matched_uid": ref_row.get("uid"),
                        }
                        ref_section_data[ref_name]["min_hamming"] = distance
                    if distance <= threshold:
                        match_info["dhash"].append((ref_row, distance))
                        ref_section_data[ref_name]["dhash_le_threshold_matches"].append({
                            "candidate": _record_brief(record),
                            "reference_uid": ref_row.get("uid"),
                            "reference_dhash64_hex": ref_row.get("dhash64_hex"),
                            "hamming": distance,
                        })
            if source_keys:
                for ref_keys, ref_row in index["source_rows"]:
                    overlap = source_keys & ref_keys
                    if overlap:
                        match_info["source"].append((ref_row, sorted([list(item) for item in overlap])))
                        ref_section_data[ref_name]["source_identity_matches"].append({
                            "candidate": _record_brief(record),
                            "reference_uid": ref_row.get("uid"),
                            "matches": [
                                {"field": field, "value": value} for field, value in sorted(overlap)
                            ],
                        })
            ref_matches_by_record[idx][ref_name] = match_info
    for ref_name, section in ref_section_data.items():
        exact_candidates = {item["candidate"]["record_id"] for item in section["exact_sha256_matches"]}
        dhash_candidates = {item["candidate"]["record_id"] for item in section["dhash_le_threshold_matches"]}
        source_candidates = {item["candidate"]["record_id"] for item in section["source_identity_matches"]}
        section["exact_match_candidate_count"] = len(exact_candidates)
        section["dhash_match_candidate_count"] = len(dhash_candidates)
        section["source_match_candidate_count"] = len(source_candidates)
        section["exact_sha256_matches"].sort(key=lambda item: (str(item["candidate"]["source_shard"]), str(item["candidate"]["uid"]), str(item["reference_uid"])))
        section["dhash_le_threshold_matches"].sort(key=lambda item: (item["hamming"], str(item["candidate"]["source_shard"]), str(item["candidate"]["uid"]), str(item["reference_uid"])))
        section["source_identity_matches"].sort(key=lambda item: (str(item["candidate"]["source_shard"]), str(item["candidate"]["uid"]), str(item["reference_uid"])))

    # Greedy canonical acceptance (schema-valid rows first; raw pair reports unchanged).
    accepted: list[dict[str, Any]] = []
    accepted_by_sha: dict[str, dict[str, Any]] = {}
    accepted_dhash: list[tuple[dict[str, Any], int]] = []
    accepted_source: list[tuple[dict[str, Any], set[tuple[str, str]]]] = []
    exclusion_records: list[dict[str, Any]] = []
    record_index_by_object = {id(record): idx for idx, record in enumerate(records)}
    for record in ordered_records:
        record_index = record_index_by_object[id(record)]
        reasons: list[str] = []
        duplicate_of: list[dict[str, Any]] = []
        sha_value = record.get("sha256")
        dhash_value = record.get("dhash64_int")
        source_keys = _source_identity_keys(record)
        # Reference checks apply to every row with parseable metadata.
        for ref_name, match_info in ref_matches_by_record.get(record_index, {}).items():
            if match_info["exact"]:
                reasons.append("exact_sha256_reference_match")
                for ref_row in match_info["exact"]:
                    duplicate_of.append({
                        "kind": "reference",
                        "reference_set": ref_name,
                        "uid": ref_row.get("uid"),
                        "sha256": ref_row.get("sha256"),
                    })
            if match_info["dhash"]:
                reasons.append("dhash_le_threshold_reference_match")
                best_ref, best_hamming = sorted(match_info["dhash"], key=lambda pair: (pair[1], str(pair[0].get("uid"))))[0]
                duplicate_of.append({
                    "kind": "reference",
                    "reference_set": ref_name,
                    "uid": best_ref.get("uid"),
                    "hamming": best_hamming,
                })
            if match_info["source"]:
                reasons.append("source_identity_reference_match")
                for ref_row, overlap in match_info["source"][:3]:
                    duplicate_of.append({
                        "kind": "reference",
                        "reference_set": ref_name,
                        "uid": ref_row.get("uid"),
                        "source_fields": [field for field, _ in overlap],
                    })
        # Candidate checks only against already-accepted schema-valid unique rows.
        if sha_value and sha_value in accepted_by_sha:
            other = accepted_by_sha[sha_value]
            reasons.append("exact_sha256_candidate_duplicate")
            duplicate_of.append({
                "kind": "candidate",
                "record_id": other["record_id"],
                "uid": other.get("uid"),
                "source_shard": other.get("source_shard"),
            })
        if dhash_value is not None and accepted_dhash:
            nearest = min(
                ((other, _hamming(int(dhash_value), int(other_dhash))) for other, other_dhash in accepted_dhash),
                key=lambda pair: (pair[1], str(pair[0].get("source_shard")), str(pair[0].get("record_id"))),
            )
            if nearest[1] <= threshold:
                reasons.append("dhash_candidate_duplicate")
                duplicate_of.append({
                    "kind": "candidate",
                    "record_id": nearest[0]["record_id"],
                    "uid": nearest[0].get("uid"),
                    "source_shard": nearest[0].get("source_shard"),
                    "hamming": nearest[1],
                })
        if source_keys and accepted_source:
            for other, other_keys in accepted_source:
                overlap = source_keys & other_keys
                if overlap:
                    reasons.append("source_identity_candidate_duplicate")
                    duplicate_of.append({
                        "kind": "candidate",
                        "record_id": other["record_id"],
                        "uid": other.get("uid"),
                        "source_shard": other.get("source_shard"),
                        "source_fields": [field for field, _ in sorted(overlap)],
                    })
                    break
        reasons = sorted(set(reasons))
        # Deduplicate duplicate_of entries deterministically (keep hamming).
        unique_duplicates: list[dict[str, Any]] = []
        seen_duplicates: set[str] = set()
        for item in duplicate_of:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key not in seen_duplicates:
                seen_duplicates.add(key)
                unique_duplicates.append(item)
        duplicate_of = sorted(unique_duplicates, key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))
        has_hash_metadata = bool(sha_value or dhash_value is not None)
        if reasons:
            record["duplicate_status"] = "excluded_duplicate"
            record["duplicate_excluded"] = True
        else:
            record["duplicate_status"] = "unique" if has_hash_metadata else "not_evaluated_missing_metadata"
            record["duplicate_excluded"] = False
        record["duplicate_reasons"] = reasons
        record["duplicate_of"] = duplicate_of
        if record["schema_valid"] and not record["duplicate_excluded"]:
            accepted.append(record)
            if sha_value:
                accepted_by_sha.setdefault(sha_value, record)
            if dhash_value is not None:
                accepted_dhash.append((record, int(dhash_value)))
            if source_keys:
                accepted_source.append((record, source_keys))
        if reasons:
            exclusion_records.append({
                **_record_brief(record),
                "schema_valid": record["schema_valid"],
                "reasons": reasons,
                "duplicate_of": duplicate_of,
            })
    exclusion_records.sort(key=lambda item: (str(item.get("source_shard") or ""), str(item.get("record_id") or "")))
    reason_counts: Counter[str] = Counter()
    for item in exclusion_records:
        for reason in item["reasons"]:
            reason_counts[reason] += 1
    ref_sections = [ref_section_data[meta["name"]] for meta, _ in references]
    duplicate_report = {
        "schema": "r5_candidate_duplicate_report_v1",
        "generated_at_beijing": generated_at,
        "policy": {
            "dhash_threshold_le": threshold,
            "metrics": ["sha256_exact", "dhash64_hamming", "source_identity_pageid_title_url"],
            "dhash_algorithm": "same as R5-04 manifests: OpenCV reduced grayscale 9x8 adjacent-x 64-bit; values reused from manifest metadata",
            "reference_manifests_metadata_only": True,
            "old_reference_image_paths_opened": False,
            "candidate_original_files_deleted_or_modified": False,
            "canonical_priority": "schema_valid first, then deterministic (source_shard, uid, source_record_index); all duplicates retained in normalized_candidates.jsonl with exclusion status",
        },
        "references": [meta for meta, _ in references],
        "within_candidate": {
            "exact_sha256_groups": exact_groups,
            "near_pairs_le_threshold": near_pairs,
            "near_pairs_le_threshold_count": len(near_pairs),
            "exact_duplicate_group_count": len(exact_groups),
            "min_hamming": min((pair["hamming"] for pair in near_pairs), default=None),
            "nearest_pair": near_pairs[0] if near_pairs else None,
        },
        "reference_comparisons": ref_sections,
        "exclusion_records": exclusion_records,
        "counts": {
            "candidate_records_total": len(records),
            "exact_duplicate_groups_within_candidates": len(exact_groups),
            "near_duplicate_pairs_within_candidates_le_threshold": len(near_pairs),
            "duplicate_excluded_records_total": len(exclusion_records),
            "duplicate_excluded_schema_valid_records": sum(1 for item in exclusion_records if item.get("schema_valid")),
            "duplicate_excluded_schema_invalid_records": sum(1 for item in exclusion_records if not item.get("schema_valid")),
            "excluded_by_reason": dict(sorted(reason_counts.items())),
            "accepted_unique_schema_valid_count": len(accepted),
            "accepted_unique_record_ids": [item["record_id"] for item in accepted],
        },
    }
    dedup_summary = {
        "exclusion_records": exclusion_records,
        "accepted_record_ids": [item["record_id"] for item in accepted],
    }
    return duplicate_report, dedup_summary


# ---------------------------------------------------------------------------
# Split proposal draft
# ---------------------------------------------------------------------------


def validate_ratios(ratios: Mapping[str, Any] | None) -> dict[str, float]:
    if ratios is None:
        return dict(DEFAULT_RATIOS)
    if not isinstance(ratios, Mapping):
        raise ValueError("ratios 必须是 mapping")
    unknown = sorted(set(ratios) - set(SPLITS))
    if unknown:
        raise ValueError(f"未知 split 比例键: {unknown}; 允许键为 {list(SPLITS)}")
    missing = [split for split in SPLITS if split not in ratios]
    if missing:
        raise ValueError(f"缺少 split 比例键: {missing}; 需要 {list(SPLITS)}")
    normalized: dict[str, float] = {}
    for split in SPLITS:
        value = ratios[split]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"比例 {split} 必须是有限数值: {value!r}")
        number = float(value)
        if number < 0:
            raise ValueError(f"比例 {split} 不能为负: {number}")
        normalized[split] = number
    total = sum(normalized.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split 比例之和必须为 1.0（当前 {total}）")
    if total <= 0:
        raise ValueError("split 比例之和必须大于 0")
    return normalized


def _largest_remainder_targets(total: int, ratios: Mapping[str, float]) -> dict[str, int]:
    raw = {split: total * ratios[split] for split in SPLITS}
    floors = {split: int(math.floor(raw[split])) for split in SPLITS}
    remainder = total - sum(floors.values())
    order = sorted(
        SPLITS,
        key=lambda split: (-(raw[split] - floors[split]), SPLITS.index(split)),
    )
    for split in order:
        if remainder <= 0:
            break
        floors[split] += 1
        remainder -= 1
    return floors


def _primary_value(values: Sequence[Any], default: str = "") -> str:
    counts = Counter(value for value in values if isinstance(value, str) and value)
    if not counts:
        return default
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def build_split_proposal(
    usable_records: list[dict[str, Any]],
    *,
    ratios: Mapping[str, Any] | None,
    seed: int,
    generated_at: str,
    coverage: Mapping[str, Any],
    excluded_counts: Mapping[str, Any],
) -> dict[str, Any]:
    validated_ratios = validate_ratios(ratios)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed 必须为整数")
    tracks: dict[str, dict[str, Any]] = {}
    global_group_assignment: dict[str, list[tuple[str, str]]] = defaultdict(list)
    combined_split_counts: dict[str, dict[str, Any]] = {split: {"real_human": 0, "non_real": 0, "groups": 0} for split in SPLITS}
    cross_split_groups: list[str] = []

    for track in ("real_human", "non_real"):
        track_records = [record for record in usable_records if record.get("realness") == track]
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in track_records:
            groups[str(record["source_group_key"])].append(record)
        # Group profile and strata.
        group_entries: list[dict[str, Any]] = []
        for group_key, members in sorted(groups.items()):
            members_sorted = sorted(members, key=lambda r: (str(r.get("source_shard") or ""), str(r.get("uid") or ""), int(r.get("source_record_index") or 0)))
            primary_label = _primary_value([m.get("proposed_label") for m in members_sorted], "unknown")
            primary_subtype = _primary_value([m.get("subtype") for m in members_sorted], "unknown")
            stratum = f"{primary_label}|{primary_subtype}"
            group_entries.append({
                "group_key": group_key,
                "members": members_sorted,
                "size": len(members_sorted),
                "primary_label": primary_label,
                "primary_subtype": primary_subtype,
                "stratum": stratum,
            })
        strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entry in group_entries:
            strata[entry["stratum"]].append(entry)
        split_groups: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
        split_stratum_targets: dict[str, dict[str, int]] = {}
        for stratum in sorted(strata):
            entries = sorted(
                strata[stratum],
                key=lambda entry: (
                    -entry["size"],
                    _stable_hash(f"{seed}:{track}:{stratum}:{entry['group_key']}"),
                    entry["group_key"],
                ),
            )
            stratum_total = sum(entry["size"] for entry in entries)
            targets = _largest_remainder_targets(stratum_total, validated_ratios)
            split_stratum_targets[stratum] = {"total": stratum_total, "targets": targets}
            assigned_counts = {split: 0 for split in SPLITS}
            for entry in entries:
                # Greedy group-atomic allocation toward stratum targets: first
                # avoid overshooting a split's target, then fill splits with the
                # most remaining capacity (deterministic split-order tie-break).
                best_split = min(
                    SPLITS,
                    key=lambda split: (
                        max(0, assigned_counts[split] + entry["size"] - targets[split]),
                        -(targets[split] - assigned_counts[split]),
                        abs(assigned_counts[split] + entry["size"] - targets[split]),
                        SPLITS.index(split),
                    ),
                )
                split_groups[best_split].append(entry)
                assigned_counts[best_split] += entry["size"]
        # Build split sections.
        total_candidates = len(track_records)
        split_sections: dict[str, dict[str, Any]] = {}
        track_group_splits: dict[str, set[str]] = defaultdict(set)
        for split in SPLITS:
            entries = sorted(split_groups[split], key=lambda entry: entry["group_key"])
            records_in_split = sorted(
                [member for entry in entries for member in entry["members"]],
                key=lambda r: (str(r.get("source_shard") or ""), str(r.get("uid") or ""), int(r.get("source_record_index") or 0)),
            )
            for entry in entries:
                track_group_splits[entry["group_key"]].add(split)
                global_group_assignment[entry["group_key"]].append((track, split))
            count = len(records_in_split)
            split_sections[split] = {
                "count": count,
                "group_count": len(entries),
                "ratio_target_count": total_candidates * validated_ratios[split],
                "ratio_actual": (count / total_candidates) if total_candidates else 0.0,
                "groups": [entry["group_key"] for entry in entries],
                "records": [
                    {
                        "record_id": record["record_id"],
                        "uid": record.get("uid"),
                        "candidate_id": record.get("candidate_id"),
                        "source_shard": record.get("source_shard"),
                        "source_group_key": record.get("source_group_key"),
                        "proposed_label": record.get("proposed_label"),
                        "category": record.get("category"),
                        "subcategory": record.get("subcategory"),
                        "subtype": record.get("subtype"),
                        "realness": record.get("realness"),
                        "license": record.get("license"),
                        "license_family": record.get("license_family"),
                        "attribution_required": record.get("attribution_required"),
                        "sha256": record.get("sha256"),
                        "dhash64": record.get("dhash64"),
                        "path": record.get("path"),
                    }
                    for record in records_in_split
                ],
                "stratum": f"{track}",
                "counts": {
                    "by_label": dict(sorted(Counter(str(r.get("proposed_label")) for r in records_in_split).items())),
                    "by_subtype": dict(sorted(Counter(str(r.get("subtype")) for r in records_in_split).items())),
                    "by_license": dict(sorted(Counter(str(r.get("license")) for r in records_in_split).items())),
                    "by_shard": dict(sorted(Counter(str(r.get("source_shard")) for r in records_in_split).items())),
                    "by_attribution_required": dict(sorted(Counter(str(r.get("attribution_required")) for r in records_in_split).items())),
                },
            }
            combined_split_counts[split][track] = count
            combined_split_counts[split]["groups"] += len(entries)
        track_cross = sorted(group for group, splits in track_group_splits.items() if len(splits) > 1)
        tracks[track] = {
            "description": (
                "真实单人候选独立 track；wearing/not_wearing 可进入分类训练/开发/评估草案"
                if track == "real_human"
                else "非真人独立 track；仅 allowed label=unable_to_determine，不与真实 wearing/not_wearing 混计"
            ),
            "total_candidates": total_candidates,
            "total_groups": len(group_entries),
            "multi_member_groups": sum(1 for entry in group_entries if entry["size"] > 1),
            "split_ratio_targets": dict(validated_ratios),
            "split_group_isolation_verified": not track_cross,
            "tracks_are_separate": True,
            "splits": split_sections,
            "strata": split_stratum_targets,
            "notes": [] if total_candidates else ["本 track 当前无可用候选（缺口，未编造）。"],
        }
    # Global invariant checks.
    for group_key, assignments in global_group_assignment.items():
        distinct = sorted(set(assignments))
        if len(distinct) > 1:
            cross_split_groups.append(group_key)
    cross_split_groups = sorted(set(cross_split_groups))
    # Verify record assigned once and non-real never in real track.
    split_record_ids: list[str] = []
    for track_name, track_data in tracks.items():
        for split in SPLITS:
            for row in track_data["splits"][split]["records"]:
                split_record_ids.append(row["record_id"])
                if track_name == "real_human" and row.get("realness") != "real_human":
                    raise ValueError("non-real candidate leaked into real_human split")
                if track_name == "non_real" and row.get("realness") != "non_real":
                    raise ValueError("real candidate leaked into non_real split")
    if len(split_record_ids) != len(set(split_record_ids)):
        raise ValueError("split draft duplicate record assignment")
    if set(split_record_ids) != {record["record_id"] for record in usable_records}:
        raise ValueError("split draft does not assign every usable record exactly once")
    if cross_split_groups:
        raise ValueError(f"group isolation violated for groups: {cross_split_groups}")
    partial = coverage.get("snapshot_status") != "all_expected_families_complete_draft_snapshot"
    gaps: list[str] = []
    if partial:
        gaps.append("当前快照为部分覆盖（缺少/未完成分片清单见 dry_run_report.json）；划分仅为草案，不得当作正式冻结集或验收集。")
    if not any(tracks[track]["total_candidates"] for track in ("real_human", "non_real")):
        gaps.append("当前无可用真人/非真人候选。")
    for track in ("real_human", "non_real"):
        if tracks[track]["total_candidates"] == 0:
            gaps.append(f"{track} track 当前无可用候选。")
        elif tracks[track]["total_candidates"] < 10:
            gaps.append(f"{track} track 可用候选仅 {tracks[track]['total_candidates']} 条，统计功效不足，仅作占位草案。")
    gaps.append("新封存验收集尚未建立；sealed_test 仅为草案分桶，未冻结、未预登记、未评估。")
    gaps.append("R5-02/R5-03 建议的新独立 dev/val/新封存验收仍需在 R5-04 补齐、独立复核与 R5-01 稳定路径后另行冻结。")
    return {
        "schema": "r5_candidate_split_proposal_draft_v1",
        "generated_at_beijing": generated_at,
        "status": "draft_proposal_only_not_frozen_not_acceptance_set",
        "draft_only": True,
        "formal_freeze_performed": False,
        "new_sealed_test_claim": "sealed_test 桶仅为草案候选，不是已冻结/未触碰/可评估验收集",
        "parameters": {
            "seed": seed,
            "ratios": dict(validated_ratios),
            "default_ratios": dict(DEFAULT_RATIOS),
            "ratio_rationale": (
                "四路默认比例参考 R5-02 §4.4 约250张新池建议（train 120/250=0.48, dev 25/250=0.10, "
                "val 30/250=0.12, 新封存 test 75/250=0.30）；R5-03 的 60-70% train-only / 15-20% dev / "
                "15-20% 新封存口径可在扩采至约310张或经理批准时通过 ratios 显式调整。"
            ),
            "group_isolation": "source_group_key 整组只进入一个 split；同组不因成员标签/分片不同而拆分",
            "stratification": "按 track 内 (primary proposed_label, primary subtype) 分层，组为最小分配单元；确定性稳定哈希+seed 排序",
            "non_real_track": "单独 track 独立分配，不与 real_human 混组/混计/混 split 训练",
            "ratio_note": "组大小与分层约束下按最大余数目标贪心分配，实际计数可能偏离理论目标；小样本/部分快照仅作草案。",
        },
        "inputs": {
            "usable_candidates": len(usable_records),
            "coverage_status": coverage.get("snapshot_status"),
            "coverage_partial": partial,
            "excluded_from_split": dict(excluded_counts),
            "note": "仅 schema_valid 且未触发去重排除的候选进入草案；阻塞/重复记录保留在 normalized_candidates.jsonl 与错误/重复报告，不删除原件。",
        },
        "historical_boundary": {
            "old_eval_sets_not_used_as_new_train_or_tuning": [
                "course1000_v1 val",
                "course1000_v1 test",
                "challenge200_m2 dev",
                "challenge200_m2 holdout",
                "course300 val/test",
                "M5_realvideo",
            ],
            "old_sets_not_untouched_acceptance": [
                "course1000_v1 test（历史已访问/分析，禁止作为 Round5 新验收）",
                "challenge200_m2 holdout（历史已评估/残余分析，禁止作为 Round5 新验收）",
                "challenge200_m2 dev（历史规则探索/M3 训练已见）",
                "course300 val/test（历史已访问）",
                "M5_realvideo（历史已评估视频基线，不抽帧入训/不混图片分母）",
            ],
            "reference_manifests_used_for_dedup_only": True,
            "old_reference_image_paths_opened": False,
            "statement": (
                "本草案仅对 R5-04 新候选做 group 隔离划分；未把任何旧 val/test/holdout/course1000 test 并入训练或调参划分，"
                "也未将任何既有旧评估集宣称为未触碰验收。course1000_v1 train 700 仅作为既有 train-only 基础背景提及，未写入本草案 split。"
            ),
        },
        "splits": list(SPLITS),
        "tracks": tracks,
        "combined_summary": {
            "tracks_are_independent": True,
            "non_real_not_mixed_into_real_class_counts": True,
            "by_split_track": combined_split_counts,
            "note": "非真人计数仅单列在 non_real track，绝不并入 real_human 的 wearing/not_wearing 分母或类别统计。",
        },
        "invariants": {
            "all_usable_records_assigned_once": True,
            "all_source_groups_atomic_within_track": True,
            "cross_split_groups": cross_split_groups,
            "non_real_mixed_into_real_track_count": 0,
            "formal_freeze_written": False,
            "dataset_processed_written": False,
            "old_eval_sets_used_as_new_acceptance": False,
        },
        "gaps_and_caveats": gaps,
    }


# ---------------------------------------------------------------------------
# Review queue / readiness / report rendering
# ---------------------------------------------------------------------------


def _ambiguity_is_low_only(value: str) -> bool:
    text = value.strip().lower()
    if not text:
        return False
    if text in {"none", "n/a", "na", "null", "无", "不适用", "低", "low"}:
        return True
    if any(token in text for token in ("中", "高", "medium", "high", "低-中", "低中", "中-高")):
        return False
    return text.startswith(("低", "low", "none", "无"))


def build_review_queue(usable_records: list[dict[str, Any]]) -> dict[str, Any]:
    queue: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    for record in usable_records:
        self_check = record.get("self_check") if isinstance(record.get("self_check"), Mapping) else {}
        confidence_raw = record.get("review_confidence")
        if confidence_raw in (None, "") and isinstance(self_check, Mapping):
            confidence_raw = self_check.get("review_confidence")
        ambiguity_raw = record.get("ambiguity")
        if ambiguity_raw in (None, "") and isinstance(self_check, Mapping):
            ambiguity_raw = self_check.get("ambiguity")
        confidence = _stringify(confidence_raw)
        ambiguity = _stringify(ambiguity_raw)
        reasons: list[str] = []
        if record.get("realness") == "non_real":
            reasons.append("non_real_track_requires_independent_review")
        if confidence:
            if confidence.strip().lower() not in {"high", "低", "low"}:
                reasons.append("review_confidence_not_high")
        if ambiguity and not _ambiguity_is_low_only(ambiguity):
            reasons.append("ambiguity_not_low")
        if not confidence and not ambiguity:
            reasons.append("structured_review_fields_missing")
        if reasons:
            for reason in reasons:
                reason_counts[reason] += 1
            queue.append({
                "record_id": record["record_id"],
                "uid": record.get("uid"),
                "source_shard": record.get("source_shard"),
                "track": record.get("realness"),
                "proposed_label": record.get("proposed_label"),
                "subtype": record.get("subtype"),
                "reasons": reasons,
                "review_confidence": confidence or None,
                "ambiguity_excerpt": ambiguity[:160] if ambiguity else None,
                "review_status": record.get("review_status"),
            })
    queue.sort(key=lambda item: (str(item.get("track")), str(item.get("source_shard")), str(item.get("uid"))))
    return {
        "note": (
            "当前所有候选均来自 R5-04 单评审自检/提案，不是双盲双评；正式冻结前建议对边界/非真人/属性风险候选做独立第二遍复核。"
            "以下为按显式 self_check 字段与非真人 track 自动提取的复核队列，未自动改标签。"
        ),
        "total_flagged": len(queue),
        "by_reason": dict(sorted(reason_counts.items())),
        "items": queue,
    }


def _print_counter_table_row(label: str, counts: Mapping[str, Any]) -> str:
    if not counts:
        return f"| {label} | — |"
    rendered = "；".join(f"`{key}`={value}" for key, value in sorted(counts.items()))
    return f"| {label} | {rendered} |"


def _render_readiness_report(
    *,
    generated_at: str,
    merge_summary: Mapping[str, Any],
    error_report: Mapping[str, Any],
    duplicate_report: Mapping[str, Any],
    split_proposal: Mapping[str, Any],
    dry_run_report: Mapping[str, Any],
    review_queue: Mapping[str, Any],
    readiness: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Round5 R5-05/06 候选转换准备报告（仅草案，未冻结、未训练）")
    lines.append("")
    lines.append(f"- 生成时间（北京）：{generated_at}")
    lines.append("- 工作组：Round5 R5-05/06 训练数据转换准备工作组（实现子代理；未委派子代理）。")
    lines.append("- 工作目录：`F:\\ML_ppe_detectation`。")
    lines.append(f"- 状态：**{merge_summary.get('status')}**；仅 R5-04 候选元数据转换/校验/去重/划分草案；**不训练、不冻结新数据集、不运行模型/GPU/新推理/封存集评估**。")
    lines.append("- 唯一写入：`scripts/r5_candidate_convert.py`、`tests/test_r5_candidate_convert.py` 与显式指定的 `.cache/dataset_work/` 或 `results/` 输出目录（默认 `.cache/dataset_work/conversion/r5_05_06_data_prep/`）。已读取冻结/参考清单仅作元数据对照，未打开旧原图路径，未改 `weights/`、任何 `dataset/` 路径、R5-01/R5-04/其他组文件。")
    lines.append(f"- CPU-only 原因：{CPU_ONLY_REASON}")
    lines.append("")

    lines.append("## 1. 实际读取的分片与覆盖快照")
    lines.append("")
    coverage = merge_summary.get("coverage", {})
    lines.append(
        f"- 快照状态：`{coverage.get('snapshot_status')}`；有清单分片：{', '.join(f'`{x}`' for x in coverage.get('shards_with_manifest', [])) or '无'}；"
        f"无清单分片：{', '.join(f'`{x}`' for x in coverage.get('shards_without_manifest', [])) or '无'}。"
    )
    lines.append(
        f"- 预期分片族中缺失目录：{', '.join(f'`{x}`' for x in coverage.get('missing_directories', [])) or '无'}；"
        f"存在目录但缺清单的族：{', '.join(f'`{x}`' for x in coverage.get('missing_manifest_families', [])) or '无'}；"
        f"helpers 缺目录：{', '.join(f'`{x}`' for x in coverage.get('helper_families_missing_directory', [])) or '无'}；"
        f"helpers 缺清单：{', '.join(f'`{x}`' for x in coverage.get('helper_families_missing_manifest', [])) or '无'}。"
    )
    lines.append("- 未出现的 helper/分片目录按缺失如实记录，未编造任何候选、id、sha256 或 dhash。")
    lines.append("")
    lines.append("| 分片目录 | 族 | 角色 | 清单 | 格式 | 清单记录数 | 目标/声称 | 覆盖状态 | 备注 |")
    lines.append("|---|---|---|---|---|---:|---|---|---|")
    for info in dry_run_report.get("scanned_shard_directories", []):
        prog = info.get("progress") or {}
        target = prog.get("target_total")
        claimed = prog.get("claimed_actual_total")
        target_text = f"{target}" if target is not None else "未声明"
        claimed_text = f"{claimed}" if claimed is not None else "未声明"
        notes = "；".join(info.get("notes") or [])
        if len(notes) > 180:
            notes = notes[:180] + "…"
        lines.append(
            f"| `{info.get('source_shard')}` | {info.get('family')} | {info.get('role')} | "
            f"{'有' if info.get('manifest_found') else '无'} | {info.get('manifest_format') or '—'} | "
            f"{info.get('manifest_record_count_raw', 0)} | {target_text}/{claimed_text} | "
            f"`{info.get('coverage_status')}` | {notes or '—'} |"
        )
    lines.append("")
    lines.append("参考对照（仅 manifest 元数据，**未打开旧原图路径**）：")
    lines.append("")
    lines.append("| 参考集 | 清单路径 | manifest SHA-256（实际） | SHA 匹配预期 | 记录数 | 预期记录数 |")
    lines.append("|---|---|---|---|---:|---:|")
    for ref in duplicate_report.get("references", []):
        lines.append(
            f"| `{ref.get('name')}` | `{ref.get('path')}` | `{ref.get('manifest_sha256')}` | "
            f"{ref.get('sha256_matches_expected')} | {ref.get('records_count')} | {ref.get('expected_records')} |"
        )
    lines.append("")

    lines.append("## 2. 候选标准化、错误与可用统计")
    lines.append("")
    totals = merge_summary.get("counts", {})
    lines.append(
        f"- 从当前已出现且含清单的分片实际读入原始清单记录 **{dry_run_report.get('coverage', {}).get('records_loaded_raw', 0)}** 条，"
        f"标准化记录 **{totals.get('records_normalized_total', 0)}** 条；schema 有效 **{totals.get('schema_valid_total', 0)}**，"
        f"schema 阻塞 **{totals.get('schema_blocked_total', 0)}**（阻塞错误条目 {error_report.get('summary', {}).get('blocking_error_entries', 0)}，"
        f"警告条目 {error_report.get('summary', {}).get('warning_entries', 0)}）。"
    )
    lines.append(
        f"- 去重后可用候选 **{totals.get('usable_total', 0)}** 条："
        f"`real_human`={totals.get('usable_by_track', {}).get('real_human', 0)}，"
        f"`non_real`={totals.get('usable_by_track', {}).get('non_real', 0)}；"
        f"重复/近重复/同源排除（schema 有效）={duplicate_report.get('counts', {}).get('duplicate_excluded_schema_valid_records', 0)} 条。"
    )
    lines.append("- 所有载入记录（含阻塞与重复排除者）均保留在 `normalized_candidates.jsonl`，不静默丢弃、不删除候选原文件；错误详情见 `schema_errors.json` / `errors.json`。")
    lines.append("- 已适配的 R5-04 schema 变体包括：JSON/JSONL 清单、`proposed_label`（中文）+`proposed_label_code`、`label`、`candidate_category`/`subcategory`/`subsubcategory`/`subtype`、`license_evidence`/`license_evidence_path`、`wikitext_evidence`、`dhash`/`dhash64` 十进制字符串/`dhash64_int`/`dhash_hex`、`path`/`local_image_path`、`source_url`/`source_page_url`/`source_page`、`author`/`artist`、顶层 `review_confidence`/`review_method`/`review_note`/`status`（无嵌套 `self_check` 时归一化审查状态）。无显式 realness 但存在具体类别且无任何非真人信号时规范化为 `real_human` 并记非阻塞警告，须在独立复核中确认；任何非真人标记/类别始终优先并触发标签不变量。")
    lines.append("")
    stats = merge_summary.get("usable_stats", {})
    lines.append("### 2.1 可用候选统计（按子类 × 标签 × 许可 × 分片）")
    lines.append("")
    lines.append("| 子类 subtype | 标签 proposed_label | 许可 license | 分片 source_shard | track | 数量 |")
    lines.append("|---|---|---|---|---|---:|")
    combo_rows = stats.get("by_subtype_label_license_shard", [])
    if combo_rows:
        for row in combo_rows:
            lines.append(
                f"| `{row.get('subtype')}` | `{row.get('proposed_label')}` | `{row.get('license')}` | "
                f"`{row.get('source_shard')}` | `{row.get('track')}` | {row.get('count')} |"
            )
    else:
        lines.append("| — | — | — | — | — | 0 |")
    lines.append("")
    lines.append(
        "- 按 track："
        + "；".join(f"`{k}`={v}" for k, v in sorted(stats.get("by_track", {}).items()))
        + "。非真人仅单列，不并入真人 wearing/not_wearing 计数。"
    )
    lines.append(
        "- 按标签："
        + "；".join(f"`{k}`={v}" for k, v in sorted(stats.get("by_label", {}).items()))
        + "。按许可："
        + "；".join(f"`{k}`={v}" for k, v in sorted(stats.get("by_license", {}).items()))
        + "。"
    )
    lines.append(
        "- 许可/署名义务：可用候选中 `attribution_required=true` "
        f"{stats.get('attribution_required_true', 0)} 条（按许可：{json.dumps(stats.get('attribution_required_true_by_license', {}), ensure_ascii=False, sort_keys=True)}）；"
        "正式训练/展示/分发需保留 author/credit/source_url/license/license_url/证据路径与相同方式共享等义务。"
    )
    lines.append("")
    lines.append("### 2.2 阻塞错误与警告汇总")
    lines.append("")
    err_by_code = error_report.get("summary", {}).get("errors_by_code", {})
    if err_by_code:
        lines.append("| 错误代码 | 条目数 |")
        lines.append("|---|---:|")
        for code, count in sorted(err_by_code.items()):
            lines.append(f"| `{code}` | {count} |")
    else:
        lines.append("- 无 schema 错误/警告条目。")
    lines.append("")
    if error_report.get("errors"):
        lines.append("错误明细（含记录/字段，最多列出前 50 条；完整见 `schema_errors.json`）：")
        lines.append("")
        lines.append("| record_id | uid | 分片 | 代码 | 级别 | 字段 | 说明 |")
        lines.append("|---|---|---|---|---|---|---|")
        for error in error_report.get("errors", [])[:50]:
            message = str(error.get("message") or "").replace("|", "\\|")
            lines.append(
                f"| `{error.get('record_id') or '—'}` | `{error.get('uid') or '—'}` | `{error.get('source_shard') or '—'}` | "
                f"`{error.get('code')}` | {error.get('severity')} | `{error.get('field') or '—'}` | {message[:180]} |"
            )
        if len(error_report.get("errors", [])) > 50:
            lines.append(f"| … | … | … | … | … | … | 其余 {len(error_report['errors']) - 50} 条见 JSON |")
        lines.append("")

    lines.append("## 3. 去重与跨集合检查")
    lines.append("")
    dup_counts = duplicate_report.get("counts", {})
    within = duplicate_report.get("within_candidate", {})
    lines.append(
        f"- 规则：SHA-256 精确 + dHash64 汉明距离 ≤ {duplicate_report.get('policy', {}).get('dhash_threshold_le')} + 同源身份"
        "（pageid/title/source_url，仅用清单元数据）；与 course1000_v1/challenge200 对照复用其 manifest SHA/dHash 字段，"
        "**未打开旧原图路径**；不删除/不改写候选原文件。"
    )
    lines.append(
        f"- 候选内部：精确重复组 {dup_counts.get('exact_duplicate_groups_within_candidates', 0)} 个；"
        f"dHash ≤6 近重复对 {dup_counts.get('near_duplicate_pairs_within_candidates_le_threshold', 0)} 对；"
        f"最小汉明距离 {within.get('min_hamming')}（最近对：`{within.get('nearest_pair')}`）。"
    )
    for section in duplicate_report.get("reference_comparisons", []):
        lines.append(
            f"- 对照 `{section.get('metadata', {}).get('name')}`："
            f"SHA 精确匹配候选 {section.get('exact_match_candidate_count', 0)}，"
            f"dHash ≤6 匹配候选 {section.get('dhash_match_candidate_count', 0)}，"
            f"同源匹配候选 {section.get('source_match_candidate_count', 0)}，"
            f"最小汉明距离 {section.get('min_hamming')}（最近：`{section.get('nearest')}`）。"
        )
    lines.append(
        f"- 去重排除记录共 {dup_counts.get('duplicate_excluded_records_total', 0)} 条（其中 schema 有效 {dup_counts.get('duplicate_excluded_schema_valid_records', 0)} 条）；"
        f"按原因：{json.dumps(dup_counts.get('excluded_by_reason', {}), ensure_ascii=False, sort_keys=True)}。"
    )
    lines.append("- 去重排除记录保留原件并在 `normalized_candidates.jsonl` 标记 `duplicate_status=excluded_duplicate` / `duplicate_reasons` / `duplicate_of`；完整对/组见 `duplicate_report.json`。")
    lines.append("")

    lines.append("## 4. 分组隔离划分草案（未冻结）")
    lines.append("")
    params = split_proposal.get("parameters", {})
    lines.append(
        f"- 状态：`{split_proposal.get('status')}`；**不是正式冻结集、不是新验收集**；"
        f"默认比例 {json.dumps(params.get('ratios', {}), ensure_ascii=False, sort_keys=True)}（{params.get('ratio_rationale')}）。"
    )
    lines.append(f"- 种子：{params.get('seed')}；{params.get('group_isolation')}；{params.get('non_real_track')}。")
    lines.append(f"- 历史边界：{split_proposal.get('historical_boundary', {}).get('statement')}")
    lines.append("")
    lines.append("| track | split | 候选数 | 组数 | 比例（目标/实际） | 标签计数 | 许可计数 |")
    lines.append("|---|---|---:|---:|---|---|---|")
    for track_name in ("real_human", "non_real"):
        track_data = split_proposal.get("tracks", {}).get(track_name, {})
        for split in SPLITS:
            section = track_data.get("splits", {}).get(split, {})
            target_count = section.get("ratio_target_count", 0)
            target_ratio = params.get("ratios", {}).get(split, 0)
            counts = section.get("counts", {})
            lines.append(
                f"| `{track_name}` | `{split}` | {section.get('count', 0)} | {section.get('group_count', 0)} | "
                f"{target_ratio:.2f}/{section.get('ratio_actual', 0):.2f} (目标≈{target_count:.1f}) | "
                f"{json.dumps(counts.get('by_label', {}), ensure_ascii=False, sort_keys=True)} | "
                f"{json.dumps(counts.get('by_license', {}), ensure_ascii=False, sort_keys=True)} |"
            )
    lines.append("")
    lines.append(
        "- 组隔离不变量："
        f"跨 split 组={split_proposal.get('invariants', {}).get('cross_split_groups', [])}；"
        f"非真人混入真人 track={split_proposal.get('invariants', {}).get('non_real_mixed_into_real_track_count', 0)}；"
        "每条可用候选仅分配一次。"
    )
    lines.append("- 缺口/注意事项：")
    for gap in split_proposal.get("gaps_and_caveats", []):
        lines.append(f"  - {gap}")
    lines.append("")

    lines.append("## 5. 需人工/独立复核的候选")
    lines.append("")
    lines.append(f"- {review_queue.get('note')}")
    lines.append(
        f"- 自动标记复核队列 **{review_queue.get('total_flagged', 0)}** 条；按原因："
        f"{json.dumps(review_queue.get('by_reason', {}), ensure_ascii=False, sort_keys=True)}。"
    )
    items = review_queue.get("items", [])
    if items:
        lines.append("- 复核队列（uid / 原因 / 置信度 / 歧义摘要；完整结构见 `merge_summary.json`）：")
        for item in items:
            lines.append(
                f"  - `{item.get('source_shard')}` `{item.get('uid')}`（{item.get('track')} / {item.get('proposed_label')} / {item.get('subtype')}）"
                f"：reasons={','.join(item.get('reasons', []))}；confidence={item.get('review_confidence') or '—'}；"
                f"ambiguity={item.get('ambiguity_excerpt') or '—'}"
            )
    else:
        lines.append("- 当前无自动提取的复核队列项；所有候选在冻结前仍需独立第二评审抽检，不得仅凭单评审自检冻结。")
    lines.append("")

    lines.append("## 6. 下游 E09/E11/E12 就绪条件与当前缺口")
    lines.append("")
    lines.append(f"- 总体状态：`{readiness.get('overall_status')}`；**E09/E11/E12 当前均不就绪，禁止启动训练/调参/封存集评估**。")
    for key, title in (("e09", "E09 困难样本"), ("e11", "E11 真人判断/有效性门控"), ("e12", "E12 综合方案"), ("e10", "E10 反向排除（可选条件）")):
        entry = readiness.get(key, {})
        lines.append(f"### {title}：`{entry.get('status')}`")
        lines.append(f"- 就绪：`{entry.get('ready')}`。")
        lines.append("- 前置条件：")
        for requirement in entry.get("requirements", []):
            lines.append(f"  - {requirement}")
        lines.append("- 当前缺口/阻断：")
        for gap in entry.get("current_gaps", []):
            lines.append(f"  - {gap}")
        lines.append("")
    lines.append("### 建议下一步")
    lines.append("")
    for index, step in enumerate(readiness.get("next_steps", []), start=1):
        lines.append(f"{index}. {step}")
    lines.append("")

    lines.append("## 7. 边界、交付索引与自检")
    lines.append("")
    lines.append("- 本轮未运行训练、GPU、新推理、封存集评估；未修改 `weights/`、`dataset/processed/`、`dataset/raw/`、`docs/`、R5-01/R5-04/R5-07/既有 R5-05 模块与测试；未执行 git commit/push/remote/SSH；未委派子代理。")
    lines.append("- 只读声明：参考集仅读取 manifest JSON 并计算 manifest 文件 SHA-256；未解析/打开其内 `path` 指向的旧原图；候选图仅做存在性与字节数 stat，未解码像素、未重算像素 SHA（最终冻结前应另行只读校验）。")
    lines.append("- 交付索引（本目录）：`normalized_candidates.jsonl`、`merge_summary.json`、`duplicate_report.json`、`schema_errors.json`、`errors.json`、`split_proposal_draft.json`、`dry_run_report.json`、`candidate_readiness_report.md`、`progress.json`。")
    lines.append("- 代码/测试（新增独立文件）：`scripts/r5_candidate_convert.py`、`tests/test_r5_candidate_convert.py`。")
    lines.append("")
    return "\n".join(lines)


def build_readiness_assessment(
    *,
    merge_summary: Mapping[str, Any],
    error_report: Mapping[str, Any],
    duplicate_report: Mapping[str, Any],
    split_proposal: Mapping[str, Any],
    coverage: Mapping[str, Any],
    review_queue: Mapping[str, Any],
) -> dict[str, Any]:
    counts = merge_summary.get("counts", {})
    usable_total = counts.get("usable_total", 0)
    real_total = counts.get("usable_by_track", {}).get("real_human", 0)
    non_real_total = counts.get("usable_by_track", {}).get("non_real", 0)
    blocking = error_report.get("summary", {}).get("blocking_error_entries", 0)
    partial = coverage.get("snapshot_status") != "all_expected_families_complete_draft_snapshot"
    shards_with_manifest = coverage.get("shards_with_manifest", [])
    shards_without = coverage.get("shards_without_manifest", [])
    missing_manifest_families = coverage.get("missing_manifest_families", [])
    shard_summary = merge_summary.get("shard_summary", [])
    shard_c_usable = next(
        (entry.get("records_usable", 0) for entry in shard_summary if entry.get("source_shard") == "shardC"),
        0,
    )
    common_gaps: list[str] = []
    if partial:
        common_gaps.append(
            f"当前仅为部分快照：有清单分片 {shards_with_manifest}；无清单/未完成分片 {shards_without}；"
            f"缺失清单的预期分片族 {missing_manifest_families}；候选未齐，工具需在分片完成后重跑并审计。"
        )
    if blocking:
        common_gaps.append(f"存在 {blocking} 条 schema/许可/非真人标签阻塞错误条目，必须先修复/独立裁决，不能进入训练或冻结。")
    if counts.get("usable_total", 0) == 0:
        common_gaps.append("当前可用候选为 0。")
    common_gaps.append(
        f"所有当前候选仅有单评审自检/提案（含非真人 {non_real_total} 条），尚未完成独立第二评审/边界裁决与冻结签字。"
    )
    common_gaps.append("R5-01 路径迁移后新数据只读派生视图/稳定路径接入尚未完成（本工具不写正式视图）。")
    common_gaps.append("尚无新独立验收集的正式冻结 manifest、分组映射、时间、许可证据与一次性预登记；sealed_test 仅为草案分桶。")

    e09_gaps = list(common_gaps) + [
        f"新 train-only 显式 subtype/困难层可用真人候选当前仅 {real_total} 条且来自部分快照，远不足以覆盖透明防护侧脸/低头/反光/小脸、着色/焊接/激光、复合 PPE、太阳镜/眼镜+口罩、面屏/口罩语义、运动透明镜、额头护目镜、黑白/高调/色偏等分层。",
        "必须按组隔离冻结新 train-only、独立新 dev/val 与新封存验收，并满足每 subtype ≥3 独立 group 等 E09 选择器前置；禁止退回 E04 式 in-sample 小样本复制，禁止用旧 val/test/M2/course300/M5。",
    ]
    e11_gaps = list(common_gaps) + [
        f"非真人独立 track 当前可用 {non_real_total} 条（其中 shardC 可用 {shard_c_usable} 条；R5-04 最低目标 50），低于 R5-03/E11b 建议的 150–250 独立组；且全部为单评审，尚无多域困难真人（gate 误拒域：黑白/高调/色偏/暗光/小脸贴顶/侧脸/头罩等）新数据。",
        "E11 先做 CPU 规则 v2 可在新独立 dev 就绪后开展，但当前无已冻结的新独立 dev/新封存；禁止用 dev19/M2 holdout/course1000 test 调阈值或恢复旧 M3 learned 权重。",
    ]
    e12_gaps = list(common_gaps) + [
        "尚无通过预登记 dev 证据门槛的 E07/E09/E10/E11 组件组合；无新 train-only/独立 dev/新封存冻结数据，不得启动多种子综合或封存评估。",
    ]
    e10_gaps = list(common_gaps) + [
        "本轮未评估反向三臂策略；新普通眼镜/太阳镜/眼镜+口罩/运动镜与复合 PPE 正例数据未齐，且无独立 dev 可用于净收益判断；保持生产默认，不训练候选反向权重。",
    ]
    readiness = {
        "schema": "r5_candidate_readiness_v1",
        "generated_at_beijing": merge_summary.get("generated_at_beijing"),
        "overall_status": "not_ready_blocked_partial_draft_snapshot",
        "formal_new_dataset_frozen": False,
        "new_acceptance_set_ready": False,
        "current_snapshot": {
            "usable_total": usable_total,
            "real_human": real_total,
            "non_real": non_real_total,
            "partial_snapshot": partial,
            "blocking_error_entries": blocking,
            "duplicate_excluded_schema_valid": duplicate_report.get("counts", {}).get("duplicate_excluded_schema_valid_records", 0),
            "review_queue_flagged": review_queue.get("total_flagged", 0),
        },
        "e07": {
            "status": "out_of_scope_candidate_conversion_task_existing_data_only",
            "ready": False,
            "requirements": ["E07 仅用 course1000_v1 train 增强、val 开发筛选；最终发布验收仍需独立新封存验收集与预登记。"],
            "current_gaps": ["本轮不执行 E07、不训练、不评估旧 val/test；新独立封存验收集未冻结。"],
        },
        "e09": {
            "status": "blocked_not_ready",
            "ready": False,
            "requirements": [
                "新 train-only 显式 subtype/可见性/许可/分组的新数据（总可用候选与各关键困难域配额达标，组隔离）",
                "独立新 dev/val 与预登记开发门槛；新独立封存验收集冻结",
                "Round5 runner 支持新数据版本、subtype、group-OOF 与受控过采样（本工具不训练）",
                "独立复核关键边界标签且不修改旧冻结标签",
            ],
            "current_gaps": e09_gaps,
        },
        "e10": {
            "status": "blocked_optional_not_ready",
            "ready": False,
            "requirements": [
                "新 train-only 普通眼镜/太阳镜/眼镜+口罩/运动透明与防护/复合正例分层数据",
                "独立新 dev 与三臂 OFF/legacy/candidate 评估沙箱；预登记阈值",
                "仅在 dev 净收益且不低于 legacy/OFF 时才考虑重训候选反向权重",
            ],
            "current_gaps": e10_gaps,
        },
        "e11": {
            "status": "blocked_not_ready",
            "ready": False,
            "requirements": [
                "独立非真人 track 多类别数据（写实雕塑/人偶/3D/插画/动物/无脸等）与多域正常真人门控通过性数据，train-only/独立 dev/新封存按组隔离",
                "新非真人拒识 ≥95% 且 0 verdict；正常真人覆盖 ≥95%、train pass-through 护栏；不使用旧 dev19/holdout/test 调阈值",
                "先 CPU rules-v2 多线索/相对特征重构与 pass-through 审计；learned/detector 仅在规则不达标且数据足够时另行审批",
            ],
            "current_gaps": e11_gaps,
        },
        "e12": {
            "status": "blocked_not_ready",
            "ready": False,
            "requirements": [
                "至少一个 E07–E11 组件通过预登记开发证据门槛且经理批准组合",
                "新 train-only 数据、独立 dev 与新封存验收集均已冻结，固定 seeds 42/123/777 预登记",
                "多种子均值达标且最差 seed 护栏通过后，选单一候选，新封存仅 claim-test 一次",
            ],
            "current_gaps": e12_gaps,
        },
        "next_steps": [
            "等待 R5-04 其余分片/helpers（shardA 补齐、shardB/B2/B3、shardD/D1、shardE/E1 等）写出 candidates_manifest.json/jsonl 后重跑本工具；对无清单/缺失目录保持缺口记录，不编造。",
            "逐条处理 schema_errors/errors（许可证据、字段缺失、非真人标签等）；若出现跨分片 SHA/dHash/同源重复，按 duplicate_report 裁决保留 canonical 记录并保留原件，不删候选。",
            "对候选（尤其全部非真人 track、边界/中高歧义与需署名样本）安排独立第二评审/标签裁决；重点复核非真人眼镜/雕塑/硬样例、透明/侧翼/复合 PPE、普通眼镜+口罩/太阳镜与色偏/黑白边界；保留双评审记录后再冻结。",
            "由经理确定最终扩采规模（E11 非真人与困难真人建议、新独立 dev ≥150–250、新封存 ≥200–300 或按 R5-02 250/310 方案）与四路比例（可经 --ratios 调整）；仅在本工具草案基础上另建正式冻结流程。",
            "R5-01 路径稳定后，在正式转换/冻结步骤复算候选文件 SHA-256/尺寸/解码并写入新 manifest（本草案不做像素改写，不写 dataset/processed）；冻结时保留许可/署名/分组/来源证据。",
            "E09/E11/E12 启动前先冻结独立 dev/新封存与预登记、接入 Round5 runner/一次性守卫；E11 优先 CPU rules-v2，E09 禁止退回 E04 in-sample，E12 仅组合已入选组件；本轮不训练、不评估任何封存集。",
        ],
    }
    return readiness


# ---------------------------------------------------------------------------
# Output orchestration
# ---------------------------------------------------------------------------


def _guard_output_dir(output_dir: Path, candidates_root: Path, base: Path) -> Path:
    candidates_resolved = candidates_root.resolve()
    resolved = ds_io.assert_writable_output(
        output_dir, base=base.resolve(), label="candidate conversion output"
    )
    if resolved == candidates_resolved or candidates_resolved in resolved.parents:
        raise ValueError(f"Refusing to write inside R5-04 candidates root: {resolved}")
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {resolved}")
    return resolved


def _counter_dict(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def _build_usable_stats(usable: list[dict[str, Any]]) -> dict[str, Any]:
    combo: Counter[tuple[str, str, str, str, str]] = Counter()
    for record in usable:
        combo[(
            str(record.get("subtype")),
            str(record.get("proposed_label")),
            str(record.get("license")),
            str(record.get("source_shard")),
            str(record.get("realness")),
        )] += 1
    by_combo = [
        {
            "subtype": subtype,
            "proposed_label": label,
            "license": license_value,
            "source_shard": shard,
            "track": track,
            "count": count,
        }
        for (subtype, label, license_value, shard, track), count in sorted(combo.items())
    ]
    by_track_label: Counter[str] = Counter()
    for record in usable:
        by_track_label[f"{record.get('realness')}:{record.get('proposed_label')}"] += 1
    attr_true = [record for record in usable if record.get("attribution_required") is True]
    return {
        "total": len(usable),
        "by_subtype_label_license_shard": by_combo,
        "by_track": _counter_dict(record.get("realness") for record in usable),
        "by_track_label": dict(sorted(by_track_label.items())),
        "by_label": _counter_dict(record.get("proposed_label") for record in usable),
        "by_subtype": _counter_dict(record.get("subtype") for record in usable),
        "by_category": _counter_dict(record.get("category") for record in usable),
        "by_license": _counter_dict(record.get("license") for record in usable),
        "by_license_family": _counter_dict(record.get("license_family") for record in usable),
        "by_shard": _counter_dict(record.get("source_shard") for record in usable),
        "by_shard_track": _counter_dict(f"{record.get('source_shard')}:{record.get('realness')}" for record in usable),
        "attribution_required_true": len(attr_true),
        "attribution_required_true_by_license": _counter_dict(record.get("license") for record in attr_true),
    }


def _public_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the normalized JSONL record (drop internal error list)."""
    excluded_keys = {"_errors"}
    return {key: value for key, value in record.items() if key not in excluded_keys}


def run_conversion(
    *,
    candidates_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    reference_manifests: Sequence[Mapping[str, Any]] | None = None,
    ratios: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    write: bool = False,
    base: str | Path | None = None,
) -> dict[str, Any]:
    """Run metadata conversion/dedup/split draft; write drafts only when write=True."""
    base_path = Path(base).resolve() if base is not None else ROOT
    candidates_path = _resolve_input_path(candidates_root or DEFAULT_CANDIDATES_ROOT, base_path)
    output_path = _resolve_input_path(output_dir or DEFAULT_OUTPUT_DIR, base_path)
    validated_ratios = validate_ratios(ratios)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed 必须为整数")
    if isinstance(dhash_threshold, bool) or not isinstance(dhash_threshold, int) or not 0 <= dhash_threshold <= 64:
        raise ValueError("dhash_threshold 必须为 0..64 的整数")
    ref_specs: list[Mapping[str, Any]] = list(reference_manifests) if reference_manifests is not None else list(DEFAULT_REFERENCE_MANIFESTS)
    references: list[tuple[dict[str, Any], list[dict[str, Any]]]] = [
        load_reference_manifest(spec, base_path) for spec in ref_specs
    ]
    if write:
        _guard_output_dir(output_path, candidates_path, base_path)
    generated_at = beijing_now()

    records, shard_infos, load_errors, coverage, _raw_items = _load_all_records(candidates_path, base_path)
    _post_validate_records(records)
    error_report = _build_error_report(records, load_errors, generated_at)
    duplicate_report, dedup_summary = deduplicate_records(records, references, dhash_threshold, generated_at)
    for record in records:
        record["eligible_for_split"] = bool(record["schema_valid"] and not record["duplicate_excluded"])
        if record["eligible_for_split"]:
            if record.get("realness") not in {"real_human", "non_real"}:
                raise ValueError(f"Eligible record has invalid realness/track: {record['record_id']}")
        else:
            record["split"] = None
            record["split_track"] = None
        # Ensure deterministic default fields exist for all normalized rows.
        record.setdefault("split", None)
        record.setdefault("split_track", None)

    usable = [record for record in records if record["eligible_for_split"]]

    # Update per-shard loaded/schema/usable counts & share coverage snapshot.
    by_shard_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_shard_records[record["source_shard"]].append(record)
    for info in shard_infos:
        shard_records = by_shard_records.get(info["source_shard"], [])
        info["records_normalized"] = len(shard_records)
        info["records_schema_valid"] = sum(1 for r in shard_records if r["schema_valid"])
        info["records_usable"] = sum(1 for r in shard_records if r["eligible_for_split"])
        info["records_schema_blocked"] = sum(1 for r in shard_records if not r["schema_valid"])
        info["records_duplicate_excluded"] = sum(
            1 for r in shard_records if r["schema_valid"] and r["duplicate_excluded"]
        )
    # Refresh coverage with post-normalization shard counts? Keep snapshot coverage intact; add loaded total.
    coverage["records_loaded_raw"] = len(records)

    excluded_counts = {
        "schema_blocked": sum(1 for r in records if not r["schema_valid"]),
        "duplicate_excluded_schema_valid": sum(1 for r in records if r["schema_valid"] and r["duplicate_excluded"]),
        "not_assigned_total": len(records) - len(usable),
    }
    split_proposal = build_split_proposal(
        usable,
        ratios=validated_ratios,
        seed=seed,
        generated_at=generated_at,
        coverage=coverage,
        excluded_counts=excluded_counts,
    )
    # Attach split assignment back to normalized records for downstream review.
    for track_name, track_data in split_proposal["tracks"].items():
        for split_name in SPLITS:
            section = track_data["splits"][split_name]
            for row in section["records"]:
                matched = next((record for record in records if record["record_id"] == row["record_id"]), None)
                if matched is not None:
                    matched["split"] = split_name
                    matched["split_track"] = track_name

    usable_stats = _build_usable_stats(usable)
    review_queue = build_review_queue(usable)

    # Counts and group summary.
    group_keys_usable = {str(record["source_group_key"]) for record in usable}
    groups_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in usable:
        groups_by_key[str(record["source_group_key"])].append(record)
    cross_shard_groups = {
        group: sorted({m["source_shard"] for m in members})
        for group, members in groups_by_key.items()
        if len({m["source_shard"] for m in members}) > 1
    }
    if split_proposal["invariants"]["all_source_groups_atomic_within_track"]:
        # Ensure group records are all in one split per track (verified by builder).
        pass
    shard_summary = []
    for info in shard_infos:
        shard_records = by_shard_records.get(info["source_shard"], [])
        shard_summary.append({
            "source_shard": info["source_shard"],
            "family": info["family"],
            "role": info["role"],
            "manifest_found": info["manifest_found"],
            "manifest_path": info["manifest_path"],
            "manifest_format": info["manifest_format"],
            "manifest_sha256": info["manifest_sha256"],
            "manifest_record_count_raw": info["manifest_record_count_raw"],
            "records_normalized": len(shard_records),
            "records_schema_valid": sum(1 for r in shard_records if r["schema_valid"]),
            "records_schema_blocked": sum(1 for r in shard_records if not r["schema_valid"]),
            "records_duplicate_excluded_schema_valid": sum(1 for r in shard_records if r["schema_valid"] and r["duplicate_excluded"]),
            "records_usable": sum(1 for r in shard_records if r["eligible_for_split"]),
            "usable_by_track": _counter_dict(r.get("realness") for r in shard_records if r["eligible_for_split"]),
            "usable_by_label": _counter_dict(r.get("proposed_label") for r in shard_records if r["eligible_for_split"]),
            "coverage_status": info["coverage_status"],
            "coverage_complete": info["coverage_complete"],
            "progress": info.get("progress"),
        })
    load_error_entries = int(error_report["summary"]["blocking_error_entries"]) - sum(
        1 for record in records for error in record["_errors"] if error.get("severity") == "blocking"
    )
    counts = {
        "records_loaded_raw": coverage["records_loaded_raw"],
        "normalized_total": len(records),
        "schema_valid_total": sum(1 for r in records if r["schema_valid"]),
        "schema_blocked_total": sum(1 for r in records if not r["schema_valid"]),
        "warning_records_total": sum(1 for r in records if r["warnings"]),
        "duplicate_excluded_schema_valid_total": sum(1 for r in records if r["schema_valid"] and r["duplicate_excluded"]),
        "usable_total": len(usable),
        "usable_by_track": usable_stats["by_track"],
        "usable_by_label": usable_stats["by_label"],
        "usable_by_shard": usable_stats["by_shard"],
        "usable_by_subtype": usable_stats["by_subtype"],
        "usable_by_license": usable_stats["by_license"],
        "excluded_from_split": excluded_counts,
        "load_error_entries": load_error_entries,
    }
    merge_summary = {
        "schema": "r5_candidate_merge_summary_v1",
        "generated_at_beijing": generated_at,
        "status": (
            "draft_partial_snapshot_not_frozen"
            if coverage.get("snapshot_status") != "all_expected_families_complete_draft_snapshot"
            else "draft_full_manifest_snapshot_not_frozen"
        ),
        "draft_only": True,
        "formal_freeze_performed": False,
        "training_performed": False,
        "gpu_used": False,
        "inference_performed": False,
        "inputs": {
            "candidates_root": _display_path(candidates_path, base_path),
            "reference_manifests": [meta for meta, _ in references],
            "old_reference_image_paths_opened": False,
        },
        "coverage": coverage,
        "counts": counts,
        "usable_stats": usable_stats,
        "rejection_stats": {
            "schema_blocked_by_error_code": {
                code: sum(1 for record in records if code in record["blocking_errors"])
                for code in sorted({code for record in records for code in record["blocking_errors"]})
            },
            "warnings_by_code": {
                code: sum(1 for record in records if code in record["warnings"])
                for code in sorted({code for record in records for code in record["warnings"]})
            },
            "duplicate_excluded_by_reason": duplicate_report["counts"]["excluded_by_reason"],
        },
        "shard_summary": shard_summary,
        "group_summary": {
            "usable_groups_total": len(group_keys_usable),
            "multi_member_groups": sum(1 for members in groups_by_key.values() if len(members) > 1),
            "cross_shard_group_keys": cross_shard_groups,
            "cross_shard_group_count": len(cross_shard_groups),
            "by_track": {
                track: {
                    "records": sum(1 for r in usable if r["realness"] == track),
                    "groups": len({r["source_group_key"] for r in usable if r["realness"] == track}),
                }
                for track in ("real_human", "non_real")
            },
            "note": "source_group_key 缺失为阻塞错误；跨分片同组会在草案划分中按整组处理并列入 cross_shard_group_keys。",
        },
        "duplicate_summary": {
            "candidate_exact_duplicate_groups": duplicate_report["counts"]["exact_duplicate_groups_within_candidates"],
            "candidate_near_duplicate_pairs_le_threshold": duplicate_report["counts"]["near_duplicate_pairs_within_candidates_le_threshold"],
            "duplicate_excluded_records_total": duplicate_report["counts"]["duplicate_excluded_records_total"],
            "duplicate_excluded_schema_valid": duplicate_report["counts"]["duplicate_excluded_schema_valid_records"],
            "excluded_by_reason": duplicate_report["counts"]["excluded_by_reason"],
            "reference_min_hamming": {
                section["metadata"]["name"]: section.get("min_hamming")
                for section in duplicate_report.get("reference_comparisons", [])
            },
            "report_file": "duplicate_report.json",
        },
        "review_summary": {
            "total_flagged": review_queue["total_flagged"],
            "by_reason": review_queue["by_reason"],
            "note": review_queue["note"],
        },
        "review_queue": review_queue,
        "outputs": {
            "output_dir": _display_path(output_path, base_path),
            "files": list(OUTPUT_FILENAMES),
            "normalized_jsonl_retains_all_records": True,
            "errors_alias": "schema_errors.json 与 errors.json 均为同一完整错误报告",
        },
    }

    readiness = build_readiness_assessment(
        merge_summary=merge_summary,
        error_report=error_report,
        duplicate_report=duplicate_report,
        split_proposal=split_proposal,
        coverage=coverage,
        review_queue=review_queue,
    )
    dry_run_report = {
        "schema": "r5_candidate_dry_run_report_v1",
        "generated_at_beijing": generated_at,
        "mode": "draft_metadata_conversion_snapshot",
        "dry_run": True,
        "writes_formal_dataset": False,
        "formal_freeze_performed": False,
        "training_performed": False,
        "inference_performed": False,
        "gpu_used": False,
        "cpu_only": True,
        "cpu_only_reason": CPU_ONLY_REASON,
        "candidates_root": _display_path(candidates_path, base_path),
        "output_dir": _display_path(output_path, base_path),
        "reference_manifests": [meta for meta, _ in references],
        "old_reference_image_paths_opened": False,
        "candidate_original_files_modified_or_deleted": False,
        "frozen_or_derived_data_modified": False,
        "dataset_processed_written": False,
        "dataset_raw_written": False,
        "weights_modified": False,
        "r5_04_candidate_files_modified": False,
        "git_operations_performed": False,
        "subagents_delegated": False,
        "scanned_shard_directories": shard_infos,
        "expected_shard_families": list(family_coverage) if (family_coverage := coverage.get("family_coverage")) else [],
        "coverage": {
            "snapshot_status": coverage.get("snapshot_status"),
            "partial_snapshot": coverage.get("snapshot_status") != "all_expected_families_complete_draft_snapshot",
            "expected_family_count": len(EXPECTED_SHARD_FAMILIES),
            "discovered_shard_directories": [info["source_shard"] for info in shard_infos],
            "shards_with_manifest": coverage.get("shards_with_manifest", []),
            "shards_without_manifest": coverage.get("shards_without_manifest", []),
            "shards_complete_or_final": coverage.get("shards_complete_or_final", []),
            "shards_partial_or_unverified": coverage.get("shards_partial_or_unverified", []),
            "missing_directories": coverage.get("missing_directories", []),
            "missing_manifest_families": coverage.get("missing_manifest_families", []),
            "helper_families_with_manifest": coverage.get("helper_families_with_manifest", []),
            "helper_families_missing_manifest": coverage.get("helper_families_missing_manifest", []),
            "helper_families_missing_directory": coverage.get("helper_families_missing_directory", []),
            "records_loaded_raw": coverage.get("records_loaded_raw"),
            "records_normalized": len(records),
            "records_schema_valid": counts["schema_valid_total"],
            "records_usable": counts["usable_total"],
            "note": "只对当前已出现且含候选清单的分片进行实际只读快照；无清单目录/缺失 helpers 不编造记录，部分覆盖状态见上。",
        },
        "partition_summary": {
            "usable_total": counts["usable_total"],
            "real_human": counts["usable_by_track"].get("real_human", 0),
            "non_real": counts["usable_by_track"].get("non_real", 0),
            "schema_blocked": counts["schema_blocked_total"],
            "duplicate_excluded_schema_valid": counts["duplicate_excluded_schema_valid_total"],
            "split_draft": {
                track_name: {
                    split_name: split_proposal["tracks"][track_name]["splits"][split_name]["count"]
                    for split_name in SPLITS
                }
                for track_name in ("real_human", "non_real")
            },
        },
        "outputs_written": list(OUTPUT_FILENAMES),
        "boundaries": {
            "frozen_data_untouched": True,
            "processed_derived_data_untouched": True,
            "weights_untouched": True,
            "candidate_originals_untouched": True,
            "formal_freeze_written": False,
            "new_acceptance_set_claimed": False,
            "training_run": False,
            "model_inference_run": False,
            "sealed_set_evaluated": False,
            "git_operations": False,
            "subagents_delegated": False,
        },
    }
    readiness_report_md = _render_readiness_report(
        generated_at=generated_at,
        merge_summary=merge_summary,
        error_report=error_report,
        duplicate_report=duplicate_report,
        split_proposal=split_proposal,
        dry_run_report=dry_run_report,
        review_queue=review_queue,
        readiness=readiness,
    )

    progress_payload: dict[str, Any] = {
        "schema": "r5_05_06_candidate_conversion_progress_v1",
        "task": "Round5 R5-05/06 训练数据转换准备（R5-04 候选 -> 标准化/去重/分组划分草案；不训练不冻结）",
        "generated_at_beijing": generated_at,
        "status": merge_summary["status"],
        "write_scope": (
            "scripts/r5_candidate_convert.py; tests/test_r5_candidate_convert.py; "
            "explicit output dir under .cache/dataset_work/ or results/ only "
            "(default .cache/dataset_work/conversion/r5_05_06_data_prep/)"
        ),
        "actual_inputs": {
            "candidates_root": merge_summary["inputs"]["candidates_root"],
            "reference_manifests": merge_summary["inputs"]["reference_manifests"],
            "scanned_shard_directories": [info["source_shard"] for info in shard_infos],
            "shards_with_manifest": coverage.get("shards_with_manifest", []),
            "shards_without_manifest": coverage.get("shards_without_manifest", []),
            "shards_complete_or_final": coverage.get("shards_complete_or_final", []),
            "shards_partial_or_unverified": coverage.get("shards_partial_or_unverified", []),
            "records_loaded_raw": counts["records_loaded_raw"],
            "records_normalized": counts["normalized_total"],
            "snapshot_status": coverage.get("snapshot_status"),
        },
        "schema_errors": {
            "blocking_error_entries": error_report["summary"]["blocking_error_entries"],
            "warning_entries": error_report["summary"]["warning_entries"],
            "records_with_blocking_errors": error_report["summary"]["records_with_blocking_errors"],
            "errors_by_code": error_report["summary"]["errors_by_code"],
            "files": ["schema_errors.json", "errors.json"],
        },
        "duplicates": duplicate_report["counts"],
        "usable_candidates": counts,
        "usable_stats": usable_stats,
        "split_draft": {
            "status": split_proposal["status"],
            "draft_only": True,
            "formal_freeze_performed": False,
            "parameters": split_proposal["parameters"],
            "split_counts": {
                track_name: {
                    split_name: {
                        "count": split_proposal["tracks"][track_name]["splits"][split_name]["count"],
                        "group_count": split_proposal["tracks"][track_name]["splits"][split_name]["group_count"],
                    }
                    for split_name in SPLITS
                }
                for track_name in ("real_human", "non_real")
            },
            "cross_split_groups": split_proposal["invariants"]["cross_split_groups"],
            "new_sealed_test_claim": split_proposal["new_sealed_test_claim"],
        },
        "readiness": {
            "overall_status": readiness["overall_status"],
            "formal_new_dataset_frozen": False,
            "new_acceptance_set_ready": False,
            "e09": readiness["e09"]["status"],
            "e10": readiness["e10"]["status"],
            "e11": readiness["e11"]["status"],
            "e12": readiness["e12"]["status"],
            "review_queue_flagged": review_queue["total_flagged"],
            "report": "candidate_readiness_report.md",
        },
        "cpu_only": True,
        "cpu_only_reason": CPU_ONLY_REASON,
        "boundaries": {
            "training_run": False,
            "gpu_used": False,
            "new_inference_run": False,
            "model_inference_run": False,
            "sealed_set_evaluated": False,
            "weights_modified": False,
            "frozen_source_modified": False,
            "dataset_processed_modified": False,
            "dataset_raw_modified": False,
            "r5_04_candidate_originals_modified": False,
            "r5_01_files_modified": False,
            "r5_05_existing_modules_modified": False,
            "r5_07_files_modified": False,
            "docs_modified": False,
            "git_commit_push_remote_ssh": False,
            "subagents_delegated": False,
            "formal_freeze_written": False,
            "new_acceptance_set_claimed": False,
        },
        "tests": {
            "status": "pending_runner_update",
            "note": "实际测试结果由最终交付前更新写入；不在这里编造。",
        },
        "notes": [
            "本工具只读取 R5-04 候选清单/证据/图片 stat 与参考 manifest 元数据；不打开旧参考原图路径，不写正式数据集。",
            "所有原始记录（含阻塞/重复）均保留在 normalized_candidates.jsonl；schema 错误与去重排除分文件记录，不静默丢弃。",
            "split_proposal_draft.json 仅为草案；sealed_test 桶不是已冻结/未触碰验收集。",
        ],
    }

    written_files: list[str] = []
    if write:
        output_path.mkdir(parents=True, exist_ok=True)
        _write_jsonl(output_path / "normalized_candidates.jsonl", [_public_record(record) for record in records])
        _write_json(output_path / "merge_summary.json", merge_summary)
        _write_json(output_path / "duplicate_report.json", duplicate_report)
        _write_json(output_path / "schema_errors.json", error_report)
        _write_json(output_path / "errors.json", error_report)
        _write_json(output_path / "split_proposal_draft.json", split_proposal)
        _write_json(output_path / "dry_run_report.json", dry_run_report)
        _atomic_write_text(output_path / "candidate_readiness_report.md", readiness_report_md)
        # Progress last, with hashes of the other files written in this pass.
        for filename in OUTPUT_FILENAMES:
            if filename == "progress.json":
                continue
            file_path = output_path / filename
            if file_path.is_file():
                progress_payload.setdefault("deliverables", {})[filename] = {
                    "path": _display_path(file_path, base_path),
                    "bytes": file_path.stat().st_size,
                    "sha256": _sha256_file(file_path),
                }
        # Code/test files are recorded when present under base root (no writes).
        for relative in ("scripts/r5_candidate_convert.py", "tests/test_r5_candidate_convert.py"):
            code_path = (base_path / relative).resolve()
            if code_path.is_file():
                progress_payload.setdefault("code_deliverables", {})[relative] = {
                    "path": relative,
                    "bytes": code_path.stat().st_size,
                    "sha256": _sha256_file(code_path),
                }
        _write_json(output_path / "progress.json", progress_payload)
        written_files = list(OUTPUT_FILENAMES)

    return {
        "generated_at_beijing": generated_at,
        "candidates_root": _display_path(candidates_path, base_path),
        "output_dir": _display_path(output_path, base_path),
        "written": bool(write),
        "written_files": written_files,
        "summary": {
            "snapshot_status": coverage.get("snapshot_status"),
            "shards_with_manifest": coverage.get("shards_with_manifest"),
            "shards_without_manifest": coverage.get("shards_without_manifest"),
            "records_loaded_raw": counts["records_loaded_raw"],
            "normalized_total": counts["normalized_total"],
            "schema_valid_total": counts["schema_valid_total"],
            "schema_blocked_total": counts["schema_blocked_total"],
            "error_entries": error_report["summary"]["total_error_entries"],
            "blocking_error_entries": error_report["summary"]["blocking_error_entries"],
            "usable_total": counts["usable_total"],
            "usable_by_track": counts["usable_by_track"],
            "duplicate_excluded_schema_valid": counts["duplicate_excluded_schema_valid_total"],
            "split_counts": {
                track_name: {
                    split_name: split_proposal["tracks"][track_name]["splits"][split_name]["count"]
                    for split_name in SPLITS
                }
                for track_name in ("real_human", "non_real")
            },
            "review_queue_flagged": review_queue["total_flagged"],
            "readiness_status": readiness["overall_status"],
        },
        "artifacts": {
            "errors": error_report,
            "duplicate_report": duplicate_report,
            "split_proposal_draft": split_proposal,
            "merge_summary": merge_summary,
            "dry_run_report": dry_run_report,
            "readiness": readiness,
            "review_queue": review_queue,
            "readiness_report_md": readiness_report_md,
            "progress": progress_payload,
            "normalized_records": [_public_record(record) for record in records],
            "references": [meta for meta, _ in references],
        },
    }


def _parse_ratios_cli(text: str | None) -> dict[str, float] | None:
    if text is None:
        return None
    ratios: dict[str, float] = {}
    for chunk in text.split(","):
        if not chunk.strip():
            continue
        if "=" not in chunk:
            raise ValueError(f"--ratios 片段必须为 split=value: {chunk!r}")
        key, value = chunk.split("=", 1)
        key = key.strip()
        try:
            ratios[key] = float(value.strip())
        except ValueError as error:
            raise ValueError(f"--ratios 值非法: {chunk!r}") from error
    return validate_ratios(ratios)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates-root",
        default=DEFAULT_CANDIDATES_ROOT,
        help="R5-04 candidates root read-only (explicit archived path for historical reproduction)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="draft output under .cache/dataset_work/ or results/ (used only with --write; never dataset/)",
    )
    parser.add_argument("--write", action="store_true", help="actually write draft outputs to --output-dir; default is no-write dry-run")
    parser.add_argument("--ratios", default=None, help="comma-separated split ratios, e.g. train=0.48,dev=0.10,val=0.12,sealed_test=0.30")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dhash-threshold", type=int, default=DEFAULT_DHASH_THRESHOLD)
    args = parser.parse_args(argv)
    ratios: Mapping[str, Any] | None
    if args.ratios is not None:
        ratios = _parse_ratios_cli(args.ratios)
    else:
        ratios = None
    result = run_conversion(
        candidates_root=args.candidates_root,
        output_dir=args.output_dir,
        ratios=ratios,
        seed=args.seed,
        dhash_threshold=args.dhash_threshold,
        write=bool(args.write),
        base=ROOT,
    )
    print(json.dumps({
        "written": result["written"],
        "written_files": result["written_files"],
        "output_dir": result["output_dir"],
        **result["summary"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
