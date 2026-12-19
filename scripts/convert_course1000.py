"""Audit the frozen course1000 manifest and convert it into a read-only YOLO data view."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, cast

from scripts import ds_training_io as ds_io
from src.common import (
    IMAGE_SUFFIXES,
    PathMappingError,
    project_path,
    resolve_data_path,
    sha256,
    utc_now,
    write_json,
)
from src.common import dataset_config  # pyright: ignore[reportUnknownVariableType] (shared YAML loader)
from src.data.check_dataset import validate

# Default new-layout source; explicit legacy manifest.json remains read-only reproduction only.
SOURCE = ds_io.GOGGLES_REL
# Derived view is disposable cache, never written back to dataset/processed or dataset/interim.
OUTPUT = f"{ds_io.TEMP_WORK_REL}/temporary/course1000_v1_20261219_yolo_view"
SPLITS = ("train", "val", "test")
CLASS_IDS = {"wearing": 0, "not_wearing": 1}
NAMES = {0: "wearing_goggles", 1: "not_wearing_goggles"}
FULL_IMAGE_BOX = "0.50000000 0.50000000 1.00000000 1.00000000"
EXPECTED_TOTAL = 1000
EXPECTED_LABEL = {"wearing": 450, "not_wearing": 550}
EXPECTED_SPLIT = {"train": 700, "val": 150, "test": 150}
EXPECTED_SPLIT_LABEL = {
    "train:wearing": 323,
    "train:not_wearing": 377,
    "val:wearing": 61,
    "val:not_wearing": 89,
    "test:wearing": 66,
    "test:not_wearing": 84,
}
EXPECTED_GROUPS = 922


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _guard_evidence_dir(path: Path) -> Path:
    return ds_io.assert_writable_output(path, label="conversion evidence dir")


def _source_base(source: Path) -> Path | None:
    """Return repo/test root when source is the DS-REF-01 dataset/goggles dir."""
    resolved = source.resolve()
    if resolved.name == "goggles" and resolved.parent.name == "dataset":
        return resolved.parent.parent
    return None


def _load_source_records(source: Path) -> dict[str, Any]:
    """Load new DS-REF-01 goggles/faces metadata or explicit legacy manifest.json."""
    source = source.resolve()
    base = _source_base(source)
    if base is not None and (source / "manifest.csv").is_file():
        identity = ds_io.load_course1000_identity(base)
        return {
            "mode": "new",
            "base": base,
            "rows": cast(list[dict[str, Any]], identity["rows"]),
            "manifest_path": Path(identity["goggles_manifest_path"]),
            "manifest_display": ds_io.display_path(Path(identity["goggles_manifest_path"]), base),
            "manifest_sha256": identity["goggles_manifest_sha256"],
            "freeze_record_sha256": identity["metadata_versions_sha256"],
            "freeze_display": ds_io.display_path(Path(identity["metadata_versions_path"]), base),
        }
    manifest = source / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing DS-REF-01 goggles manifest.csv under {source} or explicit legacy manifest.json"
        )
    payload = _read_json(manifest)
    freeze = source / "freeze_record.json"
    return {
        "mode": "legacy",
        "base": _source_base(source),
        "rows": cast(list[dict[str, Any]], payload.get("records", [])),
        "manifest_path": manifest,
        "manifest_display": manifest.as_posix(),
        "manifest_sha256": sha256(manifest),
        "freeze_record_sha256": sha256(freeze) if freeze.is_file() else None,
        "freeze_display": freeze.as_posix() if freeze.is_file() else None,
    }


def _row_source_path(row: dict[str, Any], source: Path) -> Path:
    if "image_path" in row:
        return Path(str(row["image_path"])).resolve()
    try:
        return resolve_data_path(str(row["path"]))
    except PathMappingError:
        raise
    except Exception:
        return (source / str(row["path"])).resolve()


def _link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copyfile(source, destination)
        return "copy"


def _convert_tif(source: Path, destination: Path) -> None:
    from PIL import Image

    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.convert("RGB").save(destination, format="PNG")


def audit_source(source: Path) -> dict[str, Any]:
    """Independently recompute course1000 counts, paths, hashes and groups."""
    source = source.resolve()
    loaded = _load_source_records(source)
    records = cast(list[dict[str, Any]], loaded["rows"])
    manifest_path = cast(Path, loaded["manifest_path"])
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, details: object) -> None:
        checks.append({"name": name, "pass": bool(ok), "details": details})

    labels = Counter(str(row.get("label")) for row in records)
    splits = Counter(str(row.get("split")) for row in records)
    split_label = Counter(f"{row.get('split')}:{row.get('label')}" for row in records)
    uids = [row.get("uid") for row in records]
    keys = [row.get("key") for row in records]
    paths = [row.get("path") for row in records]
    hashes = [str(row.get("sha256") or "").lower() for row in records]
    group_names = [str(row.get("group_key", row.get("group"))) for row in records]
    groups = set(group_names)
    group_splits: dict[str, set[str]] = {}
    for row, group_name in zip(records, group_names, strict=True):
        group_splits.setdefault(group_name, set()).add(str(row.get("split")))
    cross_split = {group: sorted(values) for group, values in group_splits.items() if len(values) > 1}

    existing = 0
    matched = 0
    bad_paths: list[str] = []
    bad_hashes: list[str] = []
    for row in records:
        raw = row.get("path")
        if not isinstance(raw, str):
            bad_paths.append(repr(raw))
            continue
        try:
            path = _row_source_path(row, source)
        except (PathMappingError, OSError, ValueError) as error:
            bad_paths.append(f"{raw} ({error})")
            continue
        if not path.is_file():
            bad_paths.append(raw)
            continue
        existing += 1
        if sha256(path) == str(row.get("sha256") or "").lower():
            matched += 1
        else:
            bad_hashes.append(raw)

    extensions = Counter(Path(str(row.get("path") or "")).suffix.lower() for row in records)
    basenames = Counter(Path(str(row.get("path") or "")).name for row in records)

    check("record_count_1000", len(records) == EXPECTED_TOTAL, len(records))
    check("label_counts_450_550", dict(sorted(labels.items())) == dict(sorted(EXPECTED_LABEL.items())), {
        "counts": dict(sorted(labels.items())),
        "expected": dict(sorted(EXPECTED_LABEL.items())),
    })
    check("split_counts_700_150_150", dict(sorted(splits.items())) == dict(sorted(EXPECTED_SPLIT.items())), {
        "counts": dict(sorted(splits.items())),
        "expected": dict(sorted(EXPECTED_SPLIT.items())),
    })
    check("split_label_counts", {key: split_label.get(key, 0) for key in EXPECTED_SPLIT_LABEL} == EXPECTED_SPLIT_LABEL, {
        key: split_label.get(key, 0) for key in EXPECTED_SPLIT_LABEL
    })
    check("all_labels_splits_known", set(labels) == set(CLASS_IDS) and set(splits) == set(SPLITS), {
        "labels": sorted(labels), "splits": sorted(splits),
    })
    check("unique_uid", len(set(uids)) == len(uids) and None not in uids, len(set(uids)))
    check("unique_key", len(set(keys)) == len(keys) and None not in keys, len(set(keys)))
    check("unique_path", len(set(paths)) == len(paths), len(set(paths)))
    check("unique_sha256", len(set(hashes)) == len(hashes), len(set(hashes)))
    check("paths_exist_1000", existing == len(records) and not bad_paths, {
        "existing": existing, "missing": bad_paths[:20],
    })
    check("sha256_match_1000", matched == len(records) and not bad_hashes, {
        "matched": matched, "mismatched": bad_hashes[:20],
    })
    check("groups_922", len(groups) == EXPECTED_GROUPS, len(groups))
    check("cross_split_groups_zero", not cross_split, cross_split)
    # Collisions are allowed in the frozen manifest but must never leak into the derived names.
    check("basename_collisions_recorded", True, {
        "unique_basenames": len(basenames),
        "extensions": dict(sorted(extensions.items())),
    })
    check("supported_extensions_except_tif", set(extensions) - set(IMAGE_SUFFIXES) <= {".tif"}, {
        "extensions": dict(sorted(extensions.items())),
        "tif_count": extensions.get(".tif", 0),
    })

    failed = [item for item in checks if not item["pass"]]
    report = {
        "audited_at": utc_now(),
        "mode": loaded["mode"],
        "source": source.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "manifest_display": loaded["manifest_display"],
        "manifest_sha256": loaded["manifest_sha256"],
        "freeze_record_sha256": loaded["freeze_record_sha256"],
        "freeze_record_display": loaded["freeze_display"],
        "total": len(records),
        "counts": {
            "label": dict(sorted(labels.items())),
            "split": dict(sorted(splits.items())),
            "split_label": dict(sorted(split_label.items())),
        },
        "groups": {
            "total": len(groups),
            "cross_split": len(cross_split),
        },
        "paths": {
            "existing": existing,
            "sha256_matched": matched,
            "missing": bad_paths,
            "mismatched": bad_hashes,
        },
        "checks": checks,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "ok": not failed,
    }
    if failed:
        raise ValueError("Frozen course1000 audit failed: " + ", ".join(item["name"] for item in failed))
    return report


def convert(
    source: Path,
    output: Path,
    *,
    evidence_dir: Path | None = None,
) -> dict[str, int]:
    """Create a new derived view in cache; the source and existing outputs are never overwritten."""
    source = source.resolve()
    output = output.resolve()
    ds_io.assert_writable_output(output, base=_source_base(source), label="converted view output")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    audit = audit_source(source)
    loaded = _load_source_records(source)
    rows = cast(list[dict[str, Any]], loaded["rows"])
    manifest_display = str(audit.get("manifest_display") or loaded["manifest_display"])
    freeze_sha = audit.get("freeze_record_sha256")
    freeze_display = audit.get("freeze_record_display") or loaded.get("freeze_display")
    if evidence_dir is not None:
        evidence_dir = _guard_evidence_dir(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        write_json(evidence_dir / "manifest_audit.json", audit)
        hash_lines = [f"{audit['manifest_sha256']}  {manifest_display}\n"]
        if freeze_sha and freeze_display:
            hash_lines.append(f"{freeze_sha}  {freeze_display}\n")
        (evidence_dir / "manifest_sha256.txt").write_text("".join(hash_lines), encoding="utf-8")

    def row_group(row: dict[str, Any]) -> str:
        return str(row.get("group_key", row.get("group")))

    def row_meta(row: dict[str, Any], key: str) -> Any:
        value = row.get(key)
        if value is not None:
            return value
        raw = row.get("raw")
        return raw.get(key) if isinstance(raw, dict) else None

    source_display = (
        ds_io.display_path(source, loaded["base"])
        if loaded["base"] is not None
        else source.as_posix()
    )
    group_names = sorted({row_group(row) for row in rows})
    group_ids = {name: index for index, name in enumerate(group_names)}
    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        raise FileExistsError(f"Staging directory already exists: {staging}")

    splits: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    counts = {split: 0 for split in SPLITS}
    actions: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    converted_tif: list[dict[str, str]] = []
    try:
        for index, row in enumerate(rows):
            split, label = row.get("split"), row.get("label")
            if split not in SPLITS:
                raise ValueError(f"Unknown split: {split}")
            if label not in CLASS_IDS:
                raise ValueError(f"Unknown label: {label}")
            source_path = _row_source_path(row, source)
            source_sha = row.get("sha256")
            if not isinstance(source_sha, str) or len(source_sha) != 64:
                raise ValueError(f"Invalid source hash: {row.get('path')}")
            if sha256(source_path) != source_sha:
                raise ValueError(f"Source image hash changed: {source_path}")
            source_rel = str(row.get("path") or source_path.name)
            suffix = source_path.suffix.lower()
            is_tif = suffix not in IMAGE_SUFFIXES
            derived_suffix = ".png" if is_tif else suffix
            filename = f"course1000_{index:04d}{derived_suffix}"
            destination = staging / "images" / split / filename
            if is_tif:
                _convert_tif(source_path, destination)
                action = "converted_tif_to_png"
                converted_tif.append({
                    "source_path": source_rel,
                    "source_sha256": source_sha,
                    "derived": destination.relative_to(staging).as_posix(),
                    "derived_sha256": sha256(destination),
                })
            else:
                action = _link_or_copy(source_path, destination)
            actions[split][action] += 1
            derived_sha = sha256(destination)
            if not is_tif and derived_sha != source_sha:
                raise ValueError(f"Derived image content changed: {destination}")
            class_id = CLASS_IDS[label]
            label_path = staging / "labels" / split / (Path(filename).stem + ".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(f"{class_id} {FULL_IMAGE_BOX}\n", encoding="utf-8")
            group_name = row_group(row)
            source_record = row.get("raw") if isinstance(row.get("raw"), dict) else row
            splits[split].append({
                "filename": filename,
                "group": group_ids[group_name],
                "group_name": group_name,
                "class_ids": [class_id],
                "sha256": derived_sha,
                "label_sha256": sha256(label_path),
                "subtype": label,
                "box_xyxy": None,
                "source_path": source_rel,
                "source_filename": Path(source_rel).name,
                "source_sha256": source_sha,
                "source_uid": row.get("uid"),
                "source_key": row.get("key"),
                "split": split,
                "label": label,
                "label_status": row_meta(row, "label_status"),
                "label_origin": row_meta(row, "label_origin"),
                "review_note": row_meta(row, "review_note"),
                "review_round": row_meta(row, "review_round"),
                "review_evidence": row_meta(row, "review_evidence"),
                "round3_adoption": row_meta(row, "round3_adoption"),
                "round3_cohort": row_meta(row, "round3_cohort"),
                "license": row_meta(row, "license"),
                "license_class": row_meta(row, "license_class"),
                "license_url": row_meta(row, "license_url"),
                "license_basis": row_meta(row, "license_basis"),
                "credit": row_meta(row, "credit"),
                "artist": row_meta(row, "artist"),
                "author": row_meta(row, "author"),
                "attribution_required": row_meta(row, "attribution_required"),
                "source": row_meta(row, "source"),
                "source_url": row_meta(row, "source_url"),
                "source_page": row_meta(row, "source_page"),
                "dhash_hex": row_meta(row, "dhash_hex"),
                "face_box": row_meta(row, "face_box"),
                "face_box_status": row_meta(row, "face_box_status"),
                "face_box_origin": row_meta(row, "face_box_origin"),
                "converted_from_tif": is_tif,
                "source_record": source_record,
            })
            counts[split] += 1
        if counts != EXPECTED_SPLIT:
            raise ValueError(f"Unexpected split counts: {counts}")

        manifest = {
            "format_version": 1,
            "source": source_display,
            "source_manifest_sha256": audit["manifest_sha256"],
            "head_boxes": "not used for course1000_v1; box_xyxy stays null and labelless whole-image markers only",
            "label_boxes": "whole-image class marker; training crops use located face boxes",
            "splits": splits,
        }
        write_json(staging / "manifest.json", manifest)
        for split in SPLITS:
            split_path = staging / "splits" / f"{split}.txt"
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text(
                "".join(row["filename"] + "\n" for row in splits[split]), encoding="utf-8"
            )
        data_yaml = (
            "path: .\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            "  0: wearing_goggles\n"
            "  1: not_wearing_goggles\n"
        )
        (staging / "data.yaml").write_text(data_yaml, encoding="utf-8")

        report, _ = validate(cast("dict[str, Any]", dataset_config(staging / "data.yaml")))
        if not report["ok"]:
            raise ValueError("Converted dataset failed validation: " + "; ".join(report["errors"]))
        write_json(staging / "quality_review.json", {
            "reviewer": "Round4 M4 course1000_v1 independent conversion audit",
            "reviewed_at": utc_now(),
            "dataset_fingerprint": report["dataset_fingerprint"],
            "source_manifest_sha256": audit["manifest_sha256"],
            "notes": (
                "Converted read-only from the DS-REF-01 stable source without changing source files. "
                "Preserves split, integer group mapping plus original group name, labels, review "
                "fields and source_record per row. Filenames are globally unique; any non-upload "
                "format image is re-encoded to PNG in this disposable derived view with source_sha256 "
                "and converted_tif records kept. No manual head boxes are added (box_xyxy null)."
            ),
            "license_source": (
                f"{manifest_display} "
                "(per-image source, license and attribution records preserved in source_record)"
            ),
        })
        (staging / "README.md").write_text(
            "# course1000 derived view (disposable cache output)\n\n"
            f"Generated read-only from `{source_display}` (manifest SHA-256 `{audit['manifest_sha256']}`).\n\n"
            "- Split, group, label, SHA-256 verification and review records are retained in "
            "`source_record`.\n"
            "- Filenames are globally unique (`course1000_0000`...) to avoid basename collisions "
            "while preserving `source_path`/`source_filename`.\n"
            "- Source files are never modified; hardlinks/copies preserve bytes, non-upload-format "
            "images are re-encoded to PNG in this derived directory only with `source_sha256`.\n"
            "- Images in `test/` are retained for frozen manifest identity only; they are never used "
            "for training, model selection or thresholds.\n",
            encoding="utf-8",
        )
        conversion_record = {
            "converted_at": utc_now(),
            "source": source_display,
            "source_manifest_sha256": audit["manifest_sha256"],
            "output": output.as_posix(),
            "counts": counts,
            "actions": {split: dict(counter) for split, counter in actions.items()},
            "converted_tif": converted_tif,
            "files_frozen_source_untouched": True,
        }
        write_json(staging / "conversion_record.json", conversion_record)

        holdout_path = staging / "holdout" / "manifest.json"
        holdout_rows = [
            {
                "filename": row["filename"],
                "split": "test",
                "group": row["group"],
                "class_ids": row["class_ids"],
                "sha256": row["sha256"],
                "source_path": row["source_path"],
                "source_sha256": row["source_sha256"],
                "box_xyxy": None,
            }
            for row in splits["test"]
        ]
        write_json(holdout_path, {
            "frozen_at": utc_now(),
            "source": source_display,
            "protocol": (
                "Disjoint test split boundary from course1000_v1; historical accessed set, never used "
                "for training, tuning or seed selection; also used for train/val leakage checks."
            ),
            "rows": holdout_rows,
        })
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=SOURCE,
        help="DS-REF-01 dataset/goggles root (explicit legacy manifest.json is read-only reproduction only)",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help=(
            "Fresh derived view under .cache/dataset_work/temporary/ or results/ "
            "(never dataset/, .archive/, weights/)"
        ),
    )
    parser.add_argument(
        "--evidence-dir",
        default=None,
        help="Optional explicit writable evidence dir under results/ or .cache/dataset_work/ (never dataset/)",
    )
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    source = project_path(args.source)
    evidence = _guard_evidence_dir(project_path(args.evidence_dir)) if args.evidence_dir else None
    if args.audit_only:
        audit = audit_source(source)
        if evidence is not None:
            evidence.mkdir(parents=True, exist_ok=True)
            write_json(evidence / "manifest_audit.json", audit)
        print(json.dumps({"ok": audit["ok"], "passed": audit["passed"], "failed": audit["failed"],
                          "manifest_sha256": audit["manifest_sha256"]}, ensure_ascii=False))
        return
    counts = convert(source, project_path(args.output), evidence_dir=evidence)
    print(
        f"已生成 {args.output}：训练 {counts['train']} 张 | 验证 {counts['val']} 张 | "
        f"测试 {counts['test']} 张（冻结源未改动）"
    )


if __name__ == "__main__":
    main()
