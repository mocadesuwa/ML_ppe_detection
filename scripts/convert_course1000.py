"""Audit the frozen course1000 manifest and convert it into a read-only YOLO data view."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, cast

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

SOURCE = "dataset/processed/course1000_v1_20261219"
OUTPUT = "dataset/processed/course1000_v1_20261219_yolo"
# R5: old default evidence dir (dataset/interim/codebuddy1/round4/M4_train) removed;
# pass --evidence-dir explicitly when audit evidence must be written.
SPLITS = ("train", "val", "test")
CLASS_IDS = {"wearing": 0, "not_wearing": 1}
NAMES = {0: "wearing_goggles", 1: "not_wearing_goggles"}
FULL_IMAGE_BOX = "0.50000000 0.50000000 1.00000000 1.00000000"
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
    resolved = path.resolve()
    for forbidden in (".archive", "dataset/raw", "dataset/processed"):
        root = project_path(forbidden).resolve()
        if resolved == root or root in resolved.parents:
            raise ValueError(f"Evidence dir must not be inside {forbidden}: {resolved}")
    return resolved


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
    """Independently recompute the frozen course1000 counts, paths, hashes and groups."""
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    payload = _read_json(manifest_path)
    records = cast(list[dict[str, Any]], payload.get("records", []))
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, details: object) -> None:
        checks.append({"name": name, "pass": bool(ok), "details": details})

    labels = Counter(str(row.get("label")) for row in records)
    splits = Counter(str(row.get("split")) for row in records)
    split_label = Counter(f"{row.get('split')}:{row.get('label')}" for row in records)
    uids = [row.get("uid") for row in records]
    keys = [row.get("key") for row in records]
    paths = [row.get("path") for row in records]
    hashes = [row.get("sha256") for row in records]
    groups = {str(row.get("group")) for row in records}
    group_splits: dict[str, set[str]] = {}
    for row in records:
        group_splits.setdefault(str(row.get("group")), set()).add(str(row.get("split")))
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
            path = resolve_data_path(raw)
        except PathMappingError as error:
            bad_paths.append(f"{raw} ({error})")
            continue
        if not path.is_file():
            bad_paths.append(raw)
            continue
        existing += 1
        if sha256(path) == row.get("sha256"):
            matched += 1
        else:
            bad_hashes.append(raw)

    extensions = Counter(Path(str(row.get("path"))).suffix.lower() for row in records)
    basenames = Counter(Path(str(row.get("path"))).name for row in records)

    check("record_count_1000", len(records) == 1000, len(records))
    check("label_counts_450_550", dict(sorted(labels.items())) == {
        "not_wearing": 550, "wearing": 450,
    }, dict(sorted(labels.items())))
    check("split_counts_700_150_150", dict(sorted(splits.items())) == {
        "test": 150, "train": 700, "val": 150,
    }, dict(sorted(splits.items())))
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
    check("supported_extensions_except_tif", set(extensions) - set(IMAGE_SUFFIXES) == {".tif"}, {
        "extensions": dict(sorted(extensions.items())),
        "tif_count": extensions.get(".tif", 0),
    })

    failed = [item for item in checks if not item["pass"]]
    report = {
        "audited_at": utc_now(),
        "source": source.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": sha256(manifest_path),
        "freeze_record_sha256": sha256(source / "freeze_record.json") if (source / "freeze_record.json").is_file() else None,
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
    """Create a new derived dataset; the frozen source and existing outputs are never overwritten."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    audit = audit_source(source)
    payload = _read_json(source / "manifest.json")
    rows = cast(list[dict[str, Any]], payload.get("records", []))
    if evidence_dir is not None:
        evidence_dir = _guard_evidence_dir(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        write_json(evidence_dir / "manifest_audit.json", audit)
        (evidence_dir / "manifest_sha256.txt").write_text(
            f"{audit['manifest_sha256']}  dataset/processed/course1000_v1_20261219/manifest.json\n"
            f"{audit['freeze_record_sha256']}  dataset/processed/course1000_v1_20261219/freeze_record.json\n",
            encoding="utf-8",
        )

    group_names = sorted({str(row["group"]) for row in rows})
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
            source_path = resolve_data_path(str(row["path"]))
            source_sha = row.get("sha256")
            if not isinstance(source_sha, str) or len(source_sha) != 64:
                raise ValueError(f"Invalid source hash: {row.get('path')}")
            if sha256(source_path) != source_sha:
                raise ValueError(f"Source image hash changed: {source_path}")
            suffix = source_path.suffix.lower()
            is_tif = suffix not in IMAGE_SUFFIXES
            derived_suffix = ".png" if is_tif else suffix
            filename = f"course1000_{index:04d}{derived_suffix}"
            destination = staging / "images" / split / filename
            if is_tif:
                _convert_tif(source_path, destination)
                action = "converted_tif_to_png"
                converted_tif.append({
                    "source_path": row["path"],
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
            group_name = str(row["group"])
            splits[split].append({
                "filename": filename,
                "group": group_ids[group_name],
                "group_name": group_name,
                "class_ids": [class_id],
                "sha256": derived_sha,
                "label_sha256": sha256(label_path),
                "subtype": label,
                "box_xyxy": None,
                "source_path": row["path"],
                "source_filename": Path(str(row["path"])).name,
                "source_sha256": source_sha,
                "source_uid": row.get("uid"),
                "source_key": row.get("key"),
                "split": split,
                "label": label,
                "label_status": row.get("label_status"),
                "label_origin": row.get("label_origin"),
                "review_note": row.get("review_note"),
                "review_round": row.get("review_round"),
                "review_evidence": row.get("review_evidence"),
                "round3_adoption": row.get("round3_adoption"),
                "round3_cohort": row.get("round3_cohort"),
                "license": row.get("license"),
                "license_class": row.get("license_class"),
                "license_url": row.get("license_url"),
                "license_basis": row.get("license_basis"),
                "credit": row.get("credit"),
                "artist": row.get("artist"),
                "author": row.get("author"),
                "attribution_required": row.get("attribution_required"),
                "source": row.get("source"),
                "source_url": row.get("source_url"),
                "source_page": row.get("source_page"),
                "dhash_hex": row.get("dhash_hex"),
                "face_box": row.get("face_box"),
                "face_box_status": row.get("face_box_status"),
                "face_box_origin": row.get("face_box_origin"),
                "converted_from_tif": is_tif,
                "source_record": row,
            })
            counts[split] += 1
        if counts != EXPECTED_SPLIT:
            raise ValueError(f"Unexpected split counts: {counts}")

        manifest = {
            "format_version": 1,
            "source": SOURCE,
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
                "Converted read-only from frozen course1000_v1_20261219 without changing source files. "
                "Preserves frozen split, integer group mapping plus original group name, labels, review "
                "fields and full source_record per row. Filenames are globally unique; the 3 frozen .tif "
                "training images are losslessly re-encoded to PNG in this derived view with source_sha256 "
                "and converted_tif records kept. No manual head boxes are added (box_xyxy null)."
            ),
            "license_source": (
                "dataset/processed/course1000_v1_20261219/manifest.json "
                "(per-image source, license and attribution records preserved in source_record)"
            ),
        })
        (staging / "README.md").write_text(
            "# course1000_v1_20261219_yolo derived training view\n\n"
            f"Generated read-only from `{SOURCE}` (manifest SHA-256 `{audit['manifest_sha256']}`).\n\n"
            "- Split, group, label, SHA-256 verification and full frozen review records are retained; "
            "`source_record` keeps the original frozen manifest row verbatim.\n"
            "- Filenames are globally unique (`course1000_0000`...) to avoid collisions between the "
            "course300 and codebuddy batches while preserving `source_path`/`source_filename`.\n"
            "- 997 files are hard-linked when possible (otherwise copied) with identical SHA-256; "
            "the 3 frozen `.tif` training files are re-encoded to PNG in this derived directory only "
            "and keep `source_sha256` and `converted_from_tif=true`.\n"
            "- Images in `test/` are retained for frozen evaluation metadata; they are never used for "
            "training, model selection or thresholds.\n",
            encoding="utf-8",
        )
        conversion_record = {
            "converted_at": utc_now(),
            "source": SOURCE,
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
            "source": SOURCE,
            "protocol": (
                "Disjoint frozen test split from course1000_v1_20261219; used only for final sealed "
                "acceptance after model/threshold selection. Also used for train/val leakage checks."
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
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument(
        "--evidence-dir",
        default=None,
        help="Optional explicit writable audit evidence directory (never .archive/dataset/raw/dataset/processed)",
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
