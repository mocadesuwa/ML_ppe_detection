"""历史复现专用：将冻结的旧版 course300 整图划分转换为已审核的 v5 兼容布局。

旧数据树原位于 ``dataset/processed/course300_20261216``；DS-REF-01 物理整理后正式
``dataset/`` 已不再包含 ``dataset/processed``。本脚本不提供旧树默认路径：
``--source`` 必须显式指定历史/备份副本，输出默认写入
``.cache/dataset_work/temporary/``，并拒绝写入 ``dataset/`` 等受保护目录。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, TypedDict, cast

from scripts import ds_training_io as ds_io
from src.common import project_path, sha256, utc_now, write_json
from src.common import dataset_config  # pyright: ignore[reportUnknownVariableType] (shared YAML loader)
from src.data.check_dataset import validate

# Canonical label of the retired historical source tree, kept only for provenance metadata.
HISTORICAL_SOURCE = "dataset/processed/course300_20261216"
# Historical reproduction requires an explicit source; never default to the retired processed tree.
SOURCE: str | None = None
# Safe cache outputs: historical reproduction must never create a legacy tree under formal dataset/.
OUTPUT = f"{ds_io.TEMP_WORK_REL}/temporary/course300_20261216_yolo"
HOLDOUT = f"{ds_io.TEMP_WORK_REL}/temporary/course300_20261216_holdout"
V5_MANIFEST: str | None = None
SPLITS = ("train", "val", "test")
CLASS_IDS = {"wearing": 0, "not_wearing": 1}
NAMES = {0: "wearing_goggles", 1: "not_wearing_goggles"}
FULL_IMAGE_BOX = "0.50000000 0.50000000 1.00000000 1.00000000"


class CourseSourceRow(TypedDict):
    group: str
    split: str
    label: str
    file: str
    sha256: object


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _v5_head_boxes(path: Path | None) -> dict[str, tuple[list[int], list[int]]]:
    if path is None or not path.is_file():
        return {}
    manifest = _read_json(path)
    boxes: dict[str, tuple[list[int], list[int]]] = {}
    for split in SPLITS:
        for row in manifest.get("splits", {}).get(split, []):
            box = row.get("box_xyxy")
            if box and len(box) == 4:
                boxes[row["sha256"]] = (list(map(int, box)), list(row["class_ids"]))
    return boxes


def _normalized_yolo_box(box: list[int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Head box outside image bounds: {box} for {width}x{height}")
    center_x = (x1 + x2) / (2 * width)
    center_y = (y1 + y2) / (2 * height)
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return f"{center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}"


def convert(
    source: Path,
    output: Path,
    holdout: Path,
    *,
    v5_manifest: Path | None = None,
) -> dict[str, int]:
    """Create a new reviewed dataset in a writable location; existing outputs are never overwritten."""
    output = ds_io.assert_writable_output(output, label="converted dataset output")
    holdout = ds_io.assert_writable_output(holdout, label="holdout manifest output")
    if output.exists() or holdout.exists():
        raise FileExistsError(f"Output already exists: {output if output.exists() else holdout}")
    source_manifest = source / "manifest.json"
    if not source_manifest.is_file():
        raise FileNotFoundError(
            f"Historical course300 source manifest.json not found: {source_manifest}. "
            f"This converter only reproduces the retired {HISTORICAL_SOURCE} layout and requires "
            "an explicit historical/backup source path; the active DS-REF-01 dataset does not "
            "contain that legacy tree."
        )
    payload = _read_json(source_manifest)
    if not isinstance(payload, list) or not payload:
        raise ValueError("Source manifest must be a non-empty list")
    rows = cast(list[CourseSourceRow], payload)
    v5_boxes = _v5_head_boxes(v5_manifest)
    group_ids = {group: index for index, group in enumerate(sorted({row["group"] for row in rows}))}
    split_groups: dict[str, set[int]] = {split: set() for split in SPLITS}
    seen_hashes: set[str] = set()
    seen_names: set[str] = set()

    staging = output.with_name(output.name + ".partial")
    holdout_staging = holdout.with_name(holdout.name + ".partial")
    for path in (staging, holdout_staging):
        if path.exists():
            raise FileExistsError(f"Staging directory already exists: {path}")

    splits: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    counts = {split: 0 for split in SPLITS}
    try:
        for row in rows:
            split, label = row.get("split"), row.get("label")
            if split not in SPLITS:
                raise ValueError(f"Unknown split: {split}")
            if label not in CLASS_IDS:
                raise ValueError(f"Unknown label: {label}")
            digest = row.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64 or digest in seen_hashes:
                raise ValueError(f"Invalid or duplicate image hash: {row.get('file')}")
            seen_hashes.add(digest)
            source_image = source / row["file"]
            if sha256(source_image) != digest:
                raise ValueError(f"Source image hash changed: {source_image}")
            filename = source_image.name
            if filename in seen_names:
                raise ValueError(f"Duplicate image filename: {filename}")
            seen_names.add(filename)

            group = group_ids[row["group"]]
            if any(
                group in members for name, members in split_groups.items() if name != split
            ):
                raise ValueError(f"Group crosses splits: {row['group']}")
            split_groups[split].add(group)

            destination = staging / "images" / split / filename
            _link_or_copy(source_image, destination)
            class_id = CLASS_IDS[label]
            head_box = None
            label_text = FULL_IMAGE_BOX
            if digest in v5_boxes:
                box, old_classes = v5_boxes[digest]
                if old_classes != [class_id]:
                    raise ValueError(f"Class mismatch with v5 head box: {filename}")
                from PIL import Image

                with Image.open(destination) as image:
                    width, height = image.size
                label_text = _normalized_yolo_box(box, width, height)
                head_box = box
            label_path = staging / "labels" / split / (destination.stem + ".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(f"{class_id} {label_text}\n", encoding="utf-8")
            splits[split].append({
                "filename": filename,
                "group": group,
                "class_ids": [class_id],
                "sha256": digest,
                "label_sha256": sha256(label_path),
                "subtype": label,
                "box_xyxy": head_box,
            })
            counts[split] += 1
        if any(counts[split] == 0 for split in SPLITS):
            raise ValueError(f"Missing split in source manifest: {counts}")

        manifest = {
            "format_version": 1,
            "source": HISTORICAL_SOURCE,
            "head_boxes": "manual head boxes reused from v5 where SHA-256 matches; otherwise null",
            "label_boxes": "head box when available, otherwise whole-image class marker",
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
            "reviewer": "Course300 dataset audit",
            "reviewed_at": utc_now(),
            "dataset_fingerprint": report["dataset_fingerprint"],
            "notes": (
                "Converted without changing the frozen source split or images. "
                "Whole-image labels are mapped to wearing_goggles=0 and not_wearing_goggles=1. "
                "Rows without a matching reviewed v5 head box keep box_xyxy null; "
                "their label text is only a whole-image class marker. "
                "Visual sampling, provenance and label limitations are documented in "
                f"{HISTORICAL_SOURCE}/README.md."
            ),
            "license_source": (
                f"{HISTORICAL_SOURCE}/manifest.json "
                "(per-image source, license and attribution records)"
            ),
        })
        (staging / "README.md").write_text(
            "# course300 v5-compatible training dataset\n\n"
            f"Generated from `{HISTORICAL_SOURCE}` without modifying the source files.\n\n"
            "- `manifest.json` keeps course300 splits and groups, maps groups to integers, "
            "maps labels to class IDs 0 (wearing) and 1 (not wearing).\n"
            "- `box_xyxy` reuses reviewed v5 head boxes when SHA-256 matches; "
            "new course300 images have no manual head box and keep `box_xyxy: null`.\n"
            "- Label files contain the head box where available, otherwise a whole-image "
            "class marker used only for dataset review/fingerprinting.\n"
            "- Images are hard-linked when possible and otherwise copied.\n",
            encoding="utf-8",
        )

        holdout_rows = [
            {
                "filename": row["filename"],
                "split": "test",
                "group": row["group"],
                "class_ids": row["class_ids"],
                "sha256": row["sha256"],
                "box_xyxy": row["box_xyxy"],
            }
            for row in splits["test"]
        ]
        write_json(holdout_staging / "manifest.json", {
            "frozen_at": utc_now(),
            "source": HISTORICAL_SOURCE,
            "protocol": (
                "Disjoint test split from the frozen course300 release; "
                "used only for leakage checks against train/val groups and image hashes."
            ),
            "rows": holdout_rows,
        })
        staging.rename(output)
        holdout_staging.rename(holdout)
    except Exception:
        for path in (staging, holdout_staging):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        raise
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "历史复现示例（仅使用显式旧源与安全输出位置）：\n"
            "  python -m scripts.convert_course300 --source <历史/备份的 course300_20261216 目录> "
            "--output .cache/dataset_work/temporary/course300_20261216_yolo "
            "--holdout .cache/dataset_work/temporary/course300_20261216_holdout"
        ),
    )
    parser.add_argument(
        "--source",
        default=SOURCE,
        help=(
            "【必须显式指定】旧版 course300 数据树（含 manifest.json 与 train/val/test 原图）的"
            "历史/备份路径；正式 DS-REF-01 dataset/ 已无 dataset/processed 旧树，不提供默认路径"
        ),
    )
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help=(
            "新的 v5 兼容 YOLO 输出目录；默认位于安全缓存 .cache/dataset_work/temporary/，"
            "显式路径仅允许 results/ 或 .cache/dataset_work/ 等非受保护位置（拒绝 dataset/）"
        ),
    )
    parser.add_argument(
        "--holdout",
        default=HOLDOUT,
        help=(
            "新的保留集输出目录；默认位于安全缓存 .cache/dataset_work/temporary/，"
            "显式路径同样不得写入 dataset/ 等受保护目录"
        ),
    )
    parser.add_argument(
        "--v5-manifest",
        default=V5_MANIFEST,
        help=(
            "可选：显式历史 head_detection_v5/manifest.json 路径，用于按 SHA-256 复用人工头框；"
            "默认不读取旧 dataset/processed 路径，未提供时 box_xyxy 为 null"
        ),
    )
    args = parser.parse_args()
    if not args.source:
        parser.error(
            "历史复现必须显式提供 --source（旧 course300 数据树的历史/备份副本路径）。"
            "正式 DS-REF-01 dataset/ 已无 dataset/processed 旧树，不会自动读取或创建它；"
            "默认输出安全写往 .cache/dataset_work/temporary/。"
        )
    v5_path = project_path(args.v5_manifest) if args.v5_manifest else None
    counts = convert(
        project_path(args.source),
        project_path(args.output),
        project_path(args.holdout),
        v5_manifest=v5_path if v5_path is not None and v5_path.is_file() else None,
    )
    print(
        f"已生成 {args.output}：训练 {counts['train']} 张 | 验证 {counts['val']} 张 | "
        f"测试 {counts['test']} 张"
    )
    print(f"保留集清单：{args.holdout}/manifest.json")


if __name__ == "__main__":
    main()
