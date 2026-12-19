"""Validate the stage-one face detector or the two-stage goggles pipeline."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from scripts import ds_training_io as ds_io
from scripts.local_config import (
    DEFAULT_CONFIG, inference_pipeline, load_local, validate_active_dataset_paths,
)
from src.common import project_path
# Legacy shared YAML helpers do not yet declare mapping key/value types.
from src.common import dataset_config, load_yaml, require_review  # pyright: ignore[reportUnknownVariableType]
from src.inference.image_io import ImageInputError, OversizedImageError
from src.inference.yolo_labels import LABELS, UNKNOWN

if TYPE_CHECKING:
    from src.inference.goggles_types import PredictionWithBox
    from src.inference.goggles_yolo import GogglesYoloClassifier


def resize_oversize_jpeg(content: bytes) -> bytes:
    """Build an in-memory upload variant and preserve face-box coordinates."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(content)) as source:
        if source.format != "JPEG":
            raise ImageInputError("Offline resizing is only supported for oversized JPEG images")
        # JPEG draft limits the decoded image before conversion and resampling.
        source.draft("RGB", (1600, 1600))
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=95)
    return out.getvalue()


def predict_validation_image(
    pipeline: GogglesYoloClassifier, content: bytes, *, resize_oversize: bool
) -> tuple[PredictionWithBox, bool]:
    try:
        prediction = pipeline.predict(content, include_face_box=True)
        return cast("PredictionWithBox", prediction), False
    except OversizedImageError:
        if not resize_oversize:
            raise
    from PIL import Image

    with Image.open(io.BytesIO(content)) as original:
        w, h = original.size
        if original.getexif().get(274, 1) in (5, 6, 7, 8):
            w, h = h, w
    prediction = pipeline.predict(resize_oversize_jpeg(content), include_face_box=True)
    result = cast("PredictionWithBox", prediction)
    if box := result["face_box"]:
        size = result["image_size"]
        sx, sy = w / size["width"], h / size["height"]
        x1, y1, x2, y2 = box
        result["face_box"] = (round(x1*sx), round(y1*sy), round(x2*sx), round(y2*sy))
    return result, True


def format_accuracy(correct: int, total: int) -> str:
    if total == 0:
        return "0/0（无样本）"
    return f"{correct}/{total}（{correct / total:.2%}）"


def print_validation_summary(
    counts: dict[str, Counter[str]],
    localization: Counter[str],
    classification: Counter[str],
    *,
    weights: str,
    resize_oversize: bool,
    resized: int,
    elapsed: float,
) -> None:
    total = sum(group["total"] for group in counts.values())
    correct = sum(group["correct"] for group in counts.values())
    rejected = sum(group["rejected"] for group in counts.values())
    abstained = sum(group["abstained"] for group in counts.values())
    profile = "超大 JPEG 内存缩图" if resize_oversize else "原图上传限制"
    lines = [
        "\n=== 开发集验证完成 ===",
        f"分类权重：{weights}",
        f"输入方式：{profile} | 共 {total} 张 | 缩图 {resized} 张 | 耗时 {elapsed:.2f} 秒",
    ]
    if localization["total"]:
        lines.append(f"人脸定位：{format_accuracy(localization['correct'], localization['total'])}")
    else:
        lines.append("人脸定位：无人工头框标注，不统计")
    lines.append(
        f"定位分母：有效 {localization['total']}/{total} | "
        f"未统计分母 {total - localization['total']}/{total}（无人工参考头框或标签未知）"
    )
    lines.extend([
        f"定位后判定：{format_accuracy(classification['correct'], classification['total'])}",
        f"端到端准确率：{format_accuracy(correct, total)}",
    ])
    if not localization["total"]:
        lines.append("说明：定位后判定按流程返回值中含人脸框的样本统计，端到端不要求人工头框。")
    for label, title in (("wearing", "已佩戴"), ("not_wearing", "未佩戴"), ("unknown", "无法判断")):
        group = counts[label]
        if group["total"]:
            lines.append(f"标注为{title}：{format_accuracy(group['correct'], group['total'])}")
    lines.append(f"模型无法判断 {abstained} 张 | 输入拒收 {rejected} 张")
    # Keep stdout machine-readable for callers that parse the JSON report.
    print("\n".join(lines), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("face", "goggles"), default="goggles")
    parser.add_argument("--config", help="Explicit stage YAML, bypassing local.yaml")
    parser.add_argument("--weights", help="Override the checkpoint for the selected stage")
    parser.add_argument("--name", help="Override the stage-one validation output name")
    parser.add_argument("--batch", type=int, help="Override the stage-one validation batch size")
    parser.add_argument("--start", action="store_true", help="Run stage-one validation rather than preview it")
    parser.add_argument("--device")
    parser.add_argument(
        "--resize-oversize", action=argparse.BooleanOptionalAction,
        help="Evaluate an in-memory resized variant of oversized JPEGs",
    )
    args = parser.parse_args()
    if args.stage == "face":
        if args.resize_oversize is not None:
            parser.error("--resize-oversize only applies to goggles validation")
        from scripts.face_validation import run_face_validation

        try:
            run_face_validation(
                project_path(args.config) if args.config else None,
                {} if args.config else load_local(),
                {key: getattr(args, key) for key in ("weights", "device", "name", "batch")},
                start=args.start,
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))
        return
    if args.name is not None or args.batch is not None or args.start:
        parser.error("--name, --batch and --start only apply to --stage face")
    started = perf_counter()

    try:
        config = cast(dict[str, Any], load_yaml(project_path(args.config or DEFAULT_CONFIG)))
        local = {} if args.config else load_local()
        validate_active_dataset_paths(local)
        if args.resize_oversize is None:
            args.resize_oversize = local.get("val", {}).get("resize_oversize", False)
        data = project_path(local.get("data", {}).get("train", config["data"]))
        new_layout = (data / "manifest.csv").is_file()
        if not new_layout:
            require_review(cast(dict[str, Any], dataset_config(data / "data.yaml")))
        from scripts.goggles_training import CLASSES, face_in_head, read

        pipeline = inference_pipeline(local, args.device, args.weights, config["face_weights"])
        counts = {label: Counter(total=0, correct=0, abstained=0, rejected=0) for label in (*CLASSES, "unknown")}
        localization = Counter(total=0, correct=0)
        classification = Counter(total=0, correct=0)
        missing_manual_head = 0
        unknown_label = 0
        reasons: Counter[str] = Counter()
        resized = 0
        labels = {value: key for key, value in LABELS.items()} | {UNKNOWN: "unknown"}
        val_items: list[dict[str, Any]] = []
        if new_layout:
            from scripts.course1000_experiments import validate_course1000_identity

            identity = validate_course1000_identity(
                ds_io.load_course1000_identity(data.parent.parent, verify_image_hashes=False)
            )
            for row in identity["rows_by_split"]["val"]:
                val_items.append({
                    "expected": str(row["label"]),
                    "path": row["image_path"],
                    "sha256": row["sha256"],
                    "head_box": row.get("box_xyxy") or row.get("reference_head"),
                })
        else:
            manifest = cast(dict[str, Any], read(data / "manifest.json"))
            for row in manifest["splits"]["val"]:
                class_ids = row["class_ids"]
                if len(class_ids) > 1:
                    raise ValueError(f"Expected a single label for {row['filename']}")
                expected = CLASSES[class_ids[0]] if class_ids else "unknown"
                val_items.append({
                    "expected": expected,
                    "path": data / "images/val" / row["filename"],
                    "sha256": row["sha256"],
                    "head_box": row.get("box_xyxy"),
                })
        for row in val_items:
            expected = str(row["expected"])
            path = row["path"]
            content = Path(path).read_bytes()
            if hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed validation image: {Path(path).name}")
            head_box = row.get("head_box")
            counts[expected]["total"] += 1
            if expected == "unknown":
                unknown_label += 1
            elif head_box:
                localization["total"] += 1
            else:
                missing_manual_head += 1
            try:
                result, was_resized = predict_validation_image(pipeline, content, resize_oversize=args.resize_oversize)
                resized += was_resized
            except ImageInputError:
                # Count upload-contract rejections separately; never convert them
                # into a correct "unknown" verdict or silently drop examples.
                reasons["input_rejected"] += 1
                counts[expected]["rejected"] += 1
                continue
            predicted = labels[result["label"]]
            face_box = result["face_box"]
            if head_box:
                located = bool(face_box and face_in_head(face_box, head_box))
            else:
                located = face_box is not None
            if expected != "unknown" and head_box:
                localization["correct"] += located
            if expected != "unknown" and located:
                classification["total"] += 1
                classification["correct"] += predicted == expected
            reasons[result["reason"]] += 1
            counts[expected]["abstained"] += predicted == "unknown"
            counts[expected]["correct"] += predicted == expected and (expected == "unknown" or located)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    total_rows = sum(group["total"] for group in counts.values())
    print(json.dumps({
        "split": "val",
        "input_profile": "oversized_jpeg_resized_to_1600" if args.resize_oversize else "original_upload",
        "resized": resized,
        "weights_sha256": pipeline.classifier_digest,
        "localization": localization,
        "localization_denominator": {
            "total_rows": total_rows,
            "effective_with_manual_head": localization["total"],
            "uncounted_missing_manual_head": missing_manual_head,
            "uncounted_unknown_label": unknown_label,
            "uncounted_total": missing_manual_head + unknown_label,
            "note": (
                "effective = wearing/not_wearing rows with a manual reference head box; "
                "uncounted rows are excluded from localization statistics (predicted face_box is never used as reference)."
            ),
        },
        "classification_after_reverse_on_localized": classification,
        "counts": counts,
        "reasons": reasons,
    }, indent=2), flush=True)
    print_validation_summary(
        counts, localization, classification,
        weights=str(pipeline.classifier_weights),
        resize_oversize=args.resize_oversize,
        resized=resized,
        elapsed=perf_counter() - started,
    )


if __name__ == "__main__":
    main()
