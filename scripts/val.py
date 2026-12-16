"""Validate two-stage goggles decisions on the reviewed development split."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from typing import TYPE_CHECKING, cast

from scripts.local_config import DEFAULT_CONFIG, inference_pipeline, load_local
from src.common import dataset_config, load_yaml, project_path, require_review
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Explicit training YAML, bypassing local.yaml")
    parser.add_argument("--weights", help="Override the configured classifier checkpoint")
    parser.add_argument("--device")
    parser.add_argument(
        "--resize-oversize", action=argparse.BooleanOptionalAction,
        help="Evaluate an in-memory resized variant of oversized JPEGs",
    )
    args = parser.parse_args()

    try:
        config = load_yaml(project_path(args.config or DEFAULT_CONFIG))
        local = {} if args.config else load_local()
        if args.resize_oversize is None:
            args.resize_oversize = local.get("val", {}).get("resize_oversize", False)
        data = project_path(local.get("data", {}).get("train", config["data"]))
        require_review(dataset_config(data / "data.yaml"))
        from scripts.goggles_training import CLASSES, face_in_head, read

        pipeline = inference_pipeline(local, args.device, args.weights, config["face_weights"])
        counts = {label: Counter(total=0, correct=0, abstained=0, rejected=0) for label in (*CLASSES, "unknown")}
        localization = Counter(total=0, correct=0)
        classification = Counter(total=0, correct=0)
        reasons: Counter[str] = Counter()
        resized = 0
        labels = {value: key for key, value in LABELS.items()} | {UNKNOWN: "unknown"}
        for row in read(data / "manifest.json")["splits"]["val"]:
            class_ids = row["class_ids"]
            if len(class_ids) > 1:
                raise ValueError(f"Expected a single label for {row['filename']}")
            expected = CLASSES[class_ids[0]] if class_ids else "unknown"
            path = data / "images/val" / row["filename"]
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed validation image: {path.name}")
            head_box = row["box_xyxy"]
            counts[expected]["total"] += 1
            if expected != "unknown" and head_box:
                localization["total"] += 1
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
            located = bool(face_box and head_box and face_in_head(face_box, head_box))
            if expected != "unknown" and head_box:
                localization["correct"] += located
                if located:
                    classification["total"] += 1
                    classification["correct"] += predicted == expected
            reasons[result["reason"]] += 1
            counts[expected]["abstained"] += predicted == "unknown"
            counts[expected]["correct"] += predicted == expected and (expected == "unknown" or located)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({
        "split": "val",
        "input_profile": "oversized_jpeg_resized_to_1600" if args.resize_oversize else "original_upload",
        "resized": resized,
        "weights_sha256": pipeline.classifier_digest,
        "localization": localization,
        "classification_after_reverse_on_localized": classification,
        "counts": counts,
        "reasons": reasons,
    }, indent=2))


if __name__ == "__main__":
    main()
