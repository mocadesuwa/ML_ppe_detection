"""Predict goggles use on one photo or a directory of photos."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from scripts.local_config import inference_pipeline, load_local
from src.common import IMAGE_SUFFIXES, project_path
from src.inference.goggles_types import Prediction
from src.inference.goggles_yolo import GogglesYoloClassifier
from src.inference.image_io import MAX_UPLOAD_BYTES
from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING

VERDICTS = {WEARING: "已佩戴", NOT_WEARING: "未佩戴", UNKNOWN: "无法判断"}


def predict_image(pipeline: GogglesYoloClassifier, path: Path) -> Prediction:
    with path.open("rb") as image:
        return pipeline.predict(image.read(MAX_UPLOAD_BYTES + 1))


def predict_directory(pipeline: GogglesYoloClassifier, directory: Path) -> int:
    images = sorted(
        path for path in directory.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )
    if not images:
        raise ValueError(f"目录中没有可用图片（JPG、JPEG、PNG、BMP、WebP）：{directory}")

    total = len(images)
    print(f"批量推理 | {total} 张 | 设备设置 {pipeline.requested_device}")
    print(f"分类权重：{pipeline.classifier_weights}", flush=True)
    counts: Counter[str] = Counter()
    failed = 0
    started = perf_counter()
    for index, path in enumerate(images, 1):
        prefix = f"[{index}/{total}] {path.name}"
        try:
            result = predict_image(pipeline, path)
        except (OSError, RuntimeError, ValueError) as error:
            failed += 1
            print(f"{prefix} | 处理失败 | {error}", flush=True)
            continue

        label = result["label"]
        counts[label] += 1
        score = result.get("probabilities", {}).get(label)
        confidence = f"{score:.2%}" if score is not None else "--"
        print(
            f"{prefix} | {VERDICTS[label]} | {confidence} | "
            f"{result['elapsed_ms']} ms | {result['reason']}",
            flush=True,
        )

    elapsed = perf_counter() - started
    print(f"\n批量推理完成 | 共 {total} 张 | 处理失败 {failed} 张")
    print(" | ".join(f"{text} {counts[label]} 张" for label, text in VERDICTS.items()))
    print(f"总耗时 {elapsed:.2f} 秒 | 平均每张 {elapsed * 1000 / total:.1f} ms")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--image", dest="image_option", type=Path, help="Image file or directory")
    parser.add_argument("--weights", help="Override the configured classifier checkpoint")
    parser.add_argument("--device")
    args = parser.parse_args()

    try:
        local = load_local()
        if args.image and args.image_option:
            raise ValueError("Specify the image either positionally or with --image")
        path = args.image or args.image_option
        if path is None:
            configured = local.get("predict", {}).get("image")
            if not configured:
                raise ValueError("Specify an image or set predict.image in configs/local.yaml")
            path = project_path(configured)
        pipeline = inference_pipeline(local, args.device, args.weights)
        if path.is_dir():
            return predict_directory(pipeline, path)
        result = predict_image(pipeline, path)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
