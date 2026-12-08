"""Run goggles classification on a single encoded image."""
from __future__ import annotations

import hashlib
import io
import threading
import time
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import open as open_pillow_image

from src.json_io import canonical, read_json
from src.model.classification_model import completed_training_record, load_classifier, predict_image
from src.common import local_caches, project_path, select_device, sha256

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
CLASSES = ["not_wearing_goggles", "wearing_goggles"]


def decode_image(content: bytes):
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("请选择不超过8MB的静态头像图片。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            # Keep the normal Pillow decoder when an optional model patches Image.open.
            with open_pillow_image(io.BytesIO(content)) as opened:
                if opened.format not in {"JPEG", "PNG", "BMP", "WEBP"} or getattr(opened, "n_frames", 1) != 1:
                    raise ValueError("只支持静态JPG、PNG、BMP和WebP，不支持动图。")
                if opened.width * opened.height > MAX_IMAGE_PIXELS or min(opened.size) < 16:
                    raise ValueError("图片尺寸需至少16×16，且总像素不超过1600万。")
                opened.verify()
            with open_pillow_image(io.BytesIO(content)) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("图片无法读取，请使用完整、尺寸合适的静态图片。") from error


class ImageClassifier:
    def __init__(self, weights: Path, requested_device: str):
        self.weights = weights.resolve()
        self.record = completed_training_record(self.weights)
        if self.record.get("parameters", {}).get("classes") != CLASSES or self.record["mode"] != "baseline":
            raise ValueError("演示仅接受已完成的护目镜二分类baseline模型。")
        self.weights_digest = sha256(self.weights)
        self.record_digest = sha256(self.weights.parent / "experiment.json")
        self.requested_device = requested_device
        self.lock = threading.Lock()
        self.network = self.transform = None
        self.known_bytes, self.known_pixels = {}, {}
        data = self.record["parameters"].get("data")
        if isinstance(data, str) and (project_path(data) / "manifest.json").is_file():
            manifest = read_json(project_path(data) / "manifest.json")
            if manifest.get("dataset_fingerprint") != self.record["dataset_fingerprint"]:
                raise ValueError("模型对应的数据清单已变化。")
            for subset, rows in manifest["splits"].items():
                for row in rows:
                    self.known_bytes.setdefault(row["sha256"], set()).add(subset)
                    self.known_pixels.setdefault(row["pixel_sha256"], set()).add(subset)

    def predict(self, content: bytes, *, crop: tuple[int, int, int, int] | None = None) -> dict:
        image = decode_image(content)
        size = {"width": image.width, "height": image.height}
        digest = hashlib.sha256(content).hexdigest()
        pixels = hashlib.sha256(canonical(size).encode("utf-8") + b"\0" + image.tobytes()).hexdigest()
        known = sorted(self.known_bytes.get(digest, set()) | self.known_pixels.get(pixels, set()))
        started = time.perf_counter()
        if crop is not None:
            image = image.crop(crop)
        with self.lock:
            if (sha256(self.weights) != self.weights_digest
                    or sha256(self.weights.parent / "experiment.json") != self.record_digest):
                raise ValueError("模型文件或运行记录已变化，请重启演示服务。")
            if self.network is None:
                import torch
                from src.model.preprocessing import build_transform
                local_caches()
                torch.set_num_threads(2)
                selected = select_device(self.requested_device)
                self.device = "cpu" if selected == "cpu" else f"cuda:{selected}"
                self.network, checkpoint = load_classifier(self.weights, self.device, classes=CLASSES,
                                                           dataset_fingerprint=self.record["dataset_fingerprint"])
                if checkpoint.get("config_sha256") != self.record["config_sha256"] or checkpoint.get("mode") != "baseline":
                    self.network = None
                    raise ValueError("模型检查点与已完成训练记录不一致。")
                self.transform = build_transform()
            row = predict_image(
                self.network, image, self.transform, self.device, CLASSES,
                invalid_output_message="模型没有返回有效的两类分数。",
            )
        return {**row, "image_size": size, "source_sha256": digest, "known_splits": known,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "weights_sha256": self.weights_digest, "device": self.device,
                "probability_note": "分数未经概率校准；未匹配到已登记头像不代表已证明来源独立。"}
