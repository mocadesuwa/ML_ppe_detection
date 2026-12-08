"""Model selection and inference shared by the web service entry points."""
from pathlib import Path
from time import perf_counter

from src.inference.goggles_yolo import GogglesYoloClassifier
from src.inference.image_classifier import MAX_UPLOAD_BYTES, ImageClassifier
from src.inference.predict_goggles_position import UNKNOWN, GogglesPositionClassifier


class DemoApplication:
    def __init__(self, weights: Path, candidate: Path | None, device: str,
                 position: GogglesPositionClassifier | None = None,
                 yolo: GogglesYoloClassifier | None = None):
        self.models = {"baseline": ImageClassifier(weights, device)}
        self.position = position
        self.yolo = yolo
        if candidate:
            self.models["candidate"] = ImageClassifier(candidate, device)

    def metadata(self) -> dict:
        models = []
        for key, model in self.models.items():
            baseline = key == "baseline"
            models.append({
                "id": key,
                "name": "当前基线" if baseline else "微调实验模型",
                "run_name": model.record["parameters"].get("name", model.weights.parent.name),
                "note": "既往测试结果见项目报告" if baseline else "仅按验证集选择，尚无新的独立测试",
            })
        if self.yolo is not None:
            models.append({
                "id": "yolo_two_stage",
                "name": "双阶段 YOLO（实验）",
                "run_name": "YOLOv8n-face + YOLO11n-cls",
                "note": "请选择眼部清晰的单人原图。检测到一张脸才会分类，分类分数不足时返回无法判断。",
            })
        if self.position is not None:
            models.append({
                "id": "combined",
                "name": "双阶段识别",
                "run_name": "位置 + MobileNetV3",
                "note": "使用单人照片。位置证据不足时，用自动裁剪的头像交给原基线。",
            })
            models.append({
                "id": "position",
                "name": "位置判定（实验）",
                "run_name": "YuNet + SafetyVision",
                "note": "请用带完整额头的单人原图。未检出人脸或护目镜时按未佩戴处理。",
            })
        return {"models": models, "max_upload_bytes": MAX_UPLOAD_BYTES}

    def predict(self, model_id: str, content: bytes) -> dict:
        if model_id == "yolo_two_stage" and self.yolo is not None:
            return {"model_id": model_id, **self.yolo.predict(content)}
        if model_id in {"combined", "position"} and self.position is not None:
            started = perf_counter()
            position = self.position.predict(content, standalone=model_id == "position")
            if model_id == "position":
                return {"model_id": model_id, **position}

            source = "undetermined" if position["label"] == UNKNOWN else "position"
            result = position
            crop = position.get("crop_xyxy_pixels")
            if (source == "undetermined" and position["reason"] == "insufficient_eye_evidence"
                    and crop is not None):
                baseline = self.models["baseline"].predict(content, crop=crop)
                result = {**position, **baseline, "position_label": UNKNOWN}
                source = "baseline"
            return {
                "model_id": model_id, **result, "decision_source": source,
                "elapsed_ms": round((perf_counter() - started) * 1000, 1),
            }
        if model_id not in self.models:
            raise ValueError("请选择页面提供的模型。")
        return {"model_id": model_id, **self.models[model_id].predict(content)}
