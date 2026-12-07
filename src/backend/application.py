"""Model selection and inference shared by the web service entry points."""
from pathlib import Path

from src.inference.image_classifier import MAX_UPLOAD_BYTES, ImageClassifier
from src.inference.predict_goggles_position import GogglesPositionClassifier


class DemoApplication:
    def __init__(self, weights: Path, candidate: Path | None, device: str,
                 position: GogglesPositionClassifier | None = None):
        self.models = {"baseline": ImageClassifier(weights, device)}
        self.position = position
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
        if self.position is not None:
            models.append({
                "id": "position",
                "name": "位置判定（实验）",
                "run_name": "YuNet + SafetyVision",
                "note": "请用带完整额头的单人原图。原验证头像 47 张中有 44 张无法判断。",
            })
        return {"models": models, "max_upload_bytes": MAX_UPLOAD_BYTES}

    def predict(self, model_id: str, content: bytes) -> dict:
        if model_id == "position" and self.position is not None:
            return {"model_id": model_id, **self.position.predict(content)}
        if model_id not in self.models:
            raise ValueError("请选择页面提供的模型。")
        return {"model_id": model_id, **self.models[model_id].predict(content)}
