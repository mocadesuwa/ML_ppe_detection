"""Expose the two-stage YOLO pipeline to the web service."""
import inspect

from src.inference.goggles_yolo import GogglesYoloClassifier
from src.inference.image_io import MAX_UPLOAD_BYTES

MODEL_ID = "yolo_two_stage"
UNKNOWN_RUNTIME_VALUE = "unknown"
_RUNTIME_FIELDS = (
    ("version", "model_version"),
    ("training_dataset", "training_dataset"),
    ("device", "device"),
    ("status", "status"),
)


def _runtime_metadata(yolo: object) -> dict:
    fallback = {field: UNKNOWN_RUNTIME_VALUE for field, _ in _RUNTIME_FIELDS}
    try:
        runtime_info = getattr(yolo, "runtime_info", None)
        if not callable(runtime_info):
            return fallback
        info = runtime_info()
    except Exception:
        return fallback
    if not isinstance(info, dict):
        return fallback
    values = {}
    for field, source in _RUNTIME_FIELDS:
        value = info.get(source)
        if not isinstance(value, str) or not value.strip():
            return fallback
        values[field] = value
    return values


class DemoApplication:
    def __init__(self, yolo: GogglesYoloClassifier):
        self.yolo = yolo

    def metadata(self) -> dict:
        model = {
            "id": MODEL_ID,
            "name": "双阶段 YOLO",
            "run_name": "YOLOv8n-face + YOLO11n-cls",
            "note": "使用眼部清晰的单人原图。没有唯一人脸或分类分数不足时，返回无法判断。",
            **_runtime_metadata(self.yolo),
        }
        return {"models": [model], "max_upload_bytes": MAX_UPLOAD_BYTES}

    def predict(self, model_id: str, content: bytes) -> dict:
        if model_id != MODEL_ID:
            raise ValueError("当前服务仅支持 yolo_two_stage。")
        predict = self.yolo.predict
        try:
            parameters = inspect.signature(predict).parameters
        except (TypeError, ValueError):
            parameters = None
        supports_explain = parameters is None or "include_explain" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        if supports_explain:
            prediction = predict(content, include_face_box=True, include_explain=True)
        else:
            # Legacy/injected pipelines without explain support keep their old contract.
            prediction = predict(content)
        return {"model_id": MODEL_ID, **prediction}
