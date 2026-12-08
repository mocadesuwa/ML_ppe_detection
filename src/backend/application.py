"""Expose the two-stage YOLO pipeline to the web service."""
from src.inference.goggles_yolo import GogglesYoloClassifier
from src.inference.image_io import MAX_UPLOAD_BYTES

MODEL_ID = "yolo_two_stage"


class DemoApplication:
    def __init__(self, yolo: GogglesYoloClassifier):
        self.yolo = yolo

    def metadata(self) -> dict:
        model = {
            "id": MODEL_ID,
            "name": "双阶段 YOLO",
            "run_name": "YOLOv8n-face + YOLO11n-cls",
            "note": "使用眼部清晰的单人原图。没有唯一人脸或分类分数不足时，返回无法判断。",
        }
        return {"models": [model], "max_upload_bytes": MAX_UPLOAD_BYTES}

    def predict(self, model_id: str, content: bytes) -> dict:
        if model_id != MODEL_ID:
            raise ValueError("当前服务仅支持 yolo_two_stage。")
        return {"model_id": MODEL_ID, **self.yolo.predict(content)}
