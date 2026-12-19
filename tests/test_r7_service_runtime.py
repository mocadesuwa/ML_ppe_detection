"""Round 7 runtime invariants for the single shared, serialized service pipeline.

These tests use tiny in-memory fakes. They never load real weights or decode
media files, so they check handshake/worker wiring, request isolation and
runtime metadata quickly and deterministically.
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import threading
import time
import unittest
from unittest.mock import patch

import src.backend.inference_worker as worker_module
from src.backend.application import DemoApplication
from src.backend.inference_worker import serve


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def frame(header: dict, body: bytes = b"") -> bytes:
    content = json.dumps(header, ensure_ascii=False).encode("utf-8")
    return struct.pack(">I", len(content)) + content + body


def image_request(request_id: str, image: bytes) -> bytes:
    return frame({
        "op": "predict",
        "id": request_id,
        "model": "yolo_two_stage",
        "meta_len": 0,
        "image_len": len(image),
    }, image)


def metadata_request(request_id: str) -> bytes:
    return frame({"op": "metadata", "id": request_id})


def output_frames(content: bytes) -> list[dict]:
    values: list[dict] = []
    position = 0
    while position < len(content):
        length = struct.unpack(">I", content[position:position + 4])[0]
        position += 4
        values.append(json.loads(content[position:position + length].decode("utf-8")))
        position += length
    return values


class RecordingPipeline:
    """Small stand-in for GogglesYoloClassifier used by DemoApplication."""

    def __init__(self, *, delay: float = 0.0, fail_on: bytes | None = None) -> None:
        self.delay = delay
        self.fail_on = fail_on
        self.status = "standby"
        self.device = "cpu"
        self.face_weights = r"C:\secret\weights\face.onnx"
        self.classifier_weights = r"C:\secret\weights\goggles.pt"
        self.reverse_weights = r"C:\secret\weights\reverse.pt"
        self._tracking_lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.predictions: list[bytes] = []
        self.predict_threads: list[str] = []
        self.runtime_info_calls = 0

    def runtime_info(self) -> dict[str, str]:
        with self._tracking_lock:
            self.runtime_info_calls += 1
        return {
            "model_version": "course1000-e06-seed123-demo",
            "training_dataset": "course1000_v1_20261219",
            "device": "cpu",
            "status": self.status,
        }

    def predict(self, content: bytes) -> dict:
        with self._tracking_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.predictions.append(content)
            self.predict_threads.append(threading.current_thread().name)
        try:
            if self.fail_on is not None and content == self.fail_on:
                raise RuntimeError("fixture inference failure")
            if self.delay:
                time.sleep(self.delay)
            self.status = "loaded"
            return {
                "label": "unable_to_determine",
                "reason": "no_reliable_face",
                "source_sha256": sha256(content),
                "byte_count": len(content),
                "device": "cpu",
            }
        finally:
            with self._tracking_lock:
                self.active -= 1


class SharedPipelineConstructionTests(unittest.TestCase):
    def test_worker_main_builds_one_pipeline_directly_for_demo_application(self) -> None:
        pipeline = RecordingPipeline()
        with (
            patch.object(
                worker_module.goggles_yolo,
                "create_inference_pipeline",
                return_value=pipeline,
            ) as create,
            patch.object(worker_module, "serve", return_value=0) as serve_mock,
            patch.object(sys, "argv", ["inference_worker.py", "--device", "cpu"]),
        ):
            code = worker_module.main()
        self.assertEqual(code, 0)
        create.assert_called_once_with("cpu")
        serve_mock.assert_called_once()
        args = serve_mock.call_args.args
        kwargs = serve_mock.call_args.kwargs
        application = args[2]
        self.assertIsInstance(application, DemoApplication)
        self.assertIs(application.yolo, pipeline)
        self.assertEqual(kwargs, {"log_predictions": False})
        before = application.metadata()["models"][0]
        self.assertEqual(
            (before["version"], before["training_dataset"], before["device"], before["status"]),
            ("course1000-e06-seed123-demo", "course1000_v1_20261219", "cpu", "standby"),
        )
        result = application.predict("yolo_two_stage", b"image-bytes")
        self.assertEqual(result["model_id"], "yolo_two_stage")
        self.assertEqual(result["source_sha256"], sha256(b"image-bytes"))
        self.assertEqual(result["byte_count"], len(b"image-bytes"))
        after = application.metadata()["models"][0]
        self.assertEqual(after["status"], "loaded")
        self.assertEqual(pipeline.active, 0)
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(pipeline.predictions, [b"image-bytes"])
        self.assertEqual(pipeline.runtime_info_calls, 2)

    def test_worker_main_defaults_to_cpu_device(self) -> None:
        pipeline = RecordingPipeline()
        with (
            patch.object(
                worker_module.goggles_yolo,
                "create_inference_pipeline",
                return_value=pipeline,
            ) as create,
            patch.object(worker_module, "serve", return_value=0),
            patch.object(sys, "argv", ["inference_worker.py"]),
        ):
            self.assertEqual(worker_module.main(), 0)
        create.assert_called_once_with("cpu")


class WorkerServeRuntimeTests(unittest.TestCase):
    def test_single_pipeline_serves_images_and_metadata_serially_on_main_thread(self) -> None:
        pipeline = RecordingPipeline(delay=0.005)
        application = DemoApplication(pipeline)
        images = {
            "img-1": b"alpha-image",
            "img-2": b"beta-image",
            "img-3": b"gamma-image",
        }
        payload = b"".join((
            metadata_request("meta-1"),
            image_request("img-1", images["img-1"]),
            image_request("img-2", images["img-2"]),
            metadata_request("meta-2"),
            image_request("img-3", images["img-3"]),
        ))
        sink = io.BytesIO()
        logs: list[str] = []
        with patch(
            "src.inference.goggles_yolo.create_inference_pipeline",
            side_effect=AssertionError("worker must not recreate the pipeline"),
        ):
            code = serve(io.BytesIO(payload), sink, application, logs.append)
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        frames = output_frames(sink.getvalue())
        self.assertEqual(
            [(item["type"], item.get("id")) for item in frames],
            [
                ("ready", None),
                ("metadata_result", "meta-1"),
                ("result", "img-1"),
                ("result", "img-2"),
                ("metadata_result", "meta-2"),
                ("result", "img-3"),
            ],
        )
        ready_model = frames[0]["metadata"]["models"][0]
        self.assertEqual(
            (ready_model["id"], ready_model["version"], ready_model["training_dataset"],
             ready_model["device"], ready_model["status"]),
            ("yolo_two_stage", "course1000-e06-seed123-demo", "course1000_v1_20261219",
             "cpu", "standby"),
        )
        metadata_frames = [item for item in frames if item["type"] == "metadata_result"]
        self.assertEqual([item["id"] for item in metadata_frames], ["meta-1", "meta-2"])
        for item, expected_status in zip(metadata_frames, ("standby", "loaded")):
            self.assertEqual(item["status"], 200)
            model = item["metadata"]["models"][0]
            self.assertEqual(
                (model["id"], model["version"], model["training_dataset"],
                 model["device"], model["status"]),
                ("yolo_two_stage", "course1000-e06-seed123-demo", "course1000_v1_20261219",
                 "cpu", expected_status),
            )
        result_frames = [item for item in frames if item["type"] == "result"]
        self.assertEqual([item["id"] for item in result_frames], ["img-1", "img-2", "img-3"])
        for item in result_frames:
            expected = images[item["id"]]
            body = item["body"]
            self.assertEqual(item["status"], 200)
            self.assertEqual(body["model_id"], "yolo_two_stage")
            self.assertEqual(body["source_sha256"], sha256(expected))
            self.assertEqual(body["byte_count"], len(expected))
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(pipeline.active, 0)
        self.assertEqual(
            pipeline.predictions,
            [images["img-1"], images["img-2"], images["img-3"]],
        )
        self.assertEqual(set(pipeline.predict_threads), {threading.main_thread().name})
        self.assertEqual(pipeline.runtime_info_calls, 1 + len(metadata_frames))
        for item in [frames[0], *metadata_frames]:
            serialized_frame = json.dumps(item, ensure_ascii=False)
            for leaked in ("secret", "weights", ".pt", ".onnx", ":\\", "C:/"):
                self.assertNotIn(leaked, serialized_frame)

    def test_prediction_error_keeps_worker_alive_for_next_sequential_image(self) -> None:
        pipeline = RecordingPipeline(fail_on=b"boom")
        application = DemoApplication(pipeline)
        payload = b"".join((
            metadata_request("meta-1"),
            image_request("boom", b"boom"),
            image_request("after-error", b"after-error"),
            metadata_request("meta-2"),
        ))
        sink = io.BytesIO()
        logs: list[str] = []
        code = serve(io.BytesIO(payload), sink, application, logs.append)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        self.assertEqual(
            [(item["type"], item.get("id")) for item in frames],
            [
                ("ready", None),
                ("metadata_result", "meta-1"),
                ("error", "boom"),
                ("result", "after-error"),
                ("metadata_result", "meta-2"),
            ],
        )
        self.assertEqual(frames[2]["status"], 500)
        self.assertEqual(frames[2]["error"], "识别失败，请检查服务窗口中的提示。")
        self.assertEqual(frames[3]["body"]["source_sha256"], sha256(b"after-error"))
        self.assertEqual(frames[4]["status"], 200)
        self.assertEqual(logs, ["worker: prediction failed: fixture inference failure"])
        self.assertEqual(pipeline.active, 0)
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(pipeline.predictions, [b"boom", b"after-error"])


if __name__ == "__main__":
    unittest.main()
