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
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import src.backend.inference_worker as worker_module
from src.backend.application import DemoApplication
from src.backend.inference_worker import serve
from src.backend.video_service import SerializedPipeline, VideoApplication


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


def video_request(request_id: str, path: str, *, sample_fps: float = 2.0,
                  method: str = "hysteresis") -> bytes:
    return frame({
        "op": "video",
        "id": request_id,
        "video_path": path,
        "sample_fps": sample_fps,
        "method": method,
    })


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
    """Small stand-in for GogglesYoloClassifier used by SerializedPipeline."""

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
        self.predictions: list[tuple[bytes, bool]] = []
        self.runtime_info_calls = 0
        self._video_started = threading.Event()

    def runtime_info(self) -> dict[str, str]:
        with self._tracking_lock:
            self.runtime_info_calls += 1
        return {
            "model_version": "course1000-e06-seed123-demo",
            "training_dataset": "course1000_v1_20261219",
            "device": "cpu",
            "status": self.status,
        }

    def wait_for_video_start(self, timeout: float = 5.0) -> bool:
        return self._video_started.wait(timeout)

    def predict(self, content: bytes, *, include_face_box: bool = False) -> dict:
        with self._tracking_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.predictions.append((content, include_face_box))
        try:
            if content.startswith(b"video-frame"):
                self._video_started.set()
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
                "include_face_box": include_face_box,
                "device": "cpu",
            }
        finally:
            with self._tracking_lock:
                self.active -= 1


class FakeVideoApplication:
    """Synchronous small-result video double that still uses the shared pipeline."""

    def __init__(self, pipeline: SerializedPipeline) -> None:
        self.pipeline = pipeline
        self.calls: list[dict] = []

    def analyze_video(self, path: str, *, sample_fps: float, method: str,
                      cancel: object = None, progress: object = None) -> dict:
        self.calls.append({
            "path": path,
            "sample_fps": sample_fps,
            "method": method,
            "cancel": cancel,
        })
        if callable(progress):
            progress({"stage": "analyzing", "percent": 50.0})
        result = self.pipeline.predict(
            b"video-frame:" + path.encode("utf-8"),
            include_face_box=True,
        )
        return {
            "path": path,
            "sample_fps": sample_fps,
            "method": method,
            "frame": result,
        }


class ScriptedSource:
    """Return scripted request frames, optionally gated on background events."""

    def __init__(self, frames: list[bytes | Callable[[], bytes]]) -> None:
        self.frames = list(frames)
        self.buffer = b""

    def read(self, length: int) -> bytes:
        while not self.buffer:
            if not self.frames:
                return b""
            item = self.frames.pop(0)
            self.buffer = item() if callable(item) else item
        chunk, self.buffer = self.buffer[:length], self.buffer[length:]
        return chunk


class SharedPipelineConstructionTests(unittest.TestCase):
    def test_concurrent_image_and_video_predictions_are_serialized_and_isolated(self) -> None:
        pipeline = RecordingPipeline(delay=0.01)
        serialized = SerializedPipeline(pipeline)
        count = 6
        start = threading.Barrier(count)
        results: list[dict | None] = [None] * count
        errors: list[BaseException] = []
        errors_lock = threading.Lock()

        def call(index: int) -> None:
            include_face_box = index % 2 == 1
            kind = "video" if include_face_box else "image"
            content = f"{kind}-frame-{index}".encode("utf-8")
            try:
                start.wait(timeout=5.0)
                results[index] = serialized.predict(content, include_face_box=include_face_box)
            except BaseException as error:  # pragma: no cover - surfaced by assertions
                with errors_lock:
                    errors.append(error)

        threads = [
            threading.Thread(target=call, args=(index,), name=f"predict-{index}", daemon=True)
            for index in range(count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(pipeline.active, 0)
        self.assertEqual(len(pipeline.predictions), count)
        for index in range(count):
            include_face_box = index % 2 == 1
            kind = "video" if include_face_box else "image"
            content = f"{kind}-frame-{index}".encode("utf-8")
            result = results[index]
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result["source_sha256"], sha256(content))
            self.assertEqual(result["byte_count"], len(content))
            self.assertEqual(result["include_face_box"], include_face_box)
        # Attribute access stays bound to the one wrapped pipeline object.
        self.assertEqual(serialized.device, "cpu")
        self.assertEqual(serialized.runtime_info()["model_version"], "course1000-e06-seed123-demo")

    def test_serialized_pipeline_releases_lock_after_error_and_isolates_next_call(self) -> None:
        pipeline = RecordingPipeline(fail_on=b"boom")
        serialized = SerializedPipeline(pipeline)
        with self.assertRaisesRegex(RuntimeError, "fixture inference failure"):
            serialized.predict(b"boom")
        result = serialized.predict(b"after-error", include_face_box=True)
        self.assertEqual(result["source_sha256"], sha256(b"after-error"))
        self.assertEqual(result["byte_count"], len(b"after-error"))
        self.assertTrue(result["include_face_box"])
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(pipeline.active, 0)
        self.assertEqual([content for content, _ in pipeline.predictions], [b"boom", b"after-error"])

    def test_worker_main_builds_one_serialized_pipeline_shared_by_both_applications(self) -> None:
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
        video_application = kwargs["video_application"]
        self.assertIsInstance(application, DemoApplication)
        self.assertIsInstance(video_application, VideoApplication)
        self.assertIsInstance(application.yolo, SerializedPipeline)
        self.assertIs(application.yolo, video_application.pipeline)
        self.assertEqual(application.yolo.runtime_info(), {
            "model_version": "course1000-e06-seed123-demo",
            "training_dataset": "course1000_v1_20261219",
            "device": "cpu",
            "status": "standby",
        })
        image_result = application.predict("yolo_two_stage", b"image-bytes")
        video_result = video_application.pipeline.predict(b"video-bytes", include_face_box=True)
        self.assertEqual(image_result["model_id"], "yolo_two_stage")
        self.assertEqual(image_result["source_sha256"], sha256(b"image-bytes"))
        self.assertEqual(video_result["source_sha256"], sha256(b"video-bytes"))
        self.assertTrue(video_result["include_face_box"])
        self.assertEqual(pipeline.active, 0)
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(
            pipeline.predictions,
            [(b"image-bytes", False), (b"video-bytes", True)],
        )
        self.assertEqual(pipeline.runtime_info_calls, 1)


class WorkerServeRuntimeTests(unittest.TestCase):
    def test_interleaved_image_metadata_and_video_requests_stay_correlated(self) -> None:
        pipeline = RecordingPipeline(delay=0.05)
        serialized = SerializedPipeline(pipeline)
        application = DemoApplication(serialized)
        video_application = FakeVideoApplication(serialized)
        video_path = str(Path("fixture-clip.mp4").resolve())
        images = {
            "img-1": b"alpha-image",
            "img-2": b"beta-image",
            "img-3": b"gamma-image",
        }
        expected_runtime = ("course1000-e06-seed123-demo", "course1000_v1_20261219", "cpu")
        metadata_requests = 2

        def after_video_starts() -> bytes:
            self.assertTrue(pipeline.wait_for_video_start(5.0), "video request did not reach pipeline")
            return image_request("img-1", images["img-1"])

        source = ScriptedSource([
            video_request("video-1", video_path, sample_fps=2.0, method="hysteresis"),
            after_video_starts,
            metadata_request("meta-1"),
            image_request("img-2", images["img-2"]),
            metadata_request("meta-2"),
            image_request("img-3", images["img-3"]),
        ])
        sink = io.BytesIO()
        logs: list[str] = []
        with patch(
            "src.inference.goggles_yolo.create_inference_pipeline",
            side_effect=AssertionError("worker must not recreate the pipeline"),
        ):
            code = serve(source, sink, application, logs.append, video_application=video_application)
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        frames = output_frames(sink.getvalue())
        self.assertEqual(frames[0]["type"], "ready")
        self.assertEqual(len(frames[0]["metadata"]["models"]), 1)
        ready_model = frames[0]["metadata"]["models"][0]
        self.assertEqual(ready_model["id"], "yolo_two_stage")
        self.assertEqual(
            (ready_model["version"], ready_model["training_dataset"],
             ready_model["device"], ready_model["status"]),
            (*expected_runtime, "standby"),
        )
        self.assertEqual(pipeline.max_active, 1)
        self.assertEqual(pipeline.active, 0)
        self.assertEqual(pipeline.runtime_info_calls, 1 + metadata_requests)
        self.assertEqual(len(pipeline.predictions), len(images) + 1)
        self.assertEqual(video_application.calls[0]["path"], video_path)
        self.assertEqual(video_application.calls[0]["sample_fps"], 2.0)
        self.assertEqual(video_application.calls[0]["method"], "hysteresis")

        metadata_frames = [item for item in frames if item["type"] == "metadata_result"]
        self.assertEqual([item["id"] for item in metadata_frames], ["meta-1", "meta-2"])
        for item in metadata_frames:
            self.assertEqual(item["status"], 200)
            self.assertEqual(len(item["metadata"]["models"]), 1)
            model = item["metadata"]["models"][0]
            self.assertEqual(
                (model["version"], model["training_dataset"],
                 model["device"], model["status"]),
                (*expected_runtime, "loaded"),
            )

        result_frames = [item for item in frames if item["type"] == "result"]
        self.assertEqual(sorted(item["id"] for item in result_frames), sorted(images))
        self.assertEqual(len(result_frames), len(images))
        for item in result_frames:
            expected = images[item["id"]]
            body = item["body"]
            self.assertEqual(item["status"], 200)
            self.assertEqual(body["model_id"], "yolo_two_stage")
            self.assertEqual(body["source_sha256"], sha256(expected))
            self.assertEqual(body["byte_count"], len(expected))
            self.assertFalse(body["include_face_box"])
        self.assertEqual(len({item["body"]["source_sha256"] for item in result_frames}), len(images))

        video_results = [item for item in frames if item["type"] == "video_result"]
        self.assertEqual(len(video_results), 1)
        video_result = video_results[0]
        self.assertEqual((video_result["id"], video_result["status"]), ("video-1", 200))
        self.assertEqual(video_result["body"]["path"], video_path)
        self.assertEqual(video_result["body"]["sample_fps"], 2.0)
        self.assertEqual(video_result["body"]["method"], "hysteresis")
        video_frame = video_result["body"]["frame"]
        self.assertEqual(
            video_frame["source_sha256"],
            sha256(b"video-frame:" + video_path.encode("utf-8")),
        )
        self.assertTrue(video_frame["include_face_box"])
        progress = [item for item in frames if item["type"] == "video_progress"]
        self.assertTrue(progress)
        self.assertTrue(all(item["id"] == "video-1" for item in progress))
        self.assertEqual([item["event"]["stage"] for item in progress], ["analyzing"])

        terminal = [
            item for item in frames
            if item["type"] in {"result", "metadata_result", "video_result", "video_cancelled", "error"}
        ]
        terminal_ids = [item["id"] for item in terminal]
        expected_ids = ["img-1", "img-2", "img-3", "meta-1", "meta-2", "video-1"]
        self.assertEqual(sorted(terminal_ids), sorted(expected_ids))
        self.assertEqual(len(terminal_ids), len(set(terminal_ids)))
        self.assertEqual(sum(1 for item in frames if item["type"] == "ready"), 1)
        for item in [frames[0], *metadata_frames]:
            serialized_frame = json.dumps(item, ensure_ascii=False)
            for leaked in ("secret", "weights", ".pt", ".onnx", ":\\", "C:/"):
                self.assertNotIn(leaked, serialized_frame)


if __name__ == "__main__":
    unittest.main()
