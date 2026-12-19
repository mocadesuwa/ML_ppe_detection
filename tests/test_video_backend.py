"""Protocol and service tests for the Python video task backend (M6a)."""
from __future__ import annotations

import io
import json
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import cv2
import numpy as np

from src.backend.application import DemoApplication
from src.backend.inference_worker import ProtocolError, read_request, serve
from src.backend.video_service import (
    SerializedPipeline,
    VideoApplication,
    video_validation_status,
)
from src.inference.image_io import MAX_UPLOAD_BYTES
from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING
from src.video import VideoCancelledError, VideoValidationError, analyze_video


def write_mp4(path: Path, *, duration_s: float = 5.0, fps: float = 5.0, size=(64, 48)) -> Path:
    frame_count = int(round(duration_s * fps))
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("无法打开 MP4 测试写入器。")
    try:
        for index in range(frame_count):
            frame = np.full(
                (height, width, 3),
                ((index * 9) % 256, (index * 5) % 256, (index * 3) % 256),
                np.uint8,
            )
            writer.write(frame)
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("MP4 测试视频写入失败。")
    return path


class FakePipeline:
    def __init__(self, label: str = WEARING, *, delay: float = 0.0, device: str = "cpu") -> None:
        self.label = label
        self.delay = delay
        self.device = device
        self.calls: list[dict] = []
        self.first_call = threading.Event()

    def predict(self, content: bytes, *, include_face_box: bool = False) -> dict:
        self.first_call.set()
        if self.delay:
            time.sleep(self.delay)
        self.calls.append({
            "include_face_box": include_face_box,
            "is_jpeg": content[:2] == b"\xff\xd8",
            "size": len(content),
        })
        other = NOT_WEARING if self.label == WEARING else WEARING
        result: dict = {
            "label": self.label,
            "reason": "yolo_classified" if self.label != UNKNOWN else "no_reliable_face",
            "face_box": (2, 2, 20, 20) if include_face_box else None,
            "elapsed_ms": 0.5,
            "device": self.device,
        }
        if self.label != UNKNOWN:
            result["probabilities"] = {self.label: 0.93, other: 0.07}
        return result


class FakeImageApplication:
    def metadata(self) -> dict:
        return {
            "models": [{"id": "yolo_two_stage", "name": "fixture", "run_name": "fixture", "note": "fixture"}],
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        }

    def predict(self, model_id: str, content: bytes) -> dict:
        return {"model_id": model_id, "byte_count": len(content)}


def frame(header: dict, body: bytes = b"") -> bytes:
    content = json.dumps(header).encode("utf-8")
    return struct.pack(">I", len(content)) + content + body


def image_request(request_id: str = "img", image: bytes = b"image") -> bytes:
    return frame({
        "op": "predict",
        "id": request_id,
        "model": "yolo_two_stage",
        "meta_len": 0,
        "image_len": len(image),
    }, image)


def video_request(request_id: str, path: str, *, sample_fps: float = 2.0,
                  method: str = "hysteresis") -> bytes:
    return frame({
        "op": "video",
        "id": request_id,
        "video_path": path,
        "sample_fps": sample_fps,
        "method": method,
    })


def probe_request(request_id: str, path: str) -> bytes:
    return frame({"op": "video_probe", "id": request_id, "video_path": path})


def cancel_request(request_id: str) -> bytes:
    return frame({"op": "video_cancel", "id": request_id})


def output_frames(content: bytes) -> list[dict]:
    values: list[dict] = []
    position = 0
    while position < len(content):
        length = struct.unpack(">I", content[position:position + 4])[0]
        position += 4
        values.append(json.loads(content[position:position + length].decode("utf-8")))
        position += length
    return values


class StagedSource:
    """Return scripted frames, optionally gating later frames on callbacks."""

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


class SignalingSink(io.BytesIO):
    def __init__(self, markers: tuple[bytes, ...]) -> None:
        super().__init__()
        self.markers = markers
        self.events = {marker: threading.Event() for marker in markers}
        self._lock = threading.Lock()

    def write(self, data: bytes) -> int:
        with self._lock:
            written = super().write(data)
        for marker in self.markers:
            if marker in data:
                self.events[marker].set()
        return written


class VideoBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="video-backend-")
        self.temp_dir = Path(self._temp.name)
        self.video_path = str(write_mp4(self.temp_dir / "valid.mp4").resolve())

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_probe_metadata_and_validation_errors(self) -> None:
        video_application = VideoApplication(FakePipeline())
        short_path = str(write_mp4(self.temp_dir / "short.mp4", duration_s=4.0).resolve())
        bad_path = self.temp_dir / "bad.mp4"
        bad_path.write_bytes(b"not a video at all")
        payload = b"".join((
            probe_request("ok", self.video_path),
            probe_request("missing", str((self.temp_dir / "missing.mp4").resolve())),
            probe_request("short", short_path),
            probe_request("bad", str(bad_path.resolve())),
        ))
        sink = io.BytesIO()
        logs: list[str] = []
        code = serve(io.BytesIO(payload), sink, FakeImageApplication(), logs.append,
                     video_application=video_application)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        self.assertEqual(frames[0]["type"], "ready")
        ok = next(item for item in frames if item.get("id") == "ok")
        self.assertEqual(ok["type"], "video_probe_result")
        self.assertEqual(ok["metadata"]["container"], "mp4")
        self.assertEqual(ok["metadata"]["width"], 64)
        self.assertEqual(ok["metadata"]["height"], 48)
        self.assertGreaterEqual(ok["metadata"]["duration_ms"], 5000)
        missing = next(item for item in frames if item.get("id") == "missing")
        self.assertEqual((missing["type"], missing["status"], missing["code"]),
                         ("error", 422, "file_not_found"))
        short = next(item for item in frames if item.get("id") == "short")
        self.assertEqual((short["type"], short["status"], short["code"]),
                         ("error", 422, "invalid_duration"))
        self.assertIn("5至60秒", short["error"])
        bad = next(item for item in frames if item.get("id") == "bad")
        self.assertEqual((bad["type"], bad["status"], bad["code"]),
                         ("error", 415, "unsupported_container"))
        self.assertIn("MP4", bad["error"])
        self.assertEqual(video_validation_status(VideoValidationError("unsupported_container", "x")), 415)
        self.assertEqual(video_validation_status(VideoValidationError("invalid_duration", "x")), 422)

    def test_video_progress_result_and_sequential_tasks_reuse_pipeline(self) -> None:
        pipeline = FakePipeline(WEARING)
        video_application = VideoApplication(pipeline)
        sink = SignalingSink((b'"video_result"',))
        first_done = sink.events[b'"video_result"']

        def second_request() -> bytes:
            self.assertTrue(first_done.wait(5.0), "first video result was not sent")
            first_done.clear()
            return video_request("video-2", self.video_path, sample_fps=2.0)

        source = StagedSource([
            video_request("video-1", self.video_path, sample_fps=2.0),
            second_request,
        ])
        code = serve(source, sink, FakeImageApplication(), lambda _message: None,
                     video_application=video_application)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        self.assertEqual(frames[0]["type"], "ready")
        results = [item for item in frames if item["type"] == "video_result"]
        self.assertEqual([item["id"] for item in results], ["video-1", "video-2"])
        progress = [item for item in frames if item["type"] == "video_progress" and item["id"] == "video-1"]
        self.assertTrue(progress)
        stages = [item["event"]["stage"] for item in progress]
        self.assertEqual(stages[0], "validating")
        self.assertIn("analyzing", stages)
        self.assertIn("aggregating", stages)
        self.assertEqual(stages[-1], "completed")
        percents = [item["event"]["percent"] for item in progress]
        self.assertEqual(percents, sorted(percents))
        self.assertEqual(progress[-1]["event"]["percent"], 100.0)
        self.assertNotIn("pipeline_device", progress[0]["event"])
        for item in progress[1:]:
            self.assertEqual(item["event"]["pipeline_device"], "cpu")
            if item["event"]["stage"] == "analyzing":
                self.assertEqual(item["event"]["frame_device"], "cpu")
        for result in results:
            body = result["body"]
            self.assertEqual(body["overall"]["status"], "wearing_throughout")
            self.assertEqual(body["durations_ms"], {"wearing": 5000, "not_wearing": 0, "unable": 0})
            self.assertEqual(body["segments"][0]["start_ms"], 0)
            self.assertEqual(body["segments"][-1]["end_ms"], 5000)
            self.assertEqual(body["sample_fps"], 2.0)
            self.assertGreater(body["valid_coverage"], 0.9)
            self.assertEqual(body["resources"]["requested_device"], "cpu")
            self.assertEqual(body["resources"]["pipeline_device"], "cpu")
            self.assertEqual(body["resources"]["frame_device_counts"], {"cpu": 10})
            self.assertEqual(
                body["resources"]["fallback"],
                {
                    "attempted_frames": 0,
                    "adopted_frames": 0,
                    "skipped_near_blank_frames": 0,
                    "skipped_dark_frames": 0,
                },
            )
            self.assertEqual(body["suppressed_raw_valid_frames"], 0)
        # Two 5s videos at 2 FPS = 10 sampled frames each, on one shared pipeline.
        self.assertEqual(len(pipeline.calls), 20)
        self.assertTrue(all(call["include_face_box"] for call in pipeline.calls))
        self.assertTrue(all(call["is_jpeg"] for call in pipeline.calls))

        # The protocol result matches a direct engine run on the same inputs.
        direct = analyze_video(
            self.video_path,
            pipeline=FakePipeline(WEARING),
            sample_fps=2.0,
            method="hysteresis",
        )
        body = results[0]["body"]
        for key in ("video", "sample_fps", "overall", "durations_ms", "durations_s",
                    "valid_coverage", "valid_wearing_rate", "longest_unable_ms",
                    "total_duration_ms", "segments"):
            self.assertEqual(body[key], direct[key], key)
        self.assertEqual(
            [(row["label"], row["status"], row["timestamp_ms"]) for row in body["frames"]],
            [(row["label"], row["status"], row["timestamp_ms"]) for row in direct["frames"]],
        )

    def test_cancel_message_stops_running_task_during_progress(self) -> None:
        pipeline = FakePipeline(WEARING, delay=0.03)
        video_application = VideoApplication(pipeline)
        first_call = pipeline.first_call

        def cancel_after_first_frame() -> bytes:
            self.assertTrue(first_call.wait(5.0), "pipeline was not called")
            return cancel_request("video-cancel")

        source = StagedSource([
            video_request("video-cancel", self.video_path, sample_fps=5.0),
            cancel_after_first_frame,
        ])
        sink = io.BytesIO()
        logs: list[str] = []
        code = serve(source, sink, FakeImageApplication(), logs.append,
                     video_application=video_application)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        self.assertEqual(frames[0]["type"], "ready")
        self.assertFalse(any(item["type"] == "video_result" for item in frames))
        cancelled = [item for item in frames if item["type"] == "video_cancelled"]
        self.assertEqual([item["id"] for item in cancelled], ["video-cancel"])
        self.assertEqual(len(pipeline.calls), 1)

    def test_busy_and_unknown_cancel_errors_keep_stream_usable(self) -> None:
        pipeline = FakePipeline(WEARING, delay=0.05)
        video_application = VideoApplication(pipeline)
        sink = io.BytesIO()
        payload = b"".join((
            video_request("busy-1", self.video_path, sample_fps=2.0),
            video_request("busy-2", self.video_path, sample_fps=2.0),
            cancel_request("unknown-task"),
            cancel_request("busy-1"),
        ))
        code = serve(io.BytesIO(payload), sink, FakeImageApplication(), lambda _message: None,
                     video_application=video_application)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        busy = next(item for item in frames if item.get("id") == "busy-2")
        self.assertEqual((busy["type"], busy["status"], busy["code"]), ("error", 503, "busy"))
        unknown = next(item for item in frames if item.get("id") == "unknown-task")
        self.assertEqual((unknown["type"], unknown["status"], unknown["code"]),
                         ("error", 404, "task_not_found"))
        self.assertTrue(any(item["type"] == "video_cancelled" and item["id"] == "busy-1"
                            for item in frames))
        self.assertFalse(any(item["type"] == "video_result" for item in frames))

    def test_continuous_image_probe_video_and_invalid_request_requests(self) -> None:
        pipeline = FakePipeline(WEARING)
        video_application = VideoApplication(pipeline)
        payload = b"".join((
            image_request("img-1", b"first-image"),
            probe_request("probe-1", self.video_path),
            video_request("bad-fps", self.video_path, sample_fps=0.0),
            video_request("bad-method", self.video_path, method="unknown_method"),
            video_request("video-1", self.video_path, sample_fps=2.0),
            image_request("img-2", b"second-image"),
        ))
        sink = io.BytesIO()
        logs: list[str] = []
        code = serve(io.BytesIO(payload), sink, FakeImageApplication(), logs.append,
                     video_application=video_application)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        self.assertEqual(frames[0]["type"], "ready")
        by_id = {item["id"]: item for item in frames if "id" in item and item["type"] != "video_progress"}
        self.assertEqual(by_id["img-1"]["type"], "result")
        self.assertEqual(by_id["img-1"]["body"]["byte_count"], len(b"first-image"))
        self.assertEqual(by_id["img-2"]["type"], "result")
        self.assertEqual(by_id["img-2"]["body"]["byte_count"], len(b"second-image"))
        self.assertEqual(by_id["probe-1"]["type"], "video_probe_result")
        self.assertEqual(by_id["bad-fps"]["type"], "error")
        self.assertEqual(by_id["bad-fps"]["status"], 422)
        self.assertEqual(by_id["bad-method"]["type"], "error")
        self.assertEqual(by_id["bad-method"]["status"], 422)
        self.assertEqual(by_id["video-1"]["type"], "video_result")

    def test_read_request_validates_video_headers_and_paths(self) -> None:
        source = io.BytesIO(video_request("v1", "relative/path.mp4"))
        with self.assertRaises(ProtocolError):
            read_request(source)
        for header in (
            {"op": "video", "id": "", "video_path": self.video_path},
            {"op": "video", "id": "v1", "video_path": self.video_path, "sample_fps": True},
            {"op": "video", "id": "v1", "video_path": self.video_path, "method": ""},
            {"op": "video_probe", "id": "v1"},
            {"op": "video_cancel", "id": ""},
        ):
            with self.subTest(header=header), self.assertRaises(ProtocolError):
                read_request(io.BytesIO(frame(header)))
        parsed = read_request(io.BytesIO(video_request("v1", self.video_path)))
        self.assertEqual((parsed.request_id, parsed.video_path, parsed.sample_fps, parsed.method),
                         ("v1", self.video_path, 2.0, "hysteresis"))

    def test_video_application_reuses_injected_pipeline_and_rejects_missing(self) -> None:
        with self.assertRaises(ValueError):
            VideoApplication(None)  # type: ignore[arg-type]
        pipeline = FakePipeline(NOT_WEARING)
        video_application = VideoApplication(pipeline)
        with patch("src.inference.goggles_yolo.create_inference_pipeline",
                   side_effect=AssertionError("must reuse injected pipeline")):
            result = video_application.analyze_video(self.video_path, sample_fps=2.0)
        self.assertEqual(result["overall"]["status"], "not_wearing_throughout")
        self.assertEqual(len(pipeline.calls), 10)

        serialized = SerializedPipeline(FakePipeline(WEARING))
        self.assertEqual(serialized.predict(b"\xff\xd8x", include_face_box=True)["label"], WEARING)

    def test_cancelled_task_can_be_reported_directly_by_service(self) -> None:
        pipeline = FakePipeline(WEARING)
        video_application = VideoApplication(pipeline)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(VideoCancelledError):
            video_application.analyze_video(self.video_path, sample_fps=2.0, cancel=cancel)

    def test_gpu_device_fields_survive_progress_and_result_protocol(self) -> None:
        pipeline = FakePipeline(WEARING, device="cuda:0")
        pipeline.requested_device = "auto"
        video_application = VideoApplication(pipeline)
        sink = io.BytesIO()
        payload = video_request("gpu-video", self.video_path, sample_fps=2.0)
        code = serve(
            io.BytesIO(payload),
            sink,
            FakeImageApplication(),
            lambda _message: None,
            video_application=video_application,
        )
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        progress = [item for item in frames if item["type"] == "video_progress"]
        analyzing = [item["event"] for item in progress if item["event"]["stage"] == "analyzing"]
        self.assertEqual(len(analyzing), 10)
        self.assertTrue(
            all(
                event["pipeline_device"] == "cuda:0" and event["frame_device"] == "cuda:0"
                for event in analyzing
            )
        )
        for event in progress:
            if event["event"]["stage"] in ("aggregating", "completed"):
                self.assertEqual(event["event"]["pipeline_device"], "cuda:0")
        result_items = [item for item in frames if item["type"] == "video_result"]
        self.assertEqual(len(result_items), 1)
        body = result_items[0]["body"]
        self.assertEqual(body["resources"]["requested_device"], "auto")
        self.assertEqual(body["resources"]["pipeline_device"], "cuda:0")
        self.assertEqual(body["resources"]["frame_device_counts"], {"cuda:0": 10})
        self.assertEqual(body["resources"]["fallback"]["attempted_frames"], 0)
        self.assertEqual(body["suppressed_raw_valid_frames"], 0)
        self.assertEqual(len(body["frames"]), 10)
        self.assertTrue(all(frame["device"] == "cuda:0" for frame in body["frames"]))
        self.assertEqual(body["overall"]["status"], "wearing_throughout")


if __name__ == "__main__":
    unittest.main()
