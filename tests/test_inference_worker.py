"""Framing and recovery checks for the persistent stdio inference worker."""
import base64
import io
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.backend.application import DemoApplication
from src.backend.inference_worker import (
    MAX_METADATA_BYTES,
    MetadataRequest,
    ProtocolError,
    read_request,
    serve,
)
from src.inference.image_io import MAX_UPLOAD_BYTES


class FakeApplication:
    def __init__(self):
        self.calls = []

    def metadata(self):
        return {
            "models": [{"id": "yolo_two_stage", "name": "双阶段 YOLO", "run_name": "fixture", "note": "fixture"}],
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        }

    def predict(self, model_id, content):
        self.calls.append((model_id, content))
        if model_id == "missing":
            raise ValueError("请选择页面提供的模型。")
        if content == b"runtime":
            raise RuntimeError("fixture runtime failure")
        if content == b"corrupt":
            raise ValueError("图片无法读取，请使用完整、尺寸合适的静态图片。")
        return {"model_id": model_id, "source_sha256": "fixture", "byte_count": len(content)}


def frame(request_id="r1", model="yolo_two_stage", metadata=b"{}", image=b"image",
          *, meta_len=None, image_len=None, op="predict", raw_header=None):
    header = raw_header if raw_header is not None else {
        "op": op,
        "id": request_id,
        "model": model,
        "meta_len": len(metadata) if meta_len is None else meta_len,
        "image_len": len(image) if image_len is None else image_len,
    }
    content = json.dumps(header).encode("utf-8")
    return struct.pack(">I", len(content)) + content + metadata + image


def output_frames(content):
    values = []
    position = 0
    while position < len(content):
        length = struct.unpack(">I", content[position:position + 4])[0]
        position += 4
        values.append(json.loads(content[position:position + length].decode("utf-8")))
        position += length
    return values


def control_request(header):
    content = json.dumps(header).encode("utf-8")
    return struct.pack(">I", len(content)) + content


def metadata_request(request_id="m1"):
    return control_request({"op": "metadata", "id": request_id})


class WorkerProtocolTests(unittest.TestCase):
    def test_local_progress_keeps_images_out_of_logs_and_frames_readable(self) -> None:
        application = Mock(spec=DemoApplication)
        application.metadata.return_value = FakeApplication().metadata()
        result = {
            "label": "not_wearing_goggles",
            "reason": "ordinary_eyewear_veto",
            "device": "cpu",
            "elapsed_ms": 42.5,
        }
        application.predict.side_effect = [ValueError("图片无法读取"), result]
        source = io.BytesIO(frame("bad", image=b"bad") + frame("ok", image=b"private-content"))
        sink = io.BytesIO()
        logs: list[str] = []
        code = serve(source, sink, application, logs.append, log_predictions=True)
        self.assertEqual(code, 0)
        frames = output_frames(sink.getvalue())
        self.assertEqual(frames[1]["status"], 422)
        self.assertEqual(frames[2]["body"], result)
        self.assertIn("开始识别 | 图片 3 B", logs[0])
        self.assertIn("图片无法读取", logs[1])
        self.assertIn("未佩戴护目镜", logs[-1])
        self.assertIn("42.5 ms", logs[-1])
        self.assertNotIn("private-content", "".join(logs))

    def test_demo_application_explain_payload_survives_worker_framing(self) -> None:
        patch_base64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png").decode("ascii")

        class ExplainYolo:
            def __init__(self):
                self.seen = None

            def runtime_info(self):
                return {
                    "model_version": "course1000-e06-seed123-demo",
                    "training_dataset": "course1000_v1_20261219",
                    "device": "cpu",
                    "status": "standby",
                }

            def predict(self, content, *, include_face_box=False, include_explain=False):
                self.seen = (content, include_face_box, include_explain)
                return {
                    "label": "not_wearing_goggles",
                    "reason": "ordinary_eyewear_veto",
                    "face_box": [120, 50, 200, 110],
                    "eye_region_box": [110, 27, 210, 97],
                    "eye_patch": {
                        "mime": "image/png", "width": 224, "height": 224, "base64": patch_base64,
                    },
                    "thresholds": {
                        "wearing": 0.6, "not_wearing": 0.5, "reverse_wearing_protection": 0.75,
                    },
                }

        yolo = ExplainYolo()
        output = io.BytesIO()
        logs: list[str] = []
        code = serve(
            io.BytesIO(frame("explain-1", image=b"img-bytes")),
            output,
            DemoApplication(yolo),
            logs.append,
        )
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        frames = output_frames(output.getvalue())
        self.assertEqual(frames[0]["type"], "ready")
        self.assertEqual(frames[1]["type"], "result")
        body = frames[1]["body"]
        self.assertEqual(body["model_id"], "yolo_two_stage")
        self.assertEqual(body["face_box"], [120, 50, 200, 110])
        self.assertEqual(body["eye_region_box"], [110, 27, 210, 97])
        self.assertEqual(body["eye_patch"]["base64"], patch_base64)
        self.assertEqual(body["thresholds"], {
            "wearing": 0.6, "not_wearing": 0.5, "reverse_wearing_protection": 0.75,
        })
        self.assertEqual(yolo.seen, (b"img-bytes", True, True))

    def run_worker(self, payload):
        output = io.BytesIO()
        logs = []
        application = FakeApplication()
        code = serve(io.BytesIO(payload), output, application, logs.append)
        return code, output_frames(output.getvalue()), logs, application

    def test_handshake_and_length_bounded_predict(self):
        metadata = json.dumps({"content_type": "image/png"}, ensure_ascii=False).encode("utf-8")
        code, frames, logs, application = self.run_worker(
            frame("request-一", metadata=metadata, image=b"\x89PNG bytes"))
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        self.assertEqual(frames[0]["type"], "ready")
        self.assertEqual(frames[0]["metadata"]["models"][0]["id"], "yolo_two_stage")
        self.assertEqual(frames[1], {
            "type": "result", "id": "request-一", "status": 200,
            "body": {"model_id": "yolo_two_stage", "source_sha256": "fixture", "byte_count": 10},
        })
        self.assertEqual(application.calls, [("yolo_two_stage", b"\x89PNG bytes")])

    def test_clean_end_of_stream_returns_zero(self):
        code, frames, logs, _ = self.run_worker(b"")
        self.assertEqual(code, 0)
        self.assertEqual(frames, [{"type": "ready", "metadata": FakeApplication().metadata()}])
        self.assertEqual(logs, [])

    def test_prediction_errors_keep_the_stream_and_correlate_ids(self):
        payload = b"".join((
            frame("bad-model", model="missing", image=b"x"),
            frame("bad-image", image=b"corrupt"),
            frame("runtime", image=b"runtime"),
            frame("ok", image=b"y"),
        ))
        code, frames, logs, _ = self.run_worker(payload)
        self.assertEqual(code, 0)
        self.assertEqual([item["id"] for item in frames[1:]], ["bad-model", "bad-image", "runtime", "ok"])
        self.assertEqual([item["status"] for item in frames[1:]], [422, 422, 500, 200])
        self.assertEqual(frames[1]["error"], "请选择页面提供的模型。")
        self.assertIn("识别失败", frames[3]["error"])
        self.assertTrue(logs and "prediction failed" in logs[0])

    def test_corrupt_header_and_unknown_operation_fail_closed(self):
        for payload in (b"\x00\x00\x00\x00", frame(op="delete"), frame(raw_header={"id": "x"})):
            with self.subTest(payload=payload[:8]):
                code, frames, logs, _ = self.run_worker(payload)
                self.assertEqual(code, 2)
                self.assertEqual(len(frames), 1)
                self.assertTrue(logs)

    def test_read_request_rejects_removed_video_operations(self) -> None:
        for operation in ("video", "video_probe", "video_cancel"):
            with self.subTest(operation=operation), self.assertRaisesRegex(
                ProtocolError, "unsupported operation"
            ):
                read_request(io.BytesIO(control_request({"op": operation, "id": "removed-1"})))

    def test_removed_video_operations_fail_closed_without_results_temp_files_or_threads(self) -> None:
        application = FakeApplication()
        thread_count = threading.active_count()
        with tempfile.TemporaryDirectory(prefix="worker-removed-op-") as temp_dir:
            temp_path = Path(temp_dir)
            before_entries = sorted(temp_path.iterdir())
            for operation in ("video", "video_probe", "video_cancel"):
                with self.subTest(operation=operation):
                    output = io.BytesIO()
                    logs: list[str] = []
                    with (
                        patch("tempfile.mkstemp", side_effect=AssertionError("unexpected temp file")),
                        patch("tempfile.NamedTemporaryFile", side_effect=AssertionError("unexpected temp file")),
                        patch("tempfile.TemporaryFile", side_effect=AssertionError("unexpected temp file")),
                        patch("tempfile.mkdtemp", side_effect=AssertionError("unexpected temp directory")),
                        patch("threading.Thread", side_effect=AssertionError("unexpected worker thread")),
                    ):
                        code = serve(
                            io.BytesIO(control_request({"op": operation, "id": "removed-1"})),
                            output,
                            application,
                            logs.append,
                        )
                    self.assertEqual(code, 2)
                    frames = output_frames(output.getvalue())
                    self.assertEqual([item["type"] for item in frames], ["ready"])
                    self.assertEqual(logs, ["worker: unsupported operation"])
                    self.assertEqual(application.calls, [])
            self.assertEqual(sorted(temp_path.iterdir()), before_entries)
            self.assertEqual(threading.active_count(), thread_count)

    def test_invalid_ids_and_declared_lengths_fail_closed(self):
        cases = (
            frame(""),
            frame(image=b"", image_len=0),
            frame(image_len=MAX_UPLOAD_BYTES + 1),
            frame(metadata=b"{}", meta_len=MAX_METADATA_BYTES + 1),
            frame(model=""),
        )
        for payload in cases:
            with self.subTest(payload=payload[:24]):
                code, _, logs, _ = self.run_worker(payload)
                self.assertEqual(code, 2)
                self.assertTrue(logs)

    def test_invalid_metadata_json_and_truncated_body_fail_closed(self):
        bad_metadata = frame(metadata=b"not-json")
        truncated = frame(image=b"short", image_len=20)
        for payload in (bad_metadata, truncated):
            with self.subTest(payload=payload[:24]):
                code, _, logs, _ = self.run_worker(payload)
                self.assertEqual(code, 2)
                self.assertTrue(logs)

    def test_metadata_request_returns_metadata_result_frame(self):
        code, frames, logs, application = self.run_worker(metadata_request("meta-1"))
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        self.assertEqual(frames, [
            {"type": "ready", "metadata": FakeApplication().metadata()},
            {
                "type": "metadata_result", "id": "meta-1", "status": 200,
                "metadata": FakeApplication().metadata(),
            },
        ])
        self.assertEqual(application.calls, [])

    def test_consecutive_metadata_and_predict_requests_correlate_ids(self):
        payload = b"".join((
            metadata_request("meta-1"),
            frame("predict-1", image=b"payload"),
            metadata_request("meta-2"),
            frame("predict-2", image=b"x"),
        ))
        code, frames, logs, application = self.run_worker(payload)
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        self.assertEqual(
            [(item["type"], item["id"]) for item in frames[1:]],
            [
                ("metadata_result", "meta-1"),
                ("result", "predict-1"),
                ("metadata_result", "meta-2"),
                ("result", "predict-2"),
            ],
        )
        self.assertTrue(all(item["type"] != "metadata_result" or item["status"] == 200 for item in frames[1:]))
        self.assertEqual(application.calls, [
            ("yolo_two_stage", b"payload"),
            ("yolo_two_stage", b"x"),
        ])

    def test_metadata_operation_reports_dynamic_runtime_state(self):
        class DynamicYolo:
            states = (
                {
                    "model_version": "unregistered", "training_dataset": "unregistered",
                    "device": "cpu", "status": "standby",
                },
                {
                    "model_version": "course1000-e06-seed123-demo", "training_dataset": "course1000_v1_20261219",
                    "device": "cuda:0", "status": "loaded",
                },
                {
                    "model_version": "course1000-e06-seed123-demo", "training_dataset": "course1000_v1_20261219",
                    "device": "cuda:0", "status": "error",
                },
            )

            def __init__(self):
                self.calls = 0

            def runtime_info(self):
                state = self.states[min(self.calls, len(self.states) - 1)]
                self.calls += 1
                return dict(state)

            def predict(self, content):
                return {"label": "unable_to_determine", "reason": "no_reliable_face"}

        output = io.BytesIO()
        logs = []
        code = serve(
            io.BytesIO(metadata_request("m1") + metadata_request("m2")),
            output, DemoApplication(DynamicYolo()), logs.append,
        )
        self.assertEqual(code, 0)
        self.assertEqual(logs, [])
        frames = output_frames(output.getvalue())
        self.assertEqual([item["type"] for item in frames],
                         ["ready", "metadata_result", "metadata_result"])
        models = [frames[0]["metadata"]["models"][0]] + [
            item["metadata"]["models"][0] for item in frames[1:]
        ]
        self.assertEqual([model["status"] for model in models], ["standby", "loaded", "error"])
        self.assertEqual([model["version"] for model in models],
                         ["unregistered", "course1000-e06-seed123-demo", "course1000-e06-seed123-demo"])
        self.assertEqual([model["training_dataset"] for model in models],
                         ["unregistered", "course1000_v1_20261219", "course1000_v1_20261219"])
        self.assertEqual([model["device"] for model in models], ["cpu", "cuda:0", "cuda:0"])

    def test_metadata_request_with_invalid_id_fails_closed(self):
        cases = (
            control_request({"op": "metadata"}),
            metadata_request(""),
            metadata_request(123),
            metadata_request(None),
            metadata_request(["id"]),
            metadata_request("x" * 129),
        )
        for payload in cases:
            with self.subTest(payload=payload[:32]):
                code, frames, logs, _ = self.run_worker(payload)
                self.assertEqual(code, 2)
                self.assertEqual(len(frames), 1)
                self.assertEqual(frames[0]["type"], "ready")
                self.assertTrue(logs)

    def test_metadata_failure_returns_safe_error_frame_and_keeps_stream_alive(self):
        class FailingMetadata(FakeApplication):
            def __init__(self):
                super().__init__()
                self.metadata_calls = 0

            def metadata(self):
                self.metadata_calls += 1
                if self.metadata_calls == 2:
                    raise RuntimeError(r"metadata failure at C:\secret\weights\goggles.pt")
                return super().metadata()

        application = FailingMetadata()
        payload = b"".join((
            metadata_request("meta-fail"),
            frame("predict-ok", image=b"x"),
            metadata_request("meta-ok"),
        ))
        output = io.BytesIO()
        logs = []
        code = serve(io.BytesIO(payload), output, application, logs.append)
        self.assertEqual(code, 0)
        frames = output_frames(output.getvalue())
        self.assertEqual([item["type"] for item in frames],
                         ["ready", "error", "result", "metadata_result"])
        self.assertEqual(frames[1], {
            "type": "error", "id": "meta-fail", "status": 500,
            "error": "识别服务元数据读取失败。",
        })
        self.assertNotIn("secret", json.dumps(frames, ensure_ascii=False))
        self.assertEqual(frames[2]["id"], "predict-ok")
        self.assertEqual(frames[3]["id"], "meta-ok")
        self.assertEqual(frames[3]["status"], 200)
        self.assertEqual(frames[3]["metadata"], FakeApplication().metadata())
        self.assertTrue(logs and "metadata failed" in logs[0])

    def test_read_request_parses_metadata_operation_and_rejects_invalid_ids(self):
        self.assertEqual(
            read_request(io.BytesIO(metadata_request("meta-1"))),
            MetadataRequest("meta-1"),
        )
        for request_id in ("", "x" * 129, None, 1, ["id"]):
            with self.subTest(request_id=request_id), self.assertRaises(ProtocolError):
                read_request(io.BytesIO(metadata_request(request_id)))

    def test_read_request_returns_none_only_at_clean_eof(self):
        self.assertIsNone(read_request(io.BytesIO(b"")))
        with self.assertRaises(ProtocolError):
            read_request(io.BytesIO(b"\x00"))


if __name__ == "__main__":
    unittest.main()
