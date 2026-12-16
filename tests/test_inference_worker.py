"""Framing and recovery checks for the persistent stdio inference worker."""
import io
import json
import struct
import unittest
from unittest.mock import Mock

from src.backend.application import DemoApplication
from src.backend.inference_worker import MAX_METADATA_BYTES, ProtocolError, read_request, serve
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

    def test_read_request_returns_none_only_at_clean_eof(self):
        self.assertIsNone(read_request(io.BytesIO(b"")))
        with self.assertRaises(ProtocolError):
            read_request(io.BytesIO(b"\x00"))


if __name__ == "__main__":
    unittest.main()
