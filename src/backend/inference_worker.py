"""Persistent stdio inference worker used by the TypeScript local service.

Frames are a 4-byte big-endian header length, a UTF-8 JSON header, then the
declared metadata and image byte lengths. The model is loaded lazily by the
two-stage YOLO pipeline and kept for the life of the process.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import traceback
from dataclasses import dataclass
from time import strftime
from typing import BinaryIO, Callable

from src.backend.application import DemoApplication
from src.inference import goggles_yolo
from src.inference.image_io import MAX_UPLOAD_BYTES
from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING

MAX_HEADER_BYTES = 64 * 1024
MAX_METADATA_BYTES = 64 * 1024
MAX_REQUEST_ID_LENGTH = 128
VERDICTS = {WEARING: "已佩戴护目镜", NOT_WEARING: "未佩戴护目镜", UNKNOWN: "无法判断"}


class ProtocolError(Exception):
    """A frame cannot be read safely; the stream must not be reused."""


@dataclass(frozen=True)
class Request:
    request_id: str
    model_id: str
    metadata: dict
    content: bytes


@dataclass(frozen=True)
class MetadataRequest:
    request_id: str


WorkerRequest = Request | MetadataRequest


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        chunk = stream.read(length - len(chunks))
        if not chunk:
            raise ProtocolError("frame ended early")
        chunks.extend(chunk)
    return bytes(chunks)


def _write_frame(stream: BinaryIO, value: dict) -> None:
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack(">I", len(content)))
    stream.write(content)
    stream.flush()


def _read_object(stream: BinaryIO, length: int, field: str) -> dict:
    try:
        value = json.loads(_read_exact(stream, length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProtocolError(f"invalid {field} JSON") from error
    if not isinstance(value, dict):
        raise ProtocolError(f"{field} must be a JSON object")
    return value


def _read_frame(stream: BinaryIO) -> dict | None:
    prefix = stream.read(4)
    if not prefix:
        return None
    if len(prefix) != 4:
        raise ProtocolError("frame header ended early")
    length = struct.unpack(">I", prefix)[0]
    if not 0 < length <= MAX_HEADER_BYTES:
        raise ProtocolError("invalid header length")
    return _read_object(stream, length, "header")


def _valid_request_id(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= MAX_REQUEST_ID_LENGTH


def _read_predict_request(stream: BinaryIO, header: dict) -> Request:
    request_id = header.get("id")
    model_id = header.get("model")
    metadata_length = header.get("meta_len")
    image_length = header.get("image_len")
    if not _valid_request_id(request_id):
        raise ProtocolError("invalid request id")
    if not isinstance(model_id, str) or not model_id:
        raise ProtocolError("invalid model id")
    if (isinstance(metadata_length, bool) or not isinstance(metadata_length, int)
            or not 0 <= metadata_length <= MAX_METADATA_BYTES):
        raise ProtocolError("invalid metadata length")
    if (isinstance(image_length, bool) or not isinstance(image_length, int)
            or not 0 < image_length <= MAX_UPLOAD_BYTES):
        raise ProtocolError("invalid image length")
    metadata = _read_object(stream, metadata_length, "metadata") if metadata_length else {}
    content = _read_exact(stream, image_length)
    return Request(request_id, model_id, metadata, content)


def read_request(stream: BinaryIO) -> WorkerRequest | None:
    header = _read_frame(stream)
    if header is None:
        return None
    operation = header.get("op")
    if operation == "predict":
        return _read_predict_request(stream, header)
    if operation == "metadata":
        request_id = header.get("id")
        if not _valid_request_id(request_id):
            raise ProtocolError("invalid request id")
        return MetadataRequest(request_id)
    raise ProtocolError("unsupported operation")


def serve(
    source: BinaryIO,
    sink: BinaryIO,
    application: DemoApplication,
    log: Callable[[str], None],
    *,
    log_predictions: bool = False,
) -> int:
    """Run the frame loop; return a process exit code.

    Image ``predict`` and ``metadata`` requests are handled synchronously in
    the main loop, keeping the original header/body framing and response
    messages. Unsupported operations fail closed through the protocol error
    path without starting workers or creating files.
    """
    def send(value: dict, *, failure_message: str = "cannot send message") -> bool:
        try:
            _write_frame(sink, value)
            return True
        except (OSError, ValueError) as error:
            log(f"worker: {failure_message}: {error}")
            return False

    if not send(
        {"type": "ready", "metadata": application.metadata()},
        failure_message="cannot send handshake",
    ):
        return 2

    def handle_metadata(request: MetadataRequest) -> None:
        try:
            metadata = application.metadata()
            response = {
                "type": "metadata_result", "id": request.request_id,
                "status": 200, "metadata": metadata,
            }
        except Exception as error:
            if isinstance(error, (OSError, RuntimeError, KeyError)):
                log(f"worker: metadata failed: {error}")
            else:
                log(f"worker: unexpected metadata failure: {error}\n{traceback.format_exc()}")
            response = {
                "type": "error", "id": request.request_id, "status": 500,
                "error": "识别服务元数据读取失败。",
            }
        send(response, failure_message="cannot send metadata result")

    while True:
        try:
            request = read_request(source)
        except ProtocolError as error:
            log(f"worker: {error}")
            return 2
        if request is None:
            return 0
        if isinstance(request, MetadataRequest):
            handle_metadata(request)
            continue
        if log_predictions:
            size = len(request.content)
            display_size = f"{size} B" if size < 1024 else f"{size / 1024:.1f} KiB"
            log(f"开始识别 | 图片 {display_size}")
        try:
            body = application.predict(request.model_id, request.content)
            response = {"type": "result", "id": request.request_id, "status": 200, "body": body}
        except ValueError as error:
            if log_predictions:
                log(f"拒绝识别 | {error}")
            response = {"type": "error", "id": request.request_id, "status": 422, "error": str(error)}
        except Exception as error:  # Keep the framing alive after a model error.
            if isinstance(error, (OSError, RuntimeError, KeyError)):
                log(f"worker: prediction failed: {error}")
            else:
                log(f"worker: unexpected prediction failure: {error}\n{traceback.format_exc()}")
            response = {"type": "error", "id": request.request_id, "status": 500,
                        "error": "识别失败，请检查服务窗口中的提示。"}
        else:
            if log_predictions:
                verdict = VERDICTS.get(body.get("label", ""), "未知结果")
                log(
                    f"识别完成 | {verdict} | 原因 {body.get('reason')} | "
                    f"设备 {body.get('device')} | 推理 {body.get('elapsed_ms')} ms"
                )
        if not send(response, failure_message="cannot send prediction"):
            return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Inference device (Round 7 demo default: cpu)")
    parser.add_argument("--local-config", action="store_true", help="Use personal model settings")
    args = parser.parse_args()

    def log_message(message: str) -> None:
        # stdout carries the binary protocol to Node.
        if args.local_config:
            message = f"[{strftime('%H:%M:%S')}] {message}"
        print(message, file=sys.stderr, flush=True)

    try:
        if args.local_config:
            from scripts.local_config import inference_pipeline, load_local

            local = load_local()
            if "experiment" in local:
                log_message(f"当前实验：{local['experiment']}")
            yolo = inference_pipeline(local, args.device, None, require_release=True)
            log_message(f"人脸定位：{yolo.face_weights}")
            log_message(f"佩戴分类：{yolo.classifier_weights}")
            log_message(f"反向排除：{yolo.reverse_weights}")
            log_message("权重文件检查完成，模型将在识别时按需加载。")
        else:
            yolo = goggles_yolo.create_inference_pipeline(args.device)
        application = DemoApplication(yolo)
    except (ValueError, OSError, KeyError) as error:
        if args.local_config:
            log_message(f"推理初始化失败：{error}")
        else:
            log_message(f"worker: cannot open YOLO weights: {error}")
        return 2
    return serve(
        sys.stdin.buffer, sys.stdout.buffer, application, log_message,
        log_predictions=args.local_config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
