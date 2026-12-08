"""Persistent stdio inference worker used by the TypeScript local service.

Frames are a 4-byte big-endian header length, a UTF-8 JSON header, then the
declared metadata and image byte lengths. The model is loaded lazily by the
existing ImageClassifier and kept for the life of the process.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import traceback
from dataclasses import dataclass
from typing import BinaryIO, Callable

from src.backend.application import DemoApplication
from src.common import project_path
from src.inference import goggles_yolo
from src.inference.image_classifier import MAX_UPLOAD_BYTES
from src.inference.predict_goggles_position import FACE_WEIGHTS, PPE_WEIGHTS, GogglesPositionClassifier

MAX_HEADER_BYTES = 64 * 1024
MAX_METADATA_BYTES = 64 * 1024
MAX_REQUEST_ID_LENGTH = 128


class ProtocolError(Exception):
    """A frame cannot be read safely; the stream must not be reused."""


@dataclass(frozen=True)
class Request:
    request_id: str
    model_id: str
    metadata: dict
    content: bytes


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


def _read_frame(stream: BinaryIO) -> dict | None:
    prefix = stream.read(4)
    if not prefix:
        return None
    if len(prefix) != 4:
        raise ProtocolError("frame header ended early")
    length = struct.unpack(">I", prefix)[0]
    if not 0 < length <= MAX_HEADER_BYTES:
        raise ProtocolError("invalid header length")
    try:
        header = json.loads(_read_exact(stream, length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProtocolError("invalid header JSON") from error
    if not isinstance(header, dict):
        raise ProtocolError("header must be a JSON object")
    return header


def read_request(stream: BinaryIO) -> Request | None:
    header = _read_frame(stream)
    if header is None:
        return None
    request_id = header.get("id")
    model_id = header.get("model")
    metadata_length = header.get("meta_len")
    image_length = header.get("image_len")
    if header.get("op") != "predict":
        raise ProtocolError("unsupported operation")
    if not isinstance(request_id, str) or not 0 < len(request_id) <= MAX_REQUEST_ID_LENGTH:
        raise ProtocolError("invalid request id")
    if not isinstance(model_id, str) or not model_id:
        raise ProtocolError("invalid model id")
    if (isinstance(metadata_length, bool) or not isinstance(metadata_length, int)
            or not 0 <= metadata_length <= MAX_METADATA_BYTES):
        raise ProtocolError("invalid metadata length")
    if (isinstance(image_length, bool) or not isinstance(image_length, int)
            or not 0 < image_length <= MAX_UPLOAD_BYTES):
        raise ProtocolError("invalid image length")
    raw_metadata = _read_exact(stream, metadata_length)
    if metadata_length:
        try:
            metadata = json.loads(raw_metadata.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ProtocolError("invalid metadata JSON") from error
        if not isinstance(metadata, dict):
            raise ProtocolError("metadata must be a JSON object")
    else:
        metadata = {}
    content = _read_exact(stream, image_length)
    return Request(request_id, model_id, metadata, content)


def serve(source: BinaryIO, sink: BinaryIO, application, log: Callable[[str], None]) -> int:
    """Run the frame loop; return a process exit code."""
    try:
        _write_frame(sink, {"type": "ready", "metadata": application.metadata()})
    except (OSError, ValueError) as error:
        log(f"worker: cannot send handshake: {error}")
        return 2
    while True:
        try:
            request = read_request(source)
        except ProtocolError as error:
            log(f"worker: {error}")
            return 2
        if request is None:
            return 0
        try:
            body = application.predict(request.model_id, request.content)
            response = {"type": "result", "id": request.request_id, "status": 200, "body": body}
        except ValueError as error:
            response = {"type": "error", "id": request.request_id, "status": 422, "error": str(error)}
        except (OSError, RuntimeError, KeyError) as error:
            log(f"worker: prediction failed: {error}")
            response = {"type": "error", "id": request.request_id, "status": 500,
                        "error": "识别失败，请检查服务窗口中的提示。"}
        except Exception as error:  # Keep the framing alive after an unexpected model error.
            log(f"worker: unexpected prediction failure: {error}\n{traceback.format_exc()}")
            response = {"type": "error", "id": request.request_id, "status": 500,
                        "error": "识别失败，请检查服务窗口中的提示。"}
        try:
            _write_frame(sink, response)
        except (OSError, ValueError) as error:
            log(f"worker: cannot send prediction: {error}")
            return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--position", action="store_true", help="Enable the optional CPU position experiment")
    parser.add_argument("--yolo", action="store_true", help="Enable the two-stage YOLO experiment")
    parser.add_argument("--device", default="0", help="Inference device (default: GPU 0)")
    args = parser.parse_args()
    try:
        position = None
        if args.position:
            position = GogglesPositionClassifier(project_path(FACE_WEIGHTS), project_path(PPE_WEIGHTS))
        yolo = None
        if args.yolo:
            yolo = goggles_yolo.GogglesYoloClassifier(
                project_path(goggles_yolo.FACE_WEIGHTS),
                project_path(goggles_yolo.CLASSIFIER_WEIGHTS),
                args.device,
            )
        application = DemoApplication(
            project_path(args.weights),
            project_path(args.candidate) if args.candidate else None,
            args.device,
            position,
            yolo,
        )
    except (ValueError, OSError, KeyError) as error:
        print(f"worker: cannot load model records: {error}", file=sys.stderr, flush=True)
        return 2
    return serve(sys.stdin.buffer, sys.stdout.buffer, application,
                 lambda message: print(message, file=sys.stderr, flush=True))


if __name__ == "__main__":
    raise SystemExit(main())
