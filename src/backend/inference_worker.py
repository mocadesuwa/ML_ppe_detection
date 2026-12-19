"""Persistent stdio inference worker used by the TypeScript local service.

Frames are a 4-byte big-endian header length, a UTF-8 JSON header, then the
declared metadata and image byte lengths. The model is loaded lazily by the
two-stage YOLO pipeline and kept for the life of the process.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import threading
import traceback
from dataclasses import dataclass
from time import strftime
from typing import BinaryIO, Callable

from src.backend.application import DemoApplication
from src.backend.video_service import (
    DEFAULT_VIDEO_METHOD,
    DEFAULT_VIDEO_SAMPLE_FPS,
    SerializedPipeline,
    VideoApplication,
    video_validation_status,
)
from src.inference import goggles_yolo
from src.inference.image_io import MAX_UPLOAD_BYTES
from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING
from src.video import VideoCancelledError, VideoValidationError
from src.video.config import validate_method, validate_sample_fps

MAX_HEADER_BYTES = 64 * 1024
MAX_METADATA_BYTES = 64 * 1024
MAX_REQUEST_ID_LENGTH = 128
MAX_VIDEO_PATH_LENGTH = 4096
MAX_METHOD_LENGTH = 64
VERDICTS = {WEARING: "已佩戴护目镜", NOT_WEARING: "未佩戴护目镜", UNKNOWN: "无法判断"}
VIDEO_VERDICTS = {
    "wearing_throughout": "全程佩戴",
    "not_wearing_segment": "存在未佩戴时段",
    "not_wearing_throughout": "全程未佩戴",
    "unable_to_determine": "无法判断",
}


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


@dataclass(frozen=True)
class VideoProbeRequest:
    request_id: str
    video_path: str


@dataclass(frozen=True)
class VideoRequest:
    request_id: str
    video_path: str
    sample_fps: float
    method: str


@dataclass(frozen=True)
class VideoCancelRequest:
    request_id: str


WorkerRequest = Request | MetadataRequest | VideoProbeRequest | VideoRequest | VideoCancelRequest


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


def _read_video_path(header: dict) -> str:
    path = header.get("video_path")
    if (not isinstance(path, str) or not 0 < len(path) <= MAX_VIDEO_PATH_LENGTH
            or "\x00" in path or not os.path.isabs(path)):
        raise ProtocolError("invalid video path")
    return path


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
    if operation == "video_probe":
        request_id = header.get("id")
        if not _valid_request_id(request_id):
            raise ProtocolError("invalid request id")
        return VideoProbeRequest(request_id, _read_video_path(header))
    if operation == "video":
        request_id = header.get("id")
        if not _valid_request_id(request_id):
            raise ProtocolError("invalid request id")
        video_path = _read_video_path(header)
        sample_fps = header.get("sample_fps", DEFAULT_VIDEO_SAMPLE_FPS)
        method = header.get("method", DEFAULT_VIDEO_METHOD)
        if (isinstance(sample_fps, bool) or not isinstance(sample_fps, (int, float))):
            raise ProtocolError("invalid sample_fps")
        if not isinstance(method, str) or not 0 < len(method) <= MAX_METHOD_LENGTH:
            raise ProtocolError("invalid method")
        return VideoRequest(request_id, video_path, float(sample_fps), method)
    if operation == "video_cancel":
        request_id = header.get("id")
        if not _valid_request_id(request_id):
            raise ProtocolError("invalid request id")
        return VideoCancelRequest(request_id)
    raise ProtocolError("unsupported operation")


def serve(
    source: BinaryIO,
    sink: BinaryIO,
    application: DemoApplication,
    log: Callable[[str], None],
    *,
    log_predictions: bool = False,
    video_application: VideoApplication | None = None,
) -> int:
    """Run the frame loop; return a process exit code.

    Image ``predict`` requests keep the original header/body framing and
    response messages. ``metadata`` requests are answered synchronously with a
    ``metadata_result`` frame. Video requests are executed on one background
    thread so the main loop can keep reading ``video_cancel`` while a task is
    running; at most one video task is active in this worker process.
    """
    write_lock = threading.Lock()

    def send(value: dict, *, failure_message: str = "cannot send message") -> bool:
        try:
            with write_lock:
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

    state_lock = threading.Lock()
    active_video: dict = {"id": None, "cancel": None, "thread": None}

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

    def handle_probe(request: VideoProbeRequest) -> None:
        if video_application is None:
            send({
                "type": "error", "id": request.request_id, "status": 501,
                "error": "视频分析未启用。", "code": "video_unavailable",
            })
            return
        try:
            metadata = video_application.probe_video(request.video_path)
            response = {
                "type": "video_probe_result", "id": request.request_id,
                "status": 200, "metadata": metadata,
            }
        except VideoValidationError as error:
            response = {
                "type": "error", "id": request.request_id,
                "status": video_validation_status(error),
                "error": str(error), "code": error.code,
            }
        except ValueError as error:
            response = {
                "type": "error", "id": request.request_id, "status": 422,
                "error": str(error), "code": "invalid_request",
            }
        except Exception as error:
            log(f"worker: video probe failed: {error}\n{traceback.format_exc()}")
            response = {
                "type": "error", "id": request.request_id, "status": 500,
                "error": "视频信息读取失败，请检查服务窗口中的提示。",
                "code": "probe_failed",
            }
        send(response, failure_message="cannot send probe result")

    def run_video(request: VideoRequest, cancel_event: threading.Event) -> None:
        task_id = request.request_id

        def on_progress(event: dict) -> None:
            send({"type": "video_progress", "id": task_id, "event": event})

        try:
            result = video_application.analyze_video(  # type: ignore[union-attr]
                request.video_path,
                sample_fps=request.sample_fps,
                method=request.method,
                cancel=cancel_event,
                progress=on_progress,
            )
            response = {"type": "video_result", "id": task_id, "status": 200, "body": result}
        except VideoCancelledError:
            response = {"type": "video_cancelled", "id": task_id}
        except VideoValidationError as error:
            response = {
                "type": "error", "id": task_id,
                "status": video_validation_status(error),
                "error": str(error), "code": error.code,
            }
        except ValueError as error:
            response = {
                "type": "error", "id": task_id, "status": 422,
                "error": str(error), "code": "invalid_request",
            }
        except Exception as error:
            if isinstance(error, (OSError, RuntimeError, KeyError)):
                log(f"worker: video analysis failed: {error}")
            else:
                log(
                    f"worker: unexpected video analysis failure: {error}\n"
                    f"{traceback.format_exc()}"
                )
            response = {
                "type": "error", "id": task_id, "status": 500,
                "error": "视频分析失败，请检查服务窗口中的提示。",
                "code": "analysis_failed",
            }
        with state_lock:
            if active_video["id"] == task_id:
                active_video["id"] = None
                active_video["cancel"] = None
                active_video["thread"] = None
        if log_predictions and response["type"] == "video_result":
            overall = response["body"].get("overall", {})
            verdict = VIDEO_VERDICTS.get(overall.get("status", ""), "未知结果")
            elapsed = response["body"].get("resources", {}).get("processing_elapsed_ms")
            log(f"视频分析完成 | {verdict} | 处理 {elapsed} ms")
        send(response, failure_message="cannot send video result")

    def handle_video(request: VideoRequest) -> None:
        if video_application is None:
            send({
                "type": "error", "id": request.request_id, "status": 501,
                "error": "视频分析未启用。", "code": "video_unavailable",
            })
            return
        try:
            validate_sample_fps(request.sample_fps)
            validate_method(request.method)
        except ValueError as error:
            send({
                "type": "error", "id": request.request_id, "status": 422,
                "error": str(error), "code": "invalid_request",
            })
            return
        cancel_event = threading.Event()
        with state_lock:
            if active_video["id"] is not None:
                busy = True
            else:
                busy = False
                active_video["id"] = request.request_id
                active_video["cancel"] = cancel_event
                thread = threading.Thread(
                    target=run_video,
                    args=(request, cancel_event),
                    name="video-analysis",
                    daemon=True,
                )
                active_video["thread"] = thread
        if busy:
            send({
                "type": "error", "id": request.request_id, "status": 503,
                "error": "已有视频任务正在处理中，请稍后再试。", "code": "busy",
            })
            return
        thread.start()

    def handle_cancel(request: VideoCancelRequest) -> None:
        with state_lock:
            cancel = active_video["cancel"] if active_video["id"] == request.request_id else None
            if cancel is not None:
                cancel.set()
        if cancel is None:
            send({
                "type": "error", "id": request.request_id, "status": 404,
                "error": "未找到正在运行的视频任务。", "code": "task_not_found",
            })

    while True:
        try:
            request = read_request(source)
        except ProtocolError as error:
            log(f"worker: {error}")
            return 2
        if request is None:
            with state_lock:
                thread = active_video["thread"]
            if thread is not None:
                thread.join()
            return 0
        if isinstance(request, MetadataRequest):
            handle_metadata(request)
            continue
        if isinstance(request, VideoProbeRequest):
            handle_probe(request)
            continue
        if isinstance(request, VideoRequest):
            handle_video(request)
            continue
        if isinstance(request, VideoCancelRequest):
            handle_cancel(request)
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
        pipeline = SerializedPipeline(yolo)
        application = DemoApplication(pipeline)
        video_application = VideoApplication(pipeline)
    except (ValueError, OSError, KeyError) as error:
        if args.local_config:
            log_message(f"推理初始化失败：{error}")
        else:
            log_message(f"worker: cannot open YOLO weights: {error}")
        return 2
    return serve(
        sys.stdin.buffer, sys.stdout.buffer, application, log_message,
        log_predictions=args.local_config,
        video_application=video_application,
    )


if __name__ == "__main__":
    raise SystemExit(main())
