"""Local single-person short video analysis engine.

The engine streams MP4 frames, reuses the shared image inference pipeline
(``create_inference_pipeline``) for every sampled frame, and aggregates the
frame verdicts into a continuous timeline with a conservative state machine.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from src.video.aggregation import (
    aggregate_frames,
    compare_aggregation_methods,
)
from src.video.config import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_METHOD,
    DEFAULT_SAMPLE_FPS,
    STATUS_CN,
    AggregationConfig,
    VideoCancelledError,
    VideoMetadata,
    VideoValidationError,
    raise_if_cancelled,
    reason_cn,
    validate_jpeg_quality,
    validate_metadata,
    validate_method,
    validate_sample_fps,
)
from src.video.frame_source import OpenCVFrameSource


def peak_memory_mb() -> float | None:
    """Return the process peak working set in MiB when psutil is available."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        value = getattr(info, "peak_wset", None)
        if value is None:
            value = getattr(info, "rss", None)
        if value is None:
            return None
        return round(float(value) / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def resolve_pipeline(pipeline: object, device: str) -> object:
    """Use an injected pipeline or lazily create the shared production pipeline."""
    if pipeline is not None:
        return pipeline
    from src.inference.goggles_yolo import create_inference_pipeline

    return create_inference_pipeline(device)


def _emit_progress(
    progress: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    percent: float,
    sampled_frames: int,
    timestamp_ms: int,
    duration_ms: int,
    frame_index: int = 0,
) -> None:
    if progress is not None:
        progress(
            {
                "stage": stage,
                "percent": round(float(percent), 1),
                "sampled_frames": sampled_frames,
                "timestamp_ms": timestamp_ms,
                "duration_ms": duration_ms,
                "frame_index": frame_index,
            }
        )


def _normalize_face_box(value: object) -> list[int] | None:
    if value is None:
        return None
    try:
        items = list(value)  # type: ignore[arg-type]
    except TypeError:
        return None
    if len(items) != 4:
        return None
    try:
        return [int(round(float(item))) for item in items]
    except (TypeError, ValueError):
        return None


def _analyze_frame(
    sampled: object,
    *,
    pipeline: object,
    metadata: VideoMetadata,
    jpeg_quality: int,
    include_face_box: bool,
) -> dict[str, Any]:
    import cv2

    from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING

    frame_image = getattr(sampled, "frame", None)
    shape = getattr(frame_image, "shape", None)
    if shape is None or len(shape) < 2:
        raise RuntimeError("视频帧格式无效，无法进行图片推理。")
    height, width = int(shape[0]), int(shape[1])
    try:
        encoded_ok, buffer = cv2.imencode(
            ".jpg",
            frame_image,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        )
    except Exception as error:
        raise RuntimeError(f"视频帧JPEG编码失败：{error}") from error
    if not encoded_ok:
        raise RuntimeError("视频帧JPEG编码失败。")
    content = buffer.tobytes()
    predict_started = perf_counter()
    prediction = pipeline.predict(content, include_face_box=include_face_box)  # type: ignore[attr-defined]
    measured_elapsed_ms = round((perf_counter() - predict_started) * 1000.0, 2)
    if not isinstance(prediction, Mapping):
        raise RuntimeError("推理管线返回结果格式无效。")
    label_value = prediction.get("label")
    label = str(label_value) if label_value else UNKNOWN
    reason_value = prediction.get("reason")
    reason = str(reason_value) if reason_value else ""
    if label == WEARING:
        status = "wearing"
    elif label == NOT_WEARING:
        status = "not_wearing"
    else:
        status = "unable"
        if not reason:
            reason = "unable_to_determine" if label == UNKNOWN else "unrecognized_label"
    probabilities: dict[str, float] = {}
    raw_probabilities = prediction.get("probabilities")
    if isinstance(raw_probabilities, Mapping):
        for key, value in raw_probabilities.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            if math.isfinite(number):
                probabilities[str(key)] = number
    confidence: float | None = None
    if status in ("wearing", "not_wearing"):
        candidate = probabilities.get(label)
        if candidate is None:
            fallback = prediction.get("confidence")
            if isinstance(fallback, (int, float)) and not isinstance(fallback, bool):
                candidate = float(fallback)
        if candidate is not None and math.isfinite(float(candidate)) and 0 <= float(candidate) <= 1:
            confidence = round(float(candidate), 6)
    raw_pipeline_elapsed = prediction.get("elapsed_ms")
    pipeline_elapsed_ms: float | None = None
    if isinstance(raw_pipeline_elapsed, (int, float)) and not isinstance(raw_pipeline_elapsed, bool):
        value = float(raw_pipeline_elapsed)
        if math.isfinite(value):
            pipeline_elapsed_ms = round(value, 2)
    raw_device = prediction.get("device")
    device = raw_device if isinstance(raw_device, str) else None
    timestamp_ms = max(0, min(int(sampled.timestamp_ms), metadata.duration_ms))
    frame_index = int(sampled.source_index)
    return {
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "timestamp_s": round(timestamp_ms / 1000.0, 3),
        "width": width,
        "height": height,
        "face_box": _normalize_face_box(prediction.get("face_box")),
        "label": label,
        "status": status,
        "status_cn": STATUS_CN[status],
        "reason": reason,
        "reason_cn": reason_cn(reason),
        "confidence": confidence,
        "probabilities": probabilities,
        "elapsed_ms": measured_elapsed_ms,
        "pipeline_elapsed_ms": pipeline_elapsed_ms,
        "encoded_bytes": len(content),
        "device": device,
    }


def analyze_video(
    video_path: str | Path | None = None,
    *,
    source: object = None,
    pipeline: object = None,
    device: str = "cpu",
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    method: str = DEFAULT_METHOD,
    config: AggregationConfig | None = None,
    cancel: object = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    compare_methods: bool = False,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    include_face_box: bool = True,
) -> dict[str, Any]:
    """Validate, stream and analyze a local single-person MP4 video.

    ``source`` allows deterministic frame source injection for tests and
    independent evaluation. When ``pipeline`` is omitted, every sampled frame
    is classified through ``create_inference_pipeline(device)``.
    """
    requested_fps = validate_sample_fps(sample_fps)
    selected_method = validate_method(method)
    quality = validate_jpeg_quality(jpeg_quality)
    aggregation_config = config if config is not None else AggregationConfig()
    if not isinstance(aggregation_config, AggregationConfig):
        raise ValueError("聚合配置必须是 AggregationConfig。")
    if progress is not None and not callable(progress):
        raise ValueError("进度回调 progress 必须是可调用对象。")
    if source is None and video_path is None:
        raise VideoValidationError("file_not_found", "未指定本机MP4视频文件。")
    raise_if_cancelled(cancel)
    started = perf_counter()
    source_obj: object | None = source
    _emit_progress(
        progress,
        stage="validating",
        percent=0.0,
        sampled_frames=0,
        timestamp_ms=0,
        duration_ms=0,
    )
    try:
        if source_obj is None:
            source_obj = OpenCVFrameSource(video_path)  # type: ignore[arg-type]
        metadata = getattr(source_obj, "metadata", None)
        if not isinstance(metadata, VideoMetadata):
            raise VideoValidationError("invalid_metadata", "帧源缺少有效的视频元数据。")
        validate_metadata(metadata)
        pipeline_obj = resolve_pipeline(pipeline, device)
        iterator = source_obj.iter_sampled(requested_fps, cancel=cancel)  # type: ignore[attr-defined]
        frames: list[dict[str, Any]] = []
        try:
            for sampled in iterator:
                raise_if_cancelled(cancel)
                record = _analyze_frame(
                    sampled,
                    pipeline=pipeline_obj,
                    metadata=metadata,
                    jpeg_quality=quality,
                    include_face_box=include_face_box,
                )
                raise_if_cancelled(cancel)
                frames.append(record)
                timestamp_ms = int(record["timestamp_ms"])
                percent = (
                    min(100.0, max(0.0, timestamp_ms / metadata.duration_ms * 100.0))
                    if metadata.duration_ms > 0
                    else 0.0
                )
                _emit_progress(
                    progress,
                    stage="analyzing",
                    percent=percent,
                    sampled_frames=len(frames),
                    timestamp_ms=timestamp_ms,
                    duration_ms=metadata.duration_ms,
                    frame_index=int(record["frame_index"]),
                )
        finally:
            close_iterator = getattr(iterator, "close", None)
            if callable(close_iterator):
                close_iterator()
        raise_if_cancelled(cancel)
        if not frames:
            raise VideoValidationError("decode_failed", "视频解码失败，未读取到任何画面。")
        _emit_progress(
            progress,
            stage="aggregating",
            percent=100.0,
            sampled_frames=len(frames),
            timestamp_ms=metadata.duration_ms,
            duration_ms=metadata.duration_ms,
        )
        aggregation = aggregate_frames(
            frames,
            metadata.duration_ms,
            method=selected_method,
            config=aggregation_config,
        )
        result: dict[str, Any] = {
            "video": {
                "duration_ms": metadata.duration_ms,
                "duration_s": round(metadata.duration_ms / 1000.0, 3),
                "fps": round(float(metadata.fps), 3),
                "frame_count": metadata.frame_count,
                "width": metadata.width,
                "height": metadata.height,
                "container": metadata.container,
                "sample_fps": requested_fps,
            },
            "sample_fps": requested_fps,
            "aggregation": {
                "method": selected_method,
                "config": aggregation_config.as_dict(),
            },
            "overall": aggregation["overall"],
            "durations_ms": aggregation["durations_ms"],
            "durations_s": aggregation["durations_s"],
            "valid_coverage": aggregation["valid_coverage"],
            "valid_wearing_rate": aggregation["valid_wearing_rate"],
            "longest_unable_ms": aggregation["longest_unable_ms"],
            "total_duration_ms": aggregation["total_duration_ms"],
            "segments": aggregation["segments"],
            "frames": frames,
        }
        if compare_methods:
            result["method_comparison"] = compare_aggregation_methods(
                frames,
                metadata.duration_ms,
                config=aggregation_config,
            )
        elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
        result["resources"] = {
            "processing_elapsed_ms": elapsed_ms,
            "peak_memory_mb": peak_memory_mb(),
            "sampled_frames": len(frames),
        }
        _emit_progress(
            progress,
            stage="completed",
            percent=100.0,
            sampled_frames=len(frames),
            timestamp_ms=metadata.duration_ms,
            duration_ms=metadata.duration_ms,
        )
        return result
    finally:
        if source_obj is not None:
            close_source = getattr(source_obj, "close", None)
            if callable(close_source):
                close_source()


class VideoAnalysisTask:
    """Task-style wrapper with an external cancel flag and progress callback.

    ``run`` executes once in the calling worker thread. ``cancel`` may be
    called from another thread; the engine checks it during frame decoding,
    before/after each frame inference and before aggregation.
    """

    def __init__(
        self,
        video_path: str | Path | None = None,
        *,
        source: object = None,
        pipeline: object = None,
        device: str = "cpu",
        sample_fps: float = DEFAULT_SAMPLE_FPS,
        method: str = DEFAULT_METHOD,
        config: AggregationConfig | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
        compare_methods: bool = False,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        include_face_box: bool = True,
    ) -> None:
        self._video_path = video_path
        self._source = source
        self._pipeline = pipeline
        self._device = device
        self._sample_fps = sample_fps
        self._method = method
        self._config = config
        self._progress = progress
        self._compare_methods = compare_methods
        self._jpeg_quality = jpeg_quality
        self._include_face_box = include_face_box
        self._cancel = threading.Event()
        self._started = False
        self._done = False
        self._result: dict[str, Any] | None = None
        self._error: BaseException | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def done(self) -> bool:
        return self._done

    @property
    def result(self) -> dict[str, Any] | None:
        return self._result

    @property
    def error(self) -> BaseException | None:
        return self._error

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> dict[str, Any]:
        if self._started:
            raise RuntimeError("视频分析任务只能运行一次。")
        self._started = True
        try:
            result = analyze_video(
                self._video_path,
                source=self._source,
                pipeline=self._pipeline,
                device=self._device,
                sample_fps=self._sample_fps,
                method=self._method,
                config=self._config,
                cancel=self._cancel,
                progress=self._progress,
                compare_methods=self._compare_methods,
                jpeg_quality=self._jpeg_quality,
                include_face_box=self._include_face_box,
            )
            self._result = result
            self._done = True
            return result
        except BaseException as error:
            self._error = error
            self._done = True
            raise
