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

# A valid verdict whose detected face box covers most of the frame is not a
# trustworthy single-face crop (e.g. retry paths on non-human artwork). Treat it
# as an unreliable face in the video layer; this never promotes a verdict.
MAX_PLAUSIBLE_FACE_AREA_RATIO = 0.75
# Second-chance deblocking blur for frames where no reliable face was found.
FALLBACK_BLUR_KERNEL = (3, 3)
FALLBACK_BLUR_SIGMA = 0.8
# Severe under-exposure/near-silhouette guard for the second-chance fallback.
# Diagnostic basis (M5_real/M5b): fallback-adopted dark-silhouette frames
# (clip25) had global mean 10.75-10.92 / P95 24, while kept recovery frames had
# clip02/05 mean ~150 / P95 ~220, M5b clip14 mean 47.8 / P95 188-189, and the
# unit-test textured frame mean 126.4 / P95 208. These thresholds are a
# defensive candidate, not a calibrated production gate for all dark faces.
FALLBACK_MIN_FRAME_MEAN = 25.0
FALLBACK_MIN_FRAME_P95 = 80.0
# Pre-inference severe under-exposure/near-silhouette short-circuit. Unlike the
# fallback guard this gate can suppress an otherwise valid verdict, so it uses
# a stricter AND condition. Diagnostic basis: M5_real clip25 raw false-wearing
# frames had global gray mean 9.9-10.9 / P95 24, whereas the darkest genuine
# wearing frames elsewhere (M5_real clip14) had mean 20.6-24.0 / P95 81-85,
# M2 challenge dev min-mean image had P95 85, and course1000 val min-mean image
# had mean 28.7 / P95 113. A looser OR or 25/80 AND rule would leave only a
# 1-level P95 margin (or misclassify 6 genuine clip14 wearing frames), so
# 15/48 keeps a wide safety margin on real dark faces while still catching all
# observed clip25 dark-silhouette frames. This is a defensive candidate gate,
# not a calibrated production threshold for all dark footage.
DARK_ANALYSIS_MAX_FRAME_MEAN = 15.0
DARK_ANALYSIS_MAX_FRAME_P95 = 48.0
# Lossless PNG fallback payloads must still be accepted by the shared image
# entry (8 MiB limit); otherwise the fallback is skipped.
MAX_FALLBACK_PNG_BYTES = 8 * 1024 * 1024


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


def _string_attribute(obj: object, name: str) -> str | None:
    try:
        value = getattr(obj, name, None)
    except Exception:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def _pipeline_device(pipeline: object) -> str | None:
    """Report the pipeline's currently effective device string when available."""
    return _string_attribute(pipeline, "device")


def _requested_device(pipeline: object, engine_device: str) -> str | None:
    """Report the requested device, preferring the injected pipeline's own setting."""
    requested = _string_attribute(pipeline, "requested_device")
    if requested is not None:
        return requested
    if isinstance(engine_device, str) and engine_device.strip():
        return engine_device.strip()
    return None


def _emit_progress(
    progress: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    percent: float,
    sampled_frames: int,
    timestamp_ms: int,
    duration_ms: int,
    frame_index: int = 0,
    pipeline_device: str | None = None,
    frame_device: str | None = None,
) -> None:
    if progress is not None:
        event: dict[str, Any] = {
            "stage": stage,
            "percent": round(float(percent), 1),
            "sampled_frames": sampled_frames,
            "timestamp_ms": timestamp_ms,
            "duration_ms": duration_ms,
            "frame_index": frame_index,
        }
        if pipeline_device:
            event["pipeline_device"] = pipeline_device
        if frame_device:
            event["frame_device"] = frame_device
        progress(event)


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


def _implausible_face_box(
    box: list[int] | None, width: int, height: int
) -> bool:
    """Return True when a box covers a near-full-frame area for a valid verdict."""
    if box is None or width <= 0 or height <= 0:
        return False
    left, top, right, bottom = box
    clipped_width = max(0, min(width, right) - max(0, left))
    clipped_height = max(0, min(height, bottom) - max(0, top))
    return (clipped_width * clipped_height) / float(width * height) >= MAX_PLAUSIBLE_FACE_AREA_RATIO


def _frame_luma_metrics(frame_image: object) -> tuple[float, float, float] | None:
    """Return global gray (mean, std, P95) on the 0-255 scale, or None on error."""
    import cv2
    import numpy as np

    try:
        if getattr(frame_image, "ndim", 3) == 2:
            gray = frame_image
        else:
            gray = cv2.cvtColor(frame_image, cv2.COLOR_BGR2GRAY)
        mean, std = cv2.meanStdDev(gray)
        return (
            float(mean[0][0]),
            float(std[0][0]),
            float(np.percentile(gray, 95)),
        )
    except Exception:
        return None


def _is_near_blank_metrics(metrics: tuple[float, float, float] | None) -> bool:
    return metrics is None or metrics[0] < 1.0 or metrics[1] < 1.0


def _is_fallback_dark_metrics(metrics: tuple[float, float, float] | None) -> bool:
    return (
        metrics is None
        or metrics[0] < FALLBACK_MIN_FRAME_MEAN
        or metrics[2] < FALLBACK_MIN_FRAME_P95
    )


def _is_analysis_dark_metrics(metrics: tuple[float, float, float] | None) -> bool:
    """True only for near-black, textureless silhouettes (mean AND P95 below)."""
    return (
        metrics is not None
        and metrics[0] < DARK_ANALYSIS_MAX_FRAME_MEAN
        and metrics[2] < DARK_ANALYSIS_MAX_FRAME_P95
    )


def _near_blank_frame(frame_image: object) -> bool:
    """True for uniform/black frames where a no-face fallback inference is pointless."""
    return _is_near_blank_metrics(_frame_luma_metrics(frame_image))


def _too_dark_for_fallback(frame_image: object) -> bool:
    """True for severely under-exposed/near-silhouette frames.

    Deblocking blur cannot recover facial structure from a near-silhouette;
    running the second inference only adds cost and can create false faces.
    """
    return _is_fallback_dark_metrics(_frame_luma_metrics(frame_image))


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
    timestamp_ms = max(0, min(int(sampled.timestamp_ms), metadata.duration_ms))
    frame_index = int(sampled.source_index)
    analysis_started = perf_counter()
    luma_metrics = _frame_luma_metrics(frame_image)
    near_blank = _is_near_blank_metrics(luma_metrics)
    if not near_blank and _is_analysis_dark_metrics(luma_metrics):
        # Severe near-black silhouette: no facial structure can be recovered by
        # inference/fallback, and running the model can create false personas or
        # high-confidence false wearing. Return conservative unable before any
        # JPEG encoding or model call. Near-blank frames keep their existing
        # base-inference + fallback-skip path for compatibility.
        return {
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "timestamp_s": round(timestamp_ms / 1000.0, 3),
            "width": width,
            "height": height,
            "face_box": None,
            "label": UNKNOWN,
            "status": "unable",
            "status_cn": STATUS_CN["unable"],
            "reason": "no_reliable_face",
            "reason_cn": reason_cn("no_reliable_face"),
            "confidence": None,
            "probabilities": {},
            "preprocessing": "original",
            "quality_fallback_attempted": False,
            "quality_fallback_skipped_reason": None,
            "quality_short_circuit_reason": "too_dark",
            "elapsed_ms": round((perf_counter() - analysis_started) * 1000.0, 2),
            "pipeline_elapsed_ms": None,
            "encoded_bytes": 0,
            "device": None,
        }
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
    preprocessing = "original"
    fallback_attempted = False
    fallback_skipped_reason: str | None = None
    if isinstance(prediction, Mapping):
        base_label_value = prediction.get("label")
        base_label = str(base_label_value) if base_label_value else UNKNOWN
        base_reason = prediction.get("reason")
        if base_label == UNKNOWN and str(base_reason or "") == "no_reliable_face":
            if near_blank:
                fallback_skipped_reason = "near_blank"
            elif _is_fallback_dark_metrics(luma_metrics):
                fallback_skipped_reason = "too_dark"
            else:
                # A mild deblocking blur recovers faces lost to video codec artifacts
                # while the lossless payload avoids a second lossy JPEG pass.
                fallback_attempted = True
                blurred = cv2.GaussianBlur(frame_image, FALLBACK_BLUR_KERNEL, FALLBACK_BLUR_SIGMA)
                try:
                    fallback_ok, fallback_buffer = cv2.imencode(
                        ".png",
                        blurred,
                        [int(cv2.IMWRITE_PNG_COMPRESSION), 3],
                    )
                    fallback_content = fallback_buffer.tobytes() if fallback_ok else b""
                except Exception:
                    fallback_content = b""
                if fallback_content and len(fallback_content) <= MAX_FALLBACK_PNG_BYTES:
                    fallback_prediction = pipeline.predict(  # type: ignore[attr-defined]
                        fallback_content, include_face_box=include_face_box
                    )
                    if isinstance(fallback_prediction, Mapping):
                        fallback_label_value = fallback_prediction.get("label")
                        fallback_label = str(fallback_label_value) if fallback_label_value else UNKNOWN
                        fallback_box = _normalize_face_box(fallback_prediction.get("face_box"))
                        if (
                            fallback_label in (WEARING, NOT_WEARING)
                            and not _implausible_face_box(fallback_box, width, height)
                        ):
                            prediction = fallback_prediction
                            content = fallback_content
                            preprocessing = "gaussian_blur_fallback"
    measured_elapsed_ms = round((perf_counter() - predict_started) * 1000.0, 2)
    if not isinstance(prediction, Mapping):
        raise RuntimeError("推理管线返回结果格式无效。")
    label_value = prediction.get("label")
    label = str(label_value) if label_value else UNKNOWN
    reason_value = prediction.get("reason")
    reason = str(reason_value) if reason_value else ""
    face_box = _normalize_face_box(prediction.get("face_box"))
    gate_implausible_box = (
        label in (WEARING, NOT_WEARING)
        and _implausible_face_box(face_box, width, height)
    )
    if gate_implausible_box:
        label = UNKNOWN
        reason = "no_reliable_face"
        face_box = None
    if label == WEARING:
        status = "wearing"
    elif label == NOT_WEARING:
        status = "not_wearing"
    else:
        status = "unable"
        if not reason:
            reason = "unable_to_determine" if label == UNKNOWN else "unrecognized_label"
    probabilities: dict[str, float] = {}
    if not gate_implausible_box:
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
    return {
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "timestamp_s": round(timestamp_ms / 1000.0, 3),
        "width": width,
        "height": height,
        "face_box": face_box,
        "label": label,
        "status": status,
        "status_cn": STATUS_CN[status],
        "reason": reason,
        "reason_cn": reason_cn(reason),
        "confidence": confidence,
        "probabilities": probabilities,
        "preprocessing": preprocessing,
        "quality_fallback_attempted": fallback_attempted,
        "quality_fallback_skipped_reason": fallback_skipped_reason,
        "quality_short_circuit_reason": None,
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
                record_device = record.get("device")
                _emit_progress(
                    progress,
                    stage="analyzing",
                    percent=percent,
                    sampled_frames=len(frames),
                    timestamp_ms=timestamp_ms,
                    duration_ms=metadata.duration_ms,
                    frame_index=int(record["frame_index"]),
                    pipeline_device=_pipeline_device(pipeline_obj),
                    frame_device=record_device if isinstance(record_device, str) and record_device else None,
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
            pipeline_device=_pipeline_device(pipeline_obj),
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
            "suppressed_raw_valid_frames": aggregation["suppressed_raw_valid_frames"],
            "suppressed_raw_valid_by_status": aggregation["suppressed_raw_valid_by_status"],
            "suppressed_raw_valid": aggregation["suppressed_raw_valid"],
            "segments": aggregation["segments"],
            "frames": frames,
        }
        if compare_methods:
            result["method_comparison"] = compare_aggregation_methods(
                frames,
                metadata.duration_ms,
                config=aggregation_config,
            )
        frame_device_counts: dict[str, int] = {}
        fallback_attempted_frames = 0
        fallback_adopted_frames = 0
        fallback_skipped_near_blank = 0
        fallback_skipped_dark = 0
        quality_short_circuit_dark = 0
        for record in frames:
            record_device = record.get("device")
            if isinstance(record_device, str) and record_device:
                frame_device_counts[record_device] = frame_device_counts.get(record_device, 0) + 1
            if record.get("quality_fallback_attempted"):
                fallback_attempted_frames += 1
            if record.get("preprocessing") == "gaussian_blur_fallback":
                fallback_adopted_frames += 1
            skip_reason = record.get("quality_fallback_skipped_reason")
            if skip_reason == "near_blank":
                fallback_skipped_near_blank += 1
            elif skip_reason == "too_dark":
                fallback_skipped_dark += 1
            if record.get("quality_short_circuit_reason") == "too_dark":
                quality_short_circuit_dark += 1
        elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
        result["resources"] = {
            "processing_elapsed_ms": elapsed_ms,
            "peak_memory_mb": peak_memory_mb(),
            "sampled_frames": len(frames),
            "requested_device": _requested_device(pipeline_obj, device),
            "pipeline_device": _pipeline_device(pipeline_obj),
            "frame_device_counts": dict(sorted(frame_device_counts.items())),
            "fallback": {
                "attempted_frames": fallback_attempted_frames,
                "adopted_frames": fallback_adopted_frames,
                "skipped_near_blank_frames": fallback_skipped_near_blank,
                "skipped_dark_frames": fallback_skipped_dark,
            },
            "quality_short_circuit": {
                "too_dark_frames": quality_short_circuit_dark,
            },
        }
        _emit_progress(
            progress,
            stage="completed",
            percent=100.0,
            sampled_frames=len(frames),
            timestamp_ms=metadata.duration_ms,
            duration_ms=metadata.duration_ms,
            pipeline_device=_pipeline_device(pipeline_obj),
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
