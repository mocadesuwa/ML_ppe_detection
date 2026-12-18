"""Configuration, validation and shared types for the local video engine."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

VIDEO_MIN_DURATION_MS = 5_000
VIDEO_MAX_DURATION_MS = 60_000
VIDEO_MAX_LONG_EDGE = 1920
VIDEO_MAX_SHORT_EDGE = 1080
DEFAULT_SAMPLE_FPS = 5.0
SUPPORTED_SAMPLE_FPS = (2.0, 5.0, 10.0)
MAX_SAMPLE_FPS = 30.0
METHODS = ("voting", "confidence_weighted", "consecutive_confirmation", "hysteresis")
DEFAULT_METHOD = "hysteresis"
DEFAULT_JPEG_QUALITY = 90

FRAME_STATUSES = ("wearing", "not_wearing", "unable")
OVERALL_STATUSES = (
    "wearing_throughout",
    "not_wearing_segment",
    "not_wearing_throughout",
    "unable_to_determine",
)
STATUS_CN = {"wearing": "佩戴", "not_wearing": "未佩戴", "unable": "无法判断"}
OVERALL_STATUS_CN = {
    "wearing_throughout": "全程佩戴",
    "not_wearing_segment": "存在未佩戴时段",
    "not_wearing_throughout": "全程未佩戴",
    "unable_to_determine": "无法判断",
}
OVERALL_REASON_CN = {
    "all_valid_intervals_wearing": "有效时段内全程佩戴",
    "not_wearing_segment_detected": "存在明确未佩戴时段",
    "all_valid_intervals_not_wearing": "有效时段内全程未佩戴",
    "insufficient_valid_coverage": "有效画面覆盖不足，无法判断",
    "long_unable_segment": "存在长时间无法判断片段",
}
SEGMENT_REASON_CN = {
    "window_voting_majority": "窗口投票多数",
    "window_voting_tie": "窗口投票平票",
    "insufficient_valid_frames": "窗口内无有效帧",
    "window_weighted_majority": "窗口置信度加权多数",
    "window_weighted_tie": "窗口置信度加权平票",
    "explicit_not_wearing_preserved": "明确未佩戴片段保留",
    "consecutive_stable": "连续确认后稳定",
    "consecutive_confirmed": "连续有效帧确认",
    "consecutive_hold": "连续确认保持",
    "awaiting_confirmation": "等待连续确认",
    "hysteresis_stable": "迟滞状态稳定",
    "hysteresis_confirmed": "迟滞连续确认",
    "hysteresis_hold": "迟滞状态保持",
    "hysteresis_bridged_occlusion": "短时遮挡桥接",
    "hysteresis_invalid_gap": "无效片段超过桥接时长",
    "no_sample_at_start": "起始无采样帧",
    "unable": "无法判断",
    "unable_to_determine": "无法判断",
    "wearing": "佩戴",
    "not_wearing": "未佩戴",
    "no_reliable_face": "未定位到可靠人脸",
    "multiple_faces": "检测到多张人脸",
    "yolo_low_confidence": "分类置信度不足",
    "ordinary_eyewear_veto": "普通眼镜反向排除",
}


class VideoValidationError(ValueError):
    """The uploaded video or its metadata cannot be accepted."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class VideoCancelledError(RuntimeError):
    """The running video task was cancelled by the caller."""

    def __init__(self, message: str = "视频分析已取消。") -> None:
        super().__init__(message)


@dataclass(frozen=True)
class VideoMetadata:
    duration_ms: int
    fps: float
    frame_count: int
    width: int
    height: int
    container: str = "mp4"


@dataclass(frozen=True)
class SampledFrame:
    source_index: int
    timestamp_ms: int
    frame: Any


@dataclass(frozen=True)
class AggregationConfig:
    window_ms: int = 1000
    min_consecutive: int = 3
    occlusion_bridge_ms: int = 500
    min_valid_coverage: float = 0.5
    long_unable_ms: int = 2000

    def __post_init__(self) -> None:
        if isinstance(self.window_ms, bool) or not isinstance(self.window_ms, int) or self.window_ms <= 0:
            raise ValueError("聚合窗口时长 window_ms 必须是正整数毫秒。")
        if (
            isinstance(self.min_consecutive, bool)
            or not isinstance(self.min_consecutive, int)
            or self.min_consecutive < 1
        ):
            raise ValueError("连续确认帧数 min_consecutive 必须是正整数。")
        if (
            isinstance(self.occlusion_bridge_ms, bool)
            or not isinstance(self.occlusion_bridge_ms, int)
            or self.occlusion_bridge_ms < 0
        ):
            raise ValueError("遮挡桥接时长 occlusion_bridge_ms 必须是非负整数毫秒。")
        coverage = self.min_valid_coverage
        if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not math.isfinite(coverage):
            raise ValueError("最小有效覆盖率 min_valid_coverage 必须是 0 到 1 之间的数值。")
        if not 0 <= float(coverage) <= 1:
            raise ValueError("最小有效覆盖率 min_valid_coverage 必须是 0 到 1 之间的数值。")
        if (
            isinstance(self.long_unable_ms, bool)
            or not isinstance(self.long_unable_ms, int)
            or self.long_unable_ms <= 0
        ):
            raise ValueError("长时无效阈值 long_unable_ms 必须是正整数毫秒。")

    def as_dict(self) -> dict[str, Any]:
        return {
            "window_ms": self.window_ms,
            "min_consecutive": self.min_consecutive,
            "occlusion_bridge_ms": self.occlusion_bridge_ms,
            "min_valid_coverage": float(self.min_valid_coverage),
            "long_unable_ms": self.long_unable_ms,
        }


def validate_sample_fps(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("采样帧率 sample_fps 必须是数字。")
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0 or fps > MAX_SAMPLE_FPS:
        raise ValueError(f"采样帧率需大于0且不超过{MAX_SAMPLE_FPS:g} FPS。")
    return fps


def validate_jpeg_quality(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
        raise ValueError("JPEG 质量参数必须是 1 到 100 之间的整数。")
    return value


def validate_method(value: object) -> str:
    if not isinstance(value, str) or value not in METHODS:
        raise ValueError(f"不支持的时序聚合方法：{value!r}；可选值为 {', '.join(METHODS)}。")
    return value


def validate_metadata(metadata: VideoMetadata) -> None:
    if metadata.container.lower() != "mp4":
        raise VideoValidationError("unsupported_container", "仅支持MP4视频，请上传有效的MP4文件。")
    if (
        isinstance(metadata.fps, bool)
        or not isinstance(metadata.fps, (int, float))
        or not math.isfinite(float(metadata.fps))
        or float(metadata.fps) <= 0
        or isinstance(metadata.frame_count, bool)
        or not isinstance(metadata.frame_count, int)
        or metadata.frame_count <= 0
        or isinstance(metadata.duration_ms, bool)
        or not isinstance(metadata.duration_ms, int)
        or metadata.duration_ms <= 0
    ):
        raise VideoValidationError("invalid_metadata", "无法读取视频信息，请确认文件完整且编码受支持。")
    if not VIDEO_MIN_DURATION_MS <= metadata.duration_ms <= VIDEO_MAX_DURATION_MS:
        seconds = metadata.duration_ms / 1000
        raise VideoValidationError(
            "invalid_duration",
            f"视频时长需在5至60秒之间（当前为{seconds:.1f}秒）。",
        )
    if (
        isinstance(metadata.width, bool)
        or isinstance(metadata.height, bool)
        or not isinstance(metadata.width, int)
        or not isinstance(metadata.height, int)
        or metadata.width <= 0
        or metadata.height <= 0
    ):
        raise VideoValidationError("invalid_metadata", "无法读取视频信息，请确认文件完整且编码受支持。")
    long_edge = max(metadata.width, metadata.height)
    short_edge = min(metadata.width, metadata.height)
    if long_edge > VIDEO_MAX_LONG_EDGE or short_edge > VIDEO_MAX_SHORT_EDGE:
        raise VideoValidationError(
            "invalid_resolution",
            f"视频分辨率不能超过1080p（当前为{metadata.width}×{metadata.height}）。",
        )


def reason_cn(reason: str) -> str:
    return SEGMENT_REASON_CN.get(reason, reason)


def is_cancelled(cancel: object) -> bool:
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())  # type: ignore[union-attr]
    if callable(cancel):
        return bool(cancel())
    return bool(cancel)


def raise_if_cancelled(cancel: object) -> None:
    if is_cancelled(cancel):
        raise VideoCancelledError()
