"""Streaming MP4 frame sources with real-timestamp sampling."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator, Sequence

from src.video.config import (
    SampledFrame,
    VideoMetadata,
    VideoValidationError,
    raise_if_cancelled,
    validate_metadata,
    validate_sample_fps,
)


class OpenCVFrameSource:
    """Open a local MP4, validate it, and stream sampled frames one at a time.

    No whole-video buffer is kept: non-sampled frames are advanced with
    ``grab`` and only sampled frames are retrieved/returned.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.metadata = self._probe()
        self.closed = False

    def __enter__(self) -> "OpenCVFrameSource":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def _probe(self) -> VideoMetadata:
        if not self.path.exists():
            raise VideoValidationError("file_not_found", "未找到视频文件，请重新选择本机MP4视频。")
        if not self.path.is_file():
            raise VideoValidationError("file_not_readable", "视频路径不是有效的文件，请重新选择本机MP4视频。")
        try:
            with self.path.open("rb") as handle:
                header = handle.read(64)
        except OSError as error:
            raise VideoValidationError("file_not_readable", "无法读取视频文件，请检查文件权限后重试。") from error
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise VideoValidationError("unsupported_container", "仅支持MP4视频，请上传有效的MP4文件。")

        import cv2

        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise VideoValidationError("decode_failed", "视频无法解码，请确认文件完整且编码受支持。")
            fps_value = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count_value = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, first = capture.read()
            if not ok or first is None or not hasattr(first, "shape") or len(first.shape) < 2:
                raise VideoValidationError("decode_failed", "视频无法解码，请确认文件完整且编码受支持。")
            if (
                not math.isfinite(fps_value)
                or fps_value <= 0
                or not math.isfinite(frame_count_value)
                or frame_count_value < 1
            ):
                raise VideoValidationError("invalid_metadata", "无法读取视频信息，请确认文件完整且编码受支持。")
            height, width = int(first.shape[0]), int(first.shape[1])
            frame_count = int(round(frame_count_value))
            duration_ms = int(round(frame_count * 1000.0 / fps_value))
            metadata = VideoMetadata(
                duration_ms=duration_ms,
                fps=fps_value,
                frame_count=frame_count,
                width=width,
                height=height,
                container="mp4",
            )
            validate_metadata(metadata)
            return metadata
        finally:
            capture.release()

    def iter_sampled(
        self,
        sample_fps: float,
        *,
        cancel: object = None,
    ) -> Iterator[SampledFrame]:
        import cv2

        requested_fps = validate_sample_fps(sample_fps)
        metadata = self.metadata
        video_fps = metadata.fps
        half_frame_ms = 500.0 / video_fps
        next_target_ms = 0.0
        frame_index = 0
        last_raw_ms = -1.0
        fallback_to_index = False

        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise VideoValidationError("decode_failed", "视频无法解码，请确认文件完整且编码受支持。")
            while True:
                raise_if_cancelled(cancel)
                if not capture.grab():
                    break
                current_index = frame_index
                frame_index += 1
                raw_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if not fallback_to_index:
                    if not math.isfinite(raw_ms) or raw_ms < 0:
                        fallback_to_index = True
                        timestamp = current_index * 1000.0 / video_fps
                    elif last_raw_ms >= 0 and raw_ms + 1.0 < last_raw_ms:
                        fallback_to_index = True
                        timestamp = current_index * 1000.0 / video_fps
                    else:
                        timestamp = raw_ms
                        last_raw_ms = raw_ms
                else:
                    timestamp = current_index * 1000.0 / video_fps

                if timestamp + half_frame_ms + 1e-6 >= next_target_ms:
                    raise_if_cancelled(cancel)
                    ok, frame = capture.retrieve()
                    if not ok or frame is None:
                        raise VideoValidationError("decode_failed", "视频解码失败，请确认文件完整且编码受支持。")
                    yield SampledFrame(
                        source_index=current_index,
                        timestamp_ms=max(0, int(round(timestamp))),
                        frame=frame,
                    )
                    target_index = math.floor(
                        (timestamp + half_frame_ms + 1e-6) * requested_fps / 1000.0
                    ) + 1
                    next_target_ms = target_index * 1000.0 / requested_fps
            if frame_index == 0:
                raise VideoValidationError("decode_failed", "视频解码失败，未读取到任何画面。")
        finally:
            capture.release()


class MemoryFrameSource:
    """Deterministic in-memory frame source for tests and offline evaluation.

    ``frames`` contains ``(timestamp_ms, bgr_frame)`` pairs in presentation
    order. The same timestamp-based sampling rule as the OpenCV source is
    applied, so callers can control frame timing without a codec.
    """

    def __init__(self, metadata: VideoMetadata, frames: Sequence[tuple[int, Any]]) -> None:
        validate_metadata(metadata)
        self.metadata = metadata
        self._frames = [(int(timestamp), frame) for timestamp, frame in frames]
        self.closed = False

    def __enter__(self) -> "MemoryFrameSource":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def iter_sampled(
        self,
        sample_fps: float,
        *,
        cancel: object = None,
    ) -> Iterator[SampledFrame]:
        requested_fps = validate_sample_fps(sample_fps)
        half_frame_ms = 500.0 / self.metadata.fps if self.metadata.fps > 0 else 0.0
        next_target_ms = 0.0
        for index, (timestamp_ms, frame) in enumerate(self._frames):
            raise_if_cancelled(cancel)
            timestamp = float(timestamp_ms)
            if timestamp + half_frame_ms + 1e-6 >= next_target_ms:
                yield SampledFrame(
                    source_index=index,
                    timestamp_ms=max(0, int(round(timestamp))),
                    frame=frame,
                )
                target_index = math.floor(
                    (timestamp + half_frame_ms + 1e-6) * requested_fps / 1000.0
                ) + 1
                next_target_ms = target_index * 1000.0 / requested_fps
