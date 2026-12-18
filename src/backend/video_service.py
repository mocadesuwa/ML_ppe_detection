"""Video analysis service shared by the persistent stdio worker.

The worker builds the shared release pipeline once through
``create_inference_pipeline()`` and passes it to both the image application
and this video application, so consecutive video tasks reuse the already
loaded model instead of creating a new pipeline branch.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from src.video import (
    DEFAULT_METHOD,
    DEFAULT_SAMPLE_FPS,
    OpenCVFrameSource,
    VideoValidationError,
    analyze_video,
)

DEFAULT_VIDEO_SAMPLE_FPS = DEFAULT_SAMPLE_FPS
DEFAULT_VIDEO_METHOD = DEFAULT_METHOD


class SerializedPipeline:
    """Serialize access to one shared pipeline across image/video threads."""

    def __init__(self, pipeline: object) -> None:
        if pipeline is None:
            raise ValueError("推理管线不能为空。")
        self._pipeline = pipeline
        self._lock = threading.Lock()

    def predict(self, content: bytes, **kwargs: Any) -> Any:
        with self._lock:
            return self._pipeline.predict(content, **kwargs)  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipeline, name)


class VideoApplication:
    """Validate uploaded temporary MP4 files and run shared-engine analysis."""

    def __init__(self, pipeline: object) -> None:
        if pipeline is None:
            raise ValueError("视频分析缺少共享推理管线。")
        self.pipeline = pipeline

    def probe_video(self, path: str) -> dict[str, Any]:
        """Validate container/duration/resolution and return metadata."""
        source = OpenCVFrameSource(path)
        try:
            metadata = source.metadata
        finally:
            source.close()
        return {
            "duration_ms": metadata.duration_ms,
            "duration_s": round(metadata.duration_ms / 1000.0, 3),
            "fps": round(float(metadata.fps), 3),
            "frame_count": metadata.frame_count,
            "width": metadata.width,
            "height": metadata.height,
            "container": metadata.container,
        }

    def analyze_video(
        self,
        path: str,
        *,
        sample_fps: float = DEFAULT_VIDEO_SAMPLE_FPS,
        method: str = DEFAULT_VIDEO_METHOD,
        cancel: object = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run streaming analysis with the injected shared pipeline."""
        return analyze_video(
            path,
            pipeline=self.pipeline,
            sample_fps=sample_fps,
            method=method,
            cancel=cancel,
            progress=progress,
        )


def video_validation_status(error: VideoValidationError) -> int:
    """Map an engine validation code to an HTTP-style status for errors."""
    if error.code == "unsupported_container":
        return 415
    return 422


__all__ = [
    "DEFAULT_VIDEO_METHOD",
    "DEFAULT_VIDEO_SAMPLE_FPS",
    "SerializedPipeline",
    "VideoApplication",
    "video_validation_status",
]
