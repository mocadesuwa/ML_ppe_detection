"""Local single-person short video analysis engine (M5)."""
from src.video.aggregation import (
    aggregate_frames,
    compare_aggregation_methods,
    compact_aggregation,
)
from src.video.config import (
    DEFAULT_METHOD,
    DEFAULT_SAMPLE_FPS,
    METHODS,
    OVERALL_STATUSES,
    OVERALL_STATUS_CN,
    STATUS_CN,
    SUPPORTED_SAMPLE_FPS,
    AggregationConfig,
    SampledFrame,
    VideoCancelledError,
    VideoMetadata,
    VideoValidationError,
)
from src.video.engine import (
    VideoAnalysisTask,
    analyze_video,
    peak_memory_mb,
    resolve_pipeline,
)
from src.video.frame_source import MemoryFrameSource, OpenCVFrameSource

__all__ = [
    "AggregationConfig",
    "DEFAULT_METHOD",
    "DEFAULT_SAMPLE_FPS",
    "METHODS",
    "MemoryFrameSource",
    "OVERALL_STATUSES",
    "OVERALL_STATUS_CN",
    "OpenCVFrameSource",
    "STATUS_CN",
    "SUPPORTED_SAMPLE_FPS",
    "SampledFrame",
    "VideoAnalysisTask",
    "VideoCancelledError",
    "VideoMetadata",
    "VideoValidationError",
    "aggregate_frames",
    "analyze_video",
    "compact_aggregation",
    "compare_aggregation_methods",
    "peak_memory_mb",
    "resolve_pipeline",
]
