"""Tests for the local single-person short video analysis engine (M5)."""
from __future__ import annotations

import copy
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING
from src.video import (
    DEFAULT_METHOD,
    METHODS,
    OVERALL_STATUSES,
    OVERALL_STATUS_CN,
    STATUS_CN,
    SUPPORTED_SAMPLE_FPS,
    AggregationConfig,
    MemoryFrameSource,
    SampledFrame,
    VideoAnalysisTask,
    VideoCancelledError,
    VideoMetadata,
    VideoValidationError,
    aggregate_frames,
    analyze_video,
    compare_aggregation_methods,
)
from src.video.config import OVERALL_REASON_CN, validate_metadata


def write_mp4(path: Path, *, fps: float = 20.0, frame_count: int = 100, size: tuple[int, int] = (64, 48)) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size,
    )
    if not writer.isOpened():
        raise RuntimeError("本机 OpenCV 无法打开 MP4 测试视频写入器。")
    try:
        width, height = size
        for index in range(frame_count):
            frame = np.full(
                (height, width, 3),
                (
                    96 + (index * 7) % 96,
                    96 + (index * 13) % 96,
                    96 + (index * 3) % 96,
                ),
                np.uint8,
            )
            frame[2:6, 2:6] = (255, 255, 255)
            writer.write(frame)
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("MP4 测试视频写入失败。")
    return path


def make_verdict(
    label: str,
    reason: str,
    *,
    confidence: float = 0.9,
    face_box: tuple[int, int, int, int] | None = (4, 4, 12, 12),
    include_probabilities: bool = True,
) -> dict:
    result: dict = {
        "label": label,
        "reason": reason,
        "face_box": face_box,
        "elapsed_ms": 1.25,
        "device": "cpu",
    }
    if include_probabilities and label in (WEARING, NOT_WEARING):
        other = NOT_WEARING if label == WEARING else WEARING
        result["probabilities"] = {label: confidence, other: round(1.0 - confidence, 4)}
    return result


class ScriptedPipeline:
    """Deterministic fake pipeline that also checks JPEG bytes are decodable."""

    def __init__(self, verdicts: list | dict | tuple) -> None:
        if isinstance(verdicts, Mapping):
            self.verdicts = [dict(verdicts)]
        else:
            self.verdicts = list(verdicts)
        self.calls: list[dict] = []

    def predict(self, content: bytes, *, include_face_box: bool = False) -> dict:
        index = len(self.calls)
        decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        self.calls.append(
            {
                "include_face_box": include_face_box,
                "size": len(content),
                "is_jpeg": content[:2] == b"\xff\xd8",
                "is_png": content[:8] == b"\x89PNG\r\n\x1a\n",
                "decoded_shape": None if decoded is None else tuple(int(v) for v in decoded.shape),
            }
        )
        if not self.verdicts:
            return make_verdict(WEARING, "scripted_default")
        spec = self.verdicts[min(index, len(self.verdicts) - 1)]
        if isinstance(spec, BaseException):
            raise spec
        if callable(spec):
            spec = spec(index)
        return copy.deepcopy(dict(spec))


class TrackingFrameSource:
    """Controllable source used to assert cancel/exception cleanup."""

    def __init__(self, metadata: VideoMetadata, frames: list[tuple[int, np.ndarray]]) -> None:
        self.metadata = metadata
        self._frames = frames
        self.closed = False
        self.iterator_closed = False
        self.yielded = 0

    def iter_sampled(self, sample_fps: float, *, cancel: object = None):
        try:
            for index, (timestamp_ms, frame) in enumerate(self._frames):
                self.yielded += 1
                yield SampledFrame(index, timestamp_ms, frame)
        finally:
            self.iterator_closed = True

    def close(self) -> None:
        self.closed = True


class VideoEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory(prefix="m5-video-")
        cls.addClassCleanup(cls._temp.cleanup)
        cls.root = Path(cls._temp.name)
        cls.video_5s = write_mp4(cls.root / "sample_5s.mp4", fps=20.0, frame_count=100)
        cls.video_short = write_mp4(cls.root / "sample_short.mp4", fps=20.0, frame_count=20)
        cls.tiny_frame = np.full((16, 16, 3), 64, np.uint8)

    def assert_timeline(self, result: Mapping, duration_ms: int | None = None) -> None:
        expected_duration = result["total_duration_ms"] if duration_ms is None else duration_ms
        self.assertEqual(result["total_duration_ms"], expected_duration)
        segments = result["segments"]
        self.assertTrue(segments)
        self.assertEqual(segments[0]["start_ms"], 0)
        self.assertEqual(segments[-1]["end_ms"], expected_duration)
        previous_end = 0
        sums = {"wearing": 0, "not_wearing": 0, "unable": 0}
        for segment in segments:
            self.assertEqual(segment["start_ms"], previous_end)
            self.assertLess(segment["start_ms"], segment["end_ms"])
            self.assertEqual(segment["duration_ms"], segment["end_ms"] - segment["start_ms"])
            self.assertEqual(segment["start_s"], round(segment["start_ms"] / 1000.0, 3))
            self.assertEqual(segment["end_s"], round(segment["end_ms"] / 1000.0, 3))
            self.assertEqual(segment["duration_s"], round(segment["duration_ms"] / 1000.0, 3))
            self.assertIn(segment["status"], ("wearing", "not_wearing", "unable"))
            self.assertEqual(segment["status_cn"], STATUS_CN[segment["status"]])
            self.assertTrue(segment["reason"])
            self.assertTrue(segment["reason_cn"])
            self.assertIn(segment["reason"], segment["reasons"])
            if "evidence_frames" in segment:
                self.assertIsInstance(segment["evidence_frames"], list)
            sums[segment["status"]] += segment["duration_ms"]
            previous_end = segment["end_ms"]
        self.assertEqual(previous_end, expected_duration)
        self.assertEqual(sum(sums.values()), expected_duration)
        self.assertEqual(result["durations_ms"], sums)
        durations_s = {key: round(value / 1000.0, 3) for key, value in sums.items()}
        self.assertEqual(result["durations_s"], durations_s)
        valid_ms = sums["wearing"] + sums["not_wearing"]
        self.assertEqual(result["valid_coverage"], round(valid_ms / expected_duration, 4))
        if valid_ms == 0:
            self.assertIsNone(result["valid_wearing_rate"])
        else:
            self.assertEqual(result["valid_wearing_rate"], round(sums["wearing"] / valid_ms, 4))
        overall = result["overall"]
        self.assertIn(overall["status"], OVERALL_STATUSES)
        self.assertEqual(overall["status_cn"], OVERALL_STATUS_CN[overall["status"]])
        self.assertIn(overall["reason"], OVERALL_REASON_CN)
        self.assertEqual(overall["reason_cn"], OVERALL_REASON_CN[overall["reason"]])
        expected_longest = max(
            (segment["duration_ms"] for segment in segments if segment["status"] == "unable"),
            default=0,
        )
        self.assertEqual(result["longest_unable_ms"], expected_longest)

    def memory_analysis(
        self,
        statuses: list[str],
        *,
        reasons: list[str] | None = None,
        method: str = DEFAULT_METHOD,
        duration_ms: int | None = None,
        frame_interval_ms: int = 200,
        fps: float = 5.0,
        sample_fps: float = 5.0,
        config: AggregationConfig | None = None,
        compare_methods: bool = False,
        progress=None,
    ):
        count = len(statuses)
        total_ms = duration_ms if duration_ms is not None else count * frame_interval_ms
        metadata = VideoMetadata(
            duration_ms=total_ms,
            fps=fps,
            frame_count=count,
            width=16,
            height=16,
            container="mp4",
        )
        frames = [(index * frame_interval_ms, self.tiny_frame) for index in range(count)]
        source = MemoryFrameSource(metadata, frames)
        verdicts = []
        for index, status in enumerate(statuses):
            reason = reasons[index] if reasons is not None else None
            if status == "wearing":
                verdicts.append(make_verdict(WEARING, reason or "yolo_classified", confidence=0.9))
            elif status == "not_wearing":
                verdicts.append(make_verdict(NOT_WEARING, reason or "yolo_classified", confidence=0.85))
            else:
                verdicts.append(make_verdict(UNKNOWN, reason or "no_reliable_face", include_probabilities=False))
        pipeline = ScriptedPipeline(verdicts)
        result = analyze_video(
            source=source,
            pipeline=pipeline,
            sample_fps=sample_fps,
            method=method,
            config=config,
            compare_methods=compare_methods,
            progress=progress,
        )
        return result, source, pipeline

    @staticmethod
    def aggregate(statuses: list[str], *, method: str = DEFAULT_METHOD,
                  config: AggregationConfig | None = None, interval_ms: int = 200,
                  duration_ms: int | None = None, confidences: list[float] | None = None) -> dict:
        count = len(statuses)
        total_ms = duration_ms if duration_ms is not None else count * interval_ms
        frames = []
        for index, status in enumerate(statuses):
            confidence = None
            if confidences is not None and status in ("wearing", "not_wearing"):
                confidence = confidences[index]
            elif status in ("wearing", "not_wearing"):
                confidence = 0.9
            frames.append(
                {
                    "timestamp_ms": index * interval_ms,
                    "status": status,
                    "reason": "scripted" if status != "unable" else "no_reliable_face",
                    "confidence": confidence,
                }
            )
        return aggregate_frames(frames, total_ms, method=method, config=config)

    def test_real_mp4_sampling_2_5_10_fps_and_codec_path(self) -> None:
        expected_counts = {2.0: 10, 5.0: 25, 10.0: 50}
        for sample_fps in SUPPORTED_SAMPLE_FPS:
            with self.subTest(sample_fps=sample_fps):
                pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified", confidence=0.91))
                result = analyze_video(self.video_5s, pipeline=pipeline, sample_fps=sample_fps)
                expected_count = expected_counts[sample_fps]
                expected_timestamps = [int(round(index * 1000.0 / sample_fps)) for index in range(expected_count)]
                actual_timestamps = [frame["timestamp_ms"] for frame in result["frames"]]
                self.assertEqual(actual_timestamps, expected_timestamps)
                self.assertEqual(len(result["frames"]), expected_count)
                self.assertEqual(result["video"]["duration_ms"], 5000)
                self.assertEqual(result["video"]["frame_count"], 100)
                self.assertEqual(result["video"]["fps"], 20.0)
                self.assertEqual(result["video"]["width"], 64)
                self.assertEqual(result["video"]["height"], 48)
                self.assertEqual(result["video"]["sample_fps"], sample_fps)
                self.assertEqual(result["sample_fps"], sample_fps)
                self.assertEqual(result["aggregation"]["method"], DEFAULT_METHOD)
                self.assertEqual(result["aggregation"]["config"], AggregationConfig().as_dict())
                self.assertEqual(result["overall"]["status"], "wearing_throughout")
                self.assertEqual(result["valid_coverage"], 1.0)
                self.assertEqual(result["valid_wearing_rate"], 1.0)
                self.assertEqual(len(pipeline.calls), expected_count)
                self.assertTrue(all(call["include_face_box"] for call in pipeline.calls))
                self.assertTrue(all(call["is_jpeg"] for call in pipeline.calls))
                self.assertTrue(all(call["decoded_shape"] == (48, 64, 3) for call in pipeline.calls))
                for frame in result["frames"]:
                    self.assertEqual(frame["status"], "wearing")
                    self.assertEqual(frame["label"], WEARING)
                    self.assertEqual(frame["reason"], "yolo_classified")
                    self.assertEqual(frame["face_box"], [4, 4, 12, 12])
                    self.assertEqual(frame["width"], 64)
                    self.assertEqual(frame["height"], 48)
                    self.assertAlmostEqual(frame["confidence"], 0.91, places=6)
                    self.assertEqual(frame["timestamp_s"], round(frame["timestamp_ms"] / 1000.0, 3))
                    self.assertIsInstance(frame["elapsed_ms"], (int, float))
                    self.assertIsInstance(frame["encoded_bytes"], int)
                    self.assertIn("probabilities", frame)
                self.assertIn("processing_elapsed_ms", result["resources"])
                self.assertIn("peak_memory_mb", result["resources"])
                self.assertEqual(result["resources"]["requested_device"], "cpu")
                self.assertIsNone(result["resources"]["pipeline_device"])
                self.assertEqual(result["resources"]["frame_device_counts"], {"cpu": expected_count})
                self.assertEqual(
                    result["resources"]["fallback"],
                    {
                        "attempted_frames": 0,
                        "adopted_frames": 0,
                        "skipped_near_blank_frames": 0,
                        "skipped_dark_frames": 0,
                    },
                )
                self.assertEqual(result["suppressed_raw_valid_frames"], 0)
                self.assertEqual(
                    result["suppressed_raw_valid_by_status"],
                    {"wearing": 0, "not_wearing": 0},
                )
                self.assert_timeline(result, 5000)

    def test_overall_four_statuses_and_timeline_invariants(self) -> None:
        # 1) wearing throughout
        result, source, _ = self.memory_analysis(["wearing"] * 25)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assertEqual(result["overall"]["reason"], "all_valid_intervals_wearing")
        self.assertEqual(result["durations_ms"], {"wearing": 5000, "not_wearing": 0, "unable": 0})
        self.assertEqual(result["valid_coverage"], 1.0)
        self.assertEqual(result["valid_wearing_rate"], 1.0)
        self.assertTrue(source.closed)
        self.assert_timeline(result)

        # 2) not wearing throughout
        result, _, _ = self.memory_analysis(["not_wearing"] * 25)
        self.assertEqual(result["overall"]["status"], "not_wearing_throughout")
        self.assertEqual(result["overall"]["reason"], "all_valid_intervals_not_wearing")
        self.assertEqual(result["durations_ms"], {"wearing": 0, "not_wearing": 5000, "unable": 0})
        self.assertEqual(result["valid_wearing_rate"], 0.0)
        self.assert_timeline(result)

        # 3) mixed: mostly wearing with a clear not-wearing tail
        result, _, _ = self.memory_analysis(["wearing"] * 20 + ["not_wearing"] * 5)
        self.assertEqual(result["overall"]["status"], "not_wearing_segment")
        self.assertEqual(result["overall"]["reason"], "not_wearing_segment_detected")
        self.assertEqual(result["durations_ms"], {"wearing": 4000, "not_wearing": 1000, "unable": 0})
        self.assertEqual(result["valid_wearing_rate"], 0.8)
        self.assert_timeline(result)

        # 4) long no-face coverage -> unable, never counted as not wearing
        result, _, _ = self.memory_analysis(["unable"] * 20 + ["wearing"] * 5)
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["overall"]["reason"], "insufficient_valid_coverage")
        self.assertEqual(result["durations_ms"], {"wearing": 1000, "not_wearing": 0, "unable": 4000})
        self.assertEqual(result["valid_coverage"], 0.2)
        self.assertEqual(result["frames"][0]["reason"], "no_reliable_face")
        self.assertEqual(result["frames"][0]["status"], "unable")
        self.assertIsNone(result["frames"][0]["confidence"])
        self.assert_timeline(result)

    def test_long_unable_segment_forces_unable_despite_high_coverage(self) -> None:
        statuses = ["wearing"] * 20 + ["unable"] * 15 + ["wearing"] * 15
        result, _, _ = self.memory_analysis(statuses, duration_ms=10000, frame_interval_ms=200)
        self.assertEqual(result["valid_coverage"], 0.7)
        self.assertEqual(result["longest_unable_ms"], 3000)
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["overall"]["reason"], "long_unable_segment")
        unable_segments = [segment for segment in result["segments"] if segment["status"] == "unable"]
        self.assertEqual(len(unable_segments), 1)
        self.assertEqual(
            (unable_segments[0]["start_ms"], unable_segments[0]["end_ms"], unable_segments[0]["duration_ms"]),
            (4000, 7000, 3000),
        )
        self.assert_timeline(result, 10000)

    def test_short_occlusion_is_bridged_but_long_occlusion_is_not(self) -> None:
        # Short 0.4 s occlusion (unknown at 1000/1200 ms, next valid at 1400 ms).
        statuses = ["wearing"] * 25
        for index in (5, 6):
            statuses[index] = "unable"
        result, _, _ = self.memory_analysis(statuses)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assertEqual(result["durations_ms"], {"wearing": 5000, "not_wearing": 0, "unable": 0})
        self.assertEqual(len(result["segments"]), 1)
        self.assertIn("hysteresis_bridged_occlusion", result["segments"][0]["reasons"])
        self.assertTrue(all(frame["status"] == "unable" for frame in result["frames"][5:7]))
        self.assert_timeline(result)

        # Long 0.8 s occlusion exceeds the 0.5 s bridge threshold.
        statuses = ["wearing"] * 25
        for index in (5, 6, 7, 8):
            statuses[index] = "unable"
        result, _, _ = self.memory_analysis(statuses)
        self.assertEqual(result["durations_ms"]["unable"], 800)
        unable_segments = [segment for segment in result["segments"] if segment["status"] == "unable"]
        self.assertEqual(len(unable_segments), 1)
        self.assertEqual((unable_segments[0]["start_ms"], unable_segments[0]["end_ms"]), (1000, 1800))
        self.assert_timeline(result)

        # A bridgeable gap immediately before a clear not-wearing run must not hide it.
        statuses = ["wearing"] * 5 + ["unable", "unable"] + ["not_wearing"] * 6 + ["wearing"] * 12
        result, _, _ = self.memory_analysis(statuses)
        self.assertEqual(result["overall"]["status"], "not_wearing_segment")
        not_segments = [segment for segment in result["segments"] if segment["status"] == "not_wearing"]
        self.assertEqual(len(not_segments), 1)
        self.assertEqual(not_segments[0]["start_ms"], 1400)
        self.assertGreaterEqual(not_segments[0]["duration_ms"], 1000)
        self.assert_timeline(result)

    def test_clear_not_wearing_segment_is_not_masked_by_majority_vote(self) -> None:
        statuses = ["wearing"] * 8 + ["not_wearing"] * 4 + ["wearing"] * 13
        confidences = [0.99] * 8 + [0.55] * 4 + [0.99] * 13
        # Hysteresis default: wearing is 84% of time yet the clear run survives.
        default = self.aggregate(statuses, confidences=confidences)
        self.assertEqual(default["overall"]["status"], "not_wearing_segment")
        self.assertEqual(default["durations_ms"]["not_wearing"], 800)
        self.assertGreater(default["durations_ms"]["wearing"], default["durations_ms"]["not_wearing"])
        self.assert_timeline(default, 5000)

        frames = []
        for index, status in enumerate(statuses):
            frames.append(
                {
                    "timestamp_ms": index * 200,
                    "status": status,
                    "reason": "scripted",
                    "confidence": confidences[index],
                }
            )
        comparison = compare_aggregation_methods(frames, 5000)
        self.assertEqual(set(comparison), set(METHODS))
        for method in METHODS:
            with self.subTest(method=method):
                summary = comparison[method]
                self.assertEqual(summary["overall"]["status"], "not_wearing_segment")
                self.assertEqual(summary["durations_ms"]["not_wearing"], 800)
                self.assertTrue(any(segment["status"] == "not_wearing" for segment in summary["segments"]))
                self.assert_timeline(summary, 5000)
        self.assertIn(
            "explicit_not_wearing_preserved",
            comparison["voting"]["segments"][1]["reasons"],
        )
        self.assertIn(
            "explicit_not_wearing_preserved",
            comparison["confidence_weighted"]["segments"][1]["reasons"],
        )

        # Contrast: a 2-frame blip (<3) is suppressed by conservative hysteresis.
        blip = self.aggregate(["wearing"] * 10 + ["not_wearing"] * 2 + ["wearing"] * 13)
        self.assertEqual(blip["overall"]["status"], "wearing_throughout")
        self.assertEqual(blip["durations_ms"]["not_wearing"], 0)
        self.assert_timeline(blip, 5000)

        # Direct voting window without the explicit guard would erase the run,
        # proving the guard is what protects explicit not-wearing segments.
        voting = self.aggregate(statuses, method="voting", confidences=confidences)
        self.assertEqual(voting["overall"]["status"], "not_wearing_segment")
        weighted = self.aggregate(statuses, method="confidence_weighted", confidences=confidences)
        self.assertEqual(weighted["overall"]["status"], "not_wearing_segment")

    def test_consecutive_confirmation_requires_three_valid_frames(self) -> None:
        statuses = ["wearing"] * 3 + ["not_wearing"] * 3 + ["wearing"] * 4
        result = self.aggregate(statuses, method="consecutive_confirmation")
        self.assert_timeline(result, 2000)
        segments = [
            (segment["start_ms"], segment["end_ms"], segment["status"], segment["reason"])
            for segment in result["segments"]
        ]
        self.assertEqual(
            segments,
            [
                (0, 400, "unable", "awaiting_confirmation"),
                (400, 1000, "wearing", "consecutive_confirmed"),
                (1000, 1600, "not_wearing", "consecutive_confirmed"),
                (1600, 2000, "wearing", "consecutive_confirmed"),
            ],
        )
        self.assertEqual(result["durations_ms"], {"wearing": 1000, "not_wearing": 600, "unable": 400})

        # Two opposite frames hold the confirmed state; the third switches.
        hold = self.aggregate(["wearing"] * 5 + ["not_wearing"] * 2, method="consecutive_confirmation")
        self.assertEqual(hold["durations_ms"]["not_wearing"], 0)
        self.assertEqual(hold["overall"]["status"], "wearing_throughout")

        # Unknown frames reset consecutive confirmation in this baseline.
        unknown_reset = self.aggregate(
            ["unable", "wearing", "wearing", "unable", "wearing", "wearing"],
            method="consecutive_confirmation",
        )
        self.assertEqual(unknown_reset["durations_ms"]["wearing"], 0)
        self.assertEqual(unknown_reset["durations_ms"]["unable"], 1200)

    def test_hysteresis_window_bridging_and_retroactive_confirmation(self) -> None:
        # Three initial valid frames confirm retroactively from t=0.
        startup = self.aggregate(["wearing"] * 4)
        self.assert_timeline(startup, 800)
        self.assertEqual(startup["durations_ms"], {"wearing": 800, "not_wearing": 0, "unable": 0})
        self.assertEqual(startup["segments"][0]["reason"], "hysteresis_confirmed")

        # The 1 s window rejects three frames spread over more than 1 s.
        narrow = self.aggregate(
            ["wearing"] * 4,
            config=AggregationConfig(window_ms=300, min_consecutive=3),
        )
        self.assert_timeline(narrow, 800)
        self.assertEqual(narrow["durations_ms"]["wearing"], 0)
        self.assertEqual(narrow["overall"]["status"], "unable_to_determine")

        # At 2 FPS three frames span exactly 1.0 s and are accepted inclusively.
        two_fps = self.aggregate(["wearing"] * 4, interval_ms=500, duration_ms=2000)
        self.assert_timeline(two_fps, 2000)
        self.assertEqual(two_fps["durations_ms"], {"wearing": 2000, "not_wearing": 0, "unable": 0})

        # 2-frame not-wearing noise is held as wearing; 3 frames switch.
        noisy = self.aggregate(["wearing"] * 5 + ["not_wearing"] * 2 + ["wearing"] * 5)
        self.assertEqual(noisy["overall"]["status"], "wearing_throughout")
        self.assertEqual(noisy["durations_ms"]["not_wearing"], 0)
        self.assert_timeline(noisy, 2400)
        switched = self.aggregate(["wearing"] * 5 + ["not_wearing"] * 3 + ["wearing"] * 5)
        self.assertEqual(switched["overall"]["status"], "not_wearing_segment")
        self.assertEqual(switched["durations_ms"]["not_wearing"], 600)
        not_segment = next(segment for segment in switched["segments"] if segment["status"] == "not_wearing")
        self.assertEqual(not_segment["start_ms"], 1000)
        self.assertEqual(not_segment["reason"], "hysteresis_confirmed")
        self.assert_timeline(switched, 2600)

    def test_hysteresis_absorbs_short_leading_blip_but_preserves_clear_run(self) -> None:
        # Clip20-style startup: 2-frame opposite blip (< min_consecutive) before
        # the first clear run is absorbed inside the bounded confirmation window.
        blip = self.aggregate(
            ["wearing", "not_wearing", "not_wearing", "wearing", "wearing", "wearing"]
        )
        self.assertEqual(blip["overall"]["status"], "wearing_throughout")
        self.assertEqual(blip["durations_ms"], {"wearing": 1200, "not_wearing": 0, "unable": 0})
        self.assertEqual(blip["segments"][0]["reason"], "hysteresis_confirmed")
        self.assert_timeline(blip, 1200)

        # A clear 3-frame not-wearing run is confirmed first and never overwritten.
        clear = self.aggregate(
            ["not_wearing", "not_wearing", "not_wearing", "wearing", "wearing", "wearing"]
        )
        self.assertEqual(clear["overall"]["status"], "not_wearing_segment")
        self.assertEqual(clear["durations_ms"], {"wearing": 600, "not_wearing": 600, "unable": 0})
        self.assert_timeline(clear, 1200)

        # A clear 3-frame opposite run is confirmed first; only the leading
        # single-frame opposite noise inside the window is absorbed into it.
        long_blip = self.aggregate(
            ["wearing", "not_wearing", "not_wearing", "not_wearing", "wearing", "wearing", "wearing"]
        )
        self.assertEqual(long_blip["durations_ms"]["not_wearing"], 800)
        self.assertEqual(long_blip["durations_ms"]["wearing"], 600)
        self.assertEqual(long_blip["overall"]["status"], "not_wearing_segment")
        self.assert_timeline(long_blip, 1400)

    def test_quality_fallback_and_implausible_face_box_gate(self) -> None:
        # Textured (non-blank) frame so the no-face deblocking fallback is eligible.
        yy, xx = np.indices((48, 64))
        textured = np.stack(
            [
                ((xx * 7 + yy * 3) % 256).astype(np.uint8),
                ((xx * 5 + yy * 11) % 256).astype(np.uint8),
                ((xx * 13 + yy * 2) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=64, height=48)
        frames = [(index * 200, textured.copy()) for index in range(25)]

        # Base path returns no_reliable_face; the lossless deblocking fallback recovers wearing.
        verdicts = []
        for _ in range(25):
            verdicts.append(make_verdict(UNKNOWN, "no_reliable_face", include_probabilities=False))
            verdicts.append(make_verdict(WEARING, "yolo_classified", confidence=0.95, face_box=(4, 4, 20, 20)))
        pipeline = ScriptedPipeline(verdicts)
        result = analyze_video(source=MemoryFrameSource(metadata, frames), pipeline=pipeline, sample_fps=5.0)
        self.assertEqual(len(pipeline.calls), 50)
        self.assertTrue(all(call["is_jpeg"] for call in pipeline.calls[0::2]))
        self.assertTrue(all(call["is_png"] for call in pipeline.calls[1::2]))
        self.assertTrue(all(call["decoded_shape"] == (48, 64, 3) for call in pipeline.calls))
        self.assertTrue(all(frame["status"] == "wearing" for frame in result["frames"]))
        self.assertTrue(all(frame["preprocessing"] == "gaussian_blur_fallback" for frame in result["frames"]))
        self.assertTrue(all(frame["quality_fallback_attempted"] for frame in result["frames"]))
        self.assertTrue(all(frame["quality_fallback_skipped_reason"] is None for frame in result["frames"]))
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assertEqual(
            result["resources"]["fallback"],
            {
                "attempted_frames": 25,
                "adopted_frames": 25,
                "skipped_near_blank_frames": 0,
                "skipped_dark_frames": 0,
            },
        )
        self.assert_timeline(result, 5000)

        # Blank frames skip the fallback entirely.
        blank_frames = [(index * 200, np.zeros((48, 64, 3), np.uint8)) for index in range(25)]
        blank_pipeline = ScriptedPipeline(make_verdict(UNKNOWN, "no_reliable_face", include_probabilities=False))
        blank_result = analyze_video(
            source=MemoryFrameSource(metadata, blank_frames), pipeline=blank_pipeline, sample_fps=5.0
        )
        self.assertEqual(len(blank_pipeline.calls), 25)
        self.assertTrue(all(not frame["quality_fallback_attempted"] for frame in blank_result["frames"]))
        self.assertTrue(
            all(frame["quality_fallback_skipped_reason"] == "near_blank" for frame in blank_result["frames"])
        )
        self.assertEqual(blank_result["overall"]["status"], "unable_to_determine")
        self.assertEqual(
            blank_result["resources"]["fallback"],
            {
                "attempted_frames": 0,
                "adopted_frames": 0,
                "skipped_near_blank_frames": 25,
                "skipped_dark_frames": 0,
            },
        )
        self.assert_timeline(blank_result, 5000)

        # A near-full-frame face box on a valid verdict must never become not_wearing.
        full_box_pipeline = ScriptedPipeline(
            make_verdict(NOT_WEARING, "yolo_classified", confidence=0.99, face_box=(0, 0, 64, 48))
        )
        gated = analyze_video(
            source=MemoryFrameSource(metadata, frames), pipeline=full_box_pipeline, sample_fps=5.0
        )
        self.assertEqual(len(full_box_pipeline.calls), 25)
        self.assertTrue(all(frame["status"] == "unable" for frame in gated["frames"]))
        self.assertTrue(all(frame["reason"] == "no_reliable_face" for frame in gated["frames"]))
        self.assertTrue(all(frame["label"] == UNKNOWN for frame in gated["frames"]))
        self.assertTrue(all(frame["face_box"] is None for frame in gated["frames"]))
        self.assertTrue(all(frame["confidence"] is None for frame in gated["frames"]))
        self.assertEqual(gated["durations_ms"], {"wearing": 0, "not_wearing": 0, "unable": 5000})
        self.assertEqual(gated["overall"]["status"], "unable_to_determine")
        self.assert_timeline(gated, 5000)

        # If the fallback still yields a near-full-frame verdict, keep the base unable result.
        rejected_verdicts = []
        for _ in range(25):
            rejected_verdicts.append(make_verdict(UNKNOWN, "no_reliable_face", include_probabilities=False))
            rejected_verdicts.append(
                make_verdict(NOT_WEARING, "yolo_classified", confidence=0.99, face_box=(0, 0, 64, 48))
            )
        rejected_fallback = ScriptedPipeline(rejected_verdicts)
        result = analyze_video(
            source=MemoryFrameSource(metadata, frames),
            pipeline=rejected_fallback,
            sample_fps=5.0,
        )
        self.assertEqual(len(rejected_fallback.calls), 50)
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["durations_ms"]["not_wearing"], 0)
        self.assert_timeline(result, 5000)

    def test_fallback_dark_guard_skips_silhouette_but_keeps_recoverable_frames(self) -> None:
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=64, height=48)
        yy, xx = np.indices((48, 64))

        def gray_bgr(gray: np.ndarray) -> np.ndarray:
            return np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)

        def luma_stats(frame: np.ndarray) -> tuple[float, float]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean, _ = cv2.meanStdDev(gray)
            return float(mean[0][0]), float(np.percentile(gray, 95))

        # Near-silhouette frames: below mean and P95 thresholds (clip25-like).
        silhouette = gray_bgr((xx + yy) % 25)
        silhouette_mean, silhouette_p95 = luma_stats(silhouette)
        self.assertLess(silhouette_mean, 25.0)
        self.assertLess(silhouette_p95, 80.0)

        # Mean passes but P95 is too dark (isolates the P95 branch).
        p95_dark = gray_bgr((xx * 3 + yy * 5) % 80)
        p95_dark_mean, p95_dark_p95 = luma_stats(p95_dark)
        self.assertGreaterEqual(p95_dark_mean, 25.0)
        self.assertLess(p95_dark_p95, 80.0)

        # Sparse bright pixels push P95 up while global mean stays under threshold (isolates mean branch).
        mean_dark_gray = np.zeros((48, 64), np.uint8)
        mean_dark_gray[:3, :] = 255
        mean_dark = gray_bgr(mean_dark_gray)
        mean_dark_mean, mean_dark_p95 = luma_stats(mean_dark)
        self.assertLess(mean_dark_mean, 25.0)
        self.assertGreaterEqual(mean_dark_p95, 80.0)

        # Moderate-dark textured frame resembling kept M5b clip14/unit test recovery frames.
        moderate_gray = ((xx + yy) % 31).astype(np.uint8)
        moderate_gray[:10, :] = (
            ((xx[:10, :] * 3 + yy[:10, :] * 5) % 30) + 170
        ).astype(np.uint8)
        moderate = gray_bgr(moderate_gray)
        moderate_mean, moderate_p95 = luma_stats(moderate)
        self.assertGreaterEqual(moderate_mean, 25.0)
        self.assertGreaterEqual(moderate_p95, 80.0)

        class FallbackWouldRecoverPipeline:
            """Base JPEG always no-face; a PNG fallback would be adopted as wearing."""

            def __init__(self) -> None:
                self.calls: list[dict] = []

            def predict(self, content: bytes, *, include_face_box: bool = False) -> dict:
                is_png = content[:8] == b"\x89PNG\r\n\x1a\n"
                decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                self.calls.append(
                    {
                        "is_png": is_png,
                        "decoded_shape": None if decoded is None else tuple(int(v) for v in decoded.shape),
                    }
                )
                if is_png:
                    return make_verdict(WEARING, "yolo_classified", confidence=0.95, face_box=(4, 4, 20, 20))
                return make_verdict(UNKNOWN, "no_reliable_face", include_probabilities=False)

        for name, frame in (
            ("silhouette", silhouette),
            ("p95_dark", p95_dark),
            ("mean_dark", mean_dark),
        ):
            with self.subTest(case=name):
                # silhouette now short-circuits before any model inference; the
                # other two frames keep exercising the pre-fallback dark guard.
                mean, p95 = luma_stats(frame)
                strict_short_circuit = mean < 15.0 and p95 < 48.0
                pipeline = FallbackWouldRecoverPipeline()
                result = analyze_video(
                    source=MemoryFrameSource(metadata, [(index * 200, frame.copy()) for index in range(25)]),
                    pipeline=pipeline,
                    sample_fps=5.0,
                )
                self.assertEqual(len(pipeline.calls), 0 if strict_short_circuit else 25)
                self.assertTrue(all(not call["is_png"] for call in pipeline.calls))
                self.assertTrue(all(item["status"] == "unable" for item in result["frames"]))
                self.assertTrue(all(item["reason"] == "no_reliable_face" for item in result["frames"]))
                self.assertTrue(all(not item["quality_fallback_attempted"] for item in result["frames"]))
                if strict_short_circuit:
                    self.assertTrue(
                        all(item["quality_fallback_skipped_reason"] is None for item in result["frames"])
                    )
                    self.assertTrue(
                        all(item["quality_short_circuit_reason"] == "too_dark" for item in result["frames"])
                    )
                else:
                    self.assertTrue(
                        all(item["quality_fallback_skipped_reason"] == "too_dark" for item in result["frames"])
                    )
                    self.assertTrue(
                        all(item["quality_short_circuit_reason"] is None for item in result["frames"])
                    )
                self.assertTrue(all(item["preprocessing"] == "original" for item in result["frames"]))
                self.assertEqual(
                    result["resources"]["fallback"],
                    {
                        "attempted_frames": 0,
                        "adopted_frames": 0,
                        "skipped_near_blank_frames": 0,
                        "skipped_dark_frames": 0 if strict_short_circuit else 25,
                    },
                )
                self.assertEqual(
                    result["resources"]["quality_short_circuit"],
                    {"too_dark_frames": 25 if strict_short_circuit else 0},
                )
                self.assertEqual(result["overall"]["status"], "unable_to_determine")
                self.assert_timeline(result, 5000)

        # Recoverable moderate-dark frame still runs and adopts the fallback.
        pipeline = FallbackWouldRecoverPipeline()
        result = analyze_video(
            source=MemoryFrameSource(metadata, [(index * 200, moderate.copy()) for index in range(25)]),
            pipeline=pipeline,
            sample_fps=5.0,
        )
        self.assertEqual(len(pipeline.calls), 50)
        self.assertTrue(all(item["status"] == "wearing" for item in result["frames"]))
        self.assertTrue(all(item["preprocessing"] == "gaussian_blur_fallback" for item in result["frames"]))
        self.assertTrue(all(item["quality_fallback_attempted"] for item in result["frames"]))
        self.assertTrue(all(item["quality_fallback_skipped_reason"] is None for item in result["frames"]))
        self.assertEqual(
            result["resources"]["fallback"],
            {
                "attempted_frames": 25,
                "adopted_frames": 25,
                "skipped_near_blank_frames": 0,
                "skipped_dark_frames": 0,
            },
        )
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assert_timeline(result, 5000)

    def test_severe_dark_silhouette_short_circuits_inference_but_keeps_other_frames(self) -> None:
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=64, height=48)
        yy, xx = np.indices((48, 64))

        def gray_bgr(gray: np.ndarray) -> np.ndarray:
            return np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)

        def stats(frame: np.ndarray) -> tuple[float, float, float]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean, std = cv2.meanStdDev(gray)
            return float(mean[0][0]), float(std[0][0]), float(np.percentile(gray, 95))

        silhouette = gray_bgr((xx * 3 + yy * 7) % 25)
        s_mean, s_std, s_p95 = stats(silhouette)
        self.assertLess(s_mean, 15.0)
        self.assertLess(s_p95, 48.0)
        self.assertGreaterEqual(s_std, 1.0)

        # Mean >= 15 with P95 < 48: must not short-circuit (AND rule).
        dark_mean_above = gray_bgr((xx * 7 + yy * 3) % 40)
        dm_mean, dm_std, dm_p95 = stats(dark_mean_above)
        self.assertGreaterEqual(dm_mean, 15.0)
        self.assertLess(dm_p95, 48.0)
        self.assertGreaterEqual(dm_std, 1.0)

        # Mean < 15 with P95 >= 48 (some brighter pixels): must not short-circuit.
        sparse_gray = np.zeros((48, 64), np.uint8)
        sparse_gray[:3, :] = 200
        sparse_bright = gray_bgr(sparse_gray)
        sb_mean, sb_std, sb_p95 = stats(sparse_bright)
        self.assertLess(sb_mean, 15.0)
        self.assertGreaterEqual(sb_p95, 48.0)
        self.assertGreaterEqual(sb_std, 1.0)

        # Clip14-like dark-but-valid frame: both metrics stay above threshold.
        dark_real_like = gray_bgr((xx * 3 + yy * 5) % 64)
        dr_mean, dr_std, dr_p95 = stats(dark_real_like)
        self.assertGreaterEqual(dr_mean, 15.0)
        self.assertGreaterEqual(dr_p95, 48.0)
        self.assertGreaterEqual(dr_std, 1.0)

        bright_textured = np.stack(
            [
                ((xx * 7 + yy * 3) % 256).astype(np.uint8),
                ((xx * 5 + yy * 11) % 256).astype(np.uint8),
                ((xx * 13 + yy * 2) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        bt_mean, _, bt_p95 = stats(bright_textured)
        self.assertGreaterEqual(bt_mean, 15.0)
        self.assertGreaterEqual(bt_p95, 48.0)

        pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified", confidence=0.99))
        result = analyze_video(
            source=MemoryFrameSource(metadata, [(index * 200, silhouette.copy()) for index in range(25)]),
            pipeline=pipeline,
            sample_fps=5.0,
        )
        self.assertEqual(len(pipeline.calls), 0)
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["durations_ms"], {"wearing": 0, "not_wearing": 0, "unable": 5000})
        self.assertEqual(result["suppressed_raw_valid_frames"], 0)
        for item in result["frames"]:
            self.assertEqual(item["label"], UNKNOWN)
            self.assertEqual(item["status"], "unable")
            self.assertEqual(item["reason"], "no_reliable_face")
            self.assertEqual(item["reason_cn"], "未定位到可靠人脸")
            self.assertIsNone(item["face_box"])
            self.assertIsNone(item["confidence"])
            self.assertEqual(item["probabilities"], {})
            self.assertEqual(item["preprocessing"], "original")
            self.assertFalse(item["quality_fallback_attempted"])
            self.assertIsNone(item["quality_fallback_skipped_reason"])
            self.assertEqual(item["quality_short_circuit_reason"], "too_dark")
            self.assertIsNone(item["pipeline_elapsed_ms"])
            self.assertEqual(item["encoded_bytes"], 0)
            self.assertIsNone(item["device"])
            self.assertIsInstance(item["elapsed_ms"], (int, float))
        resources = result["resources"]
        self.assertEqual(resources["sampled_frames"], 25)
        self.assertEqual(resources["requested_device"], "cpu")
        self.assertIsNone(resources["pipeline_device"])
        self.assertEqual(resources["frame_device_counts"], {})
        self.assertEqual(
            resources["fallback"],
            {
                "attempted_frames": 0,
                "adopted_frames": 0,
                "skipped_near_blank_frames": 0,
                "skipped_dark_frames": 0,
            },
        )
        self.assertEqual(resources["quality_short_circuit"], {"too_dark_frames": 25})
        self.assert_timeline(result, 5000)

        for name, frame in (
            ("dark_mean_above", dark_mean_above),
            ("sparse_bright", sparse_bright),
            ("dark_real_like", dark_real_like),
            ("bright_textured", bright_textured),
        ):
            with self.subTest(case=name):
                pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified", confidence=0.9))
                result = analyze_video(
                    source=MemoryFrameSource(metadata, [(index * 200, frame.copy()) for index in range(25)]),
                    pipeline=pipeline,
                    sample_fps=5.0,
                )
                self.assertEqual(len(pipeline.calls), 25)
                self.assertTrue(all(item["status"] == "wearing" for item in result["frames"]))
                self.assertTrue(all(item["quality_short_circuit_reason"] is None for item in result["frames"]))
                self.assertEqual(result["resources"]["quality_short_circuit"], {"too_dark_frames": 0})
                self.assertEqual(result["overall"]["status"], "wearing_throughout")
                self.assert_timeline(result, 5000)

    def test_dark_short_circuit_bridges_short_gap_and_preserves_not_wearing(self) -> None:
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=64, height=48)
        yy, xx = np.indices((48, 64))

        def gray_bgr(gray: np.ndarray) -> np.ndarray:
            return np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)

        bright = gray_bgr(((xx * 7 + yy * 3) % 206 + 25).astype(np.uint8))
        silhouette = gray_bgr((xx * 3 + yy * 7) % 25)
        black = np.zeros((48, 64, 3), np.uint8)

        # Two short-circuited dark frames (0.4s gap) stay bridgeable.
        frames = [bright.copy() for _ in range(5)] + [silhouette.copy() for _ in range(2)] + [
            bright.copy() for _ in range(18)
        ]
        pipeline = ScriptedPipeline(
            [make_verdict(WEARING, "yolo_classified", confidence=0.9) for _ in range(23)]
        )
        result = analyze_video(
            source=MemoryFrameSource(metadata, [(index * 200, frame) for index, frame in enumerate(frames)]),
            pipeline=pipeline,
            sample_fps=5.0,
        )
        self.assertEqual(len(pipeline.calls), 23)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assertEqual(result["durations_ms"], {"wearing": 5000, "not_wearing": 0, "unable": 0})
        self.assertEqual(len(result["segments"]), 1)
        self.assertIn("hysteresis_bridged_occlusion", result["segments"][0]["reasons"])
        for index in (5, 6):
            item = result["frames"][index]
            self.assertEqual((item["status"], item["reason"], item["reason_cn"]),
                             ("unable", "no_reliable_face", "未定位到可靠人脸"))
            self.assertEqual(item["quality_short_circuit_reason"], "too_dark")
        self.assertEqual(result["resources"]["quality_short_circuit"]["too_dark_frames"], 2)
        self.assertEqual(result["resources"]["fallback"]["skipped_dark_frames"], 0)
        self.assert_timeline(result, 5000)

        # A clear explicit not-wearing run after a dark gap is preserved.
        verdicts = (
            [make_verdict(WEARING, "yolo_classified", confidence=0.9) for _ in range(5)]
            + [make_verdict(NOT_WEARING, "yolo_classified", confidence=0.85) for _ in range(4)]
            + [make_verdict(WEARING, "yolo_classified", confidence=0.9) for _ in range(14)]
        )
        pipeline = ScriptedPipeline(verdicts)
        result = analyze_video(
            source=MemoryFrameSource(metadata, [(index * 200, frame) for index, frame in enumerate(frames)]),
            pipeline=pipeline,
            sample_fps=5.0,
        )
        self.assertEqual(len(pipeline.calls), 23)
        self.assertEqual(result["overall"]["status"], "not_wearing_segment")
        self.assertEqual(result["durations_ms"], {"wearing": 4200, "not_wearing": 800, "unable": 0})
        not_segment = next(segment for segment in result["segments"] if segment["status"] == "not_wearing")
        self.assertEqual((not_segment["start_ms"], not_segment["end_ms"]), (1400, 2200))
        self.assertEqual(result["suppressed_raw_valid_frames"], 0)
        self.assert_timeline(result, 5000)

        # Pure black near-blank frames keep the existing base-inference + near_blank
        # fallback-skip path and still bridge a short occlusion.
        class BrightnessAwarePipeline:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, content: bytes, *, include_face_box: bool = False) -> dict:
                self.calls += 1
                decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
                mean, _ = cv2.meanStdDev(gray)
                if float(mean[0][0]) < 1.0:
                    return make_verdict(UNKNOWN, "no_reliable_face", include_probabilities=False)
                return make_verdict(WEARING, "yolo_classified", confidence=0.9)

        black_frames = [bright.copy() for _ in range(5)] + [black.copy() for _ in range(2)] + [
            bright.copy() for _ in range(18)
        ]
        near_blank_pipeline = BrightnessAwarePipeline()
        result = analyze_video(
            source=MemoryFrameSource(
                metadata, [(index * 200, frame) for index, frame in enumerate(black_frames)]
            ),
            pipeline=near_blank_pipeline,
            sample_fps=5.0,
        )
        self.assertEqual(near_blank_pipeline.calls, 25)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assertEqual(result["durations_ms"], {"wearing": 5000, "not_wearing": 0, "unable": 0})
        for index in (5, 6):
            item = result["frames"][index]
            self.assertEqual(item["status"], "unable")
            self.assertEqual(item["quality_fallback_skipped_reason"], "near_blank")
            self.assertIsNone(item["quality_short_circuit_reason"])
        self.assertEqual(result["resources"]["fallback"]["skipped_near_blank_frames"], 2)
        self.assertEqual(result["resources"]["quality_short_circuit"]["too_dark_frames"], 0)
        self.assert_timeline(result, 5000)

    def test_dark_short_circuit_never_emits_not_wearing_and_keeps_progress_fields(self) -> None:
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=64, height=48)
        yy, xx = np.indices((48, 64))

        def gray_bgr(gray: np.ndarray) -> np.ndarray:
            return np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)

        silhouette = gray_bgr((xx * 3 + yy * 7) % 25)
        bright = gray_bgr(((xx * 7 + yy * 3) % 206 + 25).astype(np.uint8))

        # Even if a pipeline would classify the silhouette as not_wearing, the
        # short-circuit returns unable/no_reliable_face and never not_wearing.
        pipeline = ScriptedPipeline(make_verdict(NOT_WEARING, "yolo_classified", confidence=0.99))
        result = analyze_video(
            source=MemoryFrameSource(metadata, [(index * 200, silhouette.copy()) for index in range(25)]),
            pipeline=pipeline,
            sample_fps=5.0,
        )
        self.assertEqual(len(pipeline.calls), 0)
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["durations_ms"], {"wearing": 0, "not_wearing": 0, "unable": 5000})
        self.assertTrue(all(item["status"] == "unable" for item in result["frames"]))
        self.assertTrue(all(item["reason"] == "no_reliable_face" for item in result["frames"]))
        self.assert_timeline(result, 5000)

        # Mixed frames keep progress/device/resources fields compatible.
        verdicts = []
        for _ in range(20):
            verdict = make_verdict(WEARING, "yolo_classified", confidence=0.9)
            verdict["device"] = "cuda:0"
            verdicts.append(verdict)
        mixed_pipeline = ScriptedPipeline(verdicts)
        mixed_pipeline.device = "cuda:0"
        mixed_pipeline.requested_device = "auto"
        frames = [bright.copy() for _ in range(20)] + [silhouette.copy() for _ in range(5)]
        events: list[dict] = []
        result = analyze_video(
            source=MemoryFrameSource(metadata, [(index * 200, frame) for index, frame in enumerate(frames)]),
            pipeline=mixed_pipeline,
            sample_fps=5.0,
            progress=events.append,
        )
        self.assertEqual(len(mixed_pipeline.calls), 20)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assertEqual(result["durations_ms"], {"wearing": 4000, "not_wearing": 0, "unable": 1000})
        self.assertTrue(all(item["status"] == "wearing" for item in result["frames"][:20]))
        self.assertTrue(all(item["device"] == "cuda:0" for item in result["frames"][:20]))
        self.assertTrue(all(item["quality_short_circuit_reason"] is None for item in result["frames"][:20]))
        self.assertTrue(all(item["status"] == "unable" for item in result["frames"][20:]))
        self.assertTrue(all(item["device"] is None for item in result["frames"][20:]))
        self.assertTrue(
            all(item["quality_short_circuit_reason"] == "too_dark" for item in result["frames"][20:])
        )
        resources = result["resources"]
        self.assertEqual(resources["requested_device"], "auto")
        self.assertEqual(resources["pipeline_device"], "cuda:0")
        self.assertEqual(resources["frame_device_counts"], {"cuda:0": 20})
        self.assertEqual(resources["quality_short_circuit"], {"too_dark_frames": 5})
        self.assertEqual(resources["fallback"]["skipped_dark_frames"], 0)
        self.assertEqual(events[0]["stage"], "validating")
        self.assertNotIn("pipeline_device", events[0])
        self.assertEqual(events[-1]["stage"], "completed")
        analyzing = [event for event in events if event["stage"] == "analyzing"]
        self.assertEqual(len(analyzing), 25)
        self.assertTrue(all(event["pipeline_device"] == "cuda:0" for event in analyzing))
        self.assertEqual(
            [event.get("frame_device") for event in analyzing],
            ["cuda:0"] * 20 + [None] * 5,
        )
        percents = [event["percent"] for event in events]
        self.assertEqual(percents, sorted(percents))
        self.assert_timeline(result, 5000)

    def test_progress_and_resources_report_device_usage(self) -> None:
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=16, height=16)
        frames = [(index * 200, self.tiny_frame) for index in range(25)]
        verdicts = []
        for index in range(25):
            if index < 5:
                verdict = make_verdict(UNKNOWN, "no_reliable_face", include_probabilities=False)
                verdict["device"] = "cpu"
            else:
                verdict = make_verdict(WEARING, "yolo_classified", confidence=0.9)
                verdict["device"] = "cuda:0"
            verdicts.append(verdict)
        pipeline = ScriptedPipeline(verdicts)
        pipeline.device = "cuda:0"
        pipeline.requested_device = "auto"
        events = []
        result = analyze_video(
            source=MemoryFrameSource(metadata, frames),
            pipeline=pipeline,
            device="cpu",
            sample_fps=5.0,
            progress=events.append,
        )
        resources = result["resources"]
        self.assertEqual(resources["requested_device"], "auto")
        self.assertEqual(resources["pipeline_device"], "cuda:0")
        self.assertEqual(resources["frame_device_counts"], {"cpu": 5, "cuda:0": 20})
        self.assertEqual(resources["fallback"]["skipped_near_blank_frames"], 5)
        self.assertEqual(events[0]["stage"], "validating")
        self.assertNotIn("pipeline_device", events[0])
        analyzing = [event for event in events if event["stage"] == "analyzing"]
        self.assertEqual(len(analyzing), 25)
        self.assertTrue(all(event["pipeline_device"] == "cuda:0" for event in analyzing))
        self.assertEqual([event["frame_device"] for event in analyzing], ["cpu"] * 5 + ["cuda:0"] * 20)
        for stage in ("aggregating", "completed"):
            event = next(item for item in events if item["stage"] == stage)
            self.assertEqual(event["pipeline_device"], "cuda:0")
        self.assertTrue(all(frame["device"] == "cpu" for frame in result["frames"][:5]))
        self.assertTrue(all(frame["device"] == "cuda:0" for frame in result["frames"][5:]))
        self.assert_timeline(result, 5000)

    def test_suppressed_raw_valid_frames_are_reported_without_changing_verdict(self) -> None:
        result, _, _ = self.memory_analysis(
            ["unable"] * 5 + ["not_wearing"] + ["unable"] * 5,
            duration_ms=5000,
        )
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["durations_ms"], {"wearing": 0, "not_wearing": 0, "unable": 5000})
        self.assertEqual(result["suppressed_raw_valid_frames"], 1)
        self.assertEqual(result["suppressed_raw_valid_by_status"], {"wearing": 0, "not_wearing": 1})
        self.assertEqual(len(result["suppressed_raw_valid"]), 1)
        detail = result["suppressed_raw_valid"][0]
        self.assertEqual(detail["timestamp_ms"], 1000)
        self.assertEqual(detail["status"], "not_wearing")
        self.assertEqual(detail["reason"], "yolo_classified")
        self.assertEqual(detail["resolved_reason"], "awaiting_confirmation")
        self.assert_timeline(result, 5000)

        preserved = self.aggregate(["unable"] * 5 + ["not_wearing"] * 3 + ["wearing"] * 17)
        self.assertEqual(preserved["overall"]["status"], "not_wearing_segment")
        self.assertEqual(preserved["suppressed_raw_valid_frames"], 0)
        self.assert_timeline(preserved, 5000)

        frames = []
        for index, status in enumerate(["unable"] * 5 + ["not_wearing"] + ["unable"] * 5):
            frames.append(
                {
                    "timestamp_ms": index * 200,
                    "status": status,
                    "reason": "no_reliable_face" if status == "unable" else "yolo_classified",
                }
            )
        comparison = compare_aggregation_methods(frames, 5000)
        self.assertEqual(comparison["hysteresis"]["suppressed_raw_valid_frames"], 1)
        self.assertEqual(
            comparison["hysteresis"]["suppressed_raw_valid_by_status"],
            {"wearing": 0, "not_wearing": 1},
        )

    def test_validation_errors_use_clear_chinese_messages(self) -> None:
        with self.assertRaisesRegex(VideoValidationError, "未找到视频文件"):
            analyze_video(self.root / "missing.mp4", pipeline=ScriptedPipeline([]))
        with self.assertRaises(VideoValidationError) as missing:
            analyze_video(self.root / "missing.mp4", pipeline=ScriptedPipeline([]))
        self.assertEqual(missing.exception.code, "file_not_found")

        non_mp4 = self.root / "not_mp4.mp4"
        non_mp4.write_bytes(b"this is not an mp4 video file" * 20)
        with self.assertRaisesRegex(VideoValidationError, "仅支持MP4"):
            analyze_video(non_mp4, pipeline=ScriptedPipeline([]))
        with self.assertRaises(VideoValidationError) as container:
            analyze_video(non_mp4, pipeline=ScriptedPipeline([]))
        self.assertEqual(container.exception.code, "unsupported_container")

        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00broken-data")
        with self.assertRaisesRegex(VideoValidationError, "视频无法解码"):
            analyze_video(corrupt, pipeline=ScriptedPipeline([]))

        with self.assertRaisesRegex(VideoValidationError, "5至60秒"):
            analyze_video(self.video_short, pipeline=ScriptedPipeline([]))
        with self.assertRaises(VideoValidationError) as short:
            analyze_video(self.video_short, pipeline=ScriptedPipeline([]))
        self.assertEqual(short.exception.code, "invalid_duration")

        too_long = VideoMetadata(duration_ms=61000, fps=5.0, frame_count=305, width=16, height=16)
        with self.assertRaisesRegex(VideoValidationError, "5至60秒"):
            MemoryFrameSource(too_long, [])
        too_wide = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=1920, height=1081)
        with self.assertRaisesRegex(VideoValidationError, "1080p"):
            MemoryFrameSource(too_wide, [])
        with self.assertRaises(VideoValidationError) as resolution:
            MemoryFrameSource(too_wide, [])
        self.assertEqual(resolution.exception.code, "invalid_resolution")
        # Portrait 1080p is accepted by metadata validation.
        validate_metadata(VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=1080, height=1920))

        for bad_fps in (0, -1, True, "5", 31, float("nan")):
            with self.subTest(bad_fps=bad_fps), self.assertRaisesRegex(ValueError, "采样帧率"):
                analyze_video(self.video_5s, pipeline=ScriptedPipeline([]), sample_fps=bad_fps)
        with self.assertRaisesRegex(ValueError, "聚合方法"):
            analyze_video(self.video_5s, pipeline=ScriptedPipeline([]), method="unknown")
        with self.assertRaisesRegex(ValueError, "JPEG"):
            analyze_video(self.video_5s, pipeline=ScriptedPipeline([]), jpeg_quality=0)
        with self.assertRaisesRegex(ValueError, "未指定"):
            analyze_video(None, pipeline=ScriptedPipeline([]))
        with self.assertRaisesRegex(ValueError, "进度回调"):
            analyze_video(self.video_5s, pipeline=ScriptedPipeline([]), progress="not-callable")

    def test_cancel_and_exception_release_resources(self) -> None:
        metadata = VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=16, height=16)
        frames = [(index * 200, self.tiny_frame) for index in range(25)]

        # Cancel callable triggered after the second inference call.
        source = TrackingFrameSource(metadata, frames)
        pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified"))
        events = []
        with self.assertRaisesRegex(VideoCancelledError, "已取消"):
            analyze_video(
                source=source,
                pipeline=pipeline,
                sample_fps=5.0,
                cancel=lambda: len(pipeline.calls) >= 2,
                progress=events.append,
            )
        self.assertEqual(len(pipeline.calls), 2)
        self.assertTrue(source.closed)
        self.assertTrue(source.iterator_closed)
        self.assertEqual(events[-1]["stage"], "analyzing")
        self.assertFalse(any(event["stage"] == "completed" for event in events))

        # A pipeline exception propagates and still closes iterator and source.
        source = TrackingFrameSource(metadata, frames)
        failing = ScriptedPipeline(
            [make_verdict(WEARING, "yolo_classified"), RuntimeError("pipeline boom")]
        )
        with self.assertRaisesRegex(RuntimeError, "pipeline boom"):
            analyze_video(source=source, pipeline=failing, sample_fps=5.0)
        self.assertEqual(len(failing.calls), 2)
        self.assertTrue(source.closed)
        self.assertTrue(source.iterator_closed)

        # Real OpenCV MP4 source cancellation after the first sampled frame.
        pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified"))
        with self.assertRaises(VideoCancelledError):
            analyze_video(
                self.video_5s,
                pipeline=pipeline,
                sample_fps=5.0,
                cancel=lambda: len(pipeline.calls) >= 1,
            )
        self.assertEqual(len(pipeline.calls), 1)

        # Task wrapper: pre-cancel skips pipeline work and run-once guard holds.
        pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified"))
        task = VideoAnalysisTask(self.video_5s, pipeline=pipeline)
        task.cancel()
        with self.assertRaises(VideoCancelledError):
            task.run()
        self.assertTrue(task.cancelled)
        self.assertTrue(task.done)
        self.assertIsInstance(task.error, VideoCancelledError)
        self.assertIsNone(task.result)
        self.assertEqual(len(pipeline.calls), 0)
        with self.assertRaisesRegex(RuntimeError, "只能运行一次"):
            task.run()

        # Task wrapper: progress callback cancels mid-run.
        pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified"))
        holder: dict[str, VideoAnalysisTask] = {}

        def cancel_after_two(event: dict) -> None:
            if event["stage"] == "analyzing" and event["sampled_frames"] >= 2:
                holder["task"].cancel()

        task = VideoAnalysisTask(self.video_5s, pipeline=pipeline, progress=cancel_after_two)
        holder["task"] = task
        with self.assertRaises(VideoCancelledError):
            task.run()
        self.assertTrue(task.cancelled)
        self.assertLessEqual(len(pipeline.calls), 3)
        self.assertGreaterEqual(len(pipeline.calls), 2)

        # Successful task run records result and closes injected source.
        source = TrackingFrameSource(metadata, frames)
        task = VideoAnalysisTask(source=source, pipeline=ScriptedPipeline(make_verdict(WEARING, "yolo_classified")))
        result = task.run()
        self.assertTrue(task.done)
        self.assertIsNone(task.error)
        self.assertIs(task.result, result)
        self.assertTrue(source.closed)

    def test_progress_is_monotonic_and_reports_completion(self) -> None:
        events = []
        result, source, _ = self.memory_analysis(
            ["wearing"] * 25,
            progress=events.append,
        )
        self.assertTrue(source.closed)
        self.assertEqual(events[0]["stage"], "validating")
        self.assertEqual(events[-1]["stage"], "completed")
        analyzing = [event for event in events if event["stage"] == "analyzing"]
        self.assertEqual(len(analyzing), 25)
        self.assertEqual([event["sampled_frames"] for event in analyzing], list(range(1, 26)))
        percents = [event["percent"] for event in events]
        self.assertEqual(percents, sorted(percents))
        self.assertEqual(events[-1]["percent"], 100.0)
        self.assertEqual(events[-1]["duration_ms"], 5000)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")

    def test_repeated_runs_are_deterministic_and_compare_methods(self) -> None:
        statuses = ["wearing"] * 8 + ["not_wearing"] * 4 + ["wearing"] * 13
        verdicts = [
            make_verdict(WEARING, "yolo_classified") if status == "wearing"
            else make_verdict(NOT_WEARING, "ordinary_eyewear_veto")
            for status in statuses
        ]

        def strip_timing(value: dict) -> dict:
            cleaned = copy.deepcopy(value)
            cleaned.pop("resources", None)
            for frame in cleaned.get("frames", []):
                frame.pop("elapsed_ms", None)
                frame.pop("pipeline_elapsed_ms", None)
            cleaned.pop("method_comparison", None)
            return cleaned

        first = analyze_video(
            self.video_5s,
            pipeline=ScriptedPipeline(verdicts),
            sample_fps=5.0,
            compare_methods=True,
        )
        second = analyze_video(
            self.video_5s,
            pipeline=ScriptedPipeline(verdicts),
            sample_fps=5.0,
            compare_methods=True,
        )
        self.assertEqual(strip_timing(first), strip_timing(second))
        self.assertEqual(first["overall"]["status"], "not_wearing_segment")
        self.assertEqual(set(first["method_comparison"]), set(METHODS))
        for method, summary in first["method_comparison"].items():
            with self.subTest(method=method):
                self.assertEqual(summary["overall"]["status"], "not_wearing_segment")
                self.assertEqual(summary["durations_ms"]["not_wearing"], 800)
                self.assert_timeline(summary, 5000)
        self.assertNotIn("evidence_frames", first["method_comparison"]["hysteresis"]["segments"][0])

    def test_pipeline_labels_and_reasons_pass_through(self) -> None:
        # Ordinary-eyewear reverse veto arrives as not_wearing from the pipeline.
        result, _, _ = self.memory_analysis(
            ["not_wearing"] * 25,
            reasons=["ordinary_eyewear_veto"] * 25,
        )
        self.assertEqual(result["overall"]["status"], "not_wearing_throughout")
        self.assertEqual(result["frames"][0]["label"], NOT_WEARING)
        self.assertEqual(result["frames"][0]["status"], "not_wearing")
        self.assertEqual(result["frames"][0]["reason"], "ordinary_eyewear_veto")
        self.assert_timeline(result)

        # Future M3 rejection reasons are passed through and never become not_wearing.
        custom_reason = "future_m3_non_human_reason"
        result, _, _ = self.memory_analysis(
            ["unable"] * 25,
            reasons=[custom_reason] * 25,
        )
        self.assertEqual(result["overall"]["status"], "unable_to_determine")
        self.assertEqual(result["durations_ms"]["not_wearing"], 0)
        self.assertEqual(result["frames"][0]["status"], "unable")
        self.assertEqual(result["frames"][0]["reason"], custom_reason)
        self.assert_timeline(result)

        # Pipeline metadata fields and missing probabilities stay optional.
        pipeline = ScriptedPipeline(
            [
                {
                    "label": WEARING,
                    "reason": "future_reason",
                    "face_box": None,
                    "device": "cpu",
                }
            ]
        )
        source = MemoryFrameSource(
            VideoMetadata(duration_ms=5000, fps=5.0, frame_count=25, width=16, height=16),
            [(index * 200, self.tiny_frame) for index in range(25)],
        )
        result = analyze_video(source=source, pipeline=pipeline, sample_fps=5.0)
        self.assertEqual(result["frames"][0]["label"], WEARING)
        self.assertEqual(result["frames"][0]["status"], "wearing")
        self.assertEqual(result["frames"][0]["reason"], "future_reason")
        self.assertIsNone(result["frames"][0]["face_box"])
        self.assertEqual(result["frames"][0]["probabilities"], {})
        self.assertIsNone(result["frames"][0]["confidence"])
        self.assertIsNone(result["frames"][0]["pipeline_elapsed_ms"])
        self.assertEqual(result["resources"]["requested_device"], "cpu")
        self.assertIsNone(result["resources"]["pipeline_device"])
        self.assertEqual(result["resources"]["frame_device_counts"], {"cpu": 25})
        self.assert_timeline(result)

    def test_default_pipeline_factory_is_used_when_omitted(self) -> None:
        fake_pipeline = ScriptedPipeline(make_verdict(WEARING, "yolo_classified"))
        with patch(
            "src.inference.goggles_yolo.create_inference_pipeline",
            return_value=fake_pipeline,
        ) as factory:
            result = analyze_video(self.video_5s, device="cpu", sample_fps=2.0)
        factory.assert_called_once_with("cpu")
        self.assertEqual(len(fake_pipeline.calls), 10)
        self.assertEqual(result["overall"]["status"], "wearing_throughout")
        self.assert_timeline(result, 5000)

    def test_aggregation_config_and_empty_frames_behavior(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_ms"):
            AggregationConfig(window_ms=0)
        with self.assertRaisesRegex(ValueError, "min_consecutive"):
            AggregationConfig(min_consecutive=0)
        with self.assertRaisesRegex(ValueError, "occlusion_bridge_ms"):
            AggregationConfig(occlusion_bridge_ms=-1)
        with self.assertRaisesRegex(ValueError, "min_valid_coverage"):
            AggregationConfig(min_valid_coverage=1.5)
        with self.assertRaisesRegex(ValueError, "long_unable_ms"):
            AggregationConfig(long_unable_ms=0)
        with self.assertRaisesRegex(ValueError, "duration_ms"):
            aggregate_frames([], 0)
        with self.assertRaisesRegex(ValueError, "状态无效"):
            aggregate_frames([{"timestamp_ms": 0, "status": "weird"}], 5000)
        with self.assertRaisesRegex(ValueError, "非递减"):
            aggregate_frames(
                [
                    {"timestamp_ms": 200, "status": "wearing"},
                    {"timestamp_ms": 100, "status": "wearing"},
                ],
                5000,
            )
        empty = aggregate_frames([], 5000)
        self.assertEqual(empty["overall"]["status"], "unable_to_determine")
        self.assertEqual(empty["valid_coverage"], 0.0)
        self.assertEqual(empty["segments"][0]["start_ms"], 0)
        self.assertEqual(empty["segments"][0]["end_ms"], 5000)
        self.assert_timeline(empty, 5000)


if __name__ == "__main__":
    unittest.main()
