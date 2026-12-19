"""Temporal aggregation methods and conservative hysteresis state machine."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from src.video.config import (
    DEFAULT_METHOD,
    FRAME_STATUSES,
    METHODS,
    OVERALL_REASON_CN,
    OVERALL_STATUS_CN,
    STATUS_CN,
    AggregationConfig,
    reason_cn,
    validate_method,
)

VALID_STATUSES = ("wearing", "not_wearing")


def _frame_confidence(frame: Mapping[str, Any]) -> float | None:
    value = frame.get("confidence")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        return None
    return number


def _normalize_frames(
    frames: Sequence[Mapping[str, Any]],
    duration_ms: int,
) -> list[dict[str, Any]]:
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms <= 0:
        raise ValueError("视频总时长 duration_ms 必须是正整数毫秒。")
    normalized: list[dict[str, Any]] = []
    last_timestamp = -1
    for index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise ValueError(f"第 {index} 个帧记录格式无效。")
        status = frame.get("status")
        if status not in FRAME_STATUSES:
            raise ValueError(f"第 {index} 个帧记录状态无效：{status!r}。")
        timestamp = frame.get("timestamp_ms")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int):
            raise ValueError(f"第 {index} 个帧记录缺少整数毫秒时间戳。")
        if timestamp < 0 or timestamp > duration_ms:
            raise ValueError(f"第 {index} 个帧时间戳超出视频时长范围。")
        if timestamp < last_timestamp:
            raise ValueError("帧时间戳必须按非递减顺序排列。")
        last_timestamp = timestamp
        reason = frame.get("reason")
        normalized.append(
            {
                "status": status,
                "timestamp_ms": timestamp,
                "reason": str(reason) if reason else "",
                "confidence": _frame_confidence(frame),
            }
        )
    return normalized


def _raw_reason(frame: Mapping[str, Any]) -> str:
    return str(frame.get("reason") or "") or frame["status"]


def _status_runs(
    frames: Sequence[Mapping[str, Any]],
    target: str,
    min_length: int,
) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, frame in enumerate(frames):
        if frame["status"] == target:
            if start is None:
                start = index
        elif start is not None:
            if index - start >= min_length:
                runs.append((start, index - 1))
            start = None
    if start is not None and len(frames) - start >= min_length:
        runs.append((start, len(frames) - 1))
    return runs


def _window_votes(
    frames: Sequence[dict[str, Any]],
    config: AggregationConfig,
    *,
    weighted: bool,
) -> tuple[list[str], list[str]]:
    count = len(frames)
    times = [frame["timestamp_ms"] for frame in frames]
    half_window = config.window_ms / 2.0
    resolved: list[str] = []
    reasons: list[str] = []
    for index in range(count):
        wearing = 0.0
        not_wearing = 0.0
        valid_frames = 0
        for other in range(count):
            if abs(times[other] - times[index]) > half_window + 1e-9:
                continue
            status = frames[other]["status"]
            if status not in VALID_STATUSES:
                continue
            valid_frames += 1
            weight = 1.0
            if weighted:
                confidence = frames[other]["confidence"]
                if confidence is not None:
                    weight = confidence
            if status == "wearing":
                wearing += weight
            else:
                not_wearing += weight
        if valid_frames == 0:
            resolved.append("unable")
            reasons.append("insufficient_valid_frames")
        elif weighted and abs(wearing - not_wearing) < 1e-9:
            resolved.append("unable")
            reasons.append("window_weighted_tie")
        elif wearing > not_wearing:
            resolved.append("wearing")
            reasons.append("window_weighted_majority" if weighted else "window_voting_majority")
        elif not_wearing > wearing:
            resolved.append("not_wearing")
            reasons.append("window_weighted_majority" if weighted else "window_voting_majority")
        elif weighted:
            resolved.append("unable")
            reasons.append("window_weighted_tie")
        else:
            resolved.append("unable")
            reasons.append("window_voting_tie")
    # Even the comparison baselines must never erase an explicit not-wearing run.
    for start, end in _status_runs(frames, "not_wearing", config.min_consecutive):
        for index in range(start, end + 1):
            resolved[index] = "not_wearing"
            reasons[index] = "explicit_not_wearing_preserved"
    return resolved, reasons


def _resolve_consecutive(
    frames: Sequence[dict[str, Any]],
    config: AggregationConfig,
) -> tuple[list[str], list[str]]:
    state = "unable"
    candidate: str | None = None
    count = 0
    resolved: list[str] = []
    reasons: list[str] = []
    for frame in frames:
        status = frame["status"]
        if status not in VALID_STATUSES:
            state = "unable"
            candidate = None
            count = 0
            resolved.append("unable")
            reasons.append(_raw_reason(frame))
            continue
        if status == candidate:
            count += 1
        else:
            candidate = status
            count = 1
        if state == status:
            resolved.append(status)
            reasons.append("consecutive_stable")
        elif count >= config.min_consecutive:
            state = status
            resolved.append(status)
            reasons.append("consecutive_confirmed")
        elif state in VALID_STATUSES:
            resolved.append(state)
            reasons.append("consecutive_hold")
        else:
            resolved.append("unable")
            reasons.append("awaiting_confirmation")
    return resolved, reasons


def _bridgeable_unknowns(
    frames: Sequence[dict[str, Any]],
    duration_ms: int,
    config: AggregationConfig,
) -> list[bool]:
    count = len(frames)
    bridgeable = [False] * count
    index = 0
    while index < count:
        if frames[index]["status"] != "unable":
            index += 1
            continue
        first = index
        while index < count and frames[index]["status"] == "unable":
            index += 1
        end_boundary = frames[index]["timestamp_ms"] if index < count else duration_ms
        gap_ms = end_boundary - frames[first]["timestamp_ms"]
        if gap_ms <= config.occlusion_bridge_ms:
            for position in range(first, index):
                bridgeable[position] = True
    return bridgeable


def _resolve_hysteresis(
    frames: Sequence[dict[str, Any]],
    duration_ms: int,
    config: AggregationConfig,
) -> tuple[list[str], list[str]]:
    count = len(frames)
    times = [frame["timestamp_ms"] for frame in frames]
    statuses = [frame["status"] for frame in frames]
    bridgeable = _bridgeable_unknowns(frames, duration_ms, config)
    resolved: list[str | None] = [None] * count
    reasons: list[str | None] = [None] * count
    state = "unable"
    candidate_label: str | None = None
    candidate: list[tuple[int, int]] = []
    for index in range(count):
        status = statuses[index]
        timestamp = times[index]
        if status not in VALID_STATUSES:
            if not bridgeable[index]:
                resolved[index] = "unable"
                reasons[index] = _raw_reason(frames[index])
                state = "unable"
                candidate_label = None
                candidate = []
            continue
        if status == state:
            resolved[index] = status
            reasons[index] = "hysteresis_stable"
            candidate_label = None
            candidate = []
            continue
        if status == candidate_label:
            candidate.append((index, timestamp))
        else:
            candidate_label = status
            candidate = [(index, timestamp)]
        cutoff = timestamp - config.window_ms
        while candidate and candidate[0][1] < cutoff:
            candidate.pop(0)
        if len(candidate) >= config.min_consecutive and timestamp - candidate[0][1] <= config.window_ms:
            start_index = candidate[0][0]
            previously_unable = state == "unable"
            for position in range(start_index, index + 1):
                if statuses[position] in VALID_STATUSES:
                    resolved[position] = status
                    reasons[position] = "hysteresis_confirmed"
                else:
                    resolved[position] = status
                    reasons[position] = "hysteresis_bridged_occlusion"
            if previously_unable:
                # Before the first confirmation there is no prior state to hold,
                # so a short opposite blip (< min_consecutive frames) inside the
                # confirmation window would otherwise leave a spurious unable
                # prefix. Absorb only awaiting/unresolved frames inside the same
                # bounded window; confirmed runs and long unable gaps stay intact.
                cutoff = timestamp - config.window_ms
                convertible: list[int] = []
                opposite_run = 0
                blocked = False
                position = start_index - 1
                while position >= 0 and times[position] >= cutoff:
                    if resolved[position] is None:
                        convertible.append(position)
                        position -= 1
                        continue
                    if (
                        resolved[position] == "unable"
                        and reasons[position] == "awaiting_confirmation"
                    ):
                        if statuses[position] in VALID_STATUSES:
                            if statuses[position] == status:
                                opposite_run = 0
                            else:
                                opposite_run += 1
                                if opposite_run >= config.min_consecutive:
                                    blocked = True
                                    break
                        else:
                            opposite_run = 0
                        convertible.append(position)
                        position -= 1
                        continue
                    break
                if not blocked:
                    for position in convertible:
                        resolved[position] = status
                        reasons[position] = (
                            "hysteresis_confirmed"
                            if statuses[position] in VALID_STATUSES
                            else "hysteresis_bridged_occlusion"
                        )
            state = status
            candidate_label = None
            candidate = []
        elif state in VALID_STATUSES:
            resolved[index] = state
            reasons[index] = "hysteresis_hold"
        else:
            resolved[index] = "unable"
            reasons[index] = "awaiting_confirmation"
    # Short bridgeable gaps are absorbed by the surrounding confirmed state.
    for index in range(count):
        if resolved[index] is not None:
            continue
        previous_status = "unable"
        for previous in range(index - 1, -1, -1):
            if resolved[previous] is not None:
                previous_status = resolved[previous]  # type: ignore[assignment]
                break
        if previous_status in VALID_STATUSES:
            resolved[index] = previous_status
            reasons[index] = "hysteresis_bridged_occlusion"
        else:
            resolved[index] = "unable"
            reasons[index] = _raw_reason(frames[index])
    return [str(item) for item in resolved], [str(item) for item in reasons]


def _build_segments(
    frames: Sequence[dict[str, Any]],
    resolved: Sequence[str],
    reasons: Sequence[str],
    duration_ms: int,
) -> list[dict[str, Any]]:
    intervals: list[tuple[int, int, str, str, int | None]] = []
    count = len(frames)
    if count == 0:
        intervals.append((0, duration_ms, "unable", "no_sample_at_start", None))
    else:
        first_timestamp = frames[0]["timestamp_ms"]
        if first_timestamp > 0:
            intervals.append((0, min(first_timestamp, duration_ms), "unable", "no_sample_at_start", None))
        for index in range(count):
            start = max(0, min(frames[index]["timestamp_ms"], duration_ms))
            end = frames[index + 1]["timestamp_ms"] if index + 1 < count else duration_ms
            end = max(0, min(end, duration_ms))
            if end > start:
                intervals.append((start, end, resolved[index], reasons[index], index))

    merged: list[dict[str, Any]] = []
    for start, end, status, reason, sample_index in intervals:
        if end <= start:
            continue
        if merged and merged[-1]["status"] == status:
            segment = merged[-1]
            segment["end_ms"] = end
            segment["duration_ms"] = end - segment["start_ms"]
            if reason not in segment["reasons"]:
                segment["reasons"].append(reason)
            if sample_index is not None:
                segment["evidence_frames"].append(sample_index)
            continue
        merged.append(
            {
                "start_ms": start,
                "end_ms": end,
                "duration_ms": end - start,
                "status": status,
                "reason": reason,
                "reasons": [reason],
                "evidence_frames": [] if sample_index is None else [sample_index],
            }
        )

    segments: list[dict[str, Any]] = []
    for segment in merged:
        start = segment["start_ms"]
        end = segment["end_ms"]
        segments.append(
            {
                "start_ms": start,
                "end_ms": end,
                "duration_ms": segment["duration_ms"],
                "start_s": round(start / 1000.0, 3),
                "end_s": round(end / 1000.0, 3),
                "duration_s": round(segment["duration_ms"] / 1000.0, 3),
                "status": segment["status"],
                "status_cn": STATUS_CN[segment["status"]],
                "reason": segment["reason"],
                "reason_cn": reason_cn(segment["reason"]),
                "reasons": segment["reasons"],
                "evidence_frames": segment["evidence_frames"],
            }
        )
    return segments


def _summarize(
    method: str,
    config: AggregationConfig,
    segments: list[dict[str, Any]],
    duration_ms: int,
) -> dict[str, Any]:
    durations = {"wearing": 0, "not_wearing": 0, "unable": 0}
    for segment in segments:
        durations[segment["status"]] += segment["duration_ms"]
    valid_ms = durations["wearing"] + durations["not_wearing"]
    coverage_raw = valid_ms / duration_ms if duration_ms > 0 else 0.0
    valid_coverage = round(coverage_raw, 4)
    valid_wearing_rate = round(durations["wearing"] / valid_ms, 4) if valid_ms > 0 else None
    longest_unable = max((segment["duration_ms"] for segment in segments if segment["status"] == "unable"), default=0)
    if coverage_raw < float(config.min_valid_coverage):
        status = "unable_to_determine"
        reason = "insufficient_valid_coverage"
    elif longest_unable >= config.long_unable_ms:
        status = "unable_to_determine"
        reason = "long_unable_segment"
    elif durations["wearing"] == 0 and durations["not_wearing"] > 0:
        status = "not_wearing_throughout"
        reason = "all_valid_intervals_not_wearing"
    elif durations["not_wearing"] == 0 and durations["wearing"] > 0:
        status = "wearing_throughout"
        reason = "all_valid_intervals_wearing"
    elif durations["wearing"] == 0 and durations["not_wearing"] == 0:
        status = "unable_to_determine"
        reason = "insufficient_valid_coverage"
    else:
        status = "not_wearing_segment"
        reason = "not_wearing_segment_detected"
    durations_s = {key: round(value / 1000.0, 3) for key, value in durations.items()}
    return {
        "method": method,
        "config": config.as_dict(),
        "overall": {
            "status": status,
            "status_cn": OVERALL_STATUS_CN[status],
            "reason": reason,
            "reason_cn": OVERALL_REASON_CN[reason],
        },
        "durations_ms": durations,
        "durations_s": durations_s,
        "valid_coverage": valid_coverage,
        "valid_wearing_rate": valid_wearing_rate,
        "longest_unable_ms": longest_unable,
        "total_duration_ms": duration_ms,
        "segments": segments,
    }


def _suppressed_raw_valid(
    frames: Sequence[Mapping[str, Any]],
    resolved: Sequence[str],
    reasons: Sequence[str],
) -> tuple[int, dict[str, int], list[dict[str, Any]]]:
    """Record raw valid verdicts that the state machine suppressed to unable.

    This is observability only: it never changes the resolved timeline or
    overall verdict (e.g. a single non-human false-positive frame inside a long
    unable run stays unable, while the raw residual remains inspectable).
    """
    by_status = {"wearing": 0, "not_wearing": 0}
    details: list[dict[str, Any]] = []
    for frame, resolved_status, resolved_reason in zip(frames, resolved, reasons):
        raw_status = frame["status"]
        if raw_status in VALID_STATUSES and resolved_status == "unable":
            by_status[raw_status] += 1
            details.append(
                {
                    "timestamp_ms": frame["timestamp_ms"],
                    "status": raw_status,
                    "reason": str(frame.get("reason") or raw_status),
                    "resolved_reason": str(resolved_reason),
                }
            )
    return len(details), by_status, details


def aggregate_frames(
    frames: Sequence[Mapping[str, Any]],
    duration_ms: int,
    *,
    method: str = DEFAULT_METHOD,
    config: AggregationConfig | None = None,
) -> dict[str, Any]:
    """Aggregate sampled frame verdicts into a continuous timeline and overall result."""
    selected_method = validate_method(method)
    effective = config or AggregationConfig()
    if not isinstance(effective, AggregationConfig):
        raise ValueError("聚合配置必须是 AggregationConfig。")
    normalized = _normalize_frames(frames, duration_ms)
    if selected_method == "voting":
        resolved, reasons = _window_votes(normalized, effective, weighted=False)
    elif selected_method == "confidence_weighted":
        resolved, reasons = _window_votes(normalized, effective, weighted=True)
    elif selected_method == "consecutive_confirmation":
        resolved, reasons = _resolve_consecutive(normalized, effective)
    else:
        resolved, reasons = _resolve_hysteresis(normalized, duration_ms, effective)
    segments = _build_segments(normalized, resolved, reasons, duration_ms)
    summary = _summarize(selected_method, effective, segments, duration_ms)
    suppressed_count, suppressed_by_status, suppressed_details = _suppressed_raw_valid(
        normalized,
        resolved,
        reasons,
    )
    summary["suppressed_raw_valid_frames"] = suppressed_count
    summary["suppressed_raw_valid_by_status"] = suppressed_by_status
    summary["suppressed_raw_valid"] = suppressed_details
    return summary


def compact_aggregation(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return the timeline/overall summary without per-frame evidence lists."""
    segments = []
    for segment in result["segments"]:
        segments.append(
            {
                "start_ms": segment["start_ms"],
                "end_ms": segment["end_ms"],
                "duration_ms": segment["duration_ms"],
                "start_s": segment["start_s"],
                "end_s": segment["end_s"],
                "duration_s": segment["duration_s"],
                "status": segment["status"],
                "status_cn": segment["status_cn"],
                "reason": segment["reason"],
                "reason_cn": segment["reason_cn"],
                "reasons": list(segment.get("reasons", [segment["reason"]])),
            }
        )
    return {
        "total_duration_ms": result["total_duration_ms"],
        "overall": dict(result["overall"]),
        "durations_ms": dict(result["durations_ms"]),
        "durations_s": dict(result["durations_s"]),
        "valid_coverage": result["valid_coverage"],
        "valid_wearing_rate": result["valid_wearing_rate"],
        "longest_unable_ms": result["longest_unable_ms"],
        "suppressed_raw_valid_frames": result.get("suppressed_raw_valid_frames", 0),
        "suppressed_raw_valid_by_status": dict(
            result.get("suppressed_raw_valid_by_status", {"wearing": 0, "not_wearing": 0})
        ),
        "segment_count": len(segments),
        "segments": segments,
    }


def compare_aggregation_methods(
    frames: Sequence[Mapping[str, Any]],
    duration_ms: int,
    *,
    config: AggregationConfig | None = None,
    methods: Sequence[str] = METHODS,
) -> dict[str, dict[str, Any]]:
    """Run every selected aggregation method on the same frame records."""
    comparison: dict[str, dict[str, Any]] = {}
    for method in methods:
        aggregated = aggregate_frames(frames, duration_ms, method=method, config=config)
        comparison[validate_method(method)] = compact_aggregation(aggregated)
    return comparison
