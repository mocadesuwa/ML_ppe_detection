"use strict";
(() => {
    const OVERALL_STATUS_LABELS = {
        wearing_throughout: "全程佩戴",
        not_wearing_segment: "存在未佩戴时段",
        not_wearing_throughout: "全程未佩戴",
        unable_to_determine: "无法判断",
    };
    const FRAME_STATUS_LABELS = {
        wearing: "佩戴",
        not_wearing: "未佩戴",
        unable: "无法判断",
    };
    const STAGE_LABELS = {
        queued: "排队中",
        validating: "校验视频",
        analyzing: "逐帧分析",
        aggregating: "聚合时间段",
        completed: "已完成",
    };
    const METHOD_LABELS = {
        voting: "窗口投票",
        confidence_weighted: "置信度加权",
        consecutive_confirmation: "连续确认",
        hysteresis: "迟滞",
    };
    // Mirrors the backend SEGMENT_REASON_CN display labels so multi-reason segments
    // can be rendered without inventing new meanings.
    const REASON_LABELS = {
        window_voting_majority: "窗口投票多数",
        window_voting_tie: "窗口投票平票",
        insufficient_valid_frames: "窗口内无有效帧",
        window_weighted_majority: "窗口置信度加权多数",
        window_weighted_tie: "窗口置信度加权平票",
        explicit_not_wearing_preserved: "明确未佩戴片段保留",
        consecutive_stable: "连续确认后稳定",
        consecutive_confirmed: "连续有效帧确认",
        consecutive_hold: "连续确认保持",
        awaiting_confirmation: "等待连续确认",
        hysteresis_stable: "迟滞状态稳定",
        hysteresis_confirmed: "迟滞连续确认",
        hysteresis_hold: "迟滞状态保持",
        hysteresis_bridged_occlusion: "短时遮挡桥接",
        hysteresis_invalid_gap: "无效片段超过桥接时长",
        no_sample_at_start: "起始无采样帧",
        unable: "无法判断",
        unable_to_determine: "无法判断",
        wearing: "佩戴",
        not_wearing: "未佩戴",
        no_reliable_face: "未定位到可靠人脸",
        multiple_faces: "检测到多张人脸",
        yolo_low_confidence: "分类置信度不足",
        ordinary_eyewear_veto: "普通眼镜反向排除",
    };
    function overallStatusLabel(status, fallback) {
        if (typeof status === "string" && Object.prototype.hasOwnProperty.call(OVERALL_STATUS_LABELS, status)) {
            return OVERALL_STATUS_LABELS[status];
        }
        if (typeof fallback === "string" && fallback) {
            return fallback;
        }
        return typeof status === "string" && status ? status : "无法判断";
    }
    function isOverallStatus(status) {
        return typeof status === "string"
            && Object.prototype.hasOwnProperty.call(OVERALL_STATUS_LABELS, status);
    }
    function frameStatusLabel(status, fallback) {
        if (typeof status === "string" && Object.prototype.hasOwnProperty.call(FRAME_STATUS_LABELS, status)) {
            return FRAME_STATUS_LABELS[status];
        }
        if (typeof fallback === "string" && fallback) {
            return fallback;
        }
        return typeof status === "string" && status ? status : "无法判断";
    }
    function stageLabel(stage) {
        if (typeof stage === "string" && Object.prototype.hasOwnProperty.call(STAGE_LABELS, stage)) {
            return STAGE_LABELS[stage];
        }
        return "分析中";
    }
    function methodLabel(method) {
        if (typeof method === "string" && Object.prototype.hasOwnProperty.call(METHOD_LABELS, method)) {
            return METHOD_LABELS[method];
        }
        return typeof method === "string" && method ? method : "—";
    }
    function deviceLabel(device) {
        if (typeof device !== "string") {
            return "—";
        }
        const value = device.trim();
        if (!value) {
            return "—";
        }
        if (/^cuda/i.test(value)) {
            return `GPU（${value}）`;
        }
        if (/^cpu$/i.test(value)) {
            return `CPU（${value}）`;
        }
        return value;
    }
    function deviceSortRank(device) {
        const value = device.trim().toLowerCase();
        if (value.startsWith("cuda") || value.includes("gpu")) {
            return 0;
        }
        if (value === "cpu") {
            return 1;
        }
        return 2;
    }
    function formatDeviceSummary(resources) {
        if (!resources || typeof resources !== "object" || Array.isArray(resources)) {
            return "";
        }
        const record = resources;
        const parts = [];
        const requested = typeof record.requested_device === "string" ? record.requested_device.trim() : "";
        const pipeline = typeof record.pipeline_device === "string" ? record.pipeline_device.trim() : "";
        if (requested && (!pipeline || requested.toLowerCase() !== pipeline.toLowerCase())) {
            parts.push(`请求设备 ${deviceLabel(requested)}`);
        }
        if (pipeline) {
            parts.push(`分类器设备 ${deviceLabel(pipeline)}`);
        }
        const counts = record.frame_device_counts;
        if (counts && typeof counts === "object" && !Array.isArray(counts)) {
            const entries = Object.entries(counts)
                .filter((entry) => typeof entry[1] === "number" && Number.isFinite(entry[1]) && entry[1] > 0)
                .map(([key, value]) => [key, Math.round(value)])
                .filter(([key]) => key.trim().length > 0)
                .sort((a, b) => deviceSortRank(a[0]) - deviceSortRank(b[0]) || a[0].localeCompare(b[0]));
            if (entries.length > 0) {
                parts.push(`帧设备 ${entries.map(([key, value]) => `${deviceLabel(key)} ${value} 帧`).join(" / ")}`);
            }
        }
        return parts.join(" · ");
    }
    function reasonLabel(reason, fallback) {
        if (typeof fallback === "string" && fallback) {
            return fallback;
        }
        if (typeof reason === "string" && Object.prototype.hasOwnProperty.call(REASON_LABELS, reason)) {
            return REASON_LABELS[reason];
        }
        return typeof reason === "string" && reason ? reason : "—";
    }
    function trimNumber(value, digits) {
        const fixed = value.toFixed(digits);
        if (!fixed.includes(".")) {
            return fixed;
        }
        return fixed.replace(/0+$/, "").replace(/\.$/, "");
    }
    function formatBytes(bytes) {
        if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) {
            return "—";
        }
        if (bytes < 1024) {
            return `${Math.round(bytes)} B`;
        }
        if (bytes < 1024 * 1024) {
            return `${(bytes / 1024).toFixed(1)} KiB`;
        }
        return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
    }
    function formatDurationSeconds(seconds) {
        if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
            return "—";
        }
        return `${trimNumber(seconds, 3)} 秒`;
    }
    function formatClock(seconds) {
        if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
            return "—";
        }
        const tenths = Math.round(seconds * 10);
        const whole = Math.floor(tenths / 10);
        const fraction = tenths % 10;
        const minutes = Math.floor(whole / 60);
        const remaining = whole % 60;
        return `${minutes}:${String(remaining).padStart(2, "0")}.${fraction}`;
    }
    function formatMsClock(milliseconds) {
        if (typeof milliseconds !== "number" || !Number.isFinite(milliseconds) || milliseconds < 0) {
            return "—";
        }
        return formatClock(milliseconds / 1000);
    }
    function formatRatioPercent(ratio) {
        if (typeof ratio !== "number" || !Number.isFinite(ratio)) {
            return "—";
        }
        return `${trimNumber(ratio * 100, 2)}%`;
    }
    function formatPercentNumber(percent) {
        if (typeof percent !== "number" || !Number.isFinite(percent)) {
            return "—";
        }
        return `${trimNumber(percent, 1)}%`;
    }
    function numericField(record, key) {
        if (!record || typeof record !== "object") {
            return null;
        }
        const value = record[key];
        return typeof value === "number" && Number.isFinite(value) ? value : null;
    }
    function segmentWidthPercent(segment, totalMs) {
        if (!segment || typeof segment !== "object") {
            return 0;
        }
        const record = segment;
        const total = typeof totalMs === "number" && Number.isFinite(totalMs) && totalMs > 0
            ? totalMs
            : 0;
        if (total <= 0) {
            return 0;
        }
        const duration = numericField(record, "duration_ms");
        const start = numericField(record, "start_ms");
        const end = numericField(record, "end_ms");
        const span = duration !== null ? duration : start !== null && end !== null ? end - start : 0;
        return Math.max(0, (span / total) * 100);
    }
    function segmentMidpointMs(segment) {
        if (!segment || typeof segment !== "object") {
            return Number.NaN;
        }
        const record = segment;
        const start = numericField(record, "start_ms");
        const end = numericField(record, "end_ms");
        if (start !== null && end !== null) {
            return (start + end) / 2;
        }
        const duration = numericField(record, "duration_ms");
        if (start !== null && duration !== null) {
            return start + duration / 2;
        }
        return Number.NaN;
    }
    function findSegmentIndexAt(segments, timestampMs) {
        if (!Array.isArray(segments) || segments.length === 0) {
            return -1;
        }
        if (typeof timestampMs !== "number" || !Number.isFinite(timestampMs)) {
            return -1;
        }
        for (let index = 0; index < segments.length; index += 1) {
            const segment = segments[index];
            if (!segment || typeof segment !== "object") {
                continue;
            }
            const start = numericField(segment, "start_ms");
            const end = numericField(segment, "end_ms");
            if (start === null || end === null) {
                continue;
            }
            if (timestampMs >= start && timestampMs < end) {
                return index;
            }
        }
        const lastIndex = segments.length - 1;
        const last = segments[lastIndex];
        if (last && typeof last === "object" && numericField(last, "end_ms") === timestampMs) {
            return lastIndex;
        }
        let nearest = -1;
        let nearestDistance = Number.POSITIVE_INFINITY;
        for (let index = 0; index < segments.length; index += 1) {
            const segment = segments[index];
            if (!segment || typeof segment !== "object") {
                continue;
            }
            const start = numericField(segment, "start_ms");
            const end = numericField(segment, "end_ms");
            if (start === null || end === null) {
                continue;
            }
            const distance = timestampMs < start ? start - timestampMs : timestampMs > end ? timestampMs - end : 0;
            if (distance < nearestDistance) {
                nearestDistance = distance;
                nearest = index;
            }
        }
        return nearest;
    }
    function frameTimestampMs(frame) {
        if (!frame || typeof frame !== "object") {
            return null;
        }
        const record = frame;
        const direct = numericField(record, "timestamp_ms");
        if (direct !== null && direct >= 0) {
            return direct;
        }
        const seconds = numericField(record, "timestamp_s");
        if (seconds !== null && seconds >= 0) {
            return seconds * 1000;
        }
        return null;
    }
    function frameTimestampSeconds(frame) {
        if (!frame || typeof frame !== "object") {
            return null;
        }
        const record = frame;
        const direct = numericField(record, "timestamp_s");
        if (direct !== null && direct >= 0) {
            return direct;
        }
        const milliseconds = numericField(record, "timestamp_ms");
        if (milliseconds !== null && milliseconds >= 0) {
            return milliseconds / 1000;
        }
        return null;
    }
    function findNearestFrameIndex(frames, timestampMs) {
        if (!Array.isArray(frames) || frames.length === 0) {
            return -1;
        }
        const target = typeof timestampMs === "number" && Number.isFinite(timestampMs) ? timestampMs : 0;
        let bestIndex = -1;
        let bestDistance = Number.POSITIVE_INFINITY;
        for (let index = 0; index < frames.length; index += 1) {
            const millis = frameTimestampMs(frames[index]);
            if (millis === null) {
                continue;
            }
            const distance = Math.abs(millis - target);
            if (distance < bestDistance) {
                bestDistance = distance;
                bestIndex = index;
            }
        }
        return bestIndex;
    }
    function resolveJumpTarget(segmentIndex, segments, frames, totalMs) {
        if (!Array.isArray(segments) || !Number.isInteger(segmentIndex)
            || segmentIndex < 0 || segmentIndex >= segments.length) {
            return { timestampS: null, frameIndex: null };
        }
        const segment = segments[segmentIndex];
        if (!segment || typeof segment !== "object") {
            return { timestampS: null, frameIndex: null };
        }
        const evidence = Array.isArray(segment.evidence_frames) ? segment.evidence_frames : [];
        if (Array.isArray(frames)) {
            for (const entry of evidence) {
                if (typeof entry === "number" && Number.isInteger(entry) && entry >= 0 && entry < frames.length) {
                    const timestamp = frameTimestampSeconds(frames[entry]);
                    if (timestamp !== null) {
                        return { timestampS: timestamp, frameIndex: entry };
                    }
                }
            }
            const midpoint = segmentMidpointMs(segment);
            if (Number.isFinite(midpoint)) {
                const nearest = findNearestFrameIndex(frames, midpoint);
                if (nearest >= 0) {
                    const timestamp = frameTimestampSeconds(frames[nearest]);
                    if (timestamp !== null) {
                        return { timestampS: timestamp, frameIndex: nearest };
                    }
                }
            }
        }
        const fallbackMidpoint = segmentMidpointMs(segment);
        return {
            timestampS: Number.isFinite(fallbackMidpoint) ? fallbackMidpoint / 1000 : null,
            frameIndex: null,
        };
    }
    function classifyInputFile(file) {
        if (!file || typeof file !== "object") {
            return null;
        }
        const name = typeof file.name === "string" ? file.name : "";
        const type = typeof file.type === "string" ? file.type.toLowerCase() : "";
        const looksMp4 = /\.mp4$/i.test(name) || type === "video/mp4" || type === "application/mp4";
        if (looksMp4) {
            return "video";
        }
        const looksImage = /\.(jpe?g|png|bmp|webp)$/i.test(name)
            || type === "image/jpeg" || type === "image/png" || type === "image/bmp"
            || type === "image/x-ms-bmp" || type === "image/webp";
        return looksImage ? "image" : null;
    }
    function validateVideoFile(file, limits) {
        if (!file || typeof file !== "object") {
            return "请选择要分析的 MP4 视频文件。";
        }
        const size = file.size;
        if (typeof size !== "number" || !Number.isFinite(size) || size <= 0) {
            return "请选择要分析的 MP4 视频文件。";
        }
        const name = typeof file.name === "string" ? file.name : "";
        const type = typeof file.type === "string" ? file.type.toLowerCase() : "";
        const looksMp4 = /\.mp4$/i.test(name) || type === "video/mp4" || type === "application/mp4";
        if (!looksMp4) {
            return "仅支持 MP4 视频，请选择 .mp4 文件。";
        }
        if (limits && typeof limits.max_upload_bytes === "number"
            && Number.isFinite(limits.max_upload_bytes) && limits.max_upload_bytes > 0
            && size > limits.max_upload_bytes) {
            const megabytes = Math.round(limits.max_upload_bytes / (1024 * 1024));
            return `视频文件不能超过${megabytes}MB。`;
        }
        return null;
    }
    function describeVideoLimits(limits) {
        const maxBytes = limits && typeof limits.max_upload_bytes === "number" && Number.isFinite(limits.max_upload_bytes)
            ? Math.round(limits.max_upload_bytes / (1024 * 1024)) : 100;
        const minSeconds = limits && typeof limits.min_duration_ms === "number" && Number.isFinite(limits.min_duration_ms)
            ? Math.round(limits.min_duration_ms / 1000) : 5;
        const maxSeconds = limits && typeof limits.max_duration_ms === "number" && Number.isFinite(limits.max_duration_ms)
            ? Math.round(limits.max_duration_ms / 1000) : 60;
        const longEdge = limits && typeof limits.max_long_edge === "number" && Number.isFinite(limits.max_long_edge)
            ? limits.max_long_edge : 1920;
        const shortEdge = limits && typeof limits.max_short_edge === "number" && Number.isFinite(limits.max_short_edge)
            ? limits.max_short_edge : 1080;
        return `MP4 · ${minSeconds}–${maxSeconds} 秒 · 最大 ${maxBytes} MiB · 最高 ${shortEdge}p（长边 ≤${longEdge}，短边 ≤${shortEdge}）`;
    }
    const api = {
        overallStatusLabel,
        isOverallStatus,
        frameStatusLabel,
        stageLabel,
        methodLabel,
        deviceLabel,
        formatDeviceSummary,
        reasonLabel,
        formatBytes,
        formatDurationSeconds,
        formatClock,
        formatMsClock,
        formatRatioPercent,
        formatPercentNumber,
        segmentWidthPercent,
        segmentMidpointMs,
        findSegmentIndexAt,
        findNearestFrameIndex,
        frameTimestampMs,
        frameTimestampSeconds,
        resolveJumpTarget,
        classifyInputFile,
        validateVideoFile,
        describeVideoLimits,
    };
    const scope = globalThis;
    scope.GogglesVideoLogic = api;
    if (typeof module === "object" && module && module.exports) {
        module.exports = api;
    }
})();
