"use strict";
/** Length-prefixed JSON frames shared with the Python stdio worker. */
Object.defineProperty(exports, "__esModule", { value: true });
exports.FrameDecoder = exports.VIDEO_OVERALL_STATUSES = exports.VIDEO_MAX_QUEUED_TASKS = exports.VIDEO_MAX_ACTIVE_TASKS = exports.VIDEO_METHODS = exports.VIDEO_DEFAULT_METHOD = exports.VIDEO_MAX_SAMPLE_FPS = exports.VIDEO_SUPPORTED_SAMPLE_FPS = exports.VIDEO_DEFAULT_SAMPLE_FPS = exports.VIDEO_MAX_SHORT_EDGE = exports.VIDEO_MAX_LONG_EDGE = exports.VIDEO_MAX_DURATION_MS = exports.VIDEO_MIN_DURATION_MS = exports.VIDEO_MAX_UPLOAD_BYTES = exports.MAX_FRAME_BYTES = exports.MAX_HEADER_BYTES = void 0;
exports.isPredictionResult = isPredictionResult;
exports.isVideoProbeInfo = isVideoProbeInfo;
exports.isVideoProgressEvent = isVideoProgressEvent;
exports.isVideoAnalysisResult = isVideoAnalysisResult;
exports.videoCapabilities = videoCapabilities;
exports.encodeJsonFrame = encodeJsonFrame;
exports.isModelsMetadata = isModelsMetadata;
exports.MAX_HEADER_BYTES = 64 * 1024;
// Video results include per-sampled-frame metadata; allow up to 16 MiB while
// keeping a hard upper bound for malformed worker output.
exports.MAX_FRAME_BYTES = 16 * 1024 * 1024;
exports.VIDEO_MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
exports.VIDEO_MIN_DURATION_MS = 5_000;
exports.VIDEO_MAX_DURATION_MS = 60_000;
exports.VIDEO_MAX_LONG_EDGE = 1920;
exports.VIDEO_MAX_SHORT_EDGE = 1080;
exports.VIDEO_DEFAULT_SAMPLE_FPS = 5;
exports.VIDEO_SUPPORTED_SAMPLE_FPS = [2, 5, 10];
exports.VIDEO_MAX_SAMPLE_FPS = 30;
exports.VIDEO_DEFAULT_METHOD = "hysteresis";
exports.VIDEO_METHODS = [
    "voting",
    "confidence_weighted",
    "consecutive_confirmation",
    "hysteresis",
];
exports.VIDEO_MAX_ACTIVE_TASKS = 1;
exports.VIDEO_MAX_QUEUED_TASKS = 2;
exports.VIDEO_OVERALL_STATUSES = [
    "wearing_throughout",
    "not_wearing_segment",
    "not_wearing_throughout",
    "unable_to_determine",
];
function isPredictionResult(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
        return false;
    }
    const result = value;
    const { label, image_size: size, probabilities, elapsed_ms: elapsed, device, reason } = result;
    if (label !== "wearing_goggles" && label !== "not_wearing_goggles" && label !== "unable_to_determine") {
        return false;
    }
    if (!size || typeof size !== "object" || Array.isArray(size)) {
        return false;
    }
    const { width, height } = size;
    const positiveInt = (n) => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
    if (!positiveInt(width) || !positiveInt(height)
        || typeof elapsed !== "number" || !Number.isFinite(elapsed) || elapsed < 0
        || typeof device !== "string" || device.length === 0
        || (reason !== undefined && typeof reason !== "string")) {
        return false;
    }
    if (probabilities === undefined) {
        return true;
    }
    if (!probabilities || typeof probabilities !== "object" || Array.isArray(probabilities)) {
        return false;
    }
    const scores = probabilities;
    return ["wearing_goggles", "not_wearing_goggles"].every((key) => {
        const score = scores[key];
        return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
    });
}
function isRecord(value) {
    return !!value && typeof value === "object" && !Array.isArray(value);
}
function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
}
function isNonNegativeNumber(value) {
    return isFiniteNumber(value) && value >= 0;
}
function isNonNegativeInteger(value) {
    return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}
function isPositiveInteger(value) {
    return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}
function isVideoProbeInfo(value) {
    if (!isRecord(value)) {
        return false;
    }
    return isPositiveInteger(value.duration_ms)
        && isFiniteNumber(value.duration_s) && value.duration_s > 0
        && isFiniteNumber(value.fps) && value.fps > 0
        && isPositiveInteger(value.frame_count)
        && isPositiveInteger(value.width)
        && isPositiveInteger(value.height)
        && typeof value.container === "string" && value.container.length > 0;
}
function isOptionalNonEmptyString(value) {
    return value === undefined || value === null
        || (typeof value === "string" && value.length > 0);
}
function isVideoProgressEvent(value) {
    if (!isRecord(value)) {
        return false;
    }
    return typeof value.stage === "string" && value.stage.length > 0
        && isFiniteNumber(value.percent) && value.percent >= 0 && value.percent <= 100
        && isNonNegativeInteger(value.sampled_frames)
        && isNonNegativeNumber(value.timestamp_ms)
        && isNonNegativeNumber(value.duration_ms)
        && isNonNegativeInteger(value.frame_index)
        && isOptionalNonEmptyString(value.pipeline_device)
        && isOptionalNonEmptyString(value.frame_device);
}
function isVideoAnalysisResult(value) {
    if (!isRecord(value)) {
        return false;
    }
    const { video, overall, durations_ms: durationsMs, durations_s: durationsS, segments, frames, resources } = value;
    if (!isRecord(video) || !isPositiveInteger(video.duration_ms)
        || !isFiniteNumber(video.fps) || video.fps <= 0
        || !isPositiveInteger(video.width) || !isPositiveInteger(video.height)
        || !isFiniteNumber(video.sample_fps) || video.sample_fps <= 0) {
        return false;
    }
    if (!isRecord(overall)
        || !exports.VIDEO_OVERALL_STATUSES.includes(String(overall.status))
        || typeof overall.status_cn !== "string"
        || typeof overall.reason !== "string"
        || typeof overall.reason_cn !== "string") {
        return false;
    }
    for (const durations of [durationsMs, durationsS]) {
        if (!isRecord(durations)
            || !isNonNegativeNumber(durations.wearing)
            || !isNonNegativeNumber(durations.not_wearing)
            || !isNonNegativeNumber(durations.unable)) {
            return false;
        }
    }
    if (!isFiniteNumber(value.valid_coverage) || value.valid_coverage < 0 || value.valid_coverage > 1
        || !(value.valid_wearing_rate === null
            || (isFiniteNumber(value.valid_wearing_rate)
                && value.valid_wearing_rate >= 0 && value.valid_wearing_rate <= 1))
        || !isNonNegativeNumber(value.longest_unable_ms)
        || !isNonNegativeNumber(value.total_duration_ms)
        || (value.suppressed_raw_valid_frames !== undefined
            && !isNonNegativeInteger(value.suppressed_raw_valid_frames))
        || !Array.isArray(segments) || !Array.isArray(frames)
        || !isRecord(resources)
        || !isNonNegativeNumber(resources.processing_elapsed_ms)
        || !isNonNegativeInteger(resources.sampled_frames)
        || !(resources.peak_memory_mb === null || isNonNegativeNumber(resources.peak_memory_mb))
        || !isOptionalNonEmptyString(resources.requested_device)
        || !isOptionalNonEmptyString(resources.pipeline_device)) {
        return false;
    }
    if (resources.frame_device_counts !== undefined) {
        if (!isRecord(resources.frame_device_counts)
            || !Object.values(resources.frame_device_counts).every(isNonNegativeInteger)) {
            return false;
        }
    }
    if (resources.fallback !== undefined) {
        const fallback = resources.fallback;
        if (!isRecord(fallback)
            || !isNonNegativeInteger(fallback.attempted_frames)
            || !isNonNegativeInteger(fallback.adopted_frames)
            || !isNonNegativeInteger(fallback.skipped_near_blank_frames)
            || !isNonNegativeInteger(fallback.skipped_dark_frames)) {
            return false;
        }
    }
    return segments.every((segment) => isRecord(segment)
        && isNonNegativeInteger(segment.start_ms)
        && isNonNegativeInteger(segment.end_ms)
        && segment.end_ms >= segment.start_ms
        && typeof segment.status === "string");
}
function videoCapabilities() {
    return {
        max_upload_bytes: exports.VIDEO_MAX_UPLOAD_BYTES,
        min_duration_ms: exports.VIDEO_MIN_DURATION_MS,
        max_duration_ms: exports.VIDEO_MAX_DURATION_MS,
        max_long_edge: exports.VIDEO_MAX_LONG_EDGE,
        max_short_edge: exports.VIDEO_MAX_SHORT_EDGE,
        default_sample_fps: exports.VIDEO_DEFAULT_SAMPLE_FPS,
        supported_sample_fps: [...exports.VIDEO_SUPPORTED_SAMPLE_FPS],
        max_sample_fps: exports.VIDEO_MAX_SAMPLE_FPS,
        default_method: exports.VIDEO_DEFAULT_METHOD,
        methods: [...exports.VIDEO_METHODS],
        max_active_tasks: exports.VIDEO_MAX_ACTIVE_TASKS,
        max_queued_tasks: exports.VIDEO_MAX_QUEUED_TASKS,
    };
}
function encodeJsonFrame(value) {
    const content = Buffer.from(JSON.stringify(value), "utf8");
    const prefix = Buffer.allocUnsafe(4);
    prefix.writeUInt32BE(content.length, 0);
    return Buffer.concat([prefix, content]);
}
function isOptionalNonEmptyMetadataString(value) {
    return value === undefined || (typeof value === "string" && value.length > 0);
}
function isModelsMetadata(value) {
    if (!value || typeof value !== "object") {
        return false;
    }
    const candidate = value;
    return Array.isArray(candidate.models)
        && candidate.models.every((model) => model
            && typeof model.id === "string"
            && typeof model.name === "string"
            && typeof model.run_name === "string"
            && typeof model.note === "string"
            && isOptionalNonEmptyMetadataString(model.version)
            && isOptionalNonEmptyMetadataString(model.training_dataset)
            && isOptionalNonEmptyMetadataString(model.device)
            && isOptionalNonEmptyMetadataString(model.status))
        && Number.isSafeInteger(candidate.max_upload_bytes)
        && candidate.max_upload_bytes > 0;
}
/** Incremental decoder that keeps partial frames between chunks. */
class FrameDecoder {
    pending = Buffer.alloc(0);
    push(chunk) {
        this.pending = this.pending.length ? Buffer.concat([this.pending, chunk]) : chunk;
        const frames = [];
        while (this.pending.length >= 4) {
            const length = this.pending.readUInt32BE(0);
            if (length <= 0 || length > exports.MAX_FRAME_BYTES) {
                throw new Error(`invalid worker frame length ${length}`);
            }
            if (this.pending.length < 4 + length) {
                break;
            }
            const content = this.pending.subarray(4, 4 + length).toString("utf8");
            this.pending = this.pending.subarray(4 + length);
            let value;
            try {
                value = JSON.parse(content);
            }
            catch {
                throw new Error("invalid worker frame JSON");
            }
            frames.push(value);
        }
        return frames;
    }
}
exports.FrameDecoder = FrameDecoder;
