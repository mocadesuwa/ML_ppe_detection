"use strict";
/** Length-prefixed JSON frames shared with the Python stdio worker. */
Object.defineProperty(exports, "__esModule", { value: true });
exports.FrameDecoder = exports.MAX_EYE_PATCH_BYTES = exports.MAX_EYE_PATCH_BASE64_CHARS = exports.MAX_FRAME_BYTES = exports.MAX_HEADER_BYTES = void 0;
exports.isPredictionResult = isPredictionResult;
exports.encodeJsonFrame = encodeJsonFrame;
exports.isModelsMetadata = isModelsMetadata;
exports.MAX_HEADER_BYTES = 64 * 1024;
// Allow up to 16 MiB for result frames while keeping a hard upper bound for
// malformed worker output.
exports.MAX_FRAME_BYTES = 16 * 1024 * 1024;
exports.MAX_EYE_PATCH_BASE64_CHARS = 512 * 1024;
exports.MAX_EYE_PATCH_BYTES = 384 * 1024;
const MAX_EYE_PATCH_SIDE = 2048;
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const BASE64_PATTERN = /^[A-Za-z0-9+/]+={0,2}$/;
const THRESHOLD_KEYS = ["wearing", "not_wearing", "reverse_wearing_protection"];
function isRecord(value) {
    return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}
function hasOnlyKeys(record, keys) {
    const actual = Object.keys(record);
    return actual.length === keys.length
        && keys.every((key) => Object.prototype.hasOwnProperty.call(record, key));
}
function isBoxWithin(value, width, height) {
    if (!Array.isArray(value) || value.length !== 4) {
        return false;
    }
    const [left, top, right, bottom] = value;
    for (const coordinate of [left, top, right, bottom]) {
        if (typeof coordinate !== "number" || !Number.isSafeInteger(coordinate)) {
            return false;
        }
    }
    return left >= 0 && top >= 0
        && right <= width && bottom <= height
        && left < right && top < bottom;
}
function isEyePatch(value) {
    if (!isRecord(value) || !hasOnlyKeys(value, ["mime", "width", "height", "base64"])) {
        return false;
    }
    const { mime, width, height, base64 } = value;
    if (mime !== "image/png"
        || typeof width !== "number" || !Number.isSafeInteger(width)
        || width <= 0 || width > MAX_EYE_PATCH_SIDE
        || typeof height !== "number" || !Number.isSafeInteger(height)
        || height <= 0 || height > MAX_EYE_PATCH_SIDE) {
        return false;
    }
    if (typeof base64 !== "string" || base64.length === 0
        || base64.length > exports.MAX_EYE_PATCH_BASE64_CHARS
        || base64.length % 4 !== 0 || !BASE64_PATTERN.test(base64)) {
        return false;
    }
    const decoded = Buffer.from(base64, "base64");
    if (decoded.length === 0 || decoded.length > exports.MAX_EYE_PATCH_BYTES
        || decoded.toString("base64") !== base64) {
        return false;
    }
    if (decoded.length < PNG_SIGNATURE.length) {
        return false;
    }
    return PNG_SIGNATURE.every((byte, index) => decoded[index] === byte);
}
function isThresholds(value) {
    if (!isRecord(value) || !hasOnlyKeys(value, THRESHOLD_KEYS)) {
        return false;
    }
    return THRESHOLD_KEYS.every((key) => {
        const score = value[key];
        return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
    });
}
function hasValidExplainMetadata(result, width, height) {
    const faceBox = result.face_box;
    const eyeRegionBox = result.eye_region_box;
    const eyePatch = result.eye_patch;
    const thresholds = result.thresholds;
    if (faceBox !== undefined && faceBox !== null && !isBoxWithin(faceBox, width, height)) {
        return false;
    }
    if (eyeRegionBox !== undefined && eyeRegionBox !== null
        && !isBoxWithin(eyeRegionBox, width, height)) {
        return false;
    }
    const hasFaceBox = faceBox !== undefined && faceBox !== null;
    const hasEyeRegionBox = eyeRegionBox !== undefined && eyeRegionBox !== null;
    if (hasEyeRegionBox && !hasFaceBox) {
        return false;
    }
    if (eyeRegionBox === null && hasFaceBox) {
        return false;
    }
    if (eyePatch !== undefined && eyePatch !== null) {
        if (!hasFaceBox || !hasEyeRegionBox || !isEyePatch(eyePatch)) {
            return false;
        }
    }
    if (thresholds !== undefined && thresholds !== null && !isThresholds(thresholds)) {
        return false;
    }
    return true;
}
function isPredictionResult(value) {
    if (!isRecord(value)) {
        return false;
    }
    const result = value;
    const { label, image_size: size, probabilities, elapsed_ms: elapsed, device, reason } = result;
    if (label !== "wearing_goggles" && label !== "not_wearing_goggles" && label !== "unable_to_determine") {
        return false;
    }
    if (!isRecord(size)) {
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
    if (!hasValidExplainMetadata(result, width, height)) {
        return false;
    }
    if (probabilities === undefined) {
        return true;
    }
    if (!isRecord(probabilities)) {
        return false;
    }
    return ["wearing_goggles", "not_wearing_goggles"].every((key) => {
        const score = probabilities[key];
        return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
    });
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
