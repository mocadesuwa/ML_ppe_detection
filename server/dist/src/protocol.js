"use strict";
/** Length-prefixed JSON frames shared with the Python stdio worker. */
Object.defineProperty(exports, "__esModule", { value: true });
exports.FrameDecoder = exports.MAX_FRAME_BYTES = exports.MAX_HEADER_BYTES = void 0;
exports.isPredictionResult = isPredictionResult;
exports.encodeJsonFrame = encodeJsonFrame;
exports.isModelsMetadata = isModelsMetadata;
exports.MAX_HEADER_BYTES = 64 * 1024;
// Allow up to 16 MiB for result frames while keeping a hard upper bound for
// malformed worker output.
exports.MAX_FRAME_BYTES = 16 * 1024 * 1024;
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
