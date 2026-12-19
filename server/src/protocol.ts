/** Length-prefixed JSON frames shared with the Python stdio worker. */

export const MAX_HEADER_BYTES = 64 * 1024;
// Allow up to 16 MiB for result frames while keeping a hard upper bound for
// malformed worker output.
export const MAX_FRAME_BYTES = 16 * 1024 * 1024;

export interface ModelInfo {
  id: string;
  name: string;
  run_name: string;
  note: string;
  version?: string;
  training_dataset?: string;
  device?: string;
  status?: string;
}

export interface ModelsMetadata {
  models: ModelInfo[];
  max_upload_bytes: number;
}

export type BoxTuple = [number, number, number, number];

export interface EyePatch {
  mime: "image/png";
  width: number;
  height: number;
  base64: string;
}

export interface DecisionThresholds {
  wearing: number;
  not_wearing: number;
  reverse_wearing_protection: number;
}

export interface PredictionResult {
  label: "wearing_goggles" | "not_wearing_goggles" | "unable_to_determine";
  reason?: string;
  probabilities?: { wearing_goggles: number; not_wearing_goggles: number };
  image_size: { width: number; height: number };
  elapsed_ms: number;
  device: string;
  face_box?: BoxTuple | null;
  eye_region_box?: BoxTuple | null;
  eye_patch?: EyePatch | null;
  thresholds?: DecisionThresholds | null;
  [key: string]: unknown;
}

export const MAX_EYE_PATCH_BASE64_CHARS = 512 * 1024;
export const MAX_EYE_PATCH_BYTES = 384 * 1024;
const MAX_EYE_PATCH_SIDE = 2048;
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;
const BASE64_PATTERN = /^[A-Za-z0-9+/]+={0,2}$/;
const THRESHOLD_KEYS = ["wearing", "not_wearing", "reverse_wearing_protection"] as const;

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function hasOnlyKeys(record: Record<string, unknown>, keys: readonly string[]): boolean {
  const actual = Object.keys(record);
  return actual.length === keys.length
    && keys.every((key) => Object.prototype.hasOwnProperty.call(record, key));
}

function isBoxWithin(value: unknown, width: number, height: number): value is BoxTuple {
  if (!Array.isArray(value) || value.length !== 4) {
    return false;
  }
  const [left, top, right, bottom] = value as unknown[];
  for (const coordinate of [left, top, right, bottom]) {
    if (typeof coordinate !== "number" || !Number.isSafeInteger(coordinate)) {
      return false;
    }
  }
  return (left as number) >= 0 && (top as number) >= 0
    && (right as number) <= width && (bottom as number) <= height
    && (left as number) < (right as number) && (top as number) < (bottom as number);
}

function isEyePatch(value: unknown): value is EyePatch {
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
      || base64.length > MAX_EYE_PATCH_BASE64_CHARS
      || base64.length % 4 !== 0 || !BASE64_PATTERN.test(base64)) {
    return false;
  }
  const decoded = Buffer.from(base64, "base64");
  if (decoded.length === 0 || decoded.length > MAX_EYE_PATCH_BYTES
      || decoded.toString("base64") !== base64) {
    return false;
  }
  if (decoded.length < PNG_SIGNATURE.length) {
    return false;
  }
  return PNG_SIGNATURE.every((byte, index) => decoded[index] === byte);
}

function isThresholds(value: unknown): value is DecisionThresholds {
  if (!isRecord(value) || !hasOnlyKeys(value, THRESHOLD_KEYS)) {
    return false;
  }
  return THRESHOLD_KEYS.every((key) => {
    const score = value[key];
    return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
  });
}

function hasValidExplainMetadata(
  result: Record<string, unknown>,
  width: number,
  height: number,
): boolean {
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

export function isPredictionResult(value: unknown): value is PredictionResult {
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
  const positiveInt = (n: unknown): n is number => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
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

export interface ReadyMessage {
  type: "ready";
  metadata: ModelsMetadata;
}

export interface MetadataResultMessage {
  type: "metadata_result";
  id: string;
  status: number;
  metadata: ModelsMetadata;
}

export interface ResultMessage {
  type: "result";
  id: string;
  status: number;
  body: PredictionResult;
}

export interface ErrorMessage {
  type: "error";
  id: string;
  status: number;
  error: string;
  code?: string;
}

export type WorkerMessage =
  | ReadyMessage
  | MetadataResultMessage
  | ResultMessage
  | ErrorMessage;

export function encodeJsonFrame(value: unknown): Buffer {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.allocUnsafe(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
}

function isOptionalNonEmptyMetadataString(value: unknown): boolean {
  return value === undefined || (typeof value === "string" && value.length > 0);
}

export function isModelsMetadata(value: unknown): value is ModelsMetadata {
  if (!value || typeof value !== "object") {
    return false;
  }
  const candidate = value as Partial<ModelsMetadata>;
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
    && (candidate.max_upload_bytes as number) > 0;
}

/** Incremental decoder that keeps partial frames between chunks. */
export class FrameDecoder {
  private pending: Buffer<ArrayBufferLike> = Buffer.alloc(0);

  push(chunk: Buffer): unknown[] {
    this.pending = this.pending.length ? Buffer.concat([this.pending, chunk]) : chunk;
    const frames: unknown[] = [];
    while (this.pending.length >= 4) {
      const length = this.pending.readUInt32BE(0);
      if (length <= 0 || length > MAX_FRAME_BYTES) {
        throw new Error(`invalid worker frame length ${length}`);
      }
      if (this.pending.length < 4 + length) {
        break;
      }
      const content = this.pending.subarray(4, 4 + length).toString("utf8");
      this.pending = this.pending.subarray(4 + length);
      let value: unknown;
      try {
        value = JSON.parse(content);
      } catch {
        throw new Error("invalid worker frame JSON");
      }
      frames.push(value);
    }
    return frames;
  }
}
