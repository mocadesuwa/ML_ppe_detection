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

export interface PredictionResult {
  label: "wearing_goggles" | "not_wearing_goggles" | "unable_to_determine";
  reason?: string;
  probabilities?: { wearing_goggles: number; not_wearing_goggles: number };
  image_size: { width: number; height: number };
  elapsed_ms: number;
  device: string;
  [key: string]: unknown;
}

export function isPredictionResult(value: unknown): value is PredictionResult {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return false;
  }
  const result = value as Record<string, unknown>;
  const { label, image_size: size, probabilities, elapsed_ms: elapsed, device, reason } = result;
  if (label !== "wearing_goggles" && label !== "not_wearing_goggles" && label !== "unable_to_determine") {
    return false;
  }
  if (!size || typeof size !== "object" || Array.isArray(size)) {
    return false;
  }
  const { width, height } = size as Record<string, unknown>;
  const positiveInt = (n: unknown): boolean => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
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
  const scores = probabilities as Record<string, unknown>;
  return ["wearing_goggles", "not_wearing_goggles"].every((key) => {
    const score = scores[key];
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
