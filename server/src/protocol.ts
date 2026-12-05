/** Length-prefixed JSON frames shared with the Python stdio worker. */

export const MAX_HEADER_BYTES = 64 * 1024;
export const MAX_FRAME_BYTES = 1024 * 1024;

export interface ModelInfo {
  id: string;
  name: string;
  run_name: string;
  note: string;
}

export interface ModelsMetadata {
  models: ModelInfo[];
  max_upload_bytes: number;
}

export interface PredictionResult {
  [key: string]: unknown;
}

export interface ReadyMessage {
  type: "ready";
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
}

export type WorkerMessage = ReadyMessage | ResultMessage | ErrorMessage;

export function encodeJsonFrame(value: unknown): Buffer {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.allocUnsafe(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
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
      && typeof model.note === "string")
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
