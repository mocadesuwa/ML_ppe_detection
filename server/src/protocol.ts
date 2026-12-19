/** Length-prefixed JSON frames shared with the Python stdio worker. */

export const MAX_HEADER_BYTES = 64 * 1024;
// Video results include per-sampled-frame metadata; allow up to 16 MiB while
// keeping a hard upper bound for malformed worker output.
export const MAX_FRAME_BYTES = 16 * 1024 * 1024;

export const VIDEO_MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
export const VIDEO_MIN_DURATION_MS = 5_000;
export const VIDEO_MAX_DURATION_MS = 60_000;
export const VIDEO_MAX_LONG_EDGE = 1920;
export const VIDEO_MAX_SHORT_EDGE = 1080;
export const VIDEO_DEFAULT_SAMPLE_FPS = 5;
export const VIDEO_SUPPORTED_SAMPLE_FPS = [2, 5, 10] as const;
export const VIDEO_MAX_SAMPLE_FPS = 30;
export const VIDEO_DEFAULT_METHOD = "hysteresis";
export const VIDEO_METHODS = [
  "voting",
  "confidence_weighted",
  "consecutive_confirmation",
  "hysteresis",
] as const;
export const VIDEO_MAX_ACTIVE_TASKS = 1;
export const VIDEO_MAX_QUEUED_TASKS = 2;
export const VIDEO_OVERALL_STATUSES = [
  "wearing_throughout",
  "not_wearing_segment",
  "not_wearing_throughout",
  "unable_to_determine",
] as const;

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

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isNonNegativeNumber(value: unknown): value is number {
  return isFiniteNumber(value) && value >= 0;
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}

export interface VideoProbeInfo {
  duration_ms: number;
  duration_s: number;
  fps: number;
  frame_count: number;
  width: number;
  height: number;
  container: string;
}

export function isVideoProbeInfo(value: unknown): value is VideoProbeInfo {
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

export interface VideoProgressEvent {
  stage: string;
  percent: number;
  sampled_frames: number;
  timestamp_ms: number;
  duration_ms: number;
  frame_index: number;
  pipeline_device?: string | null;
  frame_device?: string | null;
}

function isOptionalNonEmptyString(value: unknown): boolean {
  return value === undefined || value === null
    || (typeof value === "string" && value.length > 0);
}

export function isVideoProgressEvent(value: unknown): value is VideoProgressEvent {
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

export interface VideoOverallResult {
  status: typeof VIDEO_OVERALL_STATUSES[number];
  status_cn: string;
  reason: string;
  reason_cn: string;
}

export interface VideoSegmentResult {
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  start_s: number;
  end_s: number;
  duration_s: number;
  status: string;
  status_cn: string;
  reason: string;
  reason_cn: string;
  reasons: string[];
  evidence_frames: number[];
  [key: string]: unknown;
}

export interface VideoAnalysisResult {
  video: {
    duration_ms: number;
    duration_s: number;
    fps: number;
    frame_count: number;
    width: number;
    height: number;
    container: string;
    sample_fps: number;
    [key: string]: unknown;
  };
  sample_fps: number;
  overall: VideoOverallResult;
  durations_ms: { wearing: number; not_wearing: number; unable: number; [key: string]: number };
  durations_s: { wearing: number; not_wearing: number; unable: number; [key: string]: number };
  valid_coverage: number;
  valid_wearing_rate: number | null;
  longest_unable_ms: number;
  total_duration_ms: number;
  suppressed_raw_valid_frames?: number;
  suppressed_raw_valid_by_status?: { wearing: number; not_wearing: number };
  suppressed_raw_valid?: Array<{
    timestamp_ms: number;
    status: string;
    reason: string;
    resolved_reason: string;
  }>;
  segments: VideoSegmentResult[];
  frames: Array<Record<string, unknown>>;
  resources: {
    processing_elapsed_ms: number;
    peak_memory_mb: number | null;
    sampled_frames: number;
    requested_device?: string | null;
    pipeline_device?: string | null;
    frame_device_counts?: Record<string, number>;
    fallback?: {
      attempted_frames: number;
      adopted_frames: number;
      skipped_near_blank_frames: number;
      skipped_dark_frames: number;
    };
  };
  [key: string]: unknown;
}

export function isVideoAnalysisResult(value: unknown): value is VideoAnalysisResult {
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
      || !(VIDEO_OVERALL_STATUSES as readonly string[]).includes(String(overall.status))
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

export interface VideoCapabilities {
  max_upload_bytes: number;
  min_duration_ms: number;
  max_duration_ms: number;
  max_long_edge: number;
  max_short_edge: number;
  default_sample_fps: number;
  supported_sample_fps: number[];
  max_sample_fps: number;
  default_method: string;
  methods: string[];
  max_active_tasks: number;
  max_queued_tasks: number;
}

export function videoCapabilities(): VideoCapabilities {
  return {
    max_upload_bytes: VIDEO_MAX_UPLOAD_BYTES,
    min_duration_ms: VIDEO_MIN_DURATION_MS,
    max_duration_ms: VIDEO_MAX_DURATION_MS,
    max_long_edge: VIDEO_MAX_LONG_EDGE,
    max_short_edge: VIDEO_MAX_SHORT_EDGE,
    default_sample_fps: VIDEO_DEFAULT_SAMPLE_FPS,
    supported_sample_fps: [...VIDEO_SUPPORTED_SAMPLE_FPS],
    max_sample_fps: VIDEO_MAX_SAMPLE_FPS,
    default_method: VIDEO_DEFAULT_METHOD,
    methods: [...VIDEO_METHODS],
    max_active_tasks: VIDEO_MAX_ACTIVE_TASKS,
    max_queued_tasks: VIDEO_MAX_QUEUED_TASKS,
  };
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

export interface VideoProbeResultMessage {
  type: "video_probe_result";
  id: string;
  status: number;
  metadata: VideoProbeInfo;
}

export interface VideoProgressMessage {
  type: "video_progress";
  id: string;
  event: VideoProgressEvent;
}

export interface VideoResultMessage {
  type: "video_result";
  id: string;
  status: number;
  body: VideoAnalysisResult;
}

export interface VideoCancelledMessage {
  type: "video_cancelled";
  id: string;
}

export type WorkerMessage =
  | ReadyMessage
  | MetadataResultMessage
  | ResultMessage
  | ErrorMessage
  | VideoProbeResultMessage
  | VideoProgressMessage
  | VideoResultMessage
  | VideoCancelledMessage;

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
