import {
  ModelsMetadata,
  PredictionResult,
  VideoAnalysisResult,
  VideoProbeInfo,
  VideoProgressEvent,
} from "./protocol";

/** Error whose HTTP status and message can be returned unchanged. */
export class ApplicationError extends Error {
  readonly status: number;
  readonly code?: string;

  constructor(status: number, message: string, code?: string) {
    super(message);
    this.name = "ApplicationError";
    this.status = status;
    this.code = code;
  }
}

export interface DemoApplication {
  metadata(): ModelsMetadata;
  queryMetadata?(): Promise<ModelsMetadata>;
  predict(modelId: string, content: Buffer, signal?: AbortSignal): Promise<PredictionResult>;
}

export interface VideoAnalysisOptions {
  sampleFps: number;
  method: string;
}

export interface VideoAnalysisHandlers {
  onProgress: (event: VideoProgressEvent) => void;
  onResult: (result: VideoAnalysisResult) => void;
  onError: (error: Error) => void;
  onCancelled: () => void;
}

export interface VideoAnalysisHandle {
  readonly id: string;
  /** Resolves after the worker has stopped the task (cancelled or terminal). */
  cancel(): Promise<void>;
}

/** Backend side of the local video task endpoints. */
export interface VideoBackend {
  probeVideo(path: string, signal?: AbortSignal): Promise<VideoProbeInfo>;
  startVideoAnalysis(
    id: string,
    path: string,
    options: VideoAnalysisOptions,
    handlers: VideoAnalysisHandlers,
  ): VideoAnalysisHandle;
}
