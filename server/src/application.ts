import {
  ModelsMetadata,
  PredictionResult,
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
