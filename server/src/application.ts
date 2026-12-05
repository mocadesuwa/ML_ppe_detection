import { ModelsMetadata, PredictionResult } from "./protocol";

/** Error whose HTTP status and message can be returned unchanged. */
export class ApplicationError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApplicationError";
    this.status = status;
  }
}

export interface DemoApplication {
  metadata(): ModelsMetadata;
  predict(modelId: string, content: Buffer, signal?: AbortSignal): Promise<PredictionResult>;
}
