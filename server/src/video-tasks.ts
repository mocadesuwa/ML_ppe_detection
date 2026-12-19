import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  ApplicationError,
  VideoAnalysisHandlers,
  VideoAnalysisOptions,
  VideoBackend,
} from "./application";
import {
  VideoAnalysisResult,
  VideoProbeInfo,
  VideoProgressEvent,
  VIDEO_MAX_ACTIVE_TASKS,
  VIDEO_MAX_QUEUED_TASKS,
} from "./protocol";

export type VideoTaskStatus = "queued" | "processing" | "succeeded" | "failed" | "cancelled";

export interface VideoTaskError {
  code?: string;
  message: string;
}

export interface VideoTaskSnapshot {
  task_id: string;
  status: VideoTaskStatus;
  queue_position: number | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  elapsed_ms: number;
  sample_fps: number;
  method: string;
  progress: VideoProgressEvent;
  video: VideoProbeInfo;
  result: VideoAnalysisResult | null;
  error: VideoTaskError | null;
}

interface TaskRecord {
  id: string;
  status: VideoTaskStatus;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  sampleFps: number;
  method: string;
  progress: VideoProgressEvent;
  video: VideoProbeInfo;
  directory: string;
  filePath: string;
  result: VideoAnalysisResult | null;
  error: VideoTaskError | null;
  handle: { cancel(): Promise<void> } | null;
  finishPromise: Promise<void> | null;
  cancelRequested: boolean;
  resolveTerminal: () => void;
  terminalPromise: Promise<void>;
}

export interface VideoTaskManagerOptions {
  backend: VideoBackend;
  tempParent?: string;
  log?: (message: string) => void;
}

export interface RegisterVideoTaskInput {
  directory: string;
  filePath: string;
  video: VideoProbeInfo;
  options: VideoAnalysisOptions;
}

// Keep only the most recent terminal task records (including their results) so
// finished videos cannot grow the in-memory Map without bound. Active and queued
// tasks are never evicted.
const MAX_TERMINAL_TASKS = 16;

const INITIAL_PROGRESS = (durationMs: number): VideoProgressEvent => ({
  stage: "queued",
  percent: 0,
  sampled_frames: 0,
  timestamp_ms: 0,
  duration_ms: durationMs,
  frame_index: 0,
});

export class VideoTaskManager {
  private readonly backend: VideoBackend;
  private readonly log?: (message: string) => void;
  private readonly maxQueued = VIDEO_MAX_QUEUED_TASKS;
  readonly tempRoot: string;
  private active: TaskRecord | null = null;
  private readonly queue: TaskRecord[] = [];
  private readonly tasks = new Map<string, TaskRecord>();
  private readonly terminalOrder: string[] = [];
  private activeUploads = 0;
  private readonly uploadWaiters: Array<() => void> = [];
  private shuttingDown = false;
  private shutdownPromise: Promise<void> | null = null;

  constructor(options: VideoTaskManagerOptions) {
    this.backend = options.backend;
    this.log = options.log;
    const parent = options.tempParent ?? tmpdir();
    mkdirSync(parent, { recursive: true });
    this.tempRoot = mkdtempSync(join(parent, "goggles-video-"));
  }

  /** Reserve one of the bounded active/queued/upload slots. */
  tryReserveUpload(): boolean {
    if (this.shuttingDown) {
      return false;
    }
    const total = (this.active ? 1 : 0) + this.queue.length + this.activeUploads;
    if (total >= VIDEO_MAX_ACTIVE_TASKS + this.maxQueued) {
      return false;
    }
    this.activeUploads += 1;
    return true;
  }

  releaseUploadReservation(): void {
    if (this.activeUploads > 0) {
      this.activeUploads -= 1;
    }
    this.notifyUploadWaiters();
  }

  createUploadDirectory(): { directory: string; filePath: string } {
    if (this.shuttingDown) {
      throw new ApplicationError(503, "服务正在关闭，无法创建视频任务。");
    }
    const directory = mkdtempSync(join(this.tempRoot, "task-"));
    const filePath = join(directory, `upload-${randomUUID()}.mp4`);
    return { directory, filePath };
  }

  async discardDirectory(directory: string): Promise<void> {
    await this.removeDirectory(directory);
  }

  registerTask(input: RegisterVideoTaskInput): VideoTaskSnapshot {
    if (this.activeUploads > 0) {
      this.activeUploads -= 1;
      this.notifyUploadWaiters();
    }
    let resolveTerminal!: () => void;
    const terminalPromise = new Promise<void>((resolve) => {
      resolveTerminal = resolve;
    });
    const record: TaskRecord = {
      id: randomUUID(),
      status: "queued",
      createdAt: Date.now(),
      startedAt: null,
      finishedAt: null,
      sampleFps: input.options.sampleFps,
      method: input.options.method,
      progress: INITIAL_PROGRESS(input.video.duration_ms),
      video: input.video,
      directory: input.directory,
      filePath: input.filePath,
      result: null,
      error: null,
      handle: null,
      finishPromise: null,
      cancelRequested: false,
      resolveTerminal,
      terminalPromise,
    };
    this.tasks.set(record.id, record);
    this.queue.push(record);
    this.dispatch();
    return this.snapshot(record);
  }

  getTask(id: string): VideoTaskSnapshot | null {
    const record = this.tasks.get(id);
    return record ? this.snapshot(record) : null;
  }

  async cancelTask(id: string): Promise<VideoTaskSnapshot | null> {
    const record = this.tasks.get(id);
    if (!record) {
      return null;
    }
    if (record.status === "queued" && !record.finishPromise) {
      const index = this.queue.indexOf(record);
      if (index !== -1) {
        this.queue.splice(index, 1);
      }
      record.cancelRequested = true;
      await this.finishRecord(record, "cancelled");
      return this.snapshot(record);
    }
    if (record.status === "processing") {
      record.cancelRequested = true;
      if (record.handle) {
        void record.handle.cancel().catch((error: Error) => {
          this.log?.(`video: cancel request failed: ${error.message}`);
        });
      }
      await record.terminalPromise;
      return this.snapshot(record);
    }
    return this.snapshot(record);
  }

  /** Stop accepting tasks, cancel running work, and remove all temp files. */
  shutdown(): Promise<void> {
    if (this.shutdownPromise) {
      return this.shutdownPromise;
    }
    this.shuttingDown = true;
    this.shutdownPromise = (async () => {
      await this.waitForUploads();
      const queued = this.queue.splice(0, this.queue.length);
      const finishing: Promise<void>[] = [];
      for (const record of queued) {
        record.cancelRequested = true;
        finishing.push(this.finishRecord(record, "cancelled"));
      }
      if (this.active) {
        const record = this.active;
        record.cancelRequested = true;
        if (record.handle) {
          try {
            void record.handle.cancel().catch((error: Error) => {
              this.log?.(`video: shutdown cancel failed: ${error.message}`);
            });
          } catch (error) {
            this.log?.(`video: shutdown cancel failed: ${(error as Error).message}`);
          }
        }
        finishing.push(record.terminalPromise);
      }
      await Promise.all(finishing);
      await this.removeDirectory(this.tempRoot);
    })();
    return this.shutdownPromise;
  }

  private snapshot(record: TaskRecord): VideoTaskSnapshot {
    let queuePosition: number | null = null;
    if (record.status === "queued") {
      const index = this.queue.indexOf(record);
      queuePosition = index >= 0 ? index + 1 : null;
    }
    const end = record.finishedAt ?? Date.now();
    const elapsed = record.startedAt === null ? 0 : Math.max(0, end - record.startedAt);
    return {
      task_id: record.id,
      status: record.status,
      queue_position: queuePosition,
      created_at: new Date(record.createdAt).toISOString(),
      started_at: record.startedAt === null ? null : new Date(record.startedAt).toISOString(),
      finished_at: record.finishedAt === null ? null : new Date(record.finishedAt).toISOString(),
      elapsed_ms: Math.round(elapsed),
      sample_fps: record.sampleFps,
      method: record.method,
      progress: { ...record.progress },
      video: { ...record.video },
      result: record.result,
      error: record.error ? { ...record.error } : null,
    };
  }

  private dispatch(): void {
    if (this.shuttingDown || this.active) {
      return;
    }
    while (this.queue.length > 0) {
      const record = this.queue.shift()!;
      if (record.status !== "queued" || record.finishPromise) {
        continue;
      }
      this.active = record;
      record.status = "processing";
      record.startedAt = Date.now();
      // The engine's first event is "validating"; do not report the queued
      // stage while the task is already processing and waiting for it.
      record.progress = { ...record.progress, stage: "validating" };
      const handlers: VideoAnalysisHandlers = {
        onProgress: (event) => {
          if (record.finishPromise || record.status !== "processing") {
            return;
          }
          record.progress = { ...event };
        },
        onResult: (result) => {
          if (record.finishPromise) {
            return;
          }
          if (record.progress.stage !== "completed") {
            record.progress = {
              stage: "completed",
              percent: 100,
              sampled_frames: result.frames.length,
              timestamp_ms: result.video.duration_ms,
              duration_ms: result.video.duration_ms,
              frame_index: 0,
            };
          }
          void this.finishRecord(record, "succeeded", result);
        },
        onError: (error) => {
          if (record.finishPromise) {
            return;
          }
          const detail = this.describeError(error);
          void this.finishRecord(record, "failed", undefined, detail);
        },
        onCancelled: () => {
          if (record.finishPromise) {
            return;
          }
          void this.finishRecord(record, "cancelled");
        },
      };
      try {
        record.handle = this.backend.startVideoAnalysis(
          record.id,
          record.filePath,
          { sampleFps: record.sampleFps, method: record.method },
          handlers,
        );
      } catch (error) {
        const detail = this.describeError(error);
        void this.finishRecord(record, "failed", undefined, detail);
      }
      break;
    }
  }

  private describeError(error: unknown): VideoTaskError {
    if (error instanceof ApplicationError) {
      return {
        message: error.message,
        ...(error.code ? { code: error.code } : {}),
      };
    }
    this.log?.(`video: unexpected task failure: ${(error as Error)?.message ?? String(error)}`);
    return {
      code: "analysis_failed",
      message: "视频分析失败，请检查服务窗口中的提示。",
    };
  }

  private finishRecord(
    record: TaskRecord,
    outcome: "succeeded" | "failed" | "cancelled",
    result?: VideoAnalysisResult,
    error?: VideoTaskError,
  ): Promise<void> {
    if (record.finishPromise) {
      return record.finishPromise;
    }
    record.finishPromise = (async () => {
      await this.removeDirectory(record.directory);
      record.finishedAt = Date.now();
      if (outcome === "succeeded") {
        record.result = result ?? null;
      }
      if (outcome === "failed") {
        record.error = error ?? { code: "analysis_failed", message: "视频分析失败，请检查服务窗口中的提示。" };
      }
      record.status = outcome;
      if (this.active === record) {
        this.active = null;
      }
      record.handle = null;
      this.recordTerminal(record);
      record.resolveTerminal();
      this.dispatch();
    })();
    return record.finishPromise;
  }

  private recordTerminal(record: TaskRecord): void {
    this.terminalOrder.push(record.id);
    while (this.terminalOrder.length > MAX_TERMINAL_TASKS) {
      const oldestId = this.terminalOrder.shift();
      if (oldestId === undefined) {
        break;
      }
      const oldest = this.tasks.get(oldestId);
      if (oldest && this.isTerminalStatus(oldest.status)) {
        this.tasks.delete(oldestId);
      }
    }
  }

  private isTerminalStatus(status: VideoTaskStatus): boolean {
    return status === "succeeded" || status === "failed" || status === "cancelled";
  }

  private async removeDirectory(directory: string): Promise<void> {
    try {
      await rm(directory, {
        recursive: true,
        force: true,
        maxRetries: 10,
        retryDelay: 100,
      });
    } catch (error) {
      this.log?.(`video: cannot remove temporary directory: ${(error as Error).message}`);
    }
  }

  private notifyUploadWaiters(): void {
    if (this.activeUploads !== 0) {
      return;
    }
    const waiters = this.uploadWaiters.splice(0, this.uploadWaiters.length);
    for (const resolve of waiters) {
      resolve();
    }
  }

  private waitForUploads(): Promise<void> {
    if (this.activeUploads === 0) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve) => {
      this.uploadWaiters.push(resolve);
    });
  }
}
