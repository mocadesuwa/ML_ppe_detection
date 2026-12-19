import { randomUUID } from "node:crypto";
import { ChildProcessWithoutNullStreams, spawn, spawnSync } from "node:child_process";

import {
  ApplicationError,
  DemoApplication,
  VideoAnalysisHandle,
  VideoAnalysisHandlers,
  VideoAnalysisOptions,
  VideoBackend,
} from "./application";
import {
  FrameDecoder,
  isModelsMetadata,
  isPredictionResult,
  isVideoAnalysisResult,
  isVideoProbeInfo,
  isVideoProgressEvent,
  ModelsMetadata,
  PredictionResult,
  VideoAnalysisResult,
  VideoProbeInfo,
  encodeJsonFrame,
} from "./protocol";

export interface InferenceWorkerOptions {
  command: string;
  args: string[];
  cwd: string;
  env?: NodeJS.ProcessEnv;
  handshakeTimeoutMs?: number;
  log?: (message: string) => void;
  onUnexpectedExit?: (message: string) => void;
}

interface PendingRequest {
  resolve: (value: PredictionResult) => void;
  reject: (error: Error) => void;
  cleanup: () => void;
}

interface MetadataPendingRequest {
  resolve: (value: ModelsMetadata) => void;
  reject: (error: Error) => void;
}

interface ProbePendingRequest {
  resolve: (value: VideoProbeInfo) => void;
  reject: (error: Error) => void;
  cleanup: () => void;
}

interface VideoPendingRequest {
  handlers: VideoAnalysisHandlers;
  settled: Promise<void>;
  resolveSettled: () => void;
  cancelSent: boolean;
}

const DEFAULT_HANDSHAKE_TIMEOUT_MS = 60_000;
const STOP_TIMEOUT_MS = 5_000;

export class InferenceWorker implements DemoApplication, VideoBackend {
  private readonly child: ChildProcessWithoutNullStreams;
  private readonly decoder = new FrameDecoder();
  private readonly pending = new Map<string, PendingRequest>();
  private readonly metadataPending = new Map<string, MetadataPendingRequest>();
  private readonly probePending = new Map<string, ProbePendingRequest>();
  private readonly videoPending = new Map<string, VideoPendingRequest>();
  private readonly exitPromise: Promise<{ code: number | null; signal: NodeJS.Signals | null }>;
  private readonly readyPromise: Promise<ModelsMetadata>;
  private resolveReady!: (metadata: ModelsMetadata) => void;
  private rejectReady!: (error: Error) => void;
  private resolveExit!: (value: { code: number | null; signal: NodeJS.Signals | null }) => void;
  private readySettled = false;
  private metadataValue: ModelsMetadata | null = null;
  private closed = false;
  private closing = false;
  private exitHandled = false;
  private handshakeTimer: NodeJS.Timeout;
  private stderrRemainder = "";

  constructor(private readonly options: InferenceWorkerOptions) {
    let resolveReady!: (metadata: ModelsMetadata) => void;
    let rejectReady!: (error: Error) => void;
    this.readyPromise = new Promise<ModelsMetadata>((resolve, reject) => {
      resolveReady = resolve;
      rejectReady = reject;
    });
    this.resolveReady = resolveReady;
    this.rejectReady = rejectReady;

    let resolveExit!: (value: { code: number | null; signal: NodeJS.Signals | null }) => void;
    this.exitPromise = new Promise((resolve) => {
      resolveExit = resolve;
    });
    this.resolveExit = resolveExit;

    this.child = spawn(options.command, options.args, {
      cwd: options.cwd,
      env: options.env,
      windowsHide: true,
      detached: process.platform !== "win32",
      stdio: ["pipe", "pipe", "pipe"],
    });

    this.child.stdout.on("data", (chunk: Buffer) => this.handleStdout(chunk));
    this.child.stdout.on("error", (error) => this.log(`worker: stdout error: ${error.message}`));
    this.child.stderr.on("data", (chunk: Buffer) => this.handleStderr(chunk));
    this.child.stderr.on("error", (error) => this.log(`worker: stderr error: ${error.message}`));
    this.child.stdin.on("error", (error) => {
      this.failAll(new ApplicationError(500, "无法向识别进程发送请求。"));
      this.log(`worker: stdin error: ${error.message}`);
    });
    this.child.on("error", (error) => {
      this.failAll(new ApplicationError(500, "识别进程未能启动。"));
      this.log(`worker: spawn error: ${error.message}`);
      this.handleExit(null, null);
    });
    this.child.on("close", (code, signal) => this.handleExit(code, signal));

    this.handshakeTimer = setTimeout(() => {
      this.fatal(new ApplicationError(500, "识别进程未在60秒内就绪。"));
    }, options.handshakeTimeoutMs ?? DEFAULT_HANDSHAKE_TIMEOUT_MS);
  }

  ready(): Promise<ModelsMetadata> {
    return this.readyPromise;
  }

  metadata(): ModelsMetadata {
    if (!this.metadataValue) {
      throw new ApplicationError(500, "识别服务尚未就绪。");
    }
    return this.metadataValue;
  }

  queryMetadata(): Promise<ModelsMetadata> {
    if (this.closed || !this.metadataValue) {
      return Promise.reject(new ApplicationError(500, "识别服务已停止，请重新启动。"));
    }
    const id = randomUUID();
    return new Promise<ModelsMetadata>((resolve, reject) => {
      this.metadataPending.set(id, { resolve, reject });
      try {
        this.child.stdin.write(encodeJsonFrame({ op: "metadata", id }), (error) => {
          if (!error) {
            return;
          }
          const entry = this.metadataPending.get(id);
          if (entry) {
            this.metadataPending.delete(id);
            entry.reject(new ApplicationError(500, "无法向识别进程发送请求。"));
          }
          this.failAll(new ApplicationError(500, "识别进程连接已中断。"));
          this.killChild();
        });
      } catch (error) {
        this.metadataPending.delete(id);
        reject(new ApplicationError(
          500,
          `无法向识别进程发送请求：${(error as Error).message}`,
        ));
      }
    });
  }

  predict(modelId: string, content: Buffer, signal?: AbortSignal): Promise<PredictionResult> {
    if (this.closed || !this.metadataValue) {
      return Promise.reject(new ApplicationError(500, "识别服务已停止，请重新启动。"));
    }
    if (!Buffer.isBuffer(content) || content.length === 0
        || content.length > this.metadataValue.max_upload_bytes) {
      return Promise.reject(new ApplicationError(413, "请选择不超过8MB的图片。"));
    }
    if (signal?.aborted) {
      return Promise.reject(new Error("请求已中断。"));
    }

    const id = randomUUID();
    const header = {
      op: "predict",
      id,
      model: modelId,
      meta_len: 0,
      image_len: content.length,
    };
    const frame = Buffer.concat([encodeJsonFrame(header), content]);

    return new Promise<PredictionResult>((resolve, reject) => {
      const onAbort = (): void => {
        const entry = this.pending.get(id);
        if (!entry) {
          return;
        }
        this.pending.delete(id);
        entry.cleanup();
        reject(new Error("请求已中断。"));
      };
      const cleanup = (): void => {
        signal?.removeEventListener("abort", onAbort);
      };
      this.pending.set(id, { resolve, reject, cleanup });
      signal?.addEventListener("abort", onAbort, { once: true });
      try {
        this.child.stdin.write(frame, (error) => {
          if (!error) {
            return;
          }
          const entry = this.pending.get(id);
          if (entry) {
            this.pending.delete(id);
            entry.cleanup();
            entry.reject(new ApplicationError(500, "无法向识别进程发送请求。"));
          }
          this.failAll(new ApplicationError(500, "识别进程连接已中断。"));
          this.killChild();
        });
      } catch (error) {
        this.pending.delete(id);
        cleanup();
        reject(new ApplicationError(500, `无法向识别进程发送请求：${(error as Error).message}`));
      }
    });
  }

  probeVideo(path: string, signal?: AbortSignal): Promise<VideoProbeInfo> {
    if (this.closed || !this.metadataValue) {
      return Promise.reject(new ApplicationError(500, "识别服务已停止，请重新启动。"));
    }
    if (signal?.aborted) {
      return Promise.reject(new Error("请求已中断。"));
    }
    const id = randomUUID();
    return new Promise<VideoProbeInfo>((resolve, reject) => {
      const cleanup = (): void => {
        signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = (): void => {
        const entry = this.probePending.get(id);
        if (!entry) {
          return;
        }
        this.probePending.delete(id);
        entry.cleanup();
        reject(new Error("请求已中断。"));
      };
      this.probePending.set(id, { resolve, reject, cleanup });
      signal?.addEventListener("abort", onAbort, { once: true });
      try {
        this.child.stdin.write(
          encodeJsonFrame({ op: "video_probe", id, video_path: path }),
          (error) => {
            if (!error) {
              return;
            }
            const entry = this.probePending.get(id);
            if (entry) {
              this.probePending.delete(id);
              entry.cleanup();
              entry.reject(new ApplicationError(500, "无法向识别进程发送请求。"));
            }
            this.failAll(new ApplicationError(500, "识别进程连接已中断。"));
            this.killChild();
          },
        );
      } catch (error) {
        const entry = this.probePending.get(id);
        if (entry) {
          this.probePending.delete(id);
          entry.cleanup();
        }
        reject(new ApplicationError(500, `无法向识别进程发送请求：${(error as Error).message}`));
      }
    });
  }

  startVideoAnalysis(
    id: string,
    path: string,
    options: VideoAnalysisOptions,
    handlers: VideoAnalysisHandlers,
  ): VideoAnalysisHandle {
    if (this.closed || !this.metadataValue) {
      throw new ApplicationError(500, "识别服务已停止，请重新启动。");
    }
    if (this.videoPending.has(id)) {
      throw new ApplicationError(500, "视频分析任务编号重复。");
    }
    let resolveSettled!: () => void;
    const settled = new Promise<void>((resolve) => {
      resolveSettled = resolve;
    });
    const entry: VideoPendingRequest = { handlers, settled, resolveSettled, cancelSent: false };
    this.videoPending.set(id, entry);
    const frame = encodeJsonFrame({
      op: "video",
      id,
      video_path: path,
      sample_fps: options.sampleFps,
      method: options.method,
    });
    try {
      this.child.stdin.write(frame, (error) => {
        if (!error) {
          return;
        }
        const current = this.videoPending.get(id);
        if (current) {
          this.videoPending.delete(id);
          this.invokeVideoError(current, new ApplicationError(500, "无法向识别进程发送请求。"));
          current.resolveSettled();
        }
        this.failAll(new ApplicationError(500, "识别进程连接已中断。"));
        this.killChild();
      });
    } catch (error) {
      this.log(`worker: cannot send video request: ${(error as Error).message}`);
      setImmediate(() => {
        this.failAll(new ApplicationError(500, "无法向识别进程发送请求。"));
        this.killChild();
      });
    }
    return {
      id,
      cancel: () => this.cancelVideo(id),
    };
  }

  private cancelVideo(id: string): Promise<void> {
    const entry = this.videoPending.get(id);
    if (!entry) {
      return Promise.resolve();
    }
    if (entry.cancelSent) {
      return entry.settled;
    }
    entry.cancelSent = true;
    if (this.closed || this.child.stdin.destroyed) {
      return entry.settled;
    }
    try {
      this.child.stdin.write(encodeJsonFrame({ op: "video_cancel", id }), (error) => {
        if (!error) {
          return;
        }
        this.log(`worker: cannot send video cancel: ${error.message}`);
        this.failAll(new ApplicationError(500, "无法向识别进程发送请求。"));
        this.killChild();
      });
    } catch (error) {
      this.log(`worker: cannot send video cancel: ${(error as Error).message}`);
      this.failAll(new ApplicationError(500, "无法向识别进程发送请求。"));
      this.killChild();
    }
    return entry.settled;
  }

  private invokeVideoError(entry: VideoPendingRequest, error: Error): void {
    try {
      entry.handlers.onError(error);
    } catch (callbackError) {
      this.log(`worker: video error handler failed: ${(callbackError as Error).message}`);
    }
  }

  private settleVideo(
    id: string,
    action: (entry: VideoPendingRequest) => void,
  ): void {
    const entry = this.videoPending.get(id);
    if (!entry) {
      return;
    }
    this.videoPending.delete(id);
    try {
      action(entry);
    } catch (callbackError) {
      this.log(`worker: video handler failed: ${(callbackError as Error).message}`);
    } finally {
      entry.resolveSettled();
    }
  }

  /** Synchronous best-effort cleanup for process exit hooks. */
  terminate(): void {
    this.closing = true;
    this.closed = true;
    this.killChild();
  }

  async close(): Promise<void> {
    if (this.closing) {
      await this.exitPromise;
      return;
    }
    this.closing = true;
    this.closed = true;
    if (!this.readySettled) {
      this.readySettled = true;
      clearTimeout(this.handshakeTimer);
      this.rejectReady(new ApplicationError(500, "识别服务已停止。"));
    }
    this.failAll(new ApplicationError(500, "识别服务已停止。"));
    this.killChild();
    const exited = await Promise.race([
      this.exitPromise.then(() => true),
      new Promise<boolean>((resolve) => setTimeout(() => resolve(false), STOP_TIMEOUT_MS)),
    ]);
    if (!exited) {
      try {
        this.child.kill("SIGKILL");
      } catch {
        // The process may have exited between the timeout and this call.
      }
      await this.exitPromise;
    }
  }

  private handleStdout(chunk: Buffer): void {
    let frames: unknown[];
    try {
      frames = this.decoder.push(chunk);
    } catch (error) {
      this.fatal(new ApplicationError(500, `识别进程返回了无效的数据：${(error as Error).message}`));
      return;
    }
    for (const frame of frames) {
      this.handleMessage(frame);
    }
  }

  private handleMessage(value: unknown): void {
    if (!value || typeof value !== "object") {
      this.fatal(new ApplicationError(500, "识别进程返回了无效的消息。"));
      return;
    }
    const message = value as Record<string, unknown>;
    if (message.type === "ready") {
      if (this.readySettled || !isModelsMetadata(message.metadata)) {
        this.fatal(new ApplicationError(500, "识别进程的启动消息无效。"));
        return;
      }
      this.readySettled = true;
      clearTimeout(this.handshakeTimer);
      this.metadataValue = message.metadata;
      this.resolveReady(message.metadata);
      return;
    }
    if (message.type === "metadata_result") {
      if (typeof message.id !== "string" || message.status !== 200
          || !isModelsMetadata(message.metadata)) {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的模型信息。"));
        return;
      }
      const metadata = message.metadata;
      this.metadataValue = metadata;
      const entry = this.metadataPending.get(message.id);
      if (!entry) {
        return;
      }
      this.metadataPending.delete(message.id);
      entry.resolve(metadata);
      return;
    }
    if (message.type === "result") {
      if (typeof message.id !== "string" || message.status !== 200
          || !isPredictionResult(message.body)) {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的结果。"));
        return;
      }
      const prediction = message.body;
      this.settle(message.id, (entry) => entry.resolve(prediction));
      return;
    }
    if (message.type === "video_probe_result") {
      if (typeof message.id !== "string" || message.status !== 200
          || !isVideoProbeInfo(message.metadata)) {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的视频信息。"));
        return;
      }
      const metadata = message.metadata;
      const entry = this.probePending.get(message.id);
      if (!entry) {
        return;
      }
      this.probePending.delete(message.id);
      entry.cleanup();
      entry.resolve(metadata);
      return;
    }
    if (message.type === "video_progress") {
      if (typeof message.id !== "string" || !isVideoProgressEvent(message.event)) {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的视频进度。"));
        return;
      }
      const entry = this.videoPending.get(message.id);
      if (!entry) {
        return;
      }
      try {
        entry.handlers.onProgress(message.event);
      } catch (callbackError) {
        this.log(`worker: video progress handler failed: ${(callbackError as Error).message}`);
      }
      return;
    }
    if (message.type === "video_result") {
      if (typeof message.id !== "string" || message.status !== 200
          || !isVideoAnalysisResult(message.body)) {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的视频结果。"));
        return;
      }
      const body: VideoAnalysisResult = message.body;
      this.settleVideo(message.id, (entry) => entry.handlers.onResult(body));
      return;
    }
    if (message.type === "video_cancelled") {
      if (typeof message.id !== "string") {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的取消消息。"));
        return;
      }
      this.settleVideo(message.id, (entry) => entry.handlers.onCancelled());
      return;
    }
    if (message.type === "error") {
      if (typeof message.id !== "string" || typeof message.status !== "number"
          || typeof message.error !== "string"
          || (message.code !== undefined && typeof message.code !== "string")) {
        this.fatal(new ApplicationError(500, "识别进程返回了无效的错误。"));
        return;
      }
      const error = new ApplicationError(
        message.status as number,
        message.error as string,
        message.code as string | undefined,
      );
      if (this.pending.has(message.id)) {
        const predictionEntry = this.pending.get(message.id)!;
        this.pending.delete(message.id);
        predictionEntry.cleanup();
        predictionEntry.reject(error);
        return;
      }
      const probeEntry = this.probePending.get(message.id);
      if (probeEntry) {
        this.probePending.delete(message.id);
        probeEntry.cleanup();
        probeEntry.reject(error);
        return;
      }
      const metadataEntry = this.metadataPending.get(message.id);
      if (metadataEntry) {
        this.metadataPending.delete(message.id);
        metadataEntry.reject(error);
        return;
      }
      if (this.videoPending.has(message.id)) {
        this.settleVideo(message.id, (entry) => entry.handlers.onError(error));
        return;
      }
      return;
    }
    this.fatal(new ApplicationError(500, "识别进程返回了未知的消息。"));
  }

  private settle(
    id: string,
    action: (entry: PendingRequest) => void,
  ): void {
    const entry = this.pending.get(id);
    if (!entry) {
      // A client may have aborted; its result is intentionally discarded.
      return;
    }
    this.pending.delete(id);
    entry.cleanup();
    action(entry);
  }

  private handleStderr(chunk: Buffer): void {
    this.stderrRemainder += chunk.toString("utf8");
    const lines = this.stderrRemainder.split(/\r?\n/);
    this.stderrRemainder = lines.pop() ?? "";
    for (const line of lines) {
      if (line) {
        this.log(`worker: ${line}`);
      }
    }
  }

  private handleExit(code: number | null, signal: NodeJS.Signals | null): void {
    if (this.exitHandled) {
      return;
    }
    this.exitHandled = true;
    clearTimeout(this.handshakeTimer);
    if (this.stderrRemainder) {
      this.log(`worker: ${this.stderrRemainder}`);
      this.stderrRemainder = "";
    }
    const unexpected = !this.closing;
    this.closed = true;
    const error = new ApplicationError(500, "识别服务已退出，请重新启动。");
    this.failAll(error);
    this.resolveExit({ code, signal });
    if (unexpected) {
      const detail = signal ? `signal ${signal}` : `exit code ${code ?? "unknown"}`;
      this.log(`worker: exited unexpectedly (${detail})`);
      this.options.onUnexpectedExit?.(detail);
    }
  }

  private failAll(error: Error): void {
    if (!this.readySettled) {
      this.readySettled = true;
      clearTimeout(this.handshakeTimer);
      this.rejectReady(error);
    }
    for (const [id, entry] of this.pending) {
      this.pending.delete(id);
      entry.cleanup();
      entry.reject(error);
    }
    for (const [id, entry] of this.metadataPending) {
      this.metadataPending.delete(id);
      entry.reject(error);
    }
    for (const [id, entry] of this.probePending) {
      this.probePending.delete(id);
      entry.cleanup();
      entry.reject(error);
    }
    for (const [id, entry] of this.videoPending) {
      this.videoPending.delete(id);
      this.invokeVideoError(entry, error);
      entry.resolveSettled();
    }
  }

  private fatal(error: Error): void {
    this.log(`worker: ${error.message}`);
    this.closed = true;
    this.failAll(error);
    this.killChild();
  }

  private killChild(): void {
    const pid = this.child.pid;
    if (!pid) {
      return;
    }
    if (process.platform === "win32") {
      try {
        // The project venv python.exe is a launcher that starts the real
        // interpreter as a child; kill the whole tree, not only the launcher.
        spawnSync("taskkill", ["/pid", String(pid), "/T", "/F"], {
          windowsHide: true,
          stdio: "ignore",
        });
      } catch {
        // Fall back to the direct child below.
      }
    } else {
      try {
        process.kill(-pid, "SIGTERM");
      } catch {
        // Fall back to the direct child below.
      }
    }
    try {
      if (this.child.exitCode === null) {
        this.child.kill();
      }
    } catch {
      // The pipe may already be gone.
    }
  }

  private log(message: string): void {
    this.options.log?.(message);
  }
}
