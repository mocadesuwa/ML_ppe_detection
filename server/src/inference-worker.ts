import { randomUUID } from "node:crypto";
import { ChildProcessWithoutNullStreams, spawn, spawnSync } from "node:child_process";

import {
  ApplicationError,
  DemoApplication,
} from "./application";
import {
  FrameDecoder,
  isModelsMetadata,
  isPredictionResult,
  ModelsMetadata,
  PredictionResult,
  encodeJsonFrame,
} from "./protocol";

export interface InferenceWorkerOptions {
  command: string;
  args: string[];
  cwd: string;
  env?: NodeJS.ProcessEnv;
  handshakeTimeoutMs?: number;
  /** Upper bound for one predict call to wait for a worker response; defaults to 30 seconds. */
  predictTimeoutMs?: number;
  /** Maximum automatic restart attempts after an unexpected exit or hung worker; defaults to 3. */
  maxRestarts?: number;
  /** Base exponential backoff between restart attempts; defaults to 500ms. */
  restartBackoffMs?: number;
  /** Time a restarted worker must stay healthy before the restart counter resets; defaults to 30s. */
  stableResetMs?: number;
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

type WorkerPhase = "starting" | "ready" | "recovering" | "failed" | "closed";

interface WorkerSession {
  generation: number;
  child: ChildProcessWithoutNullStreams;
  decoder: FrameDecoder;
  pending: Map<string, PendingRequest>;
  metadataPending: Map<string, MetadataPendingRequest>;
  handshakeTimer: NodeJS.Timeout | null;
  stableResetTimer: NodeJS.Timeout | null;
  exitPromise: Promise<void>;
  resolveExit: () => void;
  closedHandled: boolean;
  dead: boolean;
  recoveryStarted: boolean;
  readyReceived: boolean;
  stderrRemainder: string;
}

const DEFAULT_HANDSHAKE_TIMEOUT_MS = 60_000;
const DEFAULT_PREDICT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RESTARTS = 3;
const DEFAULT_RESTART_BACKOFF_MS = 500;
const RESTART_BACKOFF_MAX_MS = 5_000;
const DEFAULT_STABLE_RESET_MS = 30_000;
const STOP_TIMEOUT_MS = 5_000;

const STOPPED_ERROR_MESSAGE = "识别服务已停止。";
const STOPPED_FOR_REQUESTS_MESSAGE = "识别服务已停止，请重新启动。";
const RECOVERY_PENDING_ERROR = "识别进程意外退出，正在恢复，请稍后重试。";
const RECOVERY_BUSY_ERROR = "识别服务正在恢复，请稍后重试。";
const RECOVERY_TIMEOUT_ERROR = "识别进程无响应，正在重启恢复，请稍后重试。";
const RECOVERY_FAILED_ERROR = "识别服务恢复失败，请重启本机服务。";

function formatDuration(milliseconds: number): string {
  return milliseconds % 1000 === 0
    ? `${milliseconds / 1000} 秒`
    : `${milliseconds} 毫秒`;
}

function formatHandshakeDuration(milliseconds: number): string {
  return milliseconds % 1000 === 0
    ? `${milliseconds / 1000}秒`
    : `${milliseconds}毫秒`;
}

function predictTimeoutError(timeoutMs: number): ApplicationError {
  return new ApplicationError(
    504,
    `识别超时（超过 ${formatDuration(timeoutMs)}），请稍后重新识别。`,
  );
}

export class InferenceWorker implements DemoApplication {
  private session: WorkerSession | null = null;
  private phase: WorkerPhase = "starting";
  private generationCounter = 0;
  private stopping = false;
  private closed = false;
  private metadataValue: ModelsMetadata | null = null;
  private failureError: ApplicationError | null = null;
  private restartAttempts = 0;
  private restartTimer: NodeJS.Timeout | null = null;
  private closePromise: Promise<void> | null = null;
  private readonly readyPromise: Promise<ModelsMetadata>;
  private resolveReady!: (metadata: ModelsMetadata) => void;
  private rejectReady!: (error: Error) => void;
  private initialReadySettled = false;
  private readonly predictTimeoutMs: number;
  private readonly maxRestarts: number;
  private readonly restartBackoffMs: number;
  private readonly stableResetMs: number;

  constructor(private readonly options: InferenceWorkerOptions) {
    this.predictTimeoutMs = options.predictTimeoutMs ?? DEFAULT_PREDICT_TIMEOUT_MS;
    this.maxRestarts = options.maxRestarts ?? DEFAULT_MAX_RESTARTS;
    this.restartBackoffMs = options.restartBackoffMs ?? DEFAULT_RESTART_BACKOFF_MS;
    this.stableResetMs = options.stableResetMs ?? DEFAULT_STABLE_RESET_MS;

    let resolveReady!: (metadata: ModelsMetadata) => void;
    let rejectReady!: (error: Error) => void;
    this.readyPromise = new Promise<ModelsMetadata>((resolve, reject) => {
      resolveReady = resolve;
      rejectReady = reject;
    });
    this.resolveReady = resolveReady;
    this.rejectReady = rejectReady;

    this.spawnSession();
  }

  ready(): Promise<ModelsMetadata> {
    return this.readyPromise;
  }

  metadata(): ModelsMetadata {
    if (!this.metadataValue) {
      throw new ApplicationError(500, "识别服务尚未就绪。");
    }
    if (this.phase === "failed" && this.failureError) {
      throw this.failureError;
    }
    return this.metadataValue;
  }

  queryMetadata(): Promise<ModelsMetadata> {
    if (this.stopping || this.closed || this.phase === "closed") {
      return Promise.reject(new ApplicationError(500, STOPPED_FOR_REQUESTS_MESSAGE));
    }
    if (this.phase === "failed") {
      return Promise.reject(
        this.failureError ?? new ApplicationError(503, RECOVERY_FAILED_ERROR),
      );
    }
    if (this.phase === "recovering") {
      return Promise.reject(new ApplicationError(503, RECOVERY_BUSY_ERROR));
    }
    const session = this.session;
    if (!session || !this.metadataValue || this.phase !== "ready"
        || session.dead || session.closedHandled) {
      return Promise.reject(new ApplicationError(500, STOPPED_FOR_REQUESTS_MESSAGE));
    }
    const id = randomUUID();
    return new Promise<ModelsMetadata>((resolve, reject) => {
      session.metadataPending.set(id, { resolve, reject });
      try {
        session.child.stdin.write(encodeJsonFrame({ op: "metadata", id }), (error) => {
          if (!error) {
            return;
          }
          const entry = session.metadataPending.get(id);
          if (entry) {
            session.metadataPending.delete(id);
            entry.reject(new ApplicationError(500, "无法向识别进程发送请求。"));
          }
          if (this.isActiveSession(session)) {
            this.log(`worker: metadata write error: ${error.message}`);
            this.handleTransportFailure(
              session,
              new ApplicationError(500, "识别进程连接已中断。"),
            );
          }
        });
      } catch (error) {
        session.metadataPending.delete(id);
        reject(new ApplicationError(
          500,
          `无法向识别进程发送请求：${(error as Error).message}`,
        ));
      }
    });
  }

  predict(modelId: string, content: Buffer, signal?: AbortSignal): Promise<PredictionResult> {
    if (this.stopping || this.closed || this.phase === "closed") {
      return Promise.reject(new ApplicationError(500, STOPPED_FOR_REQUESTS_MESSAGE));
    }
    if (this.phase === "failed") {
      return Promise.reject(
        this.failureError ?? new ApplicationError(503, RECOVERY_FAILED_ERROR),
      );
    }
    if (this.phase === "recovering") {
      return Promise.reject(new ApplicationError(503, RECOVERY_BUSY_ERROR));
    }
    const session = this.session;
    if (!session || this.phase !== "ready" || !session.readyReceived
        || session.dead || session.closedHandled) {
      return Promise.reject(new ApplicationError(500, "识别服务尚未就绪。"));
    }
    if (!this.metadataValue || !Buffer.isBuffer(content) || content.length === 0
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
    const timeoutMs = this.predictTimeoutMs;

    return new Promise<PredictionResult>((resolve, reject) => {
      let timer: NodeJS.Timeout | null = null;
      let cleaned = false;
      const onAbort = (): void => {
        const entry = session.pending.get(id);
        if (!entry) {
          return;
        }
        session.pending.delete(id);
        entry.cleanup();
        reject(new Error("请求已中断。"));
      };
      const cleanup = (): void => {
        if (cleaned) {
          return;
        }
        cleaned = true;
        if (timer) {
          clearTimeout(timer);
          timer = null;
        }
        signal?.removeEventListener("abort", onAbort);
      };
      const onTimeout = (): void => {
        const entry = session.pending.get(id);
        if (!entry) {
          return;
        }
        session.pending.delete(id);
        entry.cleanup();
        entry.reject(predictTimeoutError(timeoutMs));
        if (this.session === session && !session.dead && !session.closedHandled
            && !this.stopping) {
          this.log(
            `worker: prediction timed out after ${timeoutMs}ms; terminating generation ${session.generation}`,
          );
          this.startRecovery(
            session,
            "predict timeout",
            new ApplicationError(503, RECOVERY_TIMEOUT_ERROR),
          );
        }
      };
      session.pending.set(id, { resolve, reject, cleanup });
      signal?.addEventListener("abort", onAbort, { once: true });
      timer = setTimeout(onTimeout, timeoutMs);
      try {
        session.child.stdin.write(frame, (error) => {
          if (!error) {
            return;
          }
          const entry = session.pending.get(id);
          if (entry) {
            session.pending.delete(id);
            entry.cleanup();
            entry.reject(new ApplicationError(500, "无法向识别进程发送请求。"));
          }
          if (this.isActiveSession(session)) {
            this.log(`worker: predict write error: ${error.message}`);
            this.handleTransportFailure(
              session,
              new ApplicationError(500, "识别进程连接已中断。"),
            );
          }
        });
      } catch (error) {
        session.pending.delete(id);
        cleanup();
        reject(new ApplicationError(500, `无法向识别进程发送请求：${(error as Error).message}`));
      }
    });
  }

  /** Synchronous best-effort cleanup for process exit hooks. */
  terminate(): void {
    this.stopping = true;
    this.closed = true;
    this.phase = "closed";
    if (this.restartTimer) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    if (!this.initialReadySettled) {
      this.initialReadySettled = true;
      this.rejectReady(new ApplicationError(500, STOPPED_ERROR_MESSAGE));
    }
    const session = this.session;
    if (!session) {
      return;
    }
    session.dead = true;
    session.recoveryStarted = true;
    this.clearSessionTimers(session);
    this.failSession(session, new ApplicationError(500, STOPPED_ERROR_MESSAGE));
    if (!session.closedHandled) {
      this.killChild(session);
    }
  }

  async close(): Promise<void> {
    if (this.closePromise) {
      return this.closePromise;
    }
    this.closePromise = this.performClose();
    return this.closePromise;
  }

  private async performClose(): Promise<void> {
    this.stopping = true;
    this.closed = true;
    this.phase = "closed";
    if (this.restartTimer) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    if (!this.initialReadySettled) {
      this.initialReadySettled = true;
      this.rejectReady(new ApplicationError(500, STOPPED_ERROR_MESSAGE));
    }
    const session = this.session;
    if (!session) {
      return;
    }
    session.dead = true;
    session.recoveryStarted = true;
    this.clearSessionTimers(session);
    this.failSession(session, new ApplicationError(500, STOPPED_ERROR_MESSAGE));
    if (!session.closedHandled) {
      this.killChild(session);
    }
    let stopTimer: NodeJS.Timeout | null = null;
    const stopped = await Promise.race([
      session.exitPromise.then(() => true),
      new Promise<boolean>((resolve) => {
        stopTimer = setTimeout(() => resolve(false), STOP_TIMEOUT_MS);
      }),
    ]);
    if (stopTimer) {
      clearTimeout(stopTimer);
      stopTimer = null;
    }
    if (!stopped) {
      try {
        session.child.kill("SIGKILL");
      } catch {
        // The process may have exited between the timeout and this call.
      }
      await session.exitPromise;
    }
  }

  private spawnSession(): void {
    const generation = ++this.generationCounter;
    const child = spawn(this.options.command, this.options.args, {
      cwd: this.options.cwd,
      env: this.options.env,
      windowsHide: true,
      detached: process.platform !== "win32",
      stdio: ["pipe", "pipe", "pipe"],
    });
    let resolveExit!: () => void;
    const exitPromise = new Promise<void>((resolve) => {
      resolveExit = resolve;
    });
    const session: WorkerSession = {
      generation,
      child,
      decoder: new FrameDecoder(),
      pending: new Map<string, PendingRequest>(),
      metadataPending: new Map<string, MetadataPendingRequest>(),
      handshakeTimer: null,
      stableResetTimer: null,
      exitPromise,
      resolveExit,
      closedHandled: false,
      dead: false,
      recoveryStarted: false,
      readyReceived: false,
      stderrRemainder: "",
    };
    this.session = session;

    child.stdout.on("data", (chunk: Buffer) => {
      if (!this.isActiveSession(session)) {
        return;
      }
      this.handleStdout(session, chunk);
    });
    child.stdout.on("error", (error) => this.log(`worker: stdout error: ${error.message}`));
    child.stderr.on("data", (chunk: Buffer) => {
      if (!this.isActiveSession(session)) {
        return;
      }
      this.handleStderr(session, chunk);
    });
    child.stderr.on("error", (error) => this.log(`worker: stderr error: ${error.message}`));
    child.stdin.on("error", (error) => {
      this.log(`worker: stdin error: ${error.message}`);
      if (!this.isActiveSession(session)) {
        return;
      }
      this.handleTransportFailure(
        session,
        new ApplicationError(500, "无法向识别进程发送请求。"),
      );
    });
    child.on("error", (error) => {
      this.log(`worker: spawn error: ${error.message}`);
      this.handleSessionError(session);
    });
    child.on("close", (code, signal) => this.handleSessionClosed(session, code, signal));

    const handshakeTimeoutMs = this.options.handshakeTimeoutMs ?? DEFAULT_HANDSHAKE_TIMEOUT_MS;
    session.handshakeTimer = setTimeout(() => {
      session.handshakeTimer = null;
      if (this.session !== session || session.dead || session.closedHandled) {
        return;
      }
      const error = new ApplicationError(
        500,
        `识别进程未在${formatHandshakeDuration(handshakeTimeoutMs)}内就绪。`,
      );
      this.log(`worker: ${error.message}`);
      if (!this.initialReadySettled) {
        this.failInitialStartup(session, error);
        return;
      }
      this.startRecovery(session, "handshake timeout", error);
    }, handshakeTimeoutMs);
  }

  private isActiveSession(session: WorkerSession): boolean {
    return this.session === session
      && !session.dead
      && !session.closedHandled
      && !this.stopping;
  }

  private handleStdout(session: WorkerSession, chunk: Buffer): void {
    let frames: unknown[];
    try {
      frames = session.decoder.push(chunk);
    } catch (error) {
      this.fatal(
        session,
        new ApplicationError(500, `识别进程返回了无效的数据：${(error as Error).message}`),
      );
      return;
    }
    for (const frame of frames) {
      this.handleMessage(session, frame);
      if (!this.isActiveSession(session)) {
        return;
      }
    }
  }

  private handleMessage(session: WorkerSession, value: unknown): void {
    if (!this.isActiveSession(session)) {
      return;
    }
    if (!value || typeof value !== "object") {
      this.fatal(session, new ApplicationError(500, "识别进程返回了无效的消息。"));
      return;
    }
    const message = value as Record<string, unknown>;
    if (message.type === "ready") {
      if (session.readyReceived || !isModelsMetadata(message.metadata)) {
        this.fatal(session, new ApplicationError(500, "识别进程的启动消息无效。"));
        return;
      }
      session.readyReceived = true;
      if (session.handshakeTimer) {
        clearTimeout(session.handshakeTimer);
        session.handshakeTimer = null;
      }
      this.metadataValue = message.metadata;
      if (!this.initialReadySettled) {
        this.initialReadySettled = true;
        this.phase = "ready";
        this.resolveReady(message.metadata);
        return;
      }
      this.phase = "ready";
      this.startStableTimer(session);
      this.log(`worker: restarted worker ready (generation ${session.generation})`);
      return;
    }
    if (message.type === "metadata_result") {
      if (typeof message.id !== "string" || message.status !== 200
          || !isModelsMetadata(message.metadata)) {
        this.fatal(session, new ApplicationError(500, "识别进程返回了无效的模型信息。"));
        return;
      }
      const metadata = message.metadata;
      this.metadataValue = metadata;
      const entry = session.metadataPending.get(message.id);
      if (!entry) {
        return;
      }
      session.metadataPending.delete(message.id);
      entry.resolve(metadata);
      return;
    }
    if (message.type === "result") {
      if (typeof message.id !== "string" || message.status !== 200
          || !isPredictionResult(message.body)) {
        this.fatal(session, new ApplicationError(500, "识别进程返回了无效的结果。"));
        return;
      }
      const prediction = message.body;
      this.settle(session, message.id, (entry) => entry.resolve(prediction));
      return;
    }
    if (message.type === "error") {
      if (typeof message.id !== "string" || typeof message.status !== "number"
          || typeof message.error !== "string"
          || (message.code !== undefined && typeof message.code !== "string")) {
        this.fatal(session, new ApplicationError(500, "识别进程返回了无效的错误。"));
        return;
      }
      const error = new ApplicationError(
        message.status as number,
        message.error as string,
        message.code as string | undefined,
      );
      if (session.pending.has(message.id)) {
        this.settle(session, message.id, (entry) => entry.reject(error));
        return;
      }
      const metadataEntry = session.metadataPending.get(message.id);
      if (metadataEntry) {
        session.metadataPending.delete(message.id);
        metadataEntry.reject(error);
        return;
      }
      return;
    }
    this.fatal(session, new ApplicationError(500, "识别进程返回了未知的消息。"));
  }

  private settle(
    session: WorkerSession,
    id: string,
    action: (entry: PendingRequest) => void,
  ): void {
    const entry = session.pending.get(id);
    if (!entry) {
      // A client may have aborted, timed out, or the response is stale from an
      // older generation; it is intentionally discarded.
      return;
    }
    session.pending.delete(id);
    entry.cleanup();
    action(entry);
  }

  private startStableTimer(session: WorkerSession): void {
    if (session.stableResetTimer) {
      clearTimeout(session.stableResetTimer);
    }
    session.stableResetTimer = setTimeout(() => {
      session.stableResetTimer = null;
      if (this.session !== session || session.dead || session.closedHandled
          || this.stopping || this.phase !== "ready") {
        return;
      }
      if (this.restartAttempts !== 0) {
        this.log(
          `worker: stable for ${this.stableResetMs}ms; resetting restart counter (generation ${session.generation})`,
        );
      }
      this.restartAttempts = 0;
    }, this.stableResetMs);
  }

  private handleStderr(session: WorkerSession, chunk: Buffer): void {
    session.stderrRemainder += chunk.toString("utf8");
    const lines = session.stderrRemainder.split(/\r?\n/);
    session.stderrRemainder = lines.pop() ?? "";
    for (const line of lines) {
      if (line) {
        this.log(`worker: ${line}`);
      }
    }
  }

  private markSessionClosed(session: WorkerSession): void {
    if (session.closedHandled) {
      return;
    }
    session.closedHandled = true;
    this.clearSessionTimers(session);
    if (session.stderrRemainder) {
      if (this.session === session && !session.dead) {
        this.log(`worker: ${session.stderrRemainder}`);
      }
      session.stderrRemainder = "";
    }
    session.resolveExit();
  }

  private handleSessionClosed(
    session: WorkerSession,
    code: number | null,
    signal: NodeJS.Signals | null,
  ): void {
    if (session.closedHandled) {
      return;
    }
    this.markSessionClosed(session);
    this.handleSessionExit(session, code, signal, false);
  }

  private handleSessionError(session: WorkerSession): void {
    if (session.closedHandled) {
      return;
    }
    this.markSessionClosed(session);
    this.handleSessionExit(session, null, null, true);
  }

  private handleSessionExit(
    session: WorkerSession,
    code: number | null,
    signal: NodeJS.Signals | null,
    spawnFailed: boolean,
  ): void {
    if (this.session !== session) {
      return;
    }
    if (session.dead) {
      return;
    }
    session.dead = true;
    if (this.stopping) {
      this.failSession(session, new ApplicationError(500, STOPPED_ERROR_MESSAGE));
      return;
    }
    if (!this.initialReadySettled) {
      const error = spawnFailed
        ? new ApplicationError(500, "识别进程未能启动。")
        : new ApplicationError(500, "识别服务已退出，请重新启动。");
      this.failInitialStartup(session, error);
      return;
    }
    const detail = spawnFailed
      ? "spawn error"
      : signal ? `signal ${signal}` : `exit code ${code ?? "unknown"}`;
    this.log(`worker: exited unexpectedly (${detail})`);
    this.options.onUnexpectedExit?.(detail);
    this.startRecovery(
      session,
      `unexpected exit (${detail})`,
      new ApplicationError(503, RECOVERY_PENDING_ERROR),
    );
  }

  private handleTransportFailure(session: WorkerSession, error: ApplicationError): void {
    if (!this.isActiveSession(session)) {
      return;
    }
    if (!this.initialReadySettled) {
      this.failInitialStartup(session, error);
      return;
    }
    this.startRecovery(session, "worker connection error", error);
  }

  private failInitialStartup(session: WorkerSession, error: Error): void {
    this.phase = "failed";
    this.failureError = error instanceof ApplicationError
      ? error
      : new ApplicationError(500, error.message);
    if (!this.initialReadySettled) {
      this.initialReadySettled = true;
      if (session.handshakeTimer) {
        clearTimeout(session.handshakeTimer);
        session.handshakeTimer = null;
      }
      this.rejectReady(error);
    }
    session.dead = true;
    session.recoveryStarted = true;
    this.clearSessionTimers(session);
    this.failSession(session, error);
    if (!session.closedHandled) {
      this.killChild(session);
    }
  }

  private startRecovery(
    session: WorkerSession,
    reason: string,
    pendingError: Error,
  ): void {
    if (session.recoveryStarted) {
      return;
    }
    session.recoveryStarted = true;
    session.dead = true;
    this.clearSessionTimers(session);
    if (this.stopping || this.phase === "closed") {
      this.failSession(session, pendingError);
      if (!session.closedHandled) {
        this.killChild(session);
      }
      return;
    }
    if (!this.initialReadySettled) {
      this.failInitialStartup(session, pendingError);
      return;
    }
    this.phase = "recovering";
    this.failSession(session, pendingError);
    if (!session.closedHandled) {
      this.log(
        `worker: terminating generation ${session.generation} after ${reason}`,
      );
      this.killChild(session);
    }
    if (this.restartAttempts >= this.maxRestarts) {
      this.failClosed();
      return;
    }
    const attempt = this.restartAttempts + 1;
    this.restartAttempts = attempt;
    const delay = this.restartBackoffDelay(attempt);
    this.log(
      `worker: restart scheduled in ${delay}ms (attempt ${attempt}/${this.maxRestarts})`,
    );
    void session.exitPromise.then(() => {
      if (this.stopping || this.phase === "closed") {
        return;
      }
      if (this.session !== session) {
        return;
      }
      this.restartTimer = setTimeout(() => {
        this.restartTimer = null;
        if (this.stopping || this.phase === "closed") {
          return;
        }
        this.spawnSession();
      }, delay);
    });
  }

  private restartBackoffDelay(attempt: number): number {
    const exponent = Math.max(0, attempt - 1);
    const cap = Math.max(this.restartBackoffMs, RESTART_BACKOFF_MAX_MS);
    return Math.min(this.restartBackoffMs * 2 ** exponent, cap);
  }

  private failClosed(): void {
    this.phase = "failed";
    this.failureError = new ApplicationError(503, RECOVERY_FAILED_ERROR);
    if (this.restartTimer) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    this.log(
      `worker: recovery failed after ${this.maxRestarts} restart attempts; entering fail-closed mode`,
    );
  }

  private fatal(session: WorkerSession, error: ApplicationError): void {
    if (this.session !== session || session.dead || session.closedHandled || this.stopping) {
      return;
    }
    this.log(`worker: ${error.message}`);
    if (!this.initialReadySettled) {
      this.failInitialStartup(session, error);
      return;
    }
    this.startRecovery(session, `worker error: ${error.message}`, error);
  }

  private clearSessionTimers(session: WorkerSession): void {
    if (session.handshakeTimer) {
      clearTimeout(session.handshakeTimer);
      session.handshakeTimer = null;
    }
    if (session.stableResetTimer) {
      clearTimeout(session.stableResetTimer);
      session.stableResetTimer = null;
    }
  }

  private failSession(session: WorkerSession, error: Error): void {
    for (const [id, entry] of session.pending) {
      session.pending.delete(id);
      entry.cleanup();
      entry.reject(error);
    }
    for (const [id, entry] of session.metadataPending) {
      session.metadataPending.delete(id);
      entry.reject(error);
    }
  }

  private killChild(session: WorkerSession): void {
    const pid = session.child.pid;
    if (!pid) {
      return;
    }
    if (session.child.exitCode !== null || session.child.signalCode !== null) {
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
      if (session.child.exitCode === null) {
        session.child.kill();
      }
    } catch {
      // The pipe may already be gone.
    }
  }

  private log(message: string): void {
    this.options.log?.(message);
  }
}
