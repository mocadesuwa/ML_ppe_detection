import { createServer, IncomingMessage, Server, ServerResponse } from "node:http";
import { createWriteStream } from "node:fs";
import { open, readFile } from "node:fs/promises";
import { join } from "node:path";
import { Transform } from "node:stream";
import { pipeline } from "node:stream/promises";

import {
  ApplicationError,
  DemoApplication,
  VideoAnalysisOptions,
  VideoBackend,
} from "./application";
import {
  VIDEO_DEFAULT_METHOD,
  VIDEO_DEFAULT_SAMPLE_FPS,
  VIDEO_MAX_SAMPLE_FPS,
  VIDEO_MAX_UPLOAD_BYTES,
  VIDEO_METHODS,
  videoCapabilities,
} from "./protocol";
import { VideoTaskManager, VideoTaskSnapshot } from "./video-tasks";

export interface ImageQueueOptions {
  /** Admitted requests (uploading + waiting + executing); defaults to 100. */
  maxAdmitted?: number;
  /** Total declared image bytes reserved across admitted requests; defaults to 128 MiB. */
  maxBufferedBytes?: number;
  /** Maximum queue wait after upload completes before a 503; defaults to 60 seconds. */
  queueTimeoutMs?: number;
}

export interface DemoServerOptions {
  application: DemoApplication;
  staticRoot: string;
  serverPreview: boolean;
  video?: VideoBackend;
  videoTempParent?: string;
  imageQueue?: ImageQueueOptions;
  log?: (message: string) => void;
}

export interface DemoServer extends Server {
  videoTasks?: VideoTaskManager;
}

const STATIC_FILES = new Map<string, { filename: string; contentType: string }>([
  ["/", { filename: "index.html", contentType: "text/html; charset=utf-8" }],
  ["/favicon.svg", { filename: "favicon.svg", contentType: "image/svg+xml" }],
  ["/theme.js", { filename: "theme.js", contentType: "text/javascript; charset=utf-8" }],
  ["/model-status.js", { filename: "model-status.js", contentType: "text/javascript; charset=utf-8" }],
  ["/wenkai-ui.woff2", { filename: "wenkai-ui.woff2", contentType: "font/woff2" }],
  ["/video-logic.js", { filename: "video-logic.js", contentType: "text/javascript; charset=utf-8" }],
  ["/app.js", { filename: "app.js", contentType: "text/javascript; charset=utf-8" }],
  ["/style.css", { filename: "style.css", contentType: "text/css; charset=utf-8" }],
  ["/training.js", { filename: "training.js", contentType: "text/javascript; charset=utf-8" }],
  ["/training-summary.json", { filename: "training-summary.json", contentType: "application/json; charset=utf-8" }],
]);

const SECURITY_HEADERS = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Content-Security-Policy":
    "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; script-src 'self'; style-src 'self'; "
    + "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
};
const UPLOAD_TIMEOUT_MS = 15_000;
// Bound the bytes discarded after an early rejection; the request is still
// dropped without buffering once this cap or the timeout above is reached.
const MAX_REJECT_DRAIN_BYTES = VIDEO_MAX_UPLOAD_BYTES + 1024 * 1024;

// Allow a burst of about 100 simultaneous demo submissions (uploading + waiting
// + executing). Memory is bounded independently by the declared bytes reserved
// at admission time; excess requests are rejected before their body is buffered.
const MAX_ADMITTED_IMAGES = 100;
const MAX_BUFFERED_IMAGE_BYTES = 128 * 1024 * 1024;
const QUEUE_TIMEOUT_MS = 60_000;
const QUEUE_FULL_ERROR = "识别队列已满，请稍后重新识别。";
const IMAGE_BYTES_FULL_ERROR = "当前排队图片过多，请稍后重新识别。";

interface ImageQueueLimits {
  maxAdmitted: number;
  maxBufferedBytes: number;
  queueTimeoutMs: number;
}

interface ImageAdmission {
  bytes: number;
  released: boolean;
}

type ImageAdmissionResult =
  | { ok: true; admission: ImageAdmission }
  | { ok: false; error: string };

function queueTimeoutError(timeoutMs: number): string {
  const duration = timeoutMs % 1000 === 0
    ? `${timeoutMs / 1000} 秒`
    : `${timeoutMs} 毫秒`;
  return `排队已超过 ${duration}，请稍后重新识别。`;
}

interface PredictionJob {
  id?: string;
  start: () => void;
}

class PredictionQueue {
  private admitted = 0;
  private bufferedBytes = 0;
  private readonly jobs: PredictionJob[] = [];

  constructor(private readonly limits: ImageQueueLimits) {}

  /** Reserve one admitted slot and the declared image bytes before reading the body. */
  tryAdmit(bytes: number): ImageAdmissionResult {
    if (this.admitted >= this.limits.maxAdmitted) {
      return { ok: false, error: QUEUE_FULL_ERROR };
    }
    if (this.bufferedBytes + bytes > this.limits.maxBufferedBytes) {
      return { ok: false, error: IMAGE_BYTES_FULL_ERROR };
    }
    this.admitted += 1;
    this.bufferedBytes += bytes;
    return { ok: true, admission: { bytes, released: false } };
  }

  release(admission: ImageAdmission): void {
    if (admission.released) {
      return;
    }
    admission.released = true;
    this.admitted -= 1;
    this.bufferedBytes -= admission.bytes;
  }

  position(id: string): number {
    return this.jobs.findIndex((job) => job.id === id);
  }

  async run(
    id: string | undefined,
    response: ServerResponse,
    predict: () => Promise<void>,
  ): Promise<void> {
    if (id && this.position(id) !== -1) {
      sendJson(response, 409, { error: "重复的排队编号，请重新识别。" });
      return;
    }

    const job: PredictionJob = { id, start: () => undefined };
    this.jobs.push(job);
    if (this.jobs.length > 1) {
      const ready = await new Promise<boolean>((resolve) => {
        let settled = false;
        const finish = (start: boolean): void => {
          if (settled) {
            return;
          }
          settled = true;
          clearTimeout(timer);
          response.off("close", cancel);
          if (!start) {
            const index = this.jobs.indexOf(job);
            if (index !== -1) {
              this.jobs.splice(index, 1);
            }
          }
          resolve(start);
        };
        const cancel = (): void => finish(false);
        const timer = setTimeout(() => {
          finish(false);
          sendJson(response, 503, { error: queueTimeoutError(this.limits.queueTimeoutMs) });
        }, this.limits.queueTimeoutMs);
        response.once("close", cancel);
        job.start = () => finish(true);
      });
      if (!ready) {
        return;
      }
    }

    try {
      if (!response.destroyed) {
        await predict();
      }
    } finally {
      // Never promote a waiter until Python has finished the previous frame.
      const index = this.jobs.indexOf(job);
      if (index !== -1) {
        this.jobs.splice(index, 1);
      }
      this.jobs[0]?.start();
    }
  }
}

class ClientAbortError extends Error {
  constructor() {
    super("client aborted");
    this.name = "ClientAbortError";
  }
}

export function createDemoServer(options: DemoServerOptions): DemoServer {
  const queue = new PredictionQueue({
    maxAdmitted: options.imageQueue?.maxAdmitted ?? MAX_ADMITTED_IMAGES,
    maxBufferedBytes: options.imageQueue?.maxBufferedBytes ?? MAX_BUFFERED_IMAGE_BYTES,
    queueTimeoutMs: options.imageQueue?.queueTimeoutMs ?? QUEUE_TIMEOUT_MS,
  });
  const videoTasks = options.video
    ? new VideoTaskManager({
      backend: options.video,
      tempParent: options.videoTempParent,
      log: options.log,
    })
    : undefined;
  const server: DemoServer = createServer((request, response) => {
    void handleRequest(request, response, options, server, queue, videoTasks);
  });
  if (videoTasks) {
    server.videoTasks = videoTasks;
    server.on("close", () => {
      void videoTasks.shutdown();
    });
  }
  server.on("clientError", (_error, socket) => {
    socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
  });
  return server;
}

async function handleRequest(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  server: Server,
  queue: PredictionQueue,
  videoTasks?: VideoTaskManager,
): Promise<void> {
  try {
    const port = serverPort(server);
    if (!allowedRequest(request, port)) {
      rejectJson(request, response, 403, { error: "仅允许本机同源访问。" });
      return;
    }
    if (request.method === "GET") {
      await handleGet(request, response, options, queue, videoTasks);
      return;
    }
    if (request.method === "POST") {
      await handlePost(request, response, options, queue, videoTasks);
      return;
    }
    if (request.method === "DELETE") {
      await handleDelete(request, response, videoTasks);
      return;
    }
    rejectJson(request, response, 404, { error: "页面不存在。" });
  } catch (error) {
    if (error instanceof ClientAbortError) {
      return;
    }
    options.log?.(`http: ${(error as Error).message}`);
    if (!response.writableEnded && !response.destroyed) {
      rejectJson(request, response, 500, { error: "服务处理请求失败。" });
    }
  }
}

async function handleGet(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  queue: PredictionQueue,
  videoTasks?: VideoTaskManager,
): Promise<void> {
  const path = requestPath(request);
  if (path === "/api/queue") {
    const id = request.headers["x-queue-id"];
    const position = typeof id === "string" && id ? queue.position(id) : -1;
    sendJson(response, 200, { ahead: position < 0 ? null : position });
    return;
  }
  if (path === "/api/models") {
    let metadata;
    try {
      metadata = options.application.queryMetadata
        ? await options.application.queryMetadata()
        : options.application.metadata();
    } catch (error) {
      sendJson(response, 500, { error: (error as Error).message });
      return;
    }
    sendJson(response, 200, {
      ...metadata,
      server_preview: options.serverPreview,
      video: videoTasks ? videoCapabilities() : null,
    });
    return;
  }
  if (path.startsWith("/api/video/")) {
    if (!videoTasks) {
      sendJson(response, 404, { error: "接口不存在。" });
      return;
    }
    const taskId = path.slice("/api/video/".length);
    if (!isValidTaskId(taskId)) {
      sendJson(response, 404, { error: "未找到视频分析任务。" });
      return;
    }
    const task = videoTasks.getTask(taskId);
    if (!task) {
      sendJson(response, 404, { error: "未找到视频分析任务。" });
      return;
    }
    sendJson(response, 200, task);
    return;
  }
  const file = STATIC_FILES.get(path);
  if (!file) {
    sendJson(response, 404, { error: "页面不存在。" });
    return;
  }
  try {
    const content = await readFile(join(options.staticRoot, file.filename));
    sendBytes(response, 200, content, file.contentType);
  } catch (error) {
    options.log?.(`http: cannot read static file ${file.filename}: ${(error as Error).message}`);
    sendJson(response, 500, { error: "页面读取失败。" });
  }
}

async function handlePost(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  queue: PredictionQueue,
  videoTasks?: VideoTaskManager,
): Promise<void> {
  const path = requestPath(request);
  if (path === "/api/video") {
    await handleVideoPost(request, response, options, videoTasks);
    return;
  }
  if (path !== "/api/predict") {
    rejectJson(request, response, 404, { error: "接口不存在。" });
    return;
  }
  if (request.headers["transfer-encoding"]) {
    rejectJson(request, response, 400, { error: "请提交完整的图片文件。" });
    return;
  }
  let maxUploadBytes: number;
  try {
    maxUploadBytes = options.application.metadata().max_upload_bytes;
  } catch (error) {
    rejectJson(request, response, 500, { error: (error as Error).message });
    return;
  }
  const rawLength = request.headers["content-length"];
  const length = typeof rawLength === "string" && /^[0-9]+$/.test(rawLength)
    ? Number(rawLength) : Number.NaN;
  if (!Number.isSafeInteger(length) || length <= 0 || length > maxUploadBytes) {
    rejectJson(request, response, 413, { error: "请选择不超过8MB的图片。" });
    return;
  }

  const admitted = queue.tryAdmit(length);
  if (!admitted.ok) {
    rejectJson(request, response, 503, { error: admitted.error });
    return;
  }

  try {
    await predictUpload(request, response, options, queue, length, maxUploadBytes);
  } finally {
    queue.release(admitted.admission);
  }
}

async function predictUpload(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  queue: PredictionQueue,
  length: number,
  maxUploadBytes: number,
): Promise<void> {
  const uploadTimer = setTimeout(() => request.destroy(), UPLOAD_TIMEOUT_MS);
  let content: Buffer;
  try {
    // The byte budget reserved at admission is the declared Content-Length.
    // Never buffer more than that declared length (also bounded by the global
    // upload cap) so a mismatched stream cannot overrun the queue budget.
    content = await readBody(request, length, Math.min(maxUploadBytes, length));
  } catch (error) {
    if (error instanceof ClientAbortError) {
      return;
    }
    if (error instanceof ApplicationError) {
      sendJson(response, error.status, { error: error.message });
      return;
    }
    options.log?.(`http: cannot read upload: ${(error as Error).message}`);
    sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" });
    return;
  } finally {
    clearTimeout(uploadTimer);
  }
  if (response.destroyed) {
    return;
  }

  const id = request.headers["x-queue-id"];
  const queueId = typeof id === "string" && id ? id : undefined;
  await queue.run(queueId, response, () => predictImage(request, response, options, content));
}

async function handleVideoPost(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  manager?: VideoTaskManager,
): Promise<void> {
  if (!manager || !options.video) {
    rejectJson(request, response, 501, { error: "视频分析未启用。" });
    return;
  }
  const backend = options.video;
  if (request.headers["transfer-encoding"]) {
    rejectJson(request, response, 400, { error: "请提交完整的视频文件。" });
    return;
  }
  const contentType = request.headers["content-type"];
  if (typeof contentType === "string" && contentType.trim()) {
    const mime = contentType.split(";")[0].trim().toLowerCase();
    if (mime !== "video/mp4" && mime !== "application/octet-stream") {
      rejectJson(request, response, 415, { error: "仅支持MP4视频，请上传有效的MP4文件。" });
      return;
    }
  }
  const rawLength = request.headers["content-length"];
  const length = typeof rawLength === "string" && /^[0-9]+$/.test(rawLength)
    ? Number(rawLength) : Number.NaN;
  if (!Number.isSafeInteger(length) || length <= 0) {
    rejectJson(request, response, 400, { error: "请选择要分析的MP4视频文件。" });
    return;
  }
  if (length > VIDEO_MAX_UPLOAD_BYTES) {
    rejectJson(request, response, 413, { error: "视频文件不能超过100MB。" });
    return;
  }
  let analysisOptions: VideoAnalysisOptions;
  try {
    analysisOptions = parseVideoOptions(request);
  } catch (error) {
    if (error instanceof ApplicationError) {
      rejectJson(request, response, error.status, { error: error.message });
      return;
    }
    throw error;
  }
  if (!manager.tryReserveUpload()) {
    rejectJson(request, response, 503, { error: "视频分析队列已满，请稍后再试。" });
    return;
  }
  let reserved = true;
  let upload: { directory: string; filePath: string } | null = null;
  try {
    upload = manager.createUploadDirectory();
    await receiveVideoFile(request, upload.filePath, length);
    if (response.destroyed) {
      throw new ClientAbortError();
    }
    if (!(await hasMp4FtypHeader(upload.filePath))) {
      throw new ApplicationError(415, "仅支持MP4视频，请上传有效的MP4文件。", "unsupported_container");
    }
    const video = await backend.probeVideo(upload.filePath);
    if (response.destroyed) {
      throw new ClientAbortError();
    }
    const snapshot = manager.registerTask({
      directory: upload.directory,
      filePath: upload.filePath,
      video,
      options: analysisOptions,
    });
    upload = null;
    reserved = false;
    sendJson(response, 202, snapshot);
  } catch (error) {
    if (upload) {
      await manager.discardDirectory(upload.directory);
      upload = null;
    }
    if (reserved) {
      manager.releaseUploadReservation();
      reserved = false;
    }
    if (error instanceof ClientAbortError) {
      return;
    }
    if (response.destroyed || response.writableEnded) {
      return;
    }
    if (error instanceof ApplicationError) {
      sendJson(response, error.status, errorBody(error));
      return;
    }
    options.log?.(`http: video upload failed: ${(error as Error).message}`);
    sendJson(response, 500, { error: "视频分析失败，请检查服务窗口中的提示。" });
  }
}

async function handleDelete(
  request: IncomingMessage,
  response: ServerResponse,
  manager?: VideoTaskManager,
): Promise<void> {
  const path = requestPath(request);
  if (!path.startsWith("/api/video/") || !manager) {
    sendJson(response, 404, { error: "接口不存在。" });
    return;
  }
  const taskId = path.slice("/api/video/".length);
  if (!isValidTaskId(taskId)) {
    sendJson(response, 404, { error: "未找到视频分析任务。" });
    return;
  }
  const task: VideoTaskSnapshot | null = await manager.cancelTask(taskId);
  if (!task) {
    sendJson(response, 404, { error: "未找到视频分析任务。" });
    return;
  }
  sendJson(response, 200, task);
}

function errorBody(error: ApplicationError): Record<string, unknown> {
  return {
    error: error.message,
    ...(error.code ? { code: error.code } : {}),
  };
}

function requestPath(request: IncomingMessage): string {
  const raw = request.url ?? "";
  const index = raw.indexOf("?");
  return index >= 0 ? raw.slice(0, index) : raw;
}

function isValidTaskId(value: string): boolean {
  return /^[A-Za-z0-9_-]{1,128}$/.test(value);
}

function parseVideoOptions(request: IncomingMessage): VideoAnalysisOptions {
  let url: URL;
  try {
    url = new URL(request.url ?? "", "http://127.0.0.1");
  } catch {
    throw new ApplicationError(400, "请求参数无效。");
  }
  const rawFps = url.searchParams.get("sample_fps");
  let sampleFps = VIDEO_DEFAULT_SAMPLE_FPS;
  if (rawFps !== null) {
    const trimmed = rawFps.trim();
    if (!/^[0-9]+(\.[0-9]+)?$/.test(trimmed)) {
      throw new ApplicationError(422, "采样帧率需为大于0且不超过30的数字。");
    }
    sampleFps = Number(trimmed);
    if (!Number.isFinite(sampleFps) || sampleFps <= 0 || sampleFps > VIDEO_MAX_SAMPLE_FPS) {
      throw new ApplicationError(422, "采样帧率需为大于0且不超过30的数字。");
    }
  }
  const rawMethod = url.searchParams.get("method");
  let method: string = VIDEO_DEFAULT_METHOD;
  if (rawMethod !== null) {
    if (!(VIDEO_METHODS as readonly string[]).includes(rawMethod)) {
      throw new ApplicationError(
        422,
        `不支持的时序聚合方法：${rawMethod}；可选值为 ${VIDEO_METHODS.join("、")}。`,
      );
    }
    method = rawMethod;
  }
  return { sampleFps, method };
}

async function hasMp4FtypHeader(filePath: string): Promise<boolean> {
  const handle = await open(filePath, "r");
  try {
    const buffer = Buffer.alloc(64);
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
    return bytesRead >= 12 && buffer.subarray(4, 8).toString("latin1") === "ftyp";
  } finally {
    await handle.close();
  }
}

async function receiveVideoFile(
  request: IncomingMessage,
  filePath: string,
  expectedLength: number,
): Promise<void> {
  let total = 0;
  const limiter = new Transform({
    transform(chunk: Buffer, _encoding, callback) {
      total += chunk.length;
      if (total > VIDEO_MAX_UPLOAD_BYTES) {
        callback(new ApplicationError(413, "视频文件不能超过100MB。"));
        return;
      }
      if (total > expectedLength) {
        callback(new ApplicationError(422, "视频上传数据长度与声明不一致。"));
        return;
      }
      callback(null, chunk);
    },
    flush(callback) {
      if (total !== expectedLength) {
        callback(new ApplicationError(422, "视频上传不完整。"));
        return;
      }
      callback();
    },
  });
  const timer = setTimeout(() => {
    request.destroy(new Error("视频上传超时。"));
  }, UPLOAD_TIMEOUT_MS);
  try {
    await pipeline(request, limiter, createWriteStream(filePath, { flags: "wx" }));
  } catch (error) {
    if (error instanceof ApplicationError) {
      throw error;
    }
    throw new ClientAbortError();
  } finally {
    clearTimeout(timer);
  }
}

async function predictImage(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  content: Buffer,
): Promise<void> {
  const modelHeader = request.headers["x-model-id"];
  const modelId = typeof modelHeader === "string" ? modelHeader : "yolo_two_stage";
  try {
    // A submitted frame keeps running in Python even if the HTTP client leaves.
    const result = await options.application.predict(modelId, content);
    if (!response.writableEnded && !response.destroyed) {
      sendJson(response, 200, result);
    }
  } catch (error) {
    if (response.destroyed || response.writableEnded) {
      return;
    }
    if (error instanceof ApplicationError) {
      sendJson(response, error.status, { error: error.message });
      return;
    }
    options.log?.(`http: prediction failed: ${(error as Error).message}`);
    sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" });
  }
}

function readBody(request: IncomingMessage, expected: number, limit: number): Promise<Buffer> {
  return new Promise<Buffer>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    const cleanup = (): void => {
      request.off("data", onData);
      request.off("end", onEnd);
      request.off("aborted", onAborted);
      request.off("error", onError);
    };
    const onData = (chunk: Buffer): void => {
      total += chunk.length;
      if (total > limit) {
        cleanup();
        reject(new ApplicationError(413, "请选择不超过8MB的图片。"));
        request.destroy();
        return;
      }
      chunks.push(chunk);
    };
    const onEnd = (): void => {
      cleanup();
      if (total !== expected) {
        reject(new ApplicationError(422, "图片上传不完整。"));
        return;
      }
      resolve(Buffer.concat(chunks));
    };
    const onAborted = (): void => {
      cleanup();
      reject(new ClientAbortError());
    };
    const onError = (error: Error): void => {
      cleanup();
      reject(error);
    };
    request.on("data", onData);
    request.on("end", onEnd);
    request.on("aborted", onAborted);
    request.on("error", onError);
  });
}

function allowedRequest(request: IncomingMessage, port: number): boolean {
  const host = request.headers.host;
  if (!host) {
    return false;
  }
  const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
  const origin = request.headers.origin;
  return hosts.has(host) && (!origin || origin === `http://${host}`);
}

function serverPort(server: Server): number {
  const address = server.address();
  return typeof address === "object" && address ? address.port : 0;
}

function sendJson(
  response: ServerResponse,
  status: number,
  value: unknown,
): void {
  sendBytes(response, status, Buffer.from(JSON.stringify(value), "utf8"),
    "application/json; charset=utf-8");
}

function sendBytes(
  response: ServerResponse,
  status: number,
  content: Buffer,
  contentType: string,
): void {
  if (response.writableEnded || response.destroyed) {
    return;
  }
  response.shouldKeepAlive = false;
  response.writeHead(status, {
    "Content-Type": contentType,
    "Content-Length": content.length,
    Connection: "close",
    ...SECURITY_HEADERS,
  });
  response.end(content);
}

/**
 * Reject a request whose body may still be arriving. The complete JSON response
 * (framed by Content-Length) is written immediately, but the connection is only
 * ended after the remaining request body has been discarded without buffering.
 * Node closes a "Connection: close" socket as soon as the response finishes;
 * doing that while a browser is still uploading causes a connection reset before
 * the browser can read this response. The timeout and discard cap bound how long
 * a stalled or oversized upload can occupy the server.
 */
function rejectJson(
  request: IncomingMessage,
  response: ServerResponse,
  status: number,
  value: unknown,
): void {
  if (response.writableEnded || response.destroyed) {
    request.resume();
    return;
  }
  const content = Buffer.from(JSON.stringify(value), "utf8");
  let requestEnded = request.readableEnded;
  let requestClosed = request.destroyed;
  let settled = false;
  let drainedBytes = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const cleanup = (): void => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    request.off("data", onData);
    request.off("end", onRequestEnd);
    request.off("close", onRequestClose);
    request.off("aborted", onRequestAborted);
    request.off("error", onRequestError);
    response.off("close", onResponseClose);
    response.off("error", onResponseError);
  };
  const finishResponse = (): void => {
    if (settled) {
      return;
    }
    settled = true;
    cleanup();
    if (!response.writableEnded && !response.destroyed) {
      response.end();
    }
  };
  const abortConnection = (): void => {
    if (settled) {
      return;
    }
    settled = true;
    cleanup();
    if (!response.destroyed) {
      response.destroy();
    }
    if (!request.destroyed) {
      request.destroy();
    }
  };
  const onData = (chunk: Buffer): void => {
    drainedBytes += chunk.length;
    if (drainedBytes > MAX_REJECT_DRAIN_BYTES) {
      abortConnection();
    }
  };
  const onRequestEnd = (): void => {
    requestEnded = true;
    finishResponse();
  };
  const onRequestClose = (): void => {
    requestClosed = true;
    if (requestEnded) {
      finishResponse();
    } else {
      abortConnection();
    }
  };
  const onRequestAborted = (): void => {
    requestClosed = true;
    abortConnection();
  };
  const onRequestError = (): void => {
    abortConnection();
  };
  const onResponseClose = (): void => {
    if (!response.writableFinished) {
      abortConnection();
    }
  };
  const onResponseError = (): void => {
    abortConnection();
  };

  request.on("data", onData);
  request.on("end", onRequestEnd);
  request.on("close", onRequestClose);
  request.on("aborted", onRequestAborted);
  request.on("error", onRequestError);
  response.once("close", onResponseClose);
  response.once("error", onResponseError);
  timer = setTimeout(abortConnection, UPLOAD_TIMEOUT_MS);
  if (!requestEnded && !requestClosed) {
    request.resume();
  }
  response.shouldKeepAlive = false;
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": content.length,
    Connection: "close",
    ...SECURITY_HEADERS,
  });
  // Send the complete body now, but keep the response open until the request
  // body is drained so Node does not tear down the socket mid-upload.
  response.write(content);
  if (requestEnded || requestClosed) {
    finishResponse();
  }
}
