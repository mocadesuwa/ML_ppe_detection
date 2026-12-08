import { createServer, IncomingMessage, Server, ServerResponse } from "node:http";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { ApplicationError, DemoApplication } from "./application";

export interface DemoServerOptions {
  application: DemoApplication;
  staticRoot: string;
  serverPreview: boolean;
  log?: (message: string) => void;
}

const STATIC_FILES = new Map<string, { filename: string; contentType: string }>([
  ["/", { filename: "index.html", contentType: "text/html; charset=utf-8" }],
  ["/favicon.svg", { filename: "favicon.svg", contentType: "image/svg+xml" }],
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
    "default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; "
    + "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
};

class ClientAbortError extends Error {
  constructor() {
    super("client aborted");
    this.name = "ClientAbortError";
  }
}

export function createDemoServer(options: DemoServerOptions): Server {
  const previewSlot = { busy: false };
  const server = createServer((request, response) => {
    void handleRequest(request, response, options, server, previewSlot);
  });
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
  previewSlot: { busy: boolean },
): Promise<void> {
  try {
    const port = serverPort(server);
    if (!allowedRequest(request, port)) {
      sendJson(response, 403, { error: "仅允许本机同源访问。" }, true, request);
      return;
    }
    if (request.method === "GET") {
      await handleGet(request, response, options);
      return;
    }
    if (request.method === "POST") {
      await handlePost(request, response, options, previewSlot);
      return;
    }
    sendJson(response, 404, { error: "页面不存在。" }, true, request);
  } catch (error) {
    if (error instanceof ClientAbortError) {
      return;
    }
    options.log?.(`http: ${(error as Error).message}`);
    if (!response.writableEnded && !response.destroyed) {
      sendJson(response, 500, { error: "服务处理请求失败。" }, true, request);
    }
  }
}

async function handleGet(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
): Promise<void> {
  const path = request.url ?? "";
  if (path === "/api/models") {
    let metadata;
    try {
      metadata = options.application.metadata();
    } catch (error) {
      sendJson(response, 500, { error: (error as Error).message }, false);
      return;
    }
    sendJson(response, 200, { ...metadata, server_preview: options.serverPreview }, false);
    return;
  }
  const file = STATIC_FILES.get(path);
  if (!file) {
    sendJson(response, 404, { error: "页面不存在。" }, false);
    return;
  }
  try {
    const content = await readFile(join(options.staticRoot, file.filename));
    sendBytes(response, 200, content, file.contentType, false);
  } catch (error) {
    options.log?.(`http: cannot read static file ${file.filename}: ${(error as Error).message}`);
    sendJson(response, 500, { error: "页面读取失败。" }, false);
  }
}

async function handlePost(
  request: IncomingMessage,
  response: ServerResponse,
  options: DemoServerOptions,
  previewSlot: { busy: boolean },
): Promise<void> {
  if (request.url !== "/api/predict") {
    sendJson(response, 404, { error: "接口不存在。" }, false);
    return;
  }
  if (request.headers["transfer-encoding"]) {
    sendJson(response, 400, { error: "请提交完整的图片文件。" }, true, request);
    return;
  }
  if (options.serverPreview && previewSlot.busy) {
    sendJson(response, 503, {
      error: "服务器正在识别另一张图片，请稍后再点“开始识别”。",
    }, true, request);
    return;
  }

  if (options.serverPreview) {
    previewSlot.busy = true;
    response.once("close", () => {
      previewSlot.busy = false;
    });
  }

  let maxUploadBytes: number;
  try {
    maxUploadBytes = options.application.metadata().max_upload_bytes;
  } catch (error) {
    sendJson(response, 500, { error: (error as Error).message }, true, request);
    return;
  }
  const rawLength = request.headers["content-length"];
  const length = typeof rawLength === "string" && /^[0-9]+$/.test(rawLength)
    ? Number(rawLength) : Number.NaN;
  if (!Number.isSafeInteger(length) || length <= 0 || length > maxUploadBytes) {
    sendJson(response, 413, { error: "请选择不超过8MB的图片。" }, true, request);
    return;
  }

  request.setTimeout(15_000, () => {
    request.destroy(new Error("上传超时"));
  });

  let content: Buffer;
  try {
    content = await readBody(request, length, maxUploadBytes);
  } catch (error) {
    if (error instanceof ClientAbortError) {
      return;
    }
    if (error instanceof ApplicationError) {
      sendJson(response, error.status, { error: error.message }, error.status !== 200, request);
      return;
    }
    options.log?.(`http: cannot read upload: ${(error as Error).message}`);
    sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" }, true, request);
    return;
  }
  // The upload timeout must not abort a slow first model load.
  request.setTimeout(0);

  const controller = new AbortController();
  response.once("close", () => {
    if (!response.writableEnded) {
      controller.abort();
    }
  });

  const modelHeader = request.headers["x-model-id"];
  const modelId = typeof modelHeader === "string" ? modelHeader : "yolo_two_stage";
  try {
    const result = await options.application.predict(modelId, content, controller.signal);
    if (!response.writableEnded && !response.destroyed) {
      sendJson(response, 200, result, false);
    }
  } catch (error) {
    if (controller.signal.aborted || response.destroyed || response.writableEnded) {
      return;
    }
    if (error instanceof ApplicationError) {
      sendJson(response, error.status, { error: error.message }, false);
      return;
    }
    options.log?.(`http: prediction failed: ${(error as Error).message}`);
    sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" }, false);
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
  closeBody = false,
  request?: IncomingMessage,
): void {
  sendBytes(response, status, Buffer.from(JSON.stringify(value), "utf8"),
    "application/json; charset=utf-8", closeBody, request);
}

function sendBytes(
  response: ServerResponse,
  status: number,
  content: Buffer,
  contentType: string,
  closeBody = false,
  request?: IncomingMessage,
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
  if (closeBody && request) {
    response.once("finish", () => {
      request.destroy();
    });
  }
}
