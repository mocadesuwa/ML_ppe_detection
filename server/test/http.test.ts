import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { IncomingHttpHeaders, request, Server } from "node:http";
import { AddressInfo, connect as connectSocket } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import test from "node:test";

import {
  ApplicationError,
  DemoApplication,
  VideoAnalysisHandlers,
  VideoAnalysisOptions,
  VideoBackend,
} from "../src/application";
import { createDemoServer, DemoServer, ImageQueueOptions } from "../src/http";
import { InferenceWorker } from "../src/inference-worker";
import {
  ModelsMetadata,
  PredictionResult,
  VIDEO_DEFAULT_METHOD,
  VIDEO_MAX_UPLOAD_BYTES,
  VIDEO_OVERALL_STATUSES,
  VideoAnalysisResult,
  VideoProbeInfo,
  VideoProgressEvent,
} from "../src/protocol";

const STATIC_ROOT = resolve(__dirname, "../../../web/dist");
const MAX_UPLOAD_BYTES = 8 * 1024 * 1024;

const fixturePrediction: PredictionResult = {
  label: "unable_to_determine",
  image_size: { width: 40, height: 50 },
  elapsed_ms: 0,
  device: "cpu",
};

class FakeApplication implements DemoApplication {
  predict = async (modelId: string, content: Buffer): Promise<PredictionResult> => ({
    ...fixturePrediction,
    model_id: modelId,
    source_sha256: createHash("sha256").update(content).digest("hex"),
  });

  metadata(): ModelsMetadata {
    return {
      models: [{ id: "yolo_two_stage", name: "双阶段 YOLO", run_name: "fixture", note: "fixture" }],
      max_upload_bytes: MAX_UPLOAD_BYTES,
    };
  }
}

interface Response {
  status: number;
  headers: IncomingHttpHeaders;
  body: Buffer;
}

interface RunningServer {
  server: Server;
  port: number;
  close: () => Promise<void>;
}

async function startServer(
  application: DemoApplication,
  serverPreview = false,
  video?: VideoBackend,
  staticRoot = STATIC_ROOT,
  imageQueue?: ImageQueueOptions,
): Promise<RunningServer> {
  const server = createDemoServer({
    application,
    staticRoot,
    serverPreview,
    video,
    imageQueue,
    log: () => undefined,
  });
  await new Promise<void>((resolveListen, rejectListen) => {
    server.once("error", rejectListen);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", rejectListen);
      resolveListen();
    });
  });
  const port = (server.address() as AddressInfo).port;
  return {
    server,
    port,
    close: async () => {
      server.closeAllConnections();
      await new Promise<void>((resolveClose) => server.close(() => resolveClose()));
    },
  };
}

function requestServer(
  port: number,
  method: string,
  path: string,
  body?: Buffer,
  headers: Record<string, string | number> = {},
): Promise<Response> {
  const requestHeaders = { ...headers };
  if (body !== undefined && requestHeaders["Content-Length"] === undefined
      && requestHeaders["Transfer-Encoding"] === undefined) {
    requestHeaders["Content-Length"] = body.length;
  }
  return new Promise<Response>((resolveResponse, rejectResponse) => {
    const req = request({
      host: "127.0.0.1",
      port,
      method,
      path,
      headers: requestHeaders,
    }, (res) => {
      const chunks: Buffer[] = [];
      res.on("data", (chunk: Buffer) => chunks.push(chunk));
      res.on("end", () => resolveResponse({
        status: res.statusCode ?? 0,
        headers: res.headers,
        body: Buffer.concat(chunks),
      }));
    });
    req.on("error", rejectResponse);
    if (body !== undefined) {
      req.write(body);
    }
    req.end();
  });
}

function json(response: Response): Record<string, unknown> {
  return JSON.parse(response.body.toString("utf8")) as Record<string, unknown>;
}

function delay(milliseconds: number): Promise<void> {
  return new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds));
}

interface SlowRejectionResponse {
  status: number;
  headers: Record<string, string>;
  body: string;
  bodyJson: Record<string, unknown> | null;
  sent: number;
  written: number;
  writeErrors: string[];
  socketError: string | null;
  hadError: boolean;
  timedOut: boolean;
}

function parseRawHttpResponse(buffer: Buffer): Pick<SlowRejectionResponse, "status" | "headers" | "body" | "bodyJson"> {
  const separator = buffer.indexOf("\r\n\r\n");
  if (separator < 0) {
    return { status: 0, headers: {}, body: "", bodyJson: null };
  }
  const lines = buffer.subarray(0, separator).toString("latin1").split("\r\n");
  const status = Number((lines.shift() ?? "").split(" ")[1] ?? 0);
  const headers: Record<string, string> = {};
  for (const line of lines) {
    const colon = line.indexOf(":");
    if (colon > 0) {
      headers[line.slice(0, colon).trim().toLowerCase()] = line.slice(colon + 1).trim();
    }
  }
  const raw = buffer.subarray(separator + 4);
  const declared = Number(headers["content-length"] ?? raw.length);
  const body = raw.subarray(0, Number.isFinite(declared) ? declared : raw.length).toString("utf8");
  let bodyJson: Record<string, unknown> | null = null;
  try {
    bodyJson = body ? JSON.parse(body) as Record<string, unknown> : null;
  } catch {
    bodyJson = null;
  }
  return { status, headers, body, bodyJson };
}

/**
 * Sends a large request body in delayed chunks. It waits until the complete
 * early JSON response has arrived before uploading the rest of the body, which
 * reproduces a browser/slow client that is still uploading after the server has
 * written its rejection. The old closeBody=request.destroy() path reset the
 * socket here before the remaining chunks could be sent or the response read.
 */
function slowRejectingPost(
  port: number,
  path: string,
  totalBytes: number,
  headers: Record<string, string>,
  options: { firstChunkBytes?: number; chunkBytes?: number; chunkDelayMs?: number } = {},
): Promise<SlowRejectionResponse> {
  const firstChunkBytes = options.firstChunkBytes ?? 16 * 1024;
  const chunkBytes = options.chunkBytes ?? 32 * 1024;
  const chunkDelayMs = options.chunkDelayMs ?? 1;
  return new Promise((resolve) => {
    const socket = connectSocket(port, "127.0.0.1");
    let responseBuffer = Buffer.alloc(0);
    let contentLength: number | null = null;
    let responseComplete = false;
    let resolveResponseReady!: () => void;
    const responseReady = new Promise<void>((resolveReady) => {
      resolveResponseReady = resolveReady;
    });
    let sent = 0;
    let written = 0;
    const writeErrors: string[] = [];
    let socketError: string | null = null;
    let hadError = false;
    let timedOut = false;
    let finished = false;
    let sendTimer: ReturnType<typeof setTimeout> | null = null;

    const finish = (): void => {
      if (finished) {
        return;
      }
      finished = true;
      clearTimeout(timeout);
      if (sendTimer) {
        clearTimeout(sendTimer);
      }
      resolveResponseReady();
      resolve({
        ...parseRawHttpResponse(responseBuffer),
        sent,
        written,
        writeErrors,
        socketError,
        hadError,
        timedOut,
      });
    };
    const writeBody = (size: number): void => {
      if (finished || socket.destroyed || timedOut || sent >= totalBytes) {
        return;
      }
      const count = Math.min(size, totalBytes - sent);
      sent += count;
      socket.write(Buffer.alloc(count, 1), (error?: Error | null) => {
        if (error) {
          writeErrors.push(error.message);
        } else {
          written += count;
        }
      });
    };
    const sendRemaining = (): void => {
      if (finished || socket.destroyed || timedOut || sent >= totalBytes) {
        return;
      }
      writeBody(chunkBytes);
      if (sent < totalBytes) {
        sendTimer = setTimeout(sendRemaining, chunkDelayMs);
      }
    };
    const timeout = setTimeout(() => {
      timedOut = true;
      socket.destroy();
      finish();
    }, 5_000);

    socket.on("connect", () => {
      const requestHeaders: Record<string, string> = {
        Host: `127.0.0.1:${port}`,
        "Content-Length": String(totalBytes),
        ...headers,
      };
      const head = [
        `POST ${path} HTTP/1.1`,
        ...Object.entries(requestHeaders).map(([name, value]) => `${name}: ${value}`),
        "",
        "",
      ].join("\r\n");
      socket.write(head);
      writeBody(firstChunkBytes);
    });
    socket.on("data", (chunk: Buffer) => {
      responseBuffer = Buffer.concat([responseBuffer, chunk]);
      if (contentLength === null) {
        const separator = responseBuffer.indexOf("\r\n\r\n");
        if (separator < 0) {
          return;
        }
        const parsed = parseRawHttpResponse(responseBuffer);
        contentLength = Number(parsed.headers["content-length"] ?? 0);
      }
      const separator = responseBuffer.indexOf("\r\n\r\n");
      if (!responseComplete && separator >= 0 && responseBuffer.length >= separator + 4 + contentLength) {
        responseComplete = true;
        resolveResponseReady();
        // Leave a gap after the early response, like a slow client still uploading.
        sendTimer = setTimeout(sendRemaining, 5);
      }
    });
    socket.on("error", (error: Error & { code?: string }) => {
      socketError = error.code ?? error.message;
    });
    socket.on("close", (closeHadError: boolean) => {
      hadError = closeHadError;
      finish();
    });
  });
}

function assertDrainedJsonRejection(
  response: SlowRejectionResponse,
  expectedStatus: number,
  expectedError: string,
): void {
  const detail = JSON.stringify(response);
  assert.equal(response.timedOut, false, detail);
  assert.equal(response.socketError, null, detail);
  assert.equal(response.hadError, false, detail);
  assert.deepEqual(response.writeErrors, [], detail);
  assert.equal(response.status, expectedStatus, detail);
  assert.deepEqual(response.bodyJson, { error: expectedError }, detail);
  assert.equal(response.headers["content-type"], "application/json; charset=utf-8");
  assert.equal(response.headers["content-length"], String(Buffer.byteLength(response.body)));
  assert.equal(response.headers["connection"], "close");
  assert.equal(response.headers["cache-control"], "no-store");
  assert.equal(response.headers["x-content-type-options"], "nosniff");
  assert.equal(response.headers["x-frame-options"], "DENY");
  assert.match(response.headers["content-security-policy"] ?? "", /media-src 'self' blob:/);
  assert.match(response.headers["content-security-policy"] ?? "", /frame-ancestors 'none'/);
}

test("serves the seven whitelisted assets with the original headers", async () => {
  const running = await startServer(new FakeApplication());
  try {
    for (const [path, expectedType] of [
      ["/", "text/html"],
      ["/favicon.svg", "image/svg+xml"],
      ["/video-logic.js", "text/javascript"],
      ["/app.js", "text/javascript"],
      ["/style.css", "text/css"],
      ["/training.js", "text/javascript"],
      ["/training-summary.json", "application/json"],
    ] as const) {
      const response = await requestServer(running.port, "GET", path);
      assert.equal(response.status, 200, path);
      assert.ok(String(response.headers["content-type"]).startsWith(expectedType), path);
      assert.ok(response.body.length > 0, path);
      assert.equal(response.headers["cache-control"], "no-store");
      assert.match(String(response.headers["content-security-policy"]), /frame-ancestors 'none'/);
      assert.match(String(response.headers["content-security-policy"]), /media-src 'self' blob:/);
      assert.equal(response.headers["x-content-type-options"], "nosniff");
      assert.equal(response.headers["x-frame-options"], "DENY");
    }
    const models = await requestServer(running.port, "GET", "/api/models");
    assert.equal(models.status, 200);
    const metadata = json(models);
    assert.equal((metadata.models as Array<{ id: string }>)[0].id, "yolo_two_stage");
    assert.equal(metadata.max_upload_bytes, MAX_UPLOAD_BYTES);
    assert.equal(metadata.server_preview, false);
  } finally {
    await running.close();
  }
});

test("GET /api/models exposes optional model metadata fields without local paths", async () => {
  class ExtendedApplication extends FakeApplication {
    override metadata(): ModelsMetadata {
      return {
        models: [{
          id: "yolo_two_stage",
          name: "双阶段 YOLO",
          run_name: "fixture",
          note: "fixture",
          version: "course1000-e06-seed123-demo",
          training_dataset: "course1000_v1_20261219",
          device: "cpu",
          status: "loaded",
        }],
        max_upload_bytes: MAX_UPLOAD_BYTES,
      };
    }
  }
  const running = await startServer(new ExtendedApplication());
  try {
    const response = await requestServer(running.port, "GET", "/api/models");
    assert.equal(response.status, 200);
    const metadata = json(response);
    assert.deepEqual(metadata.models, [{
      id: "yolo_two_stage",
      name: "双阶段 YOLO",
      run_name: "fixture",
      note: "fixture",
      version: "course1000-e06-seed123-demo",
      training_dataset: "course1000_v1_20261219",
      device: "cpu",
      status: "loaded",
    }]);
    assert.equal(metadata.max_upload_bytes, MAX_UPLOAD_BYTES);
    assert.equal(metadata.server_preview, false);
    assert.equal(metadata.video, null);
    assert.equal(JSON.stringify(metadata).includes(STATIC_ROOT), false);
  } finally {
    await running.close();
  }
});

test("GET /api/models prefers queryMetadata and refreshes dynamic values", async () => {
  let metadataCalls = 0;
  let queryCalls = 0;
  class DynamicApplication extends FakeApplication {
    override metadata(): ModelsMetadata {
      metadataCalls += 1;
      return {
        models: [{
          id: "yolo_two_stage",
          name: "双阶段 YOLO",
          run_name: "fixture",
          note: "cached",
          version: "old",
          training_dataset: "old",
          device: "cpu",
          status: "standby",
        }],
        max_upload_bytes: MAX_UPLOAD_BYTES,
      };
    }

    async queryMetadata(): Promise<ModelsMetadata> {
      queryCalls += 1;
      return {
        models: [{
          id: "yolo_two_stage",
          name: "双阶段 YOLO",
          run_name: "fixture",
          note: `query-${queryCalls}`,
          version: `v${queryCalls}`,
          training_dataset: "course1000_v1_20261219",
          device: queryCalls === 1 ? "cpu" : "cuda:0",
          status: queryCalls === 1 ? "standby" : "loaded",
        }],
        max_upload_bytes: MAX_UPLOAD_BYTES + queryCalls,
      };
    }
  }
  const running = await startServer(new DynamicApplication(), true);
  try {
    const first = json(await requestServer(running.port, "GET", "/api/models"));
    const firstModel = (first.models as Array<Record<string, unknown>>)[0];
    assert.equal(firstModel.note, "query-1");
    assert.equal(firstModel.version, "v1");
    assert.equal(firstModel.training_dataset, "course1000_v1_20261219");
    assert.equal(firstModel.device, "cpu");
    assert.equal(firstModel.status, "standby");
    assert.equal(first.max_upload_bytes, MAX_UPLOAD_BYTES + 1);
    assert.equal(first.server_preview, true);
    assert.equal(first.video, null);
    assert.equal(metadataCalls, 0);
    assert.equal(queryCalls, 1);

    const second = json(await requestServer(running.port, "GET", "/api/models"));
    const secondModel = (second.models as Array<Record<string, unknown>>)[0];
    assert.equal(secondModel.note, "query-2");
    assert.equal(secondModel.version, "v2");
    assert.equal(secondModel.device, "cuda:0");
    assert.equal(secondModel.status, "loaded");
    assert.equal(second.max_upload_bytes, MAX_UPLOAD_BYTES + 2);
    assert.equal(metadataCalls, 0);
    assert.equal(queryCalls, 2);

    const upload = await requestServer(running.port, "POST", "/api/predict", Buffer.from("ok"));
    assert.equal(upload.status, 200);
    assert.equal(metadataCalls, 1);
    assert.equal(queryCalls, 2);
  } finally {
    await running.close();
  }
});

test("GET /api/models returns 500 when metadata lookup fails", async () => {
  class FailingQueryApplication extends FakeApplication {
    async queryMetadata(): Promise<ModelsMetadata> {
      throw new ApplicationError(503, "元数据暂不可用。");
    }
  }
  class FailingLegacyApplication extends FakeApplication {
    override metadata(): ModelsMetadata {
      throw new Error("legacy metadata unavailable");
    }
  }
  for (const [application, expected] of [
    [new FailingQueryApplication(), "元数据暂不可用。"],
    [new FailingLegacyApplication(), "legacy metadata unavailable"],
  ] as const) {
    const running = await startServer(application);
    try {
      const response = await requestServer(running.port, "GET", "/api/models");
      assert.equal(response.status, 500);
      assert.deepEqual(json(response), { error: expected });
    } finally {
      await running.close();
    }
  }
});

test("serves the whitelisted model-status.js static asset", async () => {
  const staticRoot = mkdtempSync(join(tmpdir(), "goggles-static-"));
  const content = "globalThis.GogglesModelStatus = {};\n";
  writeFileSync(join(staticRoot, "model-status.js"), content, "utf8");
  const running = await startServer(new FakeApplication(), false, undefined, staticRoot);
  try {
    const response = await requestServer(running.port, "GET", "/model-status.js");
    assert.equal(response.status, 200);
    assert.equal(response.headers["content-type"], "text/javascript; charset=utf-8");
    assert.equal(response.body.toString("utf8"), content);
    assert.equal(response.headers["cache-control"], "no-store");
    assert.equal(response.headers["x-content-type-options"], "nosniff");
    assert.equal(response.headers["x-frame-options"], "DENY");
    assert.match(String(response.headers["content-security-policy"]), /frame-ancestors 'none'/);
    assert.equal((await requestServer(running.port, "GET", "/model-status.json")).status, 404);
  } finally {
    await running.close();
    rmSync(staticRoot, { recursive: true, force: true });
  }
});

test("rejects foreign hosts, cross-origin requests and non-whitelisted paths", async () => {
  const running = await startServer(new FakeApplication());
  try {
    const forbiddenHeaders: Array<Record<string, string>> = [
      { Origin: "https://example.org" },
      { Host: "foreign.example" },
      { Host: "127.0.0.1:1" },
    ];
    for (const headers of forbiddenHeaders) {
      const response = await requestServer(
        running.port, "POST", "/api/predict", Buffer.from("png"), headers,
      );
      assert.equal(response.status, 403);
    }
    for (const path of ["/.git/config", "/../README.md", "/weights/best.pt", "/dataset/", "/api/unknown"]) {
      assert.equal((await requestServer(running.port, "GET", path)).status, 404, path);
    }
  } finally {
    await running.close();
  }
});

test("round-trips binary uploads and honors the selected model", async () => {
  const running = await startServer(new FakeApplication());
  try {
    const image = Buffer.from("not-a-real-png-but-round-tripped");
    const selected = await requestServer(
      running.port, "POST", "/api/predict", image, { "X-Model-Id": "yolo_two_stage" },
    );
    assert.equal(selected.status, 200);
    const result = json(selected);
    assert.equal(result.model_id, "yolo_two_stage");
    assert.equal(result.source_sha256, createHash("sha256").update(image).digest("hex"));
    assert.deepEqual(result.image_size, { width: 40, height: 50 });

    const defaultModel = await requestServer(running.port, "POST", "/api/predict", image);
    assert.equal(json(defaultModel).model_id, "yolo_two_stage");
  } finally {
    await running.close();
  }
});

test("returns the original status codes for empty, oversized, chunked and bad requests", async () => {
  const application = new FakeApplication();
  application.predict = async (modelId: string) => {
    if (modelId === "../weights") {
      throw new ApplicationError(422, "请选择页面提供的模型。");
    }
    throw new ApplicationError(422, "图片无法读取，请使用完整、尺寸合适的静态图片。");
  };
  const running = await startServer(application);
  try {
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.alloc(0))).status, 413);
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("bad"), {
      "X-Model-Id": "../weights",
    })).status, 422);
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("bad"))).status, 422);

    const oversized = await new Promise<Response>((resolveResponse, rejectResponse) => {
      const req = request({
        host: "127.0.0.1",
        port: running.port,
        method: "POST",
        path: "/api/predict",
        headers: { "Content-Length": String(MAX_UPLOAD_BYTES + 1) },
      }, (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => resolveResponse({
          status: res.statusCode ?? 0, headers: res.headers, body: Buffer.concat(chunks),
        }));
      });
      req.on("error", rejectResponse);
      req.end();
    });
    assert.equal(oversized.status, 413);

    const chunked = await requestServer(running.port, "POST", "/api/predict", Buffer.from("abc"), {
      "Transfer-Encoding": "chunked",
    });
    assert.equal(chunked.status, 400);
    assert.equal((await requestServer(running.port, "POST", "/api/unknown", Buffer.from("x"))).status, 404);
  } finally {
    await running.close();
  }
});

async function waitForPosition(port: number, id: string, expected: number | null) {
  for (let attempt = 0; attempt < 500; attempt += 1) {
    const status = await requestServer(port, "GET", "/api/queue", undefined, { "X-Queue-Id": id });
    if (json(status).ahead === expected) {
      return;
    }
    await delay(10);
  }
  assert.fail(`Expected ${id} to have ${expected} ahead`);
}

test("runs one prediction and ten waiters in FIFO order with isolated results (injected cap)", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const calls: string[] = [];
  const application = new FakeApplication();
  const predict = application.predict;
  application.predict = async (modelId, content) => {
    calls.push(content.toString());
    await gate;
    return predict(modelId, content);
  };
  const running = await startServer(application, false, undefined, STATIC_ROOT, { maxAdmitted: 11 });
  try {
    const requests: Promise<Response>[] = [];
    const ids = Array.from({ length: 11 }, (_, index) => `photo-${index}`);
    for (const [index, id] of ids.entries()) {
      requests.push(requestServer(running.port, "POST", "/api/predict", Buffer.from(id), {
        "X-Queue-Id": id,
      }));
      await waitForPosition(running.port, id, index);
    }
    assert.deepEqual(calls, [ids[0]]);
    const full = await requestServer(running.port, "POST", "/api/predict", Buffer.alloc(256 * 1024));
    assert.equal(full.status, 503);
    assert.match(String(json(full).error), /队列已满/);
    const slowFull = await slowRejectingPost(running.port, "/api/predict", 256 * 1024, {
      "Content-Type": "image/png",
    });
    assertDrainedJsonRejection(slowFull, 503, "识别队列已满，请稍后重新识别。");
    assert.equal(slowFull.sent, 256 * 1024);
    assert.equal(slowFull.written, 256 * 1024);
    assert.equal((await requestServer(running.port, "GET", "/api/models")).status, 200);

    finish();
    const responses = await Promise.all(requests);
    assert.deepEqual(calls, ids);
    for (const [index, response] of responses.entries()) {
      assert.equal(response.status, 200);
      assert.equal(json(response).source_sha256, createHash("sha256").update(ids[index]).digest("hex"));
    }
    await waitForPosition(running.port, ids[0], null);
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("retry"))).status, 200);
  } finally {
    finish();
    await running.close();
  }
});

test("canceling a waiter updates positions and a failed prediction releases the next job", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const calls: string[] = [];
  const application = new FakeApplication();
  application.predict = async (_model, content) => {
    calls.push(content.toString());
    if (calls.length === 1) {
      await gate;
      throw new ApplicationError(422, "坏图");
    }
    return fixturePrediction;
  };
  const running = await startServer(application, true);
  const url = `http://127.0.0.1:${running.port}/api/predict`;
  try {
    const first = requestServer(running.port, "POST", "/api/predict", Buffer.from("first"), {
      "X-Queue-Id": "first",
    });
    await waitForPosition(running.port, "first", 0);
    const controller = new AbortController();
    const canceled = fetch(url, {
      method: "POST", body: "cancel", headers: { "X-Queue-Id": "cancel" }, signal: controller.signal,
    });
    await waitForPosition(running.port, "cancel", 1);
    const next = requestServer(running.port, "POST", "/api/predict", Buffer.from("next"), {
      "X-Queue-Id": "next",
    });
    await waitForPosition(running.port, "next", 2);
    controller.abort();
    await assert.rejects(canceled, { name: "AbortError" });
    await waitForPosition(running.port, "next", 1);
    await waitForPosition(running.port, "cancel", null);
    finish();
    assert.equal((await first).status, 422);
    assert.equal((await next).status, 200);
    assert.deepEqual(calls, ["first", "next"]);
  } finally {
    finish();
    await running.close();
  }
});

test("default limits admit 100 near-simultaneous images in FIFO order with isolated results", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const calls: string[] = [];
  const application = new FakeApplication();
  const predict = application.predict;
  application.predict = async (modelId, content) => {
    calls.push(content.toString());
    await gate;
    return predict(modelId, content);
  };
  const running = await startServer(application);
  try {
    const ids = Array.from({ length: 100 }, (_, index) => `photo-${index}`);
    const payloads = ids.map((id) => Buffer.from(`payload-${id}`));
    const requests = ids.map((id, index) => requestServer(
      running.port, "POST", "/api/predict", payloads[index], { "X-Queue-Id": id },
    ));
    let positions: Array<number | null> = [];
    const deadline = Date.now() + 8_000;
    while (Date.now() < deadline) {
      positions = await Promise.all(ids.map(async (id) => {
        const response = await requestServer(running.port, "GET", "/api/queue", undefined, {
          "X-Queue-Id": id,
        });
        assert.equal(response.status, 200);
        return json(response).ahead as number | null;
      }));
      if (positions.every((position) => position !== null)) {
        break;
      }
      await delay(10);
    }
    assert.ok(positions.every((position) => position !== null), "not all 100 requests were queued");
    const numericPositions = positions as number[];
    assert.deepEqual(
      [...numericPositions].sort((left, right) => left - right),
      Array.from({ length: 100 }, (_, index) => index),
    );
    const orderedIds = ids
      .map((id, index) => ({ id, position: numericPositions[index] }))
      .sort((left, right) => left.position - right.position)
      .map(({ id }) => id);
    assert.deepEqual(calls, [`payload-${orderedIds[0]}`]);

    const overflow = await requestServer(
      running.port, "POST", "/api/predict", Buffer.from("overflow"),
    );
    assert.equal(overflow.status, 503);
    assert.deepEqual(json(overflow), { error: "识别队列已满，请稍后重新识别。" });

    finish();
    const responses = await Promise.all(requests);
    assert.deepEqual(calls, orderedIds.map((id) => `payload-${id}`));
    for (const [index, response] of responses.entries()) {
      assert.equal(response.status, 200, ids[index]);
      assert.equal(
        json(response).source_sha256,
        createHash("sha256").update(payloads[index]).digest("hex"),
      );
    }
    await waitForPosition(running.port, ids[0], null);
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("retry"))).status, 200);
  } finally {
    finish();
    await running.close();
  }
});

test("byte budget rejects excess image buffers with 503 JSON and drains slow uploads", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const application = new FakeApplication();
  const predict = application.predict;
  application.predict = async (modelId, content) => {
    await gate;
    return predict(modelId, content);
  };
  const running = await startServer(application, false, undefined, STATIC_ROOT, {
    maxAdmitted: 100,
    maxBufferedBytes: 100 * 1024,
  });
  try {
    const holder = requestServer(running.port, "POST", "/api/predict", Buffer.alloc(64 * 1024, 1), {
      "X-Queue-Id": "holder",
    });
    await waitForPosition(running.port, "holder", 0);
    const slow = await slowRejectingPost(running.port, "/api/predict", 64 * 1024, {
      "Content-Type": "image/png",
    });
    assertDrainedJsonRejection(slow, 503, "当前排队图片过多，请稍后重新识别。");
    assert.equal(slow.sent, 64 * 1024);
    assert.equal(slow.written, 64 * 1024);
    const normal = await requestServer(
      running.port, "POST", "/api/predict", Buffer.alloc(64 * 1024, 2),
    );
    assert.equal(normal.status, 503);
    assert.deepEqual(json(normal), { error: "当前排队图片过多，请稍后重新识别。" });
    finish();
    assert.equal((await holder).status, 200);
    const retry = await requestServer(
      running.port, "POST", "/api/predict", Buffer.alloc(64 * 1024, 3),
    );
    assert.equal(retry.status, 200);
  } finally {
    finish();
    await running.close();
  }
});

test("a waiting image times out with 503, frees its position and lets the queue advance", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const calls: string[] = [];
  const application = new FakeApplication();
  const predict = application.predict;
  application.predict = async (modelId, content) => {
    calls.push(content.toString());
    await gate;
    return predict(modelId, content);
  };
  const running = await startServer(application, false, undefined, STATIC_ROOT, {
    maxAdmitted: 2,
    queueTimeoutMs: 300,
  });
  try {
    const first = requestServer(running.port, "POST", "/api/predict", Buffer.from("first"), {
      "X-Queue-Id": "first",
    });
    await waitForPosition(running.port, "first", 0);
    const expiring = requestServer(running.port, "POST", "/api/predict", Buffer.from("expiring"), {
      "X-Queue-Id": "expiring",
    });
    await waitForPosition(running.port, "expiring", 1);
    const timedOut = await expiring;
    assert.equal(timedOut.status, 503);
    assert.deepEqual(json(timedOut), { error: "排队已超过 300 毫秒，请稍后重新识别。" });
    await waitForPosition(running.port, "expiring", null);
    const next = requestServer(running.port, "POST", "/api/predict", Buffer.from("next"), {
      "X-Queue-Id": "next",
    });
    await waitForPosition(running.port, "next", 1);
    assert.deepEqual(calls, ["first"]);
    finish();
    assert.equal((await first).status, 200);
    assert.equal((await next).status, 200);
    assert.deepEqual(calls, ["first", "next"]);
  } finally {
    finish();
    await running.close();
  }
});

test("disconnecting a waiting client frees its position and byte budget immediately", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const calls: string[] = [];
  const application = new FakeApplication();
  const predict = application.predict;
  application.predict = async (modelId, content) => {
    calls.push(content.toString());
    await gate;
    return predict(modelId, content);
  };
  const holderPayload = "h".repeat(32);
  const waiterPayload = "w".repeat(32);
  const thirdPayload = "t".repeat(32);
  const running = await startServer(application, true, undefined, STATIC_ROOT, {
    maxAdmitted: 3,
    maxBufferedBytes: 64,
  });
  const url = `http://127.0.0.1:${running.port}/api/predict`;
  try {
    const holder = requestServer(running.port, "POST", "/api/predict", Buffer.from(holderPayload), {
      "X-Queue-Id": "holder",
    });
    await waitForPosition(running.port, "holder", 0);
    const controller = new AbortController();
    const waiter = fetch(url, {
      method: "POST",
      body: waiterPayload,
      headers: { "X-Queue-Id": "waiter" },
      signal: controller.signal,
    });
    await waitForPosition(running.port, "waiter", 1);
    const budgetFull = await requestServer(
      running.port, "POST", "/api/predict", Buffer.from(thirdPayload), { "X-Queue-Id": "third" },
    );
    assert.equal(budgetFull.status, 503);
    assert.deepEqual(json(budgetFull), { error: "当前排队图片过多，请稍后重新识别。" });
    controller.abort();
    await assert.rejects(waiter, { name: "AbortError" });
    await waitForPosition(running.port, "waiter", null);
    const third = requestServer(running.port, "POST", "/api/predict", Buffer.from(thirdPayload), {
      "X-Queue-Id": "third",
    });
    await waitForPosition(running.port, "third", 1);
    finish();
    assert.equal((await holder).status, 200);
    assert.equal((await third).status, 200);
    assert.deepEqual(calls, [holderPayload, thirdPayload]);
    await waitForPosition(running.port, "third", null);
  } finally {
    finish();
    await running.close();
  }
});

test("duplicate waiting queue ids return 409 without leaking admission capacity", async () => {
  let finish!: () => void;
  const gate = new Promise<void>((resolve) => {
    finish = resolve;
  });
  const application = new FakeApplication();
  const predict = application.predict;
  application.predict = async (modelId, content) => {
    await gate;
    return predict(modelId, content);
  };
  const running = await startServer(application, false, undefined, STATIC_ROOT, { maxAdmitted: 2 });
  try {
    const first = requestServer(running.port, "POST", "/api/predict", Buffer.from("first"), {
      "X-Queue-Id": "same",
    });
    await waitForPosition(running.port, "same", 0);
    const duplicate = await requestServer(
      running.port, "POST", "/api/predict", Buffer.from("duplicate"), { "X-Queue-Id": "same" },
    );
    assert.equal(duplicate.status, 409);
    assert.deepEqual(json(duplicate), { error: "重复的排队编号，请重新识别。" });
    const second = requestServer(running.port, "POST", "/api/predict", Buffer.from("second"), {
      "X-Queue-Id": "other",
    });
    await waitForPosition(running.port, "other", 1);
    finish();
    assert.equal((await first).status, 200);
    assert.equal((await second).status, 200);
  } finally {
    finish();
    await running.close();
  }
});

test("an incomplete upload does not block complete images and can be interrupted", async () => {
  const running = await startServer(new FakeApplication(), true);
  try {
    const accepted = once(running.server, "request");
    const upload = request({
      host: "127.0.0.1",
      port: running.port,
      method: "POST",
      path: "/api/predict",
      headers: { "Content-Length": "5" },
    });
    upload.on("error", () => undefined);
    upload.write("a");
    const [incoming] = await accepted;
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("next"))).status, 200);
    const interrupted = once(incoming, "aborted");
    upload.destroy();
    await interrupted;
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("next"))).status, 200);
  } finally {
    await running.close();
  }
});

test("a disconnect during prediction retains the preview slot until the worker finishes", async () => {
  let started!: () => void;
  const start = new Promise<void>((resolve) => {
    started = resolve;
  });
  let finish!: (result: PredictionResult) => void;
  const pending = new Promise<PredictionResult>((resolve) => {
    finish = resolve;
  });
  const application = new FakeApplication();
  application.predict = async () => {
    started();
    return pending;
  };
  const running = await startServer(application, true);
  try {
    const accepted = once(running.server, "request");
    const req = request({
      host: "127.0.0.1",
      port: running.port,
      method: "POST",
      path: "/api/predict",
      headers: { "Content-Length": "5" },
    });
    req.on("error", () => undefined);
    req.end("abort");
    const [, response] = await accepted;
    const disconnected = once(response, "close");
    await Promise.race([
      start,
      delay(2_000).then(() => {
        throw new Error("aborted upload did not reach prediction");
      }),
    ]);
    req.destroy();
    await disconnected;
    const next = requestServer(running.port, "POST", "/api/predict", Buffer.from("next"), {
      "X-Queue-Id": "next",
    });
    await waitForPosition(running.port, "next", 1);
    finish({ ...fixturePrediction, model_id: "yolo_two_stage" });
    assert.equal((await next).status, 200);
  } finally {
    finish({ ...fixturePrediction, model_id: "yolo_two_stage" });
    await running.close();
  }
});

test("closing the server ends a pending request without leaving the server hanging", async () => {
  const application = new FakeApplication();
  let started!: () => void;
  const startedPromise = new Promise<void>((resolveStarted) => {
    started = resolveStarted;
  });
  let finish!: (result: PredictionResult) => void;
  const prediction = new Promise<PredictionResult>((resolve) => {
    finish = resolve;
  });
  application.predict = async () => {
    started();
    return prediction;
  };
  const running = await startServer(application);
  const pending = requestServer(running.port, "POST", "/api/predict", Buffer.from("pending"));
  const pendingRejection = assert.rejects(pending);
  await startedPromise;
  const closed = running.close();
  await Promise.race([
    closed,
    delay(2_000).then(() => {
      throw new Error("server close timed out");
    }),
  ]);
  await pendingRejection;
  finish({ ...fixturePrediction, model_id: "yolo_two_stage" });
});

const MP4_FIXTURE = Buffer.concat([
  Buffer.from([0, 0, 0, 0x18]),
  Buffer.from("ftypisom", "latin1"),
  Buffer.alloc(128, 7),
]);

const VIDEO_PROBE_FIXTURE: VideoProbeInfo = {
  duration_ms: 5000,
  duration_s: 5,
  fps: 20,
  frame_count: 100,
  width: 64,
  height: 48,
  container: "mp4",
};

function videoResultFixture(overrides: Partial<VideoAnalysisResult> = {}): VideoAnalysisResult {
  return {
    video: {
      duration_ms: 5000,
      duration_s: 5,
      fps: 20,
      frame_count: 100,
      width: 64,
      height: 48,
      container: "mp4",
      sample_fps: 5,
    },
    sample_fps: 5,
    aggregation: {
      method: "hysteresis",
      config: {
        window_ms: 1000,
        min_consecutive: 3,
        occlusion_bridge_ms: 500,
        min_valid_coverage: 0.5,
        long_unable_ms: 2000,
      },
    },
    overall: {
      status: "wearing_throughout",
      status_cn: "全程佩戴",
      reason: "all_valid_intervals_wearing",
      reason_cn: "有效时段内全程佩戴",
    },
    durations_ms: { wearing: 5000, not_wearing: 0, unable: 0 },
    durations_s: { wearing: 5, not_wearing: 0, unable: 0 },
    valid_coverage: 1,
    valid_wearing_rate: 1,
    longest_unable_ms: 0,
    total_duration_ms: 5000,
    segments: [{
      start_ms: 0,
      end_ms: 5000,
      duration_ms: 5000,
      start_s: 0,
      end_s: 5,
      duration_s: 5,
      status: "wearing",
      status_cn: "佩戴",
      reason: "hysteresis_confirmed",
      reason_cn: "迟滞连续确认",
      reasons: ["hysteresis_confirmed"],
      evidence_frames: [0, 1],
    }],
    frames: [{
      frame_index: 0,
      timestamp_ms: 0,
      timestamp_s: 0,
      width: 64,
      height: 48,
      face_box: null,
      label: "wearing_goggles",
      status: "wearing",
      status_cn: "佩戴",
      reason: "yolo_classified",
      reason_cn: "yolo_classified",
      confidence: 0.9,
      probabilities: { wearing_goggles: 0.9, not_wearing_goggles: 0.1 },
      elapsed_ms: 2,
      pipeline_elapsed_ms: 1,
      encoded_bytes: 100,
      device: "cpu",
    }],
    resources: {
      processing_elapsed_ms: 123,
      peak_memory_mb: 64,
      sampled_frames: 25,
      requested_device: "0",
      pipeline_device: "cuda:0",
      frame_device_counts: { "cuda:0": 20, cpu: 5 },
      fallback: {
        attempted_frames: 3,
        adopted_frames: 1,
        skipped_near_blank_frames: 0,
        skipped_dark_frames: 2,
      },
    },
    suppressed_raw_valid_frames: 0,
    suppressed_raw_valid_by_status: { wearing: 0, not_wearing: 0 },
    suppressed_raw_valid: [],
    ...overrides,
  };
}

interface FakeVideoRun {
  id: string;
  path: string;
  options: VideoAnalysisOptions;
  handlers: VideoAnalysisHandlers;
  cancelCalls: number;
}

class FakeVideoBackend implements VideoBackend {
  probes: string[] = [];
  probeError: Error | null = null;
  runs: FakeVideoRun[] = [];

  async probeVideo(path: string): Promise<VideoProbeInfo> {
    this.probes.push(path);
    if (this.probeError) {
      throw this.probeError;
    }
    return { ...VIDEO_PROBE_FIXTURE };
  }

  startVideoAnalysis(
    id: string,
    path: string,
    options: VideoAnalysisOptions,
    handlers: VideoAnalysisHandlers,
  ): { id: string; cancel(): Promise<void> } {
    const run: FakeVideoRun = { id, path, options, handlers, cancelCalls: 0 };
    this.runs.push(run);
    let resolveSettled!: () => void;
    const settled = new Promise<void>((resolvePromise) => {
      resolveSettled = resolvePromise;
    });
    return {
      id,
      cancel: async () => {
        run.cancelCalls += 1;
        try {
          handlers.onCancelled();
        } finally {
          resolveSettled();
        }
      },
    };
  }

  run(id: string): FakeVideoRun {
    const run = [...this.runs].reverse().find((candidate) => candidate.id === id);
    assert.ok(run, `missing fake video run ${id}`);
    return run;
  }

  emitProgress(id: string, event: VideoProgressEvent): void {
    this.run(id).handlers.onProgress(event);
  }

  emitResult(id: string, result: VideoAnalysisResult): void {
    this.run(id).handlers.onResult(result);
  }

  emitError(id: string, error: Error): void {
    this.run(id).handlers.onError(error);
  }
}

function managerOf(running: RunningServer) {
  const manager = (running.server as DemoServer).videoTasks;
  assert.ok(manager, "video task manager missing");
  return manager;
}

async function waitForTask(
  port: number,
  id: string,
  predicate: (body: Record<string, unknown>) => boolean,
  timeoutMs = 5_000,
  intervalMs = 10,
): Promise<Record<string, unknown>> {
  const deadline = Date.now() + timeoutMs;
  let last: Record<string, unknown> = {};
  while (Date.now() < deadline) {
    const response = await requestServer(port, "GET", `/api/video/${id}`);
    assert.equal(response.status, 200);
    last = json(response);
    if (predicate(last)) {
      return last;
    }
    await delay(intervalMs);
  }
  assert.fail(`video task ${id} did not reach expected state: ${JSON.stringify(last)}`);
}

async function postVideo(
  port: number,
  body: Buffer = MP4_FIXTURE,
  path = "/api/video",
  headers: Record<string, string | number> = { "Content-Type": "video/mp4" },
) {
  return requestServer(port, "POST", path, body, headers);
}

async function waitForDirectoryEmpty(directory: string, timeoutMs = 3_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!existsSync(directory) || readdirSync(directory).length === 0) {
      return;
    }
    await delay(20);
  }
  assert.fail(`temporary directory is not empty: ${readdirSync(directory).join(", ")}`);
}

test("video capabilities are additive in GET /api/models without changing image fields", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  try {
    const response = await requestServer(running.port, "GET", "/api/models");
    assert.equal(response.status, 200);
    const metadata = json(response);
    assert.equal((metadata.models as Array<{ id: string }>)[0].id, "yolo_two_stage");
    assert.equal(metadata.max_upload_bytes, MAX_UPLOAD_BYTES);
    assert.equal(metadata.server_preview, false);
    const capabilities = metadata.video as Record<string, unknown>;
    assert.equal(capabilities.max_upload_bytes, VIDEO_MAX_UPLOAD_BYTES);
    assert.equal(capabilities.min_duration_ms, 5_000);
    assert.equal(capabilities.max_duration_ms, 60_000);
    assert.equal(capabilities.max_long_edge, 1920);
    assert.equal(capabilities.max_short_edge, 1080);
    assert.equal(capabilities.default_sample_fps, 5);
    assert.deepEqual(capabilities.supported_sample_fps, [2, 5, 10]);
    assert.equal(capabilities.default_method, VIDEO_DEFAULT_METHOD);
    assert.deepEqual(capabilities.methods, [
      "voting", "confidence_weighted", "consecutive_confirmation", "hysteresis",
    ]);
    assert.equal(capabilities.max_active_tasks, 1);
    assert.equal(capabilities.max_queued_tasks, 2);
  } finally {
    await running.close();
    await managerOf(running).shutdown();
  }
});

test("video upload rejects empty, wrong type, chunked, oversized and invalid videos cleanly", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const tempRoot = managerOf(running).tempRoot;
  try {
    const empty = await requestServer(running.port, "POST", "/api/video", Buffer.alloc(0));
    assert.equal(empty.status, 400);
    assert.match(String(json(empty).error), /MP4/);

    const wrongType = await postVideo(running.port, MP4_FIXTURE, "/api/video", {
      "Content-Type": "image/png",
    });
    assert.equal(wrongType.status, 415);
    assert.match(String(json(wrongType).error), /MP4/);

    const fakeMp4 = await postVideo(running.port, Buffer.from("not-an-mp4-file"));
    assert.equal(fakeMp4.status, 415);
    assert.match(String(json(fakeMp4).error), /MP4/);

    const chunked = await postVideo(running.port, MP4_FIXTURE, "/api/video", {
      "Content-Type": "video/mp4",
      "Transfer-Encoding": "chunked",
    });
    assert.equal(chunked.status, 400);

    const oversized = await new Promise<Response>((resolveResponse, rejectResponse) => {
      const req = request({
        host: "127.0.0.1",
        port: running.port,
        method: "POST",
        path: "/api/video",
        headers: {
          "Content-Type": "video/mp4",
          "Content-Length": String(VIDEO_MAX_UPLOAD_BYTES + 1),
        },
      }, (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => resolveResponse({
          status: res.statusCode ?? 0, headers: res.headers, body: Buffer.concat(chunks),
        }));
      });
      req.on("error", rejectResponse);
      req.end();
    });
    assert.equal(oversized.status, 413);
    assert.match(String(json(oversized).error), /100MB/);

    video.probeError = new ApplicationError(
      422,
      "视频时长需在5至60秒之间（当前为2.0秒）。",
      "invalid_duration",
    );
    const invalidDuration = await postVideo(running.port);
    assert.equal(invalidDuration.status, 422);
    assert.equal(json(invalidDuration).error, "视频时长需在5至60秒之间（当前为2.0秒）。");
    assert.equal(json(invalidDuration).code, "invalid_duration");
    video.probeError = null;

    const badFps = await postVideo(running.port, MP4_FIXTURE, "/api/video?sample_fps=0");
    assert.equal(badFps.status, 422);
    assert.match(String(json(badFps).error), /采样帧率/);
    const badMethod = await postVideo(running.port, MP4_FIXTURE, "/api/video?method=unknown");
    assert.equal(badMethod.status, 422);
    assert.match(String(json(badMethod).error), /聚合方法/);

    assert.equal(video.runs.length, 0);
    assert.deepEqual(readdirSync(tempRoot), []);
  } finally {
    await running.close();
    await managerOf(running).shutdown();
  }
});

test("queue-full video rejection drains slow large uploads and returns 503 JSON", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  const tempRoot = manager.tempRoot;
  try {
    const created: string[] = [];
    for (let index = 0; index < 3; index += 1) {
      const response = await postVideo(running.port);
      assert.equal(response.status, 202);
      created.push(String(json(response).task_id));
    }
    for (const size of [64 * 1024, 576_883]) {
      const response = await slowRejectingPost(running.port, "/api/video", size, {
        "Content-Type": "video/mp4",
      });
      assertDrainedJsonRejection(response, 503, "视频分析队列已满，请稍后再试。");
      assert.equal(response.sent, size);
      assert.equal(response.written, size);
    }
    for (const size of [1024, 64 * 1024, 576_883, 5 * 1024 * 1024]) {
      const response = await fetch(`http://127.0.0.1:${running.port}/api/video`, {
        method: "POST",
        headers: { "Content-Type": "video/mp4" },
        body: Buffer.alloc(size, 2),
      });
      const text = await response.text();
      assert.equal(response.status, 503, `${size}: ${text}`);
      assert.equal(response.headers.get("content-type"), "application/json; charset=utf-8");
      assert.equal(response.headers.get("content-length"), String(Buffer.byteLength(text)));
      assert.equal(response.headers.get("cache-control"), "no-store");
      assert.equal(response.headers.get("x-content-type-options"), "nosniff");
      assert.equal(response.headers.get("x-frame-options"), "DENY");
      assert.match(response.headers.get("content-security-policy") ?? "", /frame-ancestors 'none'/);
      assert.deepEqual(JSON.parse(text), { error: "视频分析队列已满，请稍后再试。" });
    }
    assert.equal(video.probes.length, 3);
    assert.equal(video.runs.length, 1);
    assert.equal(readdirSync(tempRoot).length, 3);
    const cancelled = await requestServer(running.port, "DELETE", `/api/video/${created[1]}`);
    assert.equal(cancelled.status, 200);
    assert.equal(json(cancelled).status, "cancelled");
    const next = await postVideo(running.port);
    assert.equal(next.status, 202);
    assert.equal(json(next).queue_position, 2);
  } finally {
    await running.close();
    await managerOf(running).shutdown();
  }
});

test("video early rejections drain slow large uploads before ending the connection", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  const tempRoot = manager.tempRoot;
  try {
    const wrongType = await slowRejectingPost(running.port, "/api/video", 576_883, {
      "Content-Type": "image/png",
    });
    assertDrainedJsonRejection(wrongType, 415, "仅支持MP4视频，请上传有效的MP4文件。");
    assert.equal(wrongType.sent, 576_883);
    assert.equal(wrongType.written, 576_883);

    const badFps = await slowRejectingPost(running.port, "/api/video?sample_fps=0", 576_883, {
      "Content-Type": "video/mp4",
    });
    assertDrainedJsonRejection(badFps, 422, "采样帧率需为大于0且不超过30的数字。");
    assert.equal(badFps.sent, 576_883);
    assert.equal(badFps.written, 576_883);

    assert.equal(video.probes.length, 0);
    assert.equal(video.runs.length, 0);
    assert.deepEqual(readdirSync(tempRoot), []);
  } finally {
    await running.close();
    await managerOf(running).shutdown();
  }

  const noVideo = await startServer(new FakeApplication());
  try {
    const disabled = await slowRejectingPost(noVideo.port, "/api/video", 64 * 1024, {
      "Content-Type": "video/mp4",
    });
    assertDrainedJsonRejection(disabled, 501, "视频分析未启用。");
    assert.equal(disabled.sent, 64 * 1024);
    assert.equal(disabled.written, 64 * 1024);
  } finally {
    await noVideo.close();
  }
});

test("video task creation reports progress and result, hides temp paths and cleans files", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  const tempRoot = manager.tempRoot;
  try {
    const created = await postVideo(running.port);
    assert.equal(created.status, 202);
    const snapshot = json(created);
    const taskId = String(snapshot.task_id);
    assert.match(taskId, /^[0-9a-f-]{36}$/);
    assert.equal(snapshot.status, "processing");
    assert.equal((snapshot.progress as VideoProgressEvent).stage, "validating");
    assert.equal(snapshot.sample_fps, 5);
    assert.equal(snapshot.method, VIDEO_DEFAULT_METHOD);
    assert.deepEqual(snapshot.video, VIDEO_PROBE_FIXTURE);
    assert.equal(snapshot.result, null);
    assert.equal(snapshot.error, null);
    assert.equal(JSON.stringify(snapshot).includes(tempRoot), false);
    const run = video.run(taskId);
    assert.ok(run.path.startsWith(tempRoot));
    assert.equal(existsSync(run.path), true);
    assert.deepEqual(run.options, { sampleFps: 5, method: VIDEO_DEFAULT_METHOD });

    const event: VideoProgressEvent = {
      stage: "analyzing",
      percent: 40,
      sampled_frames: 10,
      timestamp_ms: 2000,
      duration_ms: 5000,
      frame_index: 20,
      pipeline_device: "cuda:0",
      frame_device: "cuda:0",
    };
    video.emitProgress(taskId, event);
    const processing = json(await requestServer(running.port, "GET", `/api/video/${taskId}`));
    assert.equal(processing.status, "processing");
    assert.deepEqual(processing.progress, event);
    assert.equal((processing.progress as VideoProgressEvent).pipeline_device, "cuda:0");
    assert.equal((processing.progress as VideoProgressEvent).frame_device, "cuda:0");
    assert.equal(JSON.stringify(processing).includes(tempRoot), false);

    const result = videoResultFixture();
    video.emitResult(taskId, result);
    const finished = await waitForTask(running.port, taskId, (body) => body.status === "succeeded");
    assert.deepEqual(finished.result, result);
    const finishedResult = finished.result as VideoAnalysisResult;
    assert.equal(finishedResult.resources.pipeline_device, "cuda:0");
    assert.equal(finishedResult.resources.requested_device, "0");
    assert.deepEqual(finishedResult.resources.frame_device_counts, { "cuda:0": 20, cpu: 5 });
    assert.equal(finishedResult.resources.fallback?.skipped_dark_frames, 2);
    assert.equal(finishedResult.suppressed_raw_valid_frames, 0);
    assert.equal(finished.error, null);
    assert.equal((finished.progress as Record<string, unknown>).stage, "completed");
    assert.equal((finished.progress as Record<string, unknown>).percent, 100);
    assert.equal((finished.video as VideoProbeInfo).duration_ms, 5000);
    assert.equal(typeof finished.started_at, "string");
    assert.equal(typeof finished.finished_at, "string");
    assert.ok(Number(finished.elapsed_ms) >= 0);
    assert.equal(existsSync(run.path), false);
    assert.deepEqual(readdirSync(tempRoot), []);

    const custom = await postVideo(running.port, MP4_FIXTURE, "/api/video?sample_fps=10&method=voting");
    assert.equal(custom.status, 202);
    const customId = String(json(custom).task_id);
    assert.deepEqual(video.run(customId).options, { sampleFps: 10, method: "voting" });
    assert.equal(json(custom).sample_fps, 10);
    assert.equal(json(custom).method, "voting");
    const customResult = videoResultFixture({
      sample_fps: 10,
      overall: {
        status: "not_wearing_segment",
        status_cn: "存在未佩戴时段",
        reason: "not_wearing_segment_detected",
        reason_cn: "存在明确未佩戴时段",
      },
      segments: [
        {
          start_ms: 0, end_ms: 3000, duration_ms: 3000, start_s: 0, end_s: 3, duration_s: 3,
          status: "wearing", status_cn: "佩戴", reason: "hysteresis_confirmed",
          reason_cn: "迟滞连续确认", reasons: ["hysteresis_confirmed"], evidence_frames: [0],
        },
        {
          start_ms: 3000, end_ms: 5000, duration_ms: 2000, start_s: 3, end_s: 5, duration_s: 2,
          status: "not_wearing", status_cn: "未佩戴", reason: "hysteresis_confirmed",
          reason_cn: "迟滞连续确认", reasons: ["hysteresis_confirmed"], evidence_frames: [1],
        },
      ],
      durations_ms: { wearing: 3000, not_wearing: 2000, unable: 0 },
      durations_s: { wearing: 3, not_wearing: 2, unable: 0 },
      valid_coverage: 1,
      valid_wearing_rate: 0.6,
    });
    video.emitResult(customId, customResult);
    const customDone = await waitForTask(running.port, customId, (body) => body.status === "succeeded");
    const customBody = customDone.result as VideoAnalysisResult;
    assert.equal(customBody.segments[0].start_ms, 0);
    assert.equal(customBody.segments[0].end_ms, 3000);
    assert.equal(customBody.segments[1].start_ms, 3000);
    assert.equal(customBody.segments[1].end_ms, 5000);
    assert.equal(customBody.overall.status, "not_wearing_segment");
    assert.deepEqual(readdirSync(tempRoot), []);
  } finally {
    await running.close();
    await manager.shutdown();
  }
});

test("video manager keeps only a bounded window of terminal tasks without dropping active or queued work", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  try {
    const completedIds: string[] = [];
    for (let index = 0; index < 20; index += 1) {
      const created = await postVideo(running.port);
      assert.equal(created.status, 202);
      const taskId = String(json(created).task_id);
      video.emitResult(taskId, videoResultFixture());
      const finished = await waitForTask(running.port, taskId, (body) => body.status === "succeeded");
      assert.equal(finished.status, "succeeded");
      assert.ok(finished.result);
      completedIds.push(taskId);
    }
    for (const evictedId of completedIds.slice(0, 4)) {
      const evicted = await requestServer(running.port, "GET", `/api/video/${evictedId}`);
      assert.equal(evicted.status, 404);
    }
    for (const retainedId of completedIds.slice(4)) {
      const retained = await requestServer(running.port, "GET", `/api/video/${retainedId}`);
      assert.equal(retained.status, 200);
      const body = json(retained);
      assert.equal(body.status, "succeeded");
      assert.ok(body.result);
    }

    const active = json(await postVideo(running.port));
    const activeId = String(active.task_id);
    assert.equal(active.status, "processing");
    const queuedA = json(await postVideo(running.port));
    const queuedB = json(await postVideo(running.port));
    const queuedAId = String(queuedA.task_id);
    const queuedBId = String(queuedB.task_id);
    assert.equal(queuedA.status, "queued");
    assert.equal(queuedB.status, "queued");
    assert.equal((await requestServer(running.port, "GET", `/api/video/${activeId}`)).status, 200);
    assert.equal(
      json(await requestServer(running.port, "GET", `/api/video/${queuedAId}`)).status,
      "queued",
    );
    assert.equal(
      json(await requestServer(running.port, "GET", `/api/video/${queuedBId}`)).status,
      "queued",
    );

    video.emitResult(activeId, videoResultFixture());
    const activeDone = await waitForTask(running.port, activeId, (body) => body.status === "succeeded");
    assert.equal(activeDone.status, "succeeded");
    assert.equal((await requestServer(running.port, "GET", `/api/video/${completedIds[4]}`)).status, 404);
    assert.equal((await requestServer(running.port, "GET", `/api/video/${completedIds[5]}`)).status, 200);
    const promoted = json(await requestServer(running.port, "GET", `/api/video/${queuedAId}`));
    assert.equal(promoted.status, "processing");
    const stillQueued = json(await requestServer(running.port, "GET", `/api/video/${queuedBId}`));
    assert.equal(stillQueued.status, "queued");
    assert.equal(stillQueued.queue_position, 1);
  } finally {
    await running.close();
    await manager.shutdown();
  }
});

test("video cancel frees active and queued slots, enforces concurrency and cleans temp files", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  const tempRoot = manager.tempRoot;
  try {
    const created = [];
    for (let index = 0; index < 3; index += 1) {
      const response = await postVideo(running.port);
      assert.equal(response.status, 202);
      created.push(response);
    }
    const ids = created.map((response) => String(json(response).task_id));
    assert.equal(json(created[0]).status, "processing");
    assert.equal(json(created[1]).status, "queued");
    assert.equal(json(created[1]).queue_position, 1);
    assert.equal(json(created[2]).status, "queued");
    assert.equal(json(created[2]).queue_position, 2);
    assert.equal(video.runs.length, 1);

    const full = await postVideo(running.port);
    assert.equal(full.status, 503);
    assert.match(String(json(full).error), /队列已满/);
    assert.equal(video.probes.length, 3);

    const cancelledQueued = await requestServer(running.port, "DELETE", `/api/video/${ids[1]}`);
    assert.equal(cancelledQueued.status, 200);
    assert.equal(json(cancelledQueued).status, "cancelled");
    assert.equal(video.run(ids[0]).cancelCalls, 0);
    const third = json(await requestServer(running.port, "GET", `/api/video/${ids[2]}`));
    assert.equal(third.queue_position, 1);
    assert.equal(existsSync(video.run(ids[0]).path), true);

    const fourth = await postVideo(running.port);
    assert.equal(fourth.status, 202);
    const fourthId = String(json(fourth).task_id);
    assert.equal(json(fourth).queue_position, 2);
    assert.equal(video.runs.some((run) => run.id === ids[1]), false);

    const cancelledActive = await requestServer(running.port, "DELETE", `/api/video/${ids[0]}`);
    assert.equal(cancelledActive.status, 200);
    assert.equal(json(cancelledActive).status, "cancelled");
    assert.equal(video.run(ids[0]).cancelCalls, 1);
    const next = json(await requestServer(running.port, "GET", `/api/video/${ids[2]}`));
    assert.equal(next.status, "processing");
    assert.ok(video.run(ids[2]));

    const repeatDelete = await requestServer(running.port, "DELETE", `/api/video/${ids[0]}`);
    assert.equal(repeatDelete.status, 200);
    assert.equal(json(repeatDelete).status, "cancelled");
    const unknownDelete = await requestServer(running.port, "DELETE", "/api/video/does-not-exist");
    assert.equal(unknownDelete.status, 404);
    const unknownGet = await requestServer(running.port, "GET", "/api/video/does-not-exist");
    assert.equal(unknownGet.status, 404);

    assert.equal((await requestServer(running.port, "DELETE", `/api/video/${ids[2]}`)).status, 200);
    const fourthProcessing = await waitForTask(
      running.port, fourthId, (body) => body.status === "processing",
    );
    assert.equal(fourthProcessing.status, "processing");
    const fourthCancelled = await requestServer(running.port, "DELETE", `/api/video/${fourthId}`);
    assert.equal(fourthCancelled.status, 200);
    assert.equal(json(fourthCancelled).status, "cancelled");
    await waitForDirectoryEmpty(tempRoot);
    assert.deepEqual(readdirSync(tempRoot), []);
  } finally {
    await running.close();
    await manager.shutdown();
  }
});

test("video worker errors fail the task, clean up and allow the next task", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const tempRoot = managerOf(running).tempRoot;
  try {
    const first = json(await postVideo(running.port));
    const firstId = String(first.task_id);
    const firstPath = video.run(firstId).path;
    video.emitError(firstId, new ApplicationError(
      500, "视频分析失败，请检查服务窗口中的提示。", "analysis_failed",
    ));
    const failed = await waitForTask(running.port, firstId, (body) => body.status === "failed");
    assert.deepEqual(failed.error, {
      code: "analysis_failed",
      message: "视频分析失败，请检查服务窗口中的提示。",
    });
    assert.equal(failed.result, null);
    assert.equal(existsSync(firstPath), false);
    assert.deepEqual(readdirSync(tempRoot), []);

    const second = json(await postVideo(running.port));
    const secondId = String(second.task_id);
    video.emitResult(secondId, videoResultFixture());
    const succeeded = await waitForTask(running.port, secondId, (body) => body.status === "succeeded");
    assert.equal(succeeded.status, "succeeded");
    assert.deepEqual(readdirSync(tempRoot), []);
  } finally {
    await running.close();
    await managerOf(running).shutdown();
  }
});

test("an aborted video upload removes the partial file and frees its slot", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  const tempRoot = manager.tempRoot;
  try {
    const req = request({
      host: "127.0.0.1",
      port: running.port,
      method: "POST",
      path: "/api/video",
      headers: {
        "Content-Type": "video/mp4",
        "Content-Length": "1000",
      },
    });
    req.on("error", () => undefined);
    req.write(MP4_FIXTURE.subarray(0, 20));
    const deadline = Date.now() + 2_000;
    while (readdirSync(tempRoot).length === 0 && Date.now() < deadline) {
      await delay(10);
    }
    assert.ok(readdirSync(tempRoot).length > 0, "upload temp directory was not created");
    req.destroy();
    await waitForDirectoryEmpty(tempRoot);
    assert.deepEqual(readdirSync(tempRoot), []);
    assert.equal(video.probes.length, 0);

    const next = await postVideo(running.port);
    assert.equal(next.status, 202);
    const nextId = String(json(next).task_id);
    video.emitResult(nextId, videoResultFixture());
    await waitForTask(running.port, nextId, (body) => body.status === "succeeded");
    assert.deepEqual(readdirSync(tempRoot), []);
  } finally {
    await running.close();
    await manager.shutdown();
  }
});

test("closing the server cancels video tasks and removes temporary files", async () => {
  const video = new FakeVideoBackend();
  const running = await startServer(new FakeApplication(), false, video);
  const manager = managerOf(running);
  const tempRoot = manager.tempRoot;
  const first = json(await postVideo(running.port));
  const second = json(await postVideo(running.port));
  assert.equal(first.status, "processing");
  assert.equal(second.status, "queued");
  assert.equal(readdirSync(tempRoot).length, 2);
  await running.close();
  await manager.shutdown();
  assert.equal(video.run(String(first.task_id)).cancelCalls, 1);
  assert.equal(existsSync(tempRoot), false);
});

function createRealSyntheticVideo(directory: string): string {
  const root = resolve(__dirname, "../../..");
  const python = process.platform === "win32"
    ? join(root, ".venv", "Scripts", "python.exe")
    : join(root, ".venv", "bin", "python");
  const path = join(directory, "synthetic-real.mp4");
  const script = [
    "import sys, cv2, numpy as np",
    "path = sys.argv[1]",
    "writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (64, 48))",
    "assert writer.isOpened()",
    "for _ in range(25):",
    "    frame = np.full((48, 64, 3), 128, np.uint8)",
    "    writer.write(frame)",
    "writer.release()",
  ].join("\n");
  const result = spawnSync(python, ["-c", script, path], { cwd: root, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr || result.stdout);
  return path;
}

test("real Python worker analyzes a synthetic MP4 through the video endpoints", { timeout: 90_000 }, async () => {
  const root = resolve(__dirname, "../../..");
  const python = process.platform === "win32"
    ? join(root, ".venv", "Scripts", "python.exe")
    : join(root, ".venv", "bin", "python");
  const tempDir = mkdtempSync(join(tmpdir(), "goggles-real-video-"));
  const logs: string[] = [];
  let worker: InferenceWorker | null = null;
  let server: DemoServer | null = null;
  try {
    const videoPath = createRealSyntheticVideo(tempDir);
    const videoBytes = readFileSync(videoPath);
    worker = new InferenceWorker({
      command: python,
      args: [
        "-X", "utf8", "-u", "-m", "src.backend.inference_worker",
        "--device", "cpu",
      ],
      cwd: root,
      env: { ...process.env, PYTHONIOENCODING: "utf-8" },
      handshakeTimeoutMs: 60_000,
      log: (message) => logs.push(message),
    });
    const metadata = await worker.ready();
    assert.equal(metadata.models[0].id, "yolo_two_stage");
    server = createDemoServer({
      application: worker,
      video: worker,
      staticRoot: STATIC_ROOT,
      serverPreview: true,
      log: (message) => logs.push(message),
    });
    await new Promise<void>((resolveListen, rejectListen) => {
      server!.once("error", rejectListen);
      server!.listen(0, "127.0.0.1", () => {
        server!.off("error", rejectListen);
        resolveListen();
      });
    });
    const port = (server.address() as AddressInfo).port;

    const created = await postVideo(port, videoBytes, "/api/video?sample_fps=2");
    assert.equal(created.status, 202, created.body.toString("utf8"));
    const createdBody = json(created);
    const taskId = String(createdBody.task_id);
    const snapshot = await waitForTask(
      port,
      taskId,
      (body) => body.status === "succeeded" || body.status === "failed" || body.status === "cancelled",
      80_000,
      100,
    );
    assert.equal(snapshot.status, "succeeded", JSON.stringify(snapshot.error));
    const result = snapshot.result as VideoAnalysisResult;
    assert.ok((VIDEO_OVERALL_STATUSES as readonly string[]).includes(result.overall.status));
    assert.equal(result.overall.status, "unable_to_determine");
    assert.equal(result.frames.length, 10);
    assert.equal(result.video.duration_ms, 5000);
    assert.equal(result.segments[0].start_ms, 0);
    assert.equal(result.segments[result.segments.length - 1].end_ms, result.video.duration_ms);
    let cursor = 0;
    let total = 0;
    for (const segment of result.segments) {
      assert.equal(segment.start_ms, cursor);
      assert.ok(segment.end_ms > segment.start_ms);
      cursor = segment.end_ms;
      total += segment.end_ms - segment.start_ms;
    }
    assert.equal(cursor, result.video.duration_ms);
    assert.equal(total, result.video.duration_ms);
    assert.ok(result.resources.processing_elapsed_ms >= 0);
    assert.equal(result.resources.requested_device, "cpu");
    assert.equal(result.resources.pipeline_device, "cpu");
    assert.deepEqual(result.resources.frame_device_counts, { cpu: 10 });
    assert.ok(result.resources.fallback);
    assert.equal(result.resources.fallback.skipped_dark_frames, 0);
    assert.equal(result.suppressed_raw_valid_frames, 0);
    assert.equal(result.sample_fps, 2);
    assert.deepEqual(readdirSync(server.videoTasks!.tempRoot), []);

    const image = await requestServer(port, "POST", "/api/predict", Buffer.from("not-an-image"), {
      "Content-Type": "image/png",
    });
    assert.equal(image.status, 422);
    assert.match(String(json(image).error), /[\u4e00-\u9fff]/);
  } finally {
    if (server) {
      try {
        server.closeAllConnections();
        await new Promise<void>((resolveClose) => server!.close(() => resolveClose()));
      } catch {
        // The server may not have started listening.
      }
      await server.videoTasks?.shutdown();
    }
    await worker?.close().catch(() => undefined);
    rmSync(tempDir, { recursive: true, force: true });
  }
});
