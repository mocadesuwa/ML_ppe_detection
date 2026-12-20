import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { once } from "node:events";
import {
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { IncomingHttpHeaders, request, Server } from "node:http";
import { AddressInfo, connect as connectSocket } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import test from "node:test";

import {
  ApplicationError,
  DemoApplication,
} from "../src/application";
import { createDemoServer, ImageQueueOptions } from "../src/http";
import { InferenceWorker } from "../src/inference-worker";
import {
  ModelsMetadata,
  PredictionResult,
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
  staticRoot = STATIC_ROOT,
  imageQueue?: ImageQueueOptions,
): Promise<RunningServer> {
  const server = createDemoServer({
    application,
    staticRoot,
    serverPreview,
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

test("serves the whitelisted static assets and returns 404 for removed /video-logic.js", async () => {
  const running = await startServer(new FakeApplication());
  try {
    for (const [path, expectedType] of [
      ["/", "text/html"],
      ["/favicon.svg", "image/svg+xml"],
      ["/app.js", "text/javascript"],
      ["/model.html", "text/html"],
      ["/model.js", "text/javascript"],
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
    for (const missingPath of ["/video-logic.js", "/model", "/unknown.js"]) {
      const removed = await requestServer(running.port, "GET", missingPath);
      assert.equal(removed.status, 404, missingPath);
      assert.deepEqual(json(removed), { error: "页面不存在。" }, missingPath);
    }
    const models = await requestServer(running.port, "GET", "/api/models");
    assert.equal(models.status, 200);
    const metadata = json(models);
    assert.equal((metadata.models as Array<{ id: string }>)[0].id, "yolo_two_stage");
    assert.equal(metadata.max_upload_bytes, MAX_UPLOAD_BYTES);
    assert.equal(metadata.server_preview, false);
    assert.deepEqual(Object.keys(metadata).sort(), ["max_upload_bytes", "models", "server_preview"]);
    assert.equal("video" in metadata, false);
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
    assert.deepEqual(Object.keys(metadata).sort(), ["max_upload_bytes", "models", "server_preview"]);
    assert.equal("video" in metadata, false);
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
    assert.deepEqual(Object.keys(first).sort(), ["max_upload_bytes", "models", "server_preview"]);
    assert.equal("video" in first, false);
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
  const running = await startServer(new FakeApplication(), false, staticRoot);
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
    for (const field of ["face_box", "eye_region_box", "eye_patch", "thresholds"]) {
      assert.equal(field in result, false, field);
    }

    const defaultModel = await requestServer(running.port, "POST", "/api/predict", image);
    assert.equal(json(defaultModel).model_id, "yolo_two_stage");
  } finally {
    await running.close();
  }
});

test("passes explain metadata fields through /api/predict unchanged", async () => {
  const patchBase64 = Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    Buffer.alloc(32, 3),
  ]).toString("base64");
  const explain: PredictionResult = {
    label: "not_wearing_goggles",
    reason: "ordinary_eyewear_veto",
    image_size: { width: 320, height: 160 },
    elapsed_ms: 12.5,
    device: "cpu",
    face_box: [120, 50, 200, 110],
    eye_region_box: [110, 27, 210, 97],
    eye_patch: { mime: "image/png", width: 224, height: 224, base64: patchBase64 },
    thresholds: { wearing: 0.6, not_wearing: 0.5, reverse_wearing_protection: 0.75 },
  };
  const application = new FakeApplication();
  application.predict = async (modelId: string, content: Buffer): Promise<PredictionResult> => ({
    ...explain,
    model_id: modelId,
    source_sha256: createHash("sha256").update(content).digest("hex"),
  });
  const running = await startServer(application);
  try {
    const response = await requestServer(
      running.port, "POST", "/api/predict", Buffer.from("explain-image"),
    );
    assert.equal(response.status, 200);
    const result = json(response);
    assert.equal(result.model_id, "yolo_two_stage");
    assert.equal(result.label, "not_wearing_goggles");
    assert.equal(result.reason, "ordinary_eyewear_veto");
    assert.deepEqual(result.face_box, [120, 50, 200, 110]);
    assert.deepEqual(result.eye_region_box, [110, 27, 210, 97]);
    assert.deepEqual(result.eye_patch, explain.eye_patch);
    assert.deepEqual(result.thresholds, explain.thresholds);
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
  const running = await startServer(application, false, STATIC_ROOT, { maxAdmitted: 11 });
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
  const running = await startServer(application, false, STATIC_ROOT, {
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
  const running = await startServer(application, false, STATIC_ROOT, {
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
  const running = await startServer(application, true, STATIC_ROOT, {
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
  const running = await startServer(application, false, STATIC_ROOT, { maxAdmitted: 2 });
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

test("GET /api/models omits removed video capabilities and keeps image fields unchanged", async () => {
  const running = await startServer(new FakeApplication());
  try {
    const response = await requestServer(running.port, "GET", "/api/models");
    assert.equal(response.status, 200);
    const metadata = json(response);
    assert.deepEqual(Object.keys(metadata).sort(), ["max_upload_bytes", "models", "server_preview"]);
    assert.equal("video" in metadata, false);
    assert.deepEqual(metadata.models, [{
      id: "yolo_two_stage",
      name: "双阶段 YOLO",
      run_name: "fixture",
      note: "fixture",
    }]);
    assert.equal(metadata.max_upload_bytes, MAX_UPLOAD_BYTES);
    assert.equal(metadata.server_preview, false);
  } finally {
    await running.close();
  }
});

const HTTP_FAKE_WORKER = String.raw`
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const spawnLog = path.join(__dirname, "spawns.log");
const receivedLog = path.join(__dirname, "received.log");
function frame(value) {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
}
function send(value) { process.stdout.write(frame(value)); }
const spawnIndex = fs.existsSync(spawnLog)
  ? fs.readFileSync(spawnLog, "utf8").split("\n").filter(Boolean).length + 1
  : 1;
fs.appendFileSync(spawnLog, Date.now() + " " + process.pid + " " + spawnIndex + "\n");
const metadata = {
  models: [{
    id: "yolo_two_stage", name: "双阶段 YOLO", run_name: "fixture",
    note: "http-fake-worker-" + spawnIndex, device: "cpu", status: "loaded"
  }],
  max_upload_bytes: 8388608
};
send({ type: "ready", metadata });
console.error("http fake worker ready " + spawnIndex);
let pending = Buffer.alloc(0);
process.stdin.on("data", (chunk) => {
  pending = Buffer.concat([pending, chunk]);
  for (;;) {
    if (pending.length < 4) return;
    const length = pending.readUInt32BE(0);
    if (pending.length < 4 + length) return;
    const header = JSON.parse(pending.subarray(4, 4 + length).toString("utf8"));
    if (header.op === "metadata") {
      pending = pending.subarray(4 + length);
      send({ type: "metadata_result", id: header.id, status: 200, metadata });
      continue;
    }
    const total = 4 + length + header.meta_len + header.image_len;
    if (pending.length < total) return;
    const image = pending.subarray(4 + length + header.meta_len, total);
    pending = pending.subarray(total);
    const text = image.toString("utf8");
    fs.appendFileSync(receivedLog, spawnIndex + "\t" + text + "\n");
    if (text === "CRASH") {
      process.exit(7);
    }
    if (text.startsWith("CRASH_DELAY:")) {
      setTimeout(() => process.exit(7), Number(text.slice(12)) || 0);
      continue;
    }
    if (text === "HANG") {
      continue;
    }
    const delayMatch = /^DELAY:(\d+)/.exec(text);
    const responseDelay = delayMatch ? Number(delayMatch[1]) : 0;
    setTimeout(() => {
      send({
        type: "result", id: header.id, status: 200,
        body: {
          model_id: header.model, label: "wearing_goggles",
          image_size: { width: 40, height: 50 }, elapsed_ms: 1, device: "cpu",
          source_sha256: crypto.createHash("sha256").update(image).digest("hex")
        }
      });
    }, responseDelay);
  }
});
process.stdin.on("end", () => process.exit(0));
`;

function readLogLines(file: string): string[] {
  if (!existsSync(file)) {
    return [];
  }
  return readFileSync(file, "utf8").split(/\r?\n/).filter((line) => line.length > 0);
}

interface WorkerServerOptions {
  predictTimeoutMs?: number;
  maxRestarts?: number;
  restartBackoffMs?: number;
  stableResetMs?: number;
  handshakeTimeoutMs?: number;
  imageQueue?: ImageQueueOptions;
}

interface RunningWorkerServer extends RunningServer {
  worker: InferenceWorker;
  directory: string;
  logs: string[];
}

async function startWorkerServer(options: WorkerServerOptions = {}): Promise<RunningWorkerServer> {
  const directory = mkdtempSync(join(tmpdir(), "goggles-http-worker-"));
  const script = join(directory, "http-fake-worker.js");
  writeFileSync(script, HTTP_FAKE_WORKER, "utf8");
  const logs: string[] = [];
  const worker = new InferenceWorker({
    command: process.execPath,
    args: [script],
    cwd: directory,
    handshakeTimeoutMs: options.handshakeTimeoutMs ?? 3_000,
    predictTimeoutMs: options.predictTimeoutMs,
    maxRestarts: options.maxRestarts,
    restartBackoffMs: options.restartBackoffMs,
    stableResetMs: options.stableResetMs,
    log: (message) => logs.push(message),
  });
  try {
    await worker.ready();
    const running = await startServer(worker, false, STATIC_ROOT, options.imageQueue);
    return {
      server: running.server,
      port: running.port,
      worker,
      directory,
      logs,
      close: async () => {
        try {
          await running.close();
        } finally {
          await worker.close();
          rmSync(directory, { recursive: true, force: true });
        }
      },
    };
  } catch (error) {
    await worker.close().catch(() => undefined);
    rmSync(directory, { recursive: true, force: true });
    throw error;
  }
}

async function waitForModelsReady(port: number, timeoutMs = 5_000): Promise<Record<string, unknown>> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const response = await requestServer(port, "GET", "/api/models");
    if (response.status === 200) {
      return json(response);
    }
    await delay(20);
  }
  assert.fail("models endpoint did not recover in time");
}

test("predict timeout returns 504 JSON, releases admission/queue and recovers without replay", async () => {
  const running = await startWorkerServer({
    predictTimeoutMs: 80,
    maxRestarts: 3,
    restartBackoffMs: 20,
    handshakeTimeoutMs: 3_000,
    stableResetMs: 10_000,
    imageQueue: { maxAdmitted: 2, maxBufferedBytes: 40 },
  });
  try {
    for (const cycle of [1, 2]) {
      const hanging = requestServer(
        running.port,
        "POST",
        "/api/predict",
        Buffer.from("HANG"),
        { "X-Queue-Id": `hang-${cycle}` },
      );
      await waitForPosition(running.port, `hang-${cycle}`, 0);
      const queuedPromise = cycle === 1
        ? requestServer(running.port, "POST", "/api/predict", Buffer.from("queued-only"), {
          "X-Queue-Id": "queued-1",
        })
        : null;
      if (queuedPromise) {
        await waitForPosition(running.port, "queued-1", 1);
      }
      const timedOut = await hanging;
      assert.equal(timedOut.status, 504);
      assert.equal(timedOut.headers["content-type"], "application/json; charset=utf-8");
      assert.deepEqual(json(timedOut), {
        error: "识别超时（超过 80 毫秒），请稍后重新识别。",
      });
      if (queuedPromise) {
        const queued = await queuedPromise;
        assert.equal(queued.status, 503);
        assert.equal(queued.headers["content-type"], "application/json; charset=utf-8");
        const queuedError = json(queued);
        assert.equal(queuedError.error, "识别服务正在恢复，请稍后重试。");
      }

      const metadata = await waitForModelsReady(running.port);
      assert.equal(metadata.server_preview, false);
      assert.equal((metadata.models as Array<{ id: string }>)[0].id, "yolo_two_stage");

      const firstProbe = Buffer.from(`DELAY:60-probe-${cycle}-a`);
      const secondProbe = Buffer.from(`DELAY:60-probe-${cycle}-b`);
      const [first, second] = await Promise.all([
        requestServer(running.port, "POST", "/api/predict", firstProbe, {
          "X-Queue-Id": `probe-${cycle}-a`,
        }),
        requestServer(running.port, "POST", "/api/predict", secondProbe, {
          "X-Queue-Id": `probe-${cycle}-b`,
        }),
      ]);
      for (const [response, payload] of [
        [first, firstProbe],
        [second, secondProbe],
      ] as const) {
        assert.equal(response.status, 200, response.body.toString("utf8"));
        const result = json(response);
        assert.equal(result.model_id, "yolo_two_stage");
        assert.equal(result.label, "wearing_goggles");
        assert.equal(
          result.source_sha256,
          createHash("sha256").update(payload).digest("hex"),
        );
      }
    }
    await delay(50);
    assert.equal(readLogLines(join(running.directory, "spawns.log")).length, 3);
    const received = readLogLines(join(running.directory, "received.log"));
    assert.equal(received.filter((line) => line.endsWith("\tHANG")).length, 2);
    assert.equal(received.filter((line) => line.endsWith("\tqueued-only")).length, 0);
    for (const cycle of [1, 2]) {
      for (const suffix of ["a", "b"]) {
        const payload = `DELAY:60-probe-${cycle}-${suffix}`;
        assert.equal(
          received.filter((line) => line.endsWith(`\t${payload}`)).length,
          1,
          payload,
        );
      }
    }
    assert.ok(running.logs.some((line) => line.includes("restart scheduled in 20ms")));
    assert.ok(running.logs.some((line) => line.includes("restarted worker ready")));
  } finally {
    await running.close();
  }
});

test("unexpected worker exit keeps HTTP alive, fails in-flight and queued requests, then recovers", async () => {
  const running = await startWorkerServer({
    predictTimeoutMs: 2_000,
    maxRestarts: 2,
    restartBackoffMs: 500,
    handshakeTimeoutMs: 3_000,
    stableResetMs: 10_000,
    imageQueue: { maxAdmitted: 2 },
  });
  try {
    const crashing = requestServer(
      running.port,
      "POST",
      "/api/predict",
      Buffer.from("CRASH_DELAY:80"),
      { "X-Queue-Id": "crash-1" },
    );
    await waitForPosition(running.port, "crash-1", 0);
    const queuedPromise = requestServer(
      running.port,
      "POST",
      "/api/predict",
      Buffer.from("queued-during-crash"),
      { "X-Queue-Id": "queued-crash-1" },
    );
    await waitForPosition(running.port, "queued-crash-1", 1);

    const crashResponse = await crashing;
    assert.equal(crashResponse.status, 503);
    assert.equal(crashResponse.headers["content-type"], "application/json; charset=utf-8");
    assert.deepEqual(json(crashResponse), {
      error: "识别进程意外退出，正在恢复，请稍后重试。",
    });
    const queuedResponse = await queuedPromise;
    assert.equal(queuedResponse.status, 503);
    assert.equal(queuedResponse.headers["content-type"], "application/json; charset=utf-8");
    assert.deepEqual(json(queuedResponse), {
      error: "识别服务正在恢复，请稍后重试。",
    });

    const recoveringModels = await requestServer(running.port, "GET", "/api/models");
    assert.equal(recoveringModels.status, 500);
    assert.equal(recoveringModels.headers["content-type"], "application/json; charset=utf-8");
    assert.deepEqual(json(recoveringModels), {
      error: "识别服务正在恢复，请稍后重试。",
    });

    const models = await waitForModelsReady(running.port);
    assert.equal((models.models as Array<{ id: string }>)[0].id, "yolo_two_stage");

    const probePayload = Buffer.from("probe-after-exit");
    const probe = await requestServer(running.port, "POST", "/api/predict", probePayload, {
      "X-Queue-Id": "probe-after-exit",
    });
    assert.equal(probe.status, 200);
    const result = json(probe);
    assert.equal(result.model_id, "yolo_two_stage");
    assert.equal(result.label, "wearing_goggles");
    assert.equal(
      result.source_sha256,
      createHash("sha256").update(probePayload).digest("hex"),
    );

    await delay(50);
    assert.equal(readLogLines(join(running.directory, "spawns.log")).length, 2);
    const received = readLogLines(join(running.directory, "received.log"));
    assert.equal(received.filter((line) => line.endsWith("\tCRASH_DELAY:80")).length, 1);
    assert.equal(received.filter((line) => line.endsWith("\tqueued-during-crash")).length, 0);
    assert.equal(received.filter((line) => line.endsWith("\tprobe-after-exit")).length, 1);
    assert.ok(running.logs.some((line) => line.includes("exited unexpectedly")));
  } finally {
    await running.close();
  }
});

test("HTTP stays fail-closed with stable JSON errors after restart budget is exhausted", async () => {
  const running = await startWorkerServer({
    predictTimeoutMs: 2_000,
    maxRestarts: 0,
    restartBackoffMs: 20,
    handshakeTimeoutMs: 3_000,
    stableResetMs: 10_000,
  });
  try {
    const crash = await requestServer(
      running.port,
      "POST",
      "/api/predict",
      Buffer.from("CRASH"),
      { "X-Queue-Id": "crash-zero" },
    );
    assert.equal(crash.status, 503);
    assert.equal(crash.headers["content-type"], "application/json; charset=utf-8");
    assert.deepEqual(json(crash), {
      error: "识别进程意外退出，正在恢复，请稍后重试。",
    });

    const models = await requestServer(running.port, "GET", "/api/models");
    assert.equal(models.status, 500);
    assert.equal(models.headers["content-type"], "application/json; charset=utf-8");
    assert.deepEqual(json(models), {
      error: "识别服务恢复失败，请重启本机服务。",
    });

    const predict = await requestServer(
      running.port,
      "POST",
      "/api/predict",
      Buffer.from("after-fail-closed"),
    );
    assert.equal(predict.status, 503);
    assert.equal(predict.headers["content-type"], "application/json; charset=utf-8");
    assert.deepEqual(json(predict), {
      error: "识别服务恢复失败，请重启本机服务。",
    });

    assert.equal((await requestServer(running.port, "GET", "/api/models")).status, 500);
    await delay(80);
    assert.equal(readLogLines(join(running.directory, "spawns.log")).length, 1);
    assert.ok(running.logs.some((line) => line.includes("entering fail-closed mode")));
  } finally {
    await running.close();
  }
});

test("removed video endpoints return 404 without queue admission or temporary disk writes", async () => {
  const running = await startServer(new FakeApplication());
  const videoTempPrefix = "goggles-video-";
  const before = readdirSync(tmpdir()).filter((name) => name.startsWith(videoTempPrefix)).sort();
  try {
    for (const path of ["/api/video", "/api/video/task-123", "/api/video/task-123?sample_fps=5"]) {
      const get = await requestServer(running.port, "GET", path);
      assert.equal(get.status, 404, path);
      assert.deepEqual(json(get), { error: "页面不存在。" }, path);
    }
    for (const path of ["/api/video", "/api/video/task-123"]) {
      const del = await requestServer(running.port, "DELETE", path);
      assert.equal(del.status, 404, path);
      assert.deepEqual(json(del), { error: "接口不存在。" }, path);
    }
    for (const [path, headers] of [
      ["/api/video", { "Content-Type": "video/mp4" }],
      ["/api/video?sample_fps=5&method=voting", { "Content-Type": "application/octet-stream" }],
      ["/api/video", { "Content-Type": "image/png", "Transfer-Encoding": "chunked" }],
    ] as Array<[string, Record<string, string>]>) {
      const post = await requestServer(running.port, "POST", path, Buffer.from("not-a-real-video"), headers);
      assert.equal(post.status, 404, path);
      assert.deepEqual(json(post), { error: "接口不存在。" }, path);
    }

    const slow = await slowRejectingPost(running.port, "/api/video", 576_883, {
      "Content-Type": "video/mp4",
    });
    assertDrainedJsonRejection(slow, 404, "接口不存在。");
    assert.equal(slow.sent, 576_883);
    assert.equal(slow.written, 576_883);

    const large = await requestServer(
      running.port,
      "POST",
      "/api/video?sample_fps=10",
      Buffer.alloc(1024 * 1024, 7),
      { "Content-Type": "video/mp4" },
    );
    assert.equal(large.status, 404);
    assert.deepEqual(json(large), { error: "接口不存在。" });

    const queue = await requestServer(running.port, "GET", "/api/queue", undefined, {
      "X-Queue-Id": "video-probe",
    });
    assert.equal(queue.status, 200);
    assert.deepEqual(json(queue), { ahead: null });
    const models = await requestServer(running.port, "GET", "/api/models");
    assert.equal(models.status, 200);
    const predict = await requestServer(running.port, "POST", "/api/predict", Buffer.from("still-image"));
    assert.equal(predict.status, 200);
    const after = readdirSync(tmpdir()).filter((name) => name.startsWith(videoTempPrefix)).sort();
    assert.deepEqual(after, before);
  } finally {
    await running.close();
  }
});
