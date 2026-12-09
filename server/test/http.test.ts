import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { IncomingHttpHeaders, request, Server } from "node:http";
import { AddressInfo } from "node:net";
import { resolve } from "node:path";
import test from "node:test";

import { ApplicationError, DemoApplication } from "../src/application";
import { createDemoServer } from "../src/http";
import { ModelsMetadata, PredictionResult } from "../src/protocol";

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
): Promise<RunningServer> {
  const server = createDemoServer({
    application,
    staticRoot: STATIC_ROOT,
    serverPreview,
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

test("serves the six whitelisted assets with the original headers", async () => {
  const running = await startServer(new FakeApplication());
  try {
    for (const [path, expectedType] of [
      ["/", "text/html"],
      ["/favicon.svg", "image/svg+xml"],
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

test("the server rejects concurrent uploads without waiting for their body and then recovers", async () => {
  let started = false;
  let startWorker!: () => void;
  const startedPromise = new Promise<void>((resolveStarted) => {
    startWorker = resolveStarted;
  });
  let finish!: () => void;
  const finished = new Promise<void>((resolveFinish) => {
    finish = resolveFinish;
  });
  const application = new FakeApplication();
  application.predict = async (modelId: string) => {
    started = true;
    startWorker();
    await finished;
    return { ...fixturePrediction, model_id: modelId };
  };
  const running = await startServer(application);
  try {
    const first = requestServer(running.port, "POST", "/api/predict", Buffer.from("first"));
    await Promise.race([
      startedPromise,
      delay(2_000).then(() => {
        throw new Error("first upload did not reach prediction");
      }),
    ]);
    assert.equal(started, true);

    const busy = await requestServer(running.port, "POST", "/api/predict", undefined, {
      "Content-Length": "128",
      Connection: "close",
    });
    assert.equal(busy.status, 503);
    assert.match(String(json(busy).error), /稍后/);
    const busyUpload = await requestServer(running.port, "POST", "/api/predict", Buffer.alloc(256 * 1024));
    assert.equal(busyUpload.status, 503);
    assert.equal((await requestServer(running.port, "GET", "/api/models")).status, 200);

    finish();
    assert.equal((await first).status, 200);
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("retry"))).status, 200);
  } finally {
    finish();
    await running.close();
  }
});

test("an interrupted upload releases the slot for the next preview request", async () => {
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
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("next"))).status, 503);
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
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("next"))).status, 503);
    finish({ ...fixturePrediction, model_id: "yolo_two_stage" });
    assert.equal((await requestServer(running.port, "POST", "/api/predict", Buffer.from("next"))).status, 200);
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
