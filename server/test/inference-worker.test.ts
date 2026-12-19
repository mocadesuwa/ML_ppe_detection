import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { ApplicationError } from "../src/application";
import { InferenceWorker } from "../src/inference-worker";
import {
  isModelsMetadata,
  isPredictionResult,
  MAX_EYE_PATCH_BASE64_CHARS,
  ModelsMetadata,
} from "../src/protocol";

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const EXPLAIN_PNG_BASE64 = Buffer.concat([PNG_SIGNATURE, Buffer.alloc(32, 7)]).toString("base64");

const FAKE_WORKER = String.raw`
function frame(value) {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
}
const EXPLAIN_PNG = ${JSON.stringify(EXPLAIN_PNG_BASE64)};
process.stdout.write(frame({
  type: "ready",
  metadata: {
    models: [{ id: "yolo_two_stage", name: "fixture", run_name: "fixture", note: "fixture" }],
    max_upload_bytes: 8388608
  }
}));
console.error("fake worker ready");
let pending = Buffer.alloc(0);
process.stdin.on("data", (chunk) => {
  pending = Buffer.concat([pending, chunk]);
  for (;;) {
    if (pending.length < 4) return;
    const length = pending.readUInt32BE(0);
    if (pending.length < 4 + length) return;
    const header = JSON.parse(pending.subarray(4, 4 + length).toString("utf8"));
    const total = 4 + length + header.meta_len + header.image_len;
    if (pending.length < total) return;
    const image = pending.subarray(4 + length + header.meta_len, total);
    pending = pending.subarray(total);
    const text = image.toString("utf8");
    if (text === "CRASH") { process.exit(7); }
    if (text === "BADFRAME") {
      process.stdout.write(Buffer.from([0, 0, 0, 7, 110, 111, 116, 106, 115, 111, 110]));
      return;
    }
    if (text === "ERROR") {
      process.stdout.write(frame({ type: "error", id: header.id, status: 422, error: "fixture error" }));
      return;
    }
    if (text === "UNSUPPORTED") {
      process.stdout.write(frame({
        type: "error", id: header.id, status: 400,
        error: "unsupported worker operation", code: "unsupported_op"
      }));
      return;
    }
    if (text === "EXPLAIN") {
      process.stdout.write(frame({
        type: "result", id: header.id, status: 200,
        body: {
          model_id: header.model, label: "not_wearing_goggles",
          reason: "ordinary_eyewear_veto",
          image_size: { width: 320, height: 160 }, elapsed_ms: 2, device: "cpu",
          face_box: [120, 50, 200, 110], eye_region_box: [110, 27, 210, 97],
          eye_patch: { mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG },
          thresholds: { wearing: 0.6, not_wearing: 0.5, reverse_wearing_protection: 0.75 }
        }
      }));
      return;
    }
    if (text === "BADEXPLAIN") {
      process.stdout.write(frame({
        type: "result", id: header.id, status: 200,
        body: {
          label: "wearing_goggles", image_size: { width: 40, height: 50 },
          elapsed_ms: 1, device: "cpu", face_box: [0, 0, 41, 50]
        }
      }));
      return;
    }
    const delay = Number(text) || 0;
    setTimeout(() => {
      process.stdout.write(frame({
        type: "result", id: header.id, status: 200,
        body: text === "MISSINGLABEL" ? { image_size: { width: 40, height: 50 } } : {
          model_id: header.model, body: text, label: "wearing_goggles",
          image_size: { width: 40, height: 50 }, elapsed_ms: 1, device: "cpu"
        }
      }));
    }, delay);
  }
});
process.stdin.on("end", () => process.exit(0));
`;

function createWorker(options: {
  handshakeTimeoutMs?: number;
  predictTimeoutMs?: number;
  maxRestarts?: number;
  restartBackoffMs?: number;
  stableResetMs?: number;
  script?: string;
  onUnexpectedExit?: (detail: string) => void;
} = {}): {
  worker: InferenceWorker;
  logs: string[];
  directory: string;
} {
  const directory = mkdtempSync(join(tmpdir(), "goggles-worker-"));
  const script = join(directory, "fake-worker.js");
  writeFileSync(script, options.script ?? FAKE_WORKER, "utf8");
  const logs: string[] = [];
  const worker = new InferenceWorker({
    command: process.execPath,
    args: [script],
    cwd: directory,
    handshakeTimeoutMs: options.handshakeTimeoutMs ?? 5_000,
    predictTimeoutMs: options.predictTimeoutMs,
    maxRestarts: options.maxRestarts,
    restartBackoffMs: options.restartBackoffMs,
    stableResetMs: options.stableResetMs,
    log: (message) => logs.push(message),
    onUnexpectedExit: options.onUnexpectedExit,
  });
  return { worker, logs, directory };
}

function remove(directory: string): void {
  rmSync(directory, { recursive: true, force: true });
}

function delay(milliseconds: number): Promise<void> {
  return new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds));
}

function readLines(file: string): string[] {
  if (!existsSync(file)) {
    return [];
  }
  return readFileSync(file, "utf8").split(/\r?\n/).filter((line) => line.length > 0);
}

async function waitFor(
  condition: () => boolean,
  description: string,
  timeoutMs = 3_000,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (condition()) {
      return;
    }
    await delay(10);
  }
  assert.fail(`timed out waiting for ${description}`);
}

function waitForLog(logs: string[], pattern: RegExp, timeoutMs = 3_000): Promise<void> {
  return waitFor(() => logs.some((line) => pattern.test(line)), String(pattern), timeoutMs);
}

function lifecycleWorkerScript(config: Record<string, unknown> = {}): string {
  return String.raw`
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const CONFIG = ${JSON.stringify(config)};
const spawnLog = path.join(__dirname, "spawns.log");
const receivedLog = path.join(__dirname, "received.log");
const lastIdFile = path.join(__dirname, "last-id.txt");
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
(function main() {
  if (spawnIndex > 1 && CONFIG.exitRestartsImmediately) {
    process.exit(5);
  }
  if (spawnIndex > 1 && CONFIG.hangRestartHandshake) {
    setInterval(() => {}, 1000);
    return;
  }
  const metadata = {
    models: [{ id: "yolo_two_stage", name: "fixture", run_name: "fixture", note: "fixture" }],
    max_upload_bytes: 8388608
  };
  send({ type: "ready", metadata });
  console.error("lifecycle fake worker ready " + spawnIndex);
  if (spawnIndex > 1 && CONFIG.emitStaleOnRestart && fs.existsSync(lastIdFile)) {
    const oldId = fs.readFileSync(lastIdFile, "utf8").trim();
    send({
      type: "result", id: oldId, status: 200,
      body: {
        model_id: "yolo_two_stage", body: "stale-result", label: "wearing_goggles",
        image_size: { width: 40, height: 50 }, elapsed_ms: 1, device: "cpu"
      }
    });
    send({ type: "error", id: oldId, status: 503, error: "stale error" });
  }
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
        const respondMetadata = () => send({
          type: "metadata_result", id: header.id, status: 200, metadata
        });
        const metadataDelay = Number(CONFIG.metadataDelayMs) || 0;
        if (metadataDelay > 0) {
          setTimeout(respondMetadata, metadataDelay);
        } else {
          respondMetadata();
        }
        continue;
      }
      const total = 4 + length + header.meta_len + header.image_len;
      if (pending.length < total) return;
      const image = pending.subarray(4 + length + header.meta_len, total);
      pending = pending.subarray(total);
      const text = image.toString("utf8");
      fs.appendFileSync(receivedLog, spawnIndex + "\t" + text + "\n");
      fs.writeFileSync(lastIdFile, header.id);
      if (text === "CRASH") {
        process.exit(7);
      }
      if (text === "HANG") {
        continue;
      }
      let responseDelay = Number(text) || 0;
      if (text.startsWith("DELAY:")) {
        responseDelay = Number(text.slice(6)) || 0;
      }
      setTimeout(() => {
        send({
          type: "result", id: header.id, status: 200,
          body: {
            model_id: header.model, body: text, label: "wearing_goggles",
            image_size: { width: 40, height: 50 }, elapsed_ms: 1, device: "cpu",
            source_sha256: crypto.createHash("sha256").update(image).digest("hex")
          }
        });
      }, responseDelay);
    }
  });
  process.stdin.on("end", () => process.exit(0));
})();
`;
}

test("reads the handshake and correlates out-of-order results", async () => {
  const { worker, logs, directory } = createWorker();
  try {
    const metadata = await worker.ready();
    assert.equal(metadata.models[0].id, "yolo_two_stage");
    assert.equal(metadata.max_upload_bytes, 8 * 1024 * 1024);
    assert.equal(worker.metadata().models[0].run_name, "fixture");
    const [slow, fast, middle] = await Promise.all([
      worker.predict("slow-model", Buffer.from("30")),
      worker.predict("fast-model", Buffer.from("0")),
      worker.predict("middle-model", Buffer.from("10")),
    ]);
    assert.equal(slow.model_id, "slow-model");
    assert.equal(slow.body, "30");
    assert.equal(slow.label, "wearing_goggles");
    assert.equal(fast.model_id, "fast-model");
    assert.equal(fast.body, "0");
    assert.equal(fast.label, "wearing_goggles");
    assert.equal(middle.model_id, "middle-model");
    assert.equal(middle.body, "10");
    assert.equal(middle.label, "wearing_goggles");
    assert.ok(logs.some((line) => line.includes("fake worker ready")));
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("maps worker errors and survives one bad request", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("ERROR")),
      (error: Error) => error instanceof ApplicationError && error.status === 422
        && error.message === "fixture error",
    );
    const result = await worker.predict("yolo_two_stage", Buffer.from("ok"));
    assert.equal(result.model_id, "yolo_two_stage");
    assert.equal(result.body, "ok");
    assert.equal(result.label, "wearing_goggles");
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("rejects an unsupported-operation error frame and keeps serving image requests", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("UNSUPPORTED")),
      (error: Error) => error instanceof ApplicationError && error.status === 400
        && error.code === "unsupported_op" && error.message === "unsupported worker operation",
    );
    const result = await worker.predict("yolo_two_stage", Buffer.from("ok"));
    assert.equal(result.model_id, "yolo_two_stage");
    assert.equal(result.body, "ok");
    assert.equal(result.label, "wearing_goggles");
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("fails pending requests when the child crashes", async () => {
  const { worker, directory } = createWorker({ restartBackoffMs: 10_000 });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
    );
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("after")),
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别服务正在恢复，请稍后重试。",
    );
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("fails all pending requests on a corrupt worker frame", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    const pending = worker.predict("yolo_two_stage", Buffer.from("BADFRAME"));
    await assert.rejects(pending, /无效的数据/);
    assert.equal(worker.metadata().models[0].id, "yolo_two_stage");
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("closing rejects pending work and reaps the child", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    const pending = worker.predict("yolo_two_stage", Buffer.from("30"));
    const pendingRejection = assert.rejects(pending, /识别服务已停止/);
    await new Promise((resolveDelay) => setTimeout(resolveDelay, 20));
    await worker.close();
    await pendingRejection;
    await assert.rejects(worker.predict("yolo_two_stage", Buffer.from("after")), /识别服务已停止/);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("rejects the handshake when the child exits before becoming ready", async () => {
  const directory = mkdtempSync(join(tmpdir(), "goggles-worker-"));
  try {
    const worker = new InferenceWorker({
      command: process.execPath,
      args: ["-e", "process.exit(3)"],
      cwd: directory,
      handshakeTimeoutMs: 2_000,
      log: () => undefined,
    });
    await assert.rejects(worker.ready(), /退出|启动/);
    await worker.close();
  } finally {
    remove(directory);
  }
});

test("rejects a successful worker response with a missing verdict", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    await assert.rejects(worker.predict("yolo_two_stage", Buffer.from("MISSINGLABEL")), /无效的结果/);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("validates all three verdicts and rejects malformed prediction fields", () => {
  const sample = { label: "unable_to_determine", image_size: { width: 1, height: 2 },
    elapsed_ms: 0, device: "cpu" };
  for (const label of ["wearing_goggles", "not_wearing_goggles", "unable_to_determine"]) {
    assert.equal(isPredictionResult({ ...sample, label }), true);
  }
  assert.equal(isPredictionResult({ ...sample, probabilities: { wearing_goggles: .6, not_wearing_goggles: .4 } }), true);
  for (const override of [
    { label: "unexpected" }, { label: undefined }, { image_size: { width: 0, height: 2 } },
    { elapsed_ms: NaN }, { device: "" }, { reason: 7 },
    { probabilities: { wearing_goggles: .6 } }, { probabilities: { wearing_goggles: 2, not_wearing_goggles: 0 } },
  ]) {
    assert.equal(isPredictionResult({ ...sample, ...override }), false);
  }
});

function explainSample(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    label: "not_wearing_goggles",
    reason: "ordinary_eyewear_veto",
    image_size: { width: 320, height: 160 },
    elapsed_ms: 12.5,
    device: "cpu",
    face_box: [120, 50, 200, 110],
    eye_region_box: [110, 27, 210, 97],
    eye_patch: { mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64 },
    thresholds: { wearing: 0.6, not_wearing: 0.5, reverse_wearing_protection: 0.75 },
    ...overrides,
  };
}

test("validates explain metadata fields strictly with and without probabilities", () => {
  const withoutProbabilities = explainSample();
  const withProbabilities = explainSample({
    probabilities: { wearing_goggles: 0.6, not_wearing_goggles: 0.4 },
  });
  assert.equal(isPredictionResult(withoutProbabilities), true);
  assert.equal(isPredictionResult(withProbabilities), true);
  assert.equal(isPredictionResult(explainSample({ face_box: null, eye_region_box: null, eye_patch: null })), true);
  assert.equal(isPredictionResult(explainSample({ thresholds: null })), true);
  assert.equal(isPredictionResult(explainSample({ eye_patch: null })), true);
  assert.equal(isPredictionResult(explainSample({
    face_box: undefined, eye_region_box: undefined, eye_patch: undefined, thresholds: undefined,
  })), true);
  assert.equal(isPredictionResult({
    label: "unable_to_determine",
    image_size: { width: 40, height: 50 },
    elapsed_ms: 0,
    device: "cpu",
  }), true);

  const invalidOverrides: Array<Record<string, unknown>> = [
    { face_box: [120, 50, 200] },
    { face_box: [120, 50, 200, 110, 1] },
    { face_box: { x1: 120, y1: 50, x2: 200, y2: 110 } },
    { face_box: "120,50,200,110" },
    { face_box: 7 },
    { face_box: true },
    { face_box: [120.5, 50, 200, 110] },
    { face_box: ["120", 50, 200, 110] },
    { face_box: [120, 50, 200, NaN] },
    { face_box: [-1, 50, 200, 110] },
    { face_box: [120, 50, 321, 110] },
    { face_box: [120, 50, 200, 161] },
    { face_box: [200, 50, 120, 110] },
    { face_box: [120, 110, 200, 50] },
    { face_box: [120, 50, Number.MAX_SAFE_INTEGER + 1, 110] },
    { eye_region_box: [110, 27, 210] },
    { eye_region_box: [110, 27, 321, 97] },
    { eye_region_box: "110,27,210,97" },
    { eye_region_box: [110, 27, 110, 97] },
    { eye_region_box: [110, 27, 210, 161] },
    { face_box: null },
    { eye_region_box: null },
    { face_box: null, eye_region_box: null, eye_patch: { mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { eye_region_box: null, eye_patch: { mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { face_box: null, eye_region_box: [110, 27, 210, 97], eye_patch: null },
    { face_box: null, eye_region_box: undefined, eye_patch: { mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { eye_patch: [] },
    { eye_patch: "png" },
    { eye_patch: 5 },
    { eye_patch: true },
    { eye_patch: { mime: "image/png", width: 224, height: 224 } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64, extra: 1 } },
    { eye_patch: { mime: "image/jpeg", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { eye_patch: { mime: "image/png", width: 0, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { eye_patch: { mime: "image/png", width: 2049, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { eye_patch: { mime: "image/png", width: 224.5, height: 224, base64: EXPLAIN_PNG_BASE64 } },
    { eye_patch: { mime: "image/png", width: 224, height: "224", base64: EXPLAIN_PNG_BASE64 } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: "" } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: 123 } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: "abc" } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: "abc!" } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: "AAAA====" } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: "AB==" } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: Buffer.from("not a png file").toString("base64") } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4]).toString("base64") } },
    { eye_patch: { mime: "image/png", width: 224, height: 224, base64: Buffer.from([0x89, 0x50, 0x4e, 0x47]).toString("base64") } },
    { thresholds: { wearing: 0.6, not_wearing: 0.5 } },
    { thresholds: { wearing: 0.6, not_wearing: 0.5, reverse_wearing_protection: 0.75, extra: 1 } },
    { thresholds: { wearing: "0.6", not_wearing: 0.5, reverse_wearing_protection: 0.75 } },
    { thresholds: { wearing: NaN, not_wearing: 0.5, reverse_wearing_protection: 0.75 } },
    { thresholds: { wearing: Infinity, not_wearing: 0.5, reverse_wearing_protection: 0.75 } },
    { thresholds: { wearing: -0.1, not_wearing: 0.5, reverse_wearing_protection: 0.75 } },
    { thresholds: { wearing: 0.6, not_wearing: 1.1, reverse_wearing_protection: 0.75 } },
    { thresholds: [] },
    { thresholds: "default" },
  ];
  for (const [path, base] of [["no-probabilities", withoutProbabilities], ["probabilities", withProbabilities]] as const) {
    for (const override of invalidOverrides) {
      assert.equal(
        isPredictionResult({ ...base, ...override }),
        false,
        `${path} ${JSON.stringify(Object.keys(override).map((key) => [key, String(override[key])]))}`,
      );
    }
  }
});

test("accepts realistic 224x224 eye patch sizes up to the protocol limit", () => {
  const realistic = Buffer.concat([PNG_SIGNATURE, Buffer.alloc(160 * 1024, 0xab)]);
  assert.equal(isPredictionResult(explainSample({
    eye_patch: { mime: "image/png", width: 224, height: 224, base64: realistic.toString("base64") },
  })), true);
  const maximum = Buffer.concat([PNG_SIGNATURE, Buffer.alloc(384 * 1024 - PNG_SIGNATURE.length, 0)]);
  const maxBase64 = maximum.toString("base64");
  assert.equal(maxBase64.length, MAX_EYE_PATCH_BASE64_CHARS);
  assert.equal(isPredictionResult(explainSample({
    eye_patch: { mime: "image/png", width: 224, height: 224, base64: maxBase64 },
  })), true);
  assert.equal(isPredictionResult(explainSample({
    eye_patch: { mime: "image/png", width: 224, height: 224, base64: `${maxBase64}AAAA` },
  })), false);
  assert.equal(isPredictionResult(explainSample({
    eye_patch: {
      mime: "image/png", width: 224, height: 224,
      base64: "A".repeat(MAX_EYE_PATCH_BASE64_CHARS + 4),
    },
  })), false);
});

test("passes validated explain metadata through the worker unchanged", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    const result = await worker.predict("yolo_two_stage", Buffer.from("EXPLAIN"));
    assert.equal(result.label, "not_wearing_goggles");
    assert.equal(result.reason, "ordinary_eyewear_veto");
    assert.deepEqual(result.face_box, [120, 50, 200, 110]);
    assert.deepEqual(result.eye_region_box, [110, 27, 210, 97]);
    assert.deepEqual(result.eye_patch, {
      mime: "image/png", width: 224, height: 224, base64: EXPLAIN_PNG_BASE64,
    });
    assert.deepEqual(result.thresholds, {
      wearing: 0.6, not_wearing: 0.5, reverse_wearing_protection: 0.75,
    });
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("fails closed on invalid explain metadata from the worker", async () => {
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    await assert.rejects(worker.predict("yolo_two_stage", Buffer.from("BADEXPLAIN")), /无效的结果/);
  } finally {
    await worker.close();
    remove(directory);
  }
});

function fakeMetadataWorker(
  mode: "ok" | "error_once" | "invalid_metadata" | "bad_status" | "hang" | "crash",
): string {
  return String.raw`
function frame(value) {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
}
function send(value) { process.stdout.write(frame(value)); }
const MODE = ${JSON.stringify(mode)};
let metadataRequests = 0;
send({
  type: "ready",
  metadata: {
    models: [{
      id: "yolo_two_stage", name: "fixture", run_name: "fixture", note: "fixture",
      version: "course1000-e06-seed123-demo", training_dataset: "course1000_v1_20261219",
      device: "cpu", status: "standby"
    }],
    max_upload_bytes: 8388608
  }
});
console.error("fake metadata worker ready");
function metadataResult(count) {
  return {
    models: [{
      id: "yolo_two_stage", name: "fixture", run_name: "fixture",
      note: "metadata-" + count,
      version: "v" + count,
      training_dataset: "course1000_v1_20261219",
      device: "cpu",
      status: "loaded"
    }],
    max_upload_bytes: 8388608 + count
  };
}
let pending = Buffer.alloc(0);
process.stdin.on("data", (chunk) => {
  pending = Buffer.concat([pending, chunk]);
  for (;;) {
    if (pending.length < 4) return;
    const length = pending.readUInt32BE(0);
    if (pending.length < 4 + length) return;
    const header = JSON.parse(pending.subarray(4, 4 + length).toString("utf8"));
    pending = pending.subarray(4 + length);
    if (header.op !== "metadata" || typeof header.id !== "string"
        || header.id.length === 0 || Object.keys(header).length !== 2) {
      send({
        type: "error",
        id: typeof header.id === "string" ? header.id : "bad",
        status: 400,
        error: "bad metadata request"
      });
      continue;
    }
    metadataRequests += 1;
    console.error("metadata request " + metadataRequests + " " + header.id);
    if (MODE === "hang") { continue; }
    if (MODE === "crash") { process.exit(9); }
    if (MODE === "error_once" && metadataRequests === 1) {
      send({
        type: "error", id: header.id, status: 503,
        error: "metadata unavailable", code: "metadata_unavailable"
      });
      continue;
    }
    if (MODE === "invalid_metadata") {
      send({
        type: "metadata_result", id: header.id, status: 200,
        metadata: {
          models: [{
            id: "yolo_two_stage", name: "fixture", run_name: "fixture",
            note: "fixture", status: ""
          }],
          max_upload_bytes: 8388608
        }
      });
      continue;
    }
    if (MODE === "bad_status") {
      send({
        type: "metadata_result", id: header.id, status: 500,
        metadata: metadataResult(metadataRequests)
      });
      continue;
    }
    send({
      type: "metadata_result", id: header.id, status: 200,
      metadata: metadataResult(metadataRequests)
    });
  }
});
process.stdin.on("end", () => process.exit(0));
`;
}

test("validates optional model metadata fields while keeping legacy fixtures valid", () => {
  const legacy: ModelsMetadata = {
    models: [{ id: "yolo_two_stage", name: "fixture", run_name: "fixture", note: "fixture" }],
    max_upload_bytes: 8 * 1024 * 1024,
  };
  assert.equal(isModelsMetadata(legacy), true);
  const extended: ModelsMetadata = {
    models: [{
      ...legacy.models[0],
      version: "course1000-e06-seed123-demo",
      training_dataset: "course1000_v1_20261219",
      device: "cpu",
      status: "loaded",
    }],
    max_upload_bytes: legacy.max_upload_bytes,
  };
  assert.equal(isModelsMetadata(extended), true);
  for (const key of ["version", "training_dataset", "device", "status"] as const) {
    for (const bad of ["", 7, null, false, {}]) {
      assert.equal(
        isModelsMetadata({ ...extended, models: [{ ...extended.models[0], [key]: bad }] }),
        false,
        `${key}: ${String(bad)}`,
      );
    }
  }
  assert.equal(isModelsMetadata({ ...legacy, max_upload_bytes: 0 }), false);
  assert.equal(isModelsMetadata({ ...legacy, models: [null] }), false);
});

test("queries worker metadata, refreshes cached values and keeps request framing", async () => {
  const { worker, logs, directory } = createWorker({ script: fakeMetadataWorker("ok") });
  try {
    const ready = await worker.ready();
    assert.equal(ready.models[0].version, "course1000-e06-seed123-demo");
    assert.equal(worker.metadata().models[0].status, "standby");
    const first = await worker.queryMetadata();
    assert.equal(first.models[0].note, "metadata-1");
    assert.equal(first.models[0].version, "v1");
    assert.equal(first.max_upload_bytes, 8 * 1024 * 1024 + 1);
    assert.equal(worker.metadata().models[0].note, "metadata-1");
    assert.equal(worker.metadata().models[0].version, "v1");
    const second = await worker.queryMetadata();
    assert.equal(second.models[0].note, "metadata-2");
    assert.equal(second.models[0].version, "v2");
    assert.equal(worker.metadata().models[0].note, "metadata-2");
    assert.ok(logs.some((line) => /metadata request 1 [0-9a-f-]{36}$/.test(line)));
    assert.ok(logs.some((line) => /metadata request 2 [0-9a-f-]{36}$/.test(line)));
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("rejects metadata queries with worker error frames and survives", async () => {
  const { worker, directory } = createWorker({ script: fakeMetadataWorker("error_once") });
  try {
    await worker.ready();
    await assert.rejects(
      worker.queryMetadata(),
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.code === "metadata_unavailable" && error.message === "metadata unavailable",
    );
    const next = await worker.queryMetadata();
    assert.equal(next.models[0].note, "metadata-2");
    assert.equal(worker.metadata().models[0].note, "metadata-2");
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("rejects malformed metadata_result frames as fatal worker errors", async () => {
  for (const mode of ["invalid_metadata", "bad_status"] as const) {
    const { worker, directory } = createWorker({
      script: fakeMetadataWorker(mode),
      restartBackoffMs: 10_000,
    });
    try {
      await worker.ready();
      await assert.rejects(worker.queryMetadata(), /无效的模型信息/);
      await assert.rejects(
        worker.queryMetadata(),
        (error: Error) => error instanceof ApplicationError && error.status === 503
          && error.message === "识别服务正在恢复，请稍后重试。",
      );
    } finally {
      await worker.close();
      remove(directory);
    }
  }
});

test("rejects pending metadata queries on close and unexpected exit", async () => {
  {
    const { worker, directory } = createWorker({ script: fakeMetadataWorker("hang") });
    try {
      await worker.ready();
      const pendingRejection = assert.rejects(worker.queryMetadata(), /识别服务已停止/);
      await new Promise((resolveDelay) => setTimeout(resolveDelay, 20));
      await worker.close();
      await pendingRejection;
      await assert.rejects(worker.queryMetadata(), /识别服务已停止/);
    } finally {
      await worker.close();
      remove(directory);
    }
  }
  {
    const { worker, directory } = createWorker({
      script: fakeMetadataWorker("crash"),
      restartBackoffMs: 10_000,
    });
    try {
      await worker.ready();
      await assert.rejects(
        worker.queryMetadata(),
        (error: Error) => error instanceof ApplicationError && error.status === 503
          && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
      );
      await assert.rejects(
        worker.queryMetadata(),
        (error: Error) => error instanceof ApplicationError && error.status === 503
          && error.message === "识别服务正在恢复，请稍后重试。",
      );
    } finally {
      await worker.close();
      remove(directory);
    }
  }
});

test("main CLI validates --predict-timeout-ms and documents its default", () => {
  const mainPath = join(__dirname, "..", "src", "main.js");
  const help = spawnSync(process.execPath, [mainPath, "--help"], { encoding: "utf8" });
  assert.equal(help.status, 0, help.stderr);
  assert.match(help.stdout, /--predict-timeout-ms/);
  assert.match(help.stdout, /30000/);
  for (const args of [
    ["--predict-timeout-ms", "0"],
    ["--predict-timeout-ms", "-5"],
    ["--predict-timeout-ms", "1.5"],
    ["--predict-timeout-ms", "abc"],
    ["--predict-timeout-ms", "2147483648"],
    ["--predict-timeout-ms"],
  ]) {
    const result = spawnSync(process.execPath, [mainPath, ...args], { encoding: "utf8" });
    assert.equal(result.status, 2, `${args.join(" ")} ${result.stderr}`);
    assert.ok(result.stderr.length > 0, args.join(" "));
  }
});

test("times out a hung prediction with 504, restarts the worker and does not replay", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript(),
    predictTimeoutMs: 80,
    restartBackoffMs: 20,
    maxRestarts: 2,
    handshakeTimeoutMs: 2_000,
    stableResetMs: 5_000,
  });
  try {
    await worker.ready();
    const started = Date.now();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("HANG")),
      (error: Error) => error instanceof ApplicationError && error.status === 504
        && error.message === "识别超时（超过 80 毫秒），请稍后重新识别。",
    );
    assert.ok(Date.now() - started >= 50, "timeout should honor the configured bound");
    await waitForLog(logs, /restart scheduled in 20ms \(attempt 1\/2\)/);
    await waitForLog(logs, /restarted worker ready \(generation 2\)/);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    const result = await worker.predict("yolo_two_stage", Buffer.from("after-timeout"));
    assert.equal(result.body, "after-timeout");
    assert.equal(result.model_id, "yolo_two_stage");
    const received = readLines(join(directory, "received.log"));
    assert.equal(received.filter((line) => line.endsWith("\tHANG")).length, 1);
    assert.equal(received.filter((line) => line.endsWith("\tafter-timeout")).length, 1);
    assert.ok(logs.some((line) => line.includes("prediction timed out after 80ms")));
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("ignores stale result and error frames for an old request id after recovery", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript({ emitStaleOnRestart: true }),
    restartBackoffMs: 20,
    maxRestarts: 2,
    handshakeTimeoutMs: 2_000,
    stableResetMs: 5_000,
  });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
    );
    await waitForLog(logs, /restarted worker ready \(generation 2\)/);
    await delay(30);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    const result = await worker.predict("yolo_two_stage", Buffer.from("fresh"));
    assert.equal(result.body, "fresh");
    assert.equal(result.model_id, "yolo_two_stage");
    await delay(30);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    assert.equal(logs.filter((line) => line.includes("exited unexpectedly")).length, 1);
    assert.equal(logs.some((line) => line.includes("无效的")), false);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("unexpected exit fails in-flight predict and metadata with 503 and restarts once", async () => {
  const exits: string[] = [];
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript({ metadataDelayMs: 300 }),
    restartBackoffMs: 30,
    maxRestarts: 2,
    handshakeTimeoutMs: 2_000,
    stableResetMs: 5_000,
    onUnexpectedExit: (detail) => exits.push(detail),
  });
  try {
    await worker.ready();
    const pendingPredict = worker.predict("yolo_two_stage", Buffer.from("HANG"));
    const pendingMetadata = worker.queryMetadata();
    const predictRejection = assert.rejects(
      pendingPredict,
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
    );
    const metadataRejection = assert.rejects(
      pendingMetadata,
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
    );
    const crashRejection = assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
    );
    await Promise.all([predictRejection, metadataRejection, crashRejection]);
    assert.deepEqual(exits, ["exit code 7"]);
    await waitForLog(logs, /restart scheduled in 30ms \(attempt 1\/2\)/);
    await waitForLog(logs, /restarted worker ready \(generation 2\)/);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    const result = await worker.predict("yolo_two_stage", Buffer.from("after-exit"));
    assert.equal(result.body, "after-exit");
    const metadata = await worker.queryMetadata();
    assert.equal(metadata.max_upload_bytes, 8388608);
    await delay(40);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    assert.equal(logs.filter((line) => line.includes("exited unexpectedly")).length, 1);
    const received = readLines(join(directory, "received.log"));
    assert.equal(received.filter((line) => line.endsWith("\tCRASH")).length, 1);
    assert.equal(received.filter((line) => line.endsWith("\tafter-exit")).length, 1);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("bounds restart storms with exponential backoff and fails closed after maxRestarts", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript({ exitRestartsImmediately: true }),
    restartBackoffMs: 30,
    maxRestarts: 2,
    handshakeTimeoutMs: 1_000,
    stableResetMs: 5_000,
  });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      (error: Error) => error instanceof ApplicationError && error.status === 503
        && error.message === "识别进程意外退出，正在恢复，请稍后重试。",
    );
    await waitForLog(logs, /recovery failed after 2 restart attempts; entering fail-closed mode/);
    assert.equal(readLines(join(directory, "spawns.log")).length, 3);
    const scheduled = logs.filter((line) => line.includes("restart scheduled in"));
    assert.equal(scheduled.length, 2);
    const delays = scheduled.map((line) => /restart scheduled in (\d+)ms/.exec(line)?.[1]);
    assert.deepEqual(delays, ["30", "60"]);
    const failClosed = (error: Error): boolean => error instanceof ApplicationError
      && error.status === 503 && error.message === "识别服务恢复失败，请重启本机服务。";
    await assert.rejects(worker.predict("yolo_two_stage", Buffer.from("after-fail")), failClosed);
    await assert.rejects(worker.queryMetadata(), failClosed);
    assert.throws(() => worker.metadata(), failClosed);
    await delay(120);
    assert.equal(readLines(join(directory, "spawns.log")).length, 3);
    assert.equal(logs.filter((line) => line.includes("restart scheduled in")).length, 2);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("counts restart handshake timeout toward the restart budget and fails closed", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript({ hangRestartHandshake: true }),
    maxRestarts: 1,
    restartBackoffMs: 20,
    handshakeTimeoutMs: 80,
    stableResetMs: 5_000,
  });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      /识别进程意外退出，正在恢复/,
    );
    await waitForLog(logs, /识别进程未在80毫秒内就绪/);
    await waitForLog(logs, /recovery failed after 1 restart attempts; entering fail-closed mode/);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("x")),
      /识别服务恢复失败，请重启本机服务。/,
    );
    await delay(80);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("resets the restart counter after a restarted worker stays stable", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript(),
    maxRestarts: 1,
    restartBackoffMs: 20,
    stableResetMs: 80,
    handshakeTimeoutMs: 1_000,
  });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      /识别进程意外退出，正在恢复/,
    );
    await waitForLog(logs, /restarted worker ready \(generation 2\)/);
    await waitForLog(logs, /resetting restart counter \(generation 2\)/);
    assert.equal(
      logs.filter((line) => line.includes("restart scheduled in 20ms (attempt 1/1)")).length,
      1,
    );
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      /识别进程意外退出，正在恢复/,
    );
    await waitForLog(logs, /restarted worker ready \(generation 3\)/);
    assert.equal(
      logs.filter((line) => line.includes("restart scheduled in 20ms (attempt 1/1)")).length,
      2,
    );
    const result = await worker.predict("yolo_two_stage", Buffer.from("after-stable"));
    assert.equal(result.body, "after-stable");
    assert.equal(readLines(join(directory, "spawns.log")).length, 3);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("close during recovery cancels restart timers and prevents respawn", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript(),
    restartBackoffMs: 80,
    maxRestarts: 3,
    handshakeTimeoutMs: 1_000,
  });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      /识别进程意外退出，正在恢复/,
    );
    await waitForLog(logs, /restart scheduled in 80ms/);
    const started = Date.now();
    await Promise.all([worker.close(), worker.close()]);
    assert.ok(Date.now() - started < 1_000, "close should resolve promptly");
    await delay(160);
    assert.equal(readLines(join(directory, "spawns.log")).length, 1);
    assert.equal(logs.filter((line) => line.includes("restarted worker ready")).length, 0);
    await worker.close();
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("close during restart handshake kills the recovering child and exits cleanly", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript({ hangRestartHandshake: true }),
    restartBackoffMs: 20,
    maxRestarts: 2,
    handshakeTimeoutMs: 5_000,
    stableResetMs: 5_000,
  });
  try {
    await worker.ready();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("CRASH")),
      /识别进程意外退出，正在恢复/,
    );
    await waitFor(
      () => readLines(join(directory, "spawns.log")).length === 2,
      "second worker spawn",
    );
    const started = Date.now();
    await worker.close();
    assert.ok(Date.now() - started < 2_000, "close should reap the handshake child promptly");
    await delay(60);
    assert.equal(readLines(join(directory, "spawns.log")).length, 2);
    assert.equal(logs.filter((line) => line.includes("restarted worker ready")).length, 0);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("clears predict timers on results and aborts without timeout conflicts", async () => {
  const { worker, logs, directory } = createWorker({
    script: lifecycleWorkerScript(),
    predictTimeoutMs: 60,
    restartBackoffMs: 10,
    maxRestarts: 2,
    handshakeTimeoutMs: 1_000,
  });
  try {
    await worker.ready();
    const quick = await worker.predict("yolo_two_stage", Buffer.from("10"));
    assert.equal(quick.body, "10");
    await delay(90);
    assert.equal(readLines(join(directory, "spawns.log")).length, 1);
    assert.equal(logs.some((line) => line.includes("timed out")), false);

    const controller = new AbortController();
    const aborted = worker.predict(
      "yolo_two_stage",
      Buffer.from("DELAY:80"),
      controller.signal,
    );
    const abortedRejection = assert.rejects(aborted, /请求已中断/);
    await delay(10);
    controller.abort();
    await abortedRejection;
    await delay(100);
    assert.equal(readLines(join(directory, "spawns.log")).length, 1);
    assert.equal(logs.some((line) => line.includes("timed out")), false);
    assert.equal(logs.some((line) => line.includes("restart scheduled")), false);

    const alreadyAborted = new AbortController();
    alreadyAborted.abort();
    await assert.rejects(
      worker.predict("yolo_two_stage", Buffer.from("0"), alreadyAborted.signal),
      /请求已中断/,
    );
    const next = await worker.predict("yolo_two_stage", Buffer.from("0"));
    assert.equal(next.body, "0");
    assert.equal(readLines(join(directory, "spawns.log")).length, 1);
    const received = readLines(join(directory, "received.log"));
    assert.equal(received.filter((line) => line.endsWith("\tDELAY:80")).length, 1);
    assert.equal(received.filter((line) => line.endsWith("\t0")).length, 1);
  } finally {
    await worker.close();
    remove(directory);
  }
});
