import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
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

function createWorker(options: { handshakeTimeoutMs?: number; script?: string } = {}): {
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
    log: (message) => logs.push(message),
  });
  return { worker, logs, directory };
}

function remove(directory: string): void {
  rmSync(directory, { recursive: true, force: true });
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
  const { worker, directory } = createWorker();
  try {
    await worker.ready();
    await assert.rejects(worker.predict("yolo_two_stage", Buffer.from("CRASH")), /识别服务已退出/);
    await assert.rejects(worker.predict("yolo_two_stage", Buffer.from("after")), /识别服务已停止|识别服务已退出/);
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
    const { worker, directory } = createWorker({ script: fakeMetadataWorker(mode) });
    try {
      await worker.ready();
      await assert.rejects(worker.queryMetadata(), /无效的模型信息/);
      await assert.rejects(worker.queryMetadata(), /识别服务已停止|识别服务已退出/);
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
    const { worker, directory } = createWorker({ script: fakeMetadataWorker("crash") });
    try {
      await worker.ready();
      await assert.rejects(worker.queryMetadata(), /识别服务已退出/);
      await assert.rejects(worker.queryMetadata(), /识别服务已停止|识别服务已退出/);
    } finally {
      await worker.close();
      remove(directory);
    }
  }
});
