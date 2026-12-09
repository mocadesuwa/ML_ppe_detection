import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { ApplicationError } from "../src/application";
import { InferenceWorker } from "../src/inference-worker";
import { isPredictionResult } from "../src/protocol";

const FAKE_WORKER = String.raw`
function frame(value) {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
}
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

function createWorker(options: { handshakeTimeoutMs?: number } = {}): {
  worker: InferenceWorker;
  logs: string[];
  directory: string;
} {
  const directory = mkdtempSync(join(tmpdir(), "goggles-worker-"));
  const script = join(directory, "fake-worker.js");
  writeFileSync(script, FAKE_WORKER, "utf8");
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
