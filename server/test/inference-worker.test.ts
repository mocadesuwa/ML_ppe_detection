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
  isVideoAnalysisResult,
  isVideoProbeInfo,
  isVideoProgressEvent,
  ModelsMetadata,
  VideoAnalysisResult,
  VideoProgressEvent,
} from "../src/protocol";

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

test("accepts optional video progress device fields and rejects malformed ones", () => {
  const event = {
    stage: "analyzing",
    percent: 40,
    sampled_frames: 2,
    timestamp_ms: 1000,
    duration_ms: 5000,
    frame_index: 5,
  };
  assert.equal(isVideoProgressEvent(event), true);
  assert.equal(isVideoProgressEvent({ ...event, pipeline_device: "cuda:0", frame_device: "cpu" }), true);
  assert.equal(isVideoProgressEvent({ ...event, pipeline_device: null, frame_device: null }), true);
  assert.equal(isVideoProgressEvent({ ...event, pipeline_device: 7 }), false);
  assert.equal(isVideoProgressEvent({ ...event, frame_device: "" }), false);
});

const FAKE_VIDEO_WORKER = String.raw`
function frame(value) {
  const content = Buffer.from(JSON.stringify(value), "utf8");
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32BE(content.length, 0);
  return Buffer.concat([prefix, content]);
}
function send(value) { process.stdout.write(frame(value)); }
const RESULT = {
  video: { duration_ms: 5000, duration_s: 5, fps: 20, frame_count: 100, width: 64, height: 48, container: "mp4", sample_fps: 5 },
  sample_fps: 5,
  overall: { status: "wearing_throughout", status_cn: "全程佩戴", reason: "all_valid_intervals_wearing", reason_cn: "有效时段内全程佩戴" },
  durations_ms: { wearing: 5000, not_wearing: 0, unable: 0 },
  durations_s: { wearing: 5, not_wearing: 0, unable: 0 },
  valid_coverage: 1,
  valid_wearing_rate: 1,
  longest_unable_ms: 0,
  total_duration_ms: 5000,
  segments: [{ start_ms: 0, end_ms: 5000, duration_ms: 5000, start_s: 0, end_s: 5, duration_s: 5, status: "wearing", status_cn: "佩戴", reason: "x", reason_cn: "x", reasons: [], evidence_frames: [] }],
  frames: [],
  resources: {
    processing_elapsed_ms: 10,
    peak_memory_mb: 10,
    sampled_frames: 10,
    requested_device: "0",
    pipeline_device: "cuda:0",
    frame_device_counts: { "cuda:0": 10 },
    fallback: { attempted_frames: 0, adopted_frames: 0, skipped_near_blank_frames: 0, skipped_dark_frames: 0 }
  }
};
process.stdout.write(frame({
  type: "ready",
  metadata: {
    models: [{ id: "yolo_two_stage", name: "fixture", run_name: "fixture", note: "fixture" }],
    max_upload_bytes: 8388608
  }
}));
console.error("fake video worker ready");
let pending = Buffer.alloc(0);
let active = null;
function handle(header) {
  const path = String(header.video_path || "");
  if (header.op === "video_probe") {
    if (path.includes("bad")) {
      send({ type: "error", id: header.id, status: 422, error: "视频时长需在5至60秒之间（当前为2.0秒）。", code: "invalid_duration" });
    } else {
      send({ type: "video_probe_result", id: header.id, status: 200, metadata: { duration_ms: 5000, duration_s: 5, fps: 20, frame_count: 100, width: 64, height: 48, container: "mp4" } });
    }
    return;
  }
  if (header.op === "video") {
    if (path.includes("crash")) { process.exit(7); }
    if (path.includes("error")) {
      send({ type: "error", id: header.id, status: 500, error: "视频分析失败，请检查服务窗口中的提示。", code: "analysis_failed" });
      return;
    }
    if (path.includes("badresult")) {
      send({ type: "video_result", id: header.id, status: 200, body: { overall: { status: "wearing_throughout" } } });
      return;
    }
    if (path.includes("slow")) {
      active = { id: header.id };
      send({ type: "video_progress", id: header.id, event: { stage: "validating", percent: 0, sampled_frames: 0, timestamp_ms: 0, duration_ms: 5000, frame_index: 0 } });
      return;
    }
    send({ type: "video_progress", id: header.id, event: { stage: "analyzing", percent: 40, sampled_frames: 2, timestamp_ms: 1000, duration_ms: 5000, frame_index: 5, pipeline_device: "cuda:0", frame_device: "cuda:0" } });
    send({ type: "video_progress", id: header.id, event: { stage: "completed", percent: 100, sampled_frames: 10, timestamp_ms: 5000, duration_ms: 5000, frame_index: 0, pipeline_device: "cuda:0" } });
    send({ type: "video_result", id: header.id, status: 200, body: RESULT });
    return;
  }
  if (header.op === "video_cancel") {
    if (active && active.id === header.id) {
      active = null;
      send({ type: "video_cancelled", id: header.id });
    } else {
      send({ type: "error", id: header.id, status: 404, error: "未找到正在运行的视频任务。", code: "task_not_found" });
    }
  }
}
process.stdin.on("data", (chunk) => {
  pending = Buffer.concat([pending, chunk]);
  for (;;) {
    if (pending.length < 4) return;
    const length = pending.readUInt32BE(0);
    if (pending.length < 4 + length) return;
    const header = JSON.parse(pending.subarray(4, 4 + length).toString("utf8"));
    pending = pending.subarray(4 + length);
    handle(header);
  }
});
process.stdin.on("end", () => process.exit(0));
`;

test("probes video files and maps validation error codes", async () => {
  const { worker, directory } = createWorker({ script: FAKE_VIDEO_WORKER });
  try {
    await worker.ready();
    const metadata = await worker.probeVideo("/tmp/ok.mp4");
    assert.equal(metadata.duration_ms, 5000);
    assert.equal(metadata.width, 64);
    await assert.rejects(
      worker.probeVideo("/tmp/bad.mp4"),
      (error: Error) => error instanceof ApplicationError && error.status === 422
        && error.code === "invalid_duration" && error.message.includes("5至60秒"),
    );
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("streams video progress, returns results and cancels running tasks", async () => {
  const { worker, directory } = createWorker({ script: FAKE_VIDEO_WORKER });
  try {
    await worker.ready();
    const progress: VideoProgressEvent[] = [];
    let result: VideoAnalysisResult | null = null;
    let resultError: Error | null = null;
    const resultPromise = new Promise<void>((resolve, reject) => {
      const handle = worker.startVideoAnalysis(
        "task-1",
        "/tmp/ok.mp4",
        { sampleFps: 5, method: "hysteresis" },
        {
          onProgress: (event) => progress.push(event),
          onResult: (value) => { result = value; resolve(); },
          onError: (error) => { resultError = error; reject(error); },
          onCancelled: () => reject(new Error("unexpected cancel")),
        },
      );
      assert.equal(handle.id, "task-1");
    });
    await resultPromise;
    assert.equal(resultError, null);
    assert.deepEqual(progress.map((event) => event.stage), ["analyzing", "completed"]);
    assert.equal(progress[1].percent, 100);
    assert.equal(progress[0].pipeline_device, "cuda:0");
    assert.equal(progress[0].frame_device, "cuda:0");
    assert.equal(progress[1].pipeline_device, "cuda:0");
    const resultBody = result as unknown as VideoAnalysisResult;
    assert.equal(resultBody.overall.status, "wearing_throughout");
    assert.equal(resultBody.resources.pipeline_device, "cuda:0");
    assert.deepEqual(resultBody.resources.frame_device_counts, { "cuda:0": 10 });

    let cancelled = false;
    let progressSeen!: () => void;
    const sawProgress = new Promise<void>((resolve) => {
      progressSeen = resolve;
    });
    const handle = worker.startVideoAnalysis(
      "slow-1",
      "/tmp/slow.mp4",
      { sampleFps: 5, method: "hysteresis" },
      {
        onProgress: () => progressSeen(),
        onResult: () => { throw new Error("unexpected result"); },
        onError: (error) => { throw error; },
        onCancelled: () => { cancelled = true; },
      },
    );
    await sawProgress;
    await handle.cancel();
    assert.equal(cancelled, true);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("maps video worker errors and rejects malformed video results", async () => {
  const { worker, directory } = createWorker({ script: FAKE_VIDEO_WORKER });
  try {
    await worker.ready();
    const errorPromise = new Promise<Error>((resolve, reject) => {
      worker.startVideoAnalysis(
        "error-1",
        "/tmp/error.mp4",
        { sampleFps: 5, method: "hysteresis" },
        {
          onProgress: () => undefined,
          onResult: () => reject(new Error("unexpected result")),
          onError: (error) => resolve(error),
          onCancelled: () => reject(new Error("unexpected cancel")),
        },
      );
    });
    const error = await errorPromise;
    assert.ok(error instanceof ApplicationError);
    assert.equal(error.status, 500);
    assert.equal(error.code, "analysis_failed");
    assert.equal(error.message, "视频分析失败，请检查服务窗口中的提示。");

    const invalidPromise = new Promise<Error>((resolve) => {
      worker.startVideoAnalysis(
        "bad-1",
        "/tmp/badresult.mp4",
        { sampleFps: 5, method: "hysteresis" },
        {
          onProgress: () => undefined,
          onResult: () => undefined,
          onError: (callbackError) => resolve(callbackError),
          onCancelled: () => undefined,
        },
      );
    });
    const invalid = await invalidPromise;
    assert.match(invalid.message, /无效的视频结果/);
  } finally {
    await worker.close();
    remove(directory);
  }
});

test("validates video protocol payloads", () => {
  const event = {
    stage: "analyzing",
    percent: 40,
    sampled_frames: 2,
    timestamp_ms: 1000,
    duration_ms: 5000,
    frame_index: 5,
  };
  assert.equal(isVideoProgressEvent(event), true);
  for (const override of [
    { stage: "" }, { percent: 101 }, { percent: -1 }, { sampled_frames: -1 },
    { sampled_frames: 1.5 }, { timestamp_ms: NaN }, { duration_ms: -1 }, { frame_index: -1 },
  ]) {
    assert.equal(isVideoProgressEvent({ ...event, ...override }), false);
  }
  const probe = {
    duration_ms: 5000, duration_s: 5, fps: 20, frame_count: 100,
    width: 64, height: 48, container: "mp4",
  };
  assert.equal(isVideoProbeInfo(probe), true);
  for (const override of [
    { duration_ms: 0 }, { duration_s: 0 }, { fps: 0 }, { frame_count: 0 },
    { width: 0 }, { height: 1.5 }, { container: "" },
  ]) {
    assert.equal(isVideoProbeInfo({ ...probe, ...override }), false);
  }
  const result = {
    video: { duration_ms: 5000, duration_s: 5, fps: 20, frame_count: 100, width: 64, height: 48, container: "mp4", sample_fps: 5 },
    sample_fps: 5,
    overall: { status: "wearing_throughout", status_cn: "全程佩戴", reason: "x", reason_cn: "x" },
    durations_ms: { wearing: 5000, not_wearing: 0, unable: 0 },
    durations_s: { wearing: 5, not_wearing: 0, unable: 0 },
    valid_coverage: 1,
    valid_wearing_rate: 1,
    longest_unable_ms: 0,
    total_duration_ms: 5000,
    segments: [{ start_ms: 0, end_ms: 5000, status: "wearing" }],
    frames: [],
    resources: { processing_elapsed_ms: 10, peak_memory_mb: 10, sampled_frames: 10 },
  };
  assert.equal(isVideoAnalysisResult(result), true);
  assert.equal(isVideoAnalysisResult({ ...result, overall: { status: "unknown" } }), false);
  assert.equal(isVideoAnalysisResult({ ...result, segments: [{ start_ms: 0, end_ms: 1.5, status: "wearing" }] }), false);
  assert.equal(isVideoAnalysisResult({ ...result, resources: { processing_elapsed_ms: -1, peak_memory_mb: null, sampled_frames: 0 } }), false);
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
