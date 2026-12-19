"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const logic = require("../dist/video-logic.js");

test("maps the four overall statuses to the required Chinese labels", () => {
  assert.equal(logic.overallStatusLabel("wearing_throughout"), "全程佩戴");
  assert.equal(logic.overallStatusLabel("not_wearing_segment"), "存在未佩戴时段");
  assert.equal(logic.overallStatusLabel("not_wearing_throughout"), "全程未佩戴");
  assert.equal(logic.overallStatusLabel("unable_to_determine"), "无法判断");
  assert.equal(logic.overallStatusLabel("unknown", "后端兜底文案"), "后端兜底文案");
  assert.equal(logic.isOverallStatus("wearing_throughout"), true);
  assert.equal(logic.isOverallStatus("wearing"), false);
});

test("maps frame status, progress stages, methods and reasons", () => {
  assert.equal(logic.frameStatusLabel("wearing"), "佩戴");
  assert.equal(logic.frameStatusLabel("not_wearing"), "未佩戴");
  assert.equal(logic.frameStatusLabel("unable"), "无法判断");
  assert.equal(logic.stageLabel("queued"), "排队中");
  assert.equal(logic.stageLabel("validating"), "校验视频");
  assert.equal(logic.stageLabel("analyzing"), "逐帧分析");
  assert.equal(logic.stageLabel("aggregating"), "聚合时间段");
  assert.equal(logic.stageLabel("completed"), "已完成");
  assert.equal(logic.stageLabel("other"), "分析中");
  assert.equal(logic.methodLabel("hysteresis"), "迟滞");
  assert.equal(logic.methodLabel("voting"), "窗口投票");
  assert.equal(logic.reasonLabel("no_reliable_face"), "未定位到可靠人脸");
  assert.equal(logic.reasonLabel("insufficient_valid_coverage", "有效画面覆盖不足，无法判断"), "有效画面覆盖不足，无法判断");
});

test("labels GPU/CPU devices and formats resource device summaries", () => {
  assert.equal(logic.deviceLabel("cuda:0"), "GPU（cuda:0）");
  assert.equal(logic.deviceLabel("cpu"), "CPU（cpu）");
  assert.equal(logic.deviceLabel("0"), "0");
  assert.equal(logic.deviceLabel(""), "—");
  assert.equal(logic.formatDeviceSummary(null), "");
  assert.equal(logic.formatDeviceSummary({}), "");
  assert.equal(
    logic.formatDeviceSummary({
      requested_device: "0",
      pipeline_device: "cuda:0",
      frame_device_counts: { cpu: 5, "cuda:0": 20 },
    }),
    "请求设备 0 · 分类器设备 GPU（cuda:0） · 帧设备 GPU（cuda:0） 20 帧 / CPU（cpu） 5 帧",
  );
  assert.equal(
    logic.formatDeviceSummary({ requested_device: "cpu", pipeline_device: "cpu", frame_device_counts: { cpu: 10 } }),
    "分类器设备 CPU（cpu） · 帧设备 CPU（cpu） 10 帧",
  );
  assert.equal(
    logic.formatDeviceSummary({ requested_device: "auto", frame_device_counts: { cpu: 3 } }),
    "请求设备 auto · 帧设备 CPU（cpu） 3 帧",
  );
  assert.equal(
    logic.formatDeviceSummary({ pipeline_device: "cuda:0", frame_device_counts: { cpu: 0, "cuda:0": 4 } }),
    "分类器设备 GPU（cuda:0） · 帧设备 GPU（cuda:0） 4 帧",
  );
});

test("formats bytes, seconds, clocks and ratios without fabricating values", () => {
  assert.equal(logic.formatBytes(0), "0 B");
  assert.equal(logic.formatBytes(1024), "1.0 KiB");
  assert.equal(logic.formatBytes(104857600), "100.0 MiB");
  assert.equal(logic.formatBytes(-1), "—");
  assert.equal(logic.formatDurationSeconds(5), "5 秒");
  assert.equal(logic.formatDurationSeconds(4.325), "4.325 秒");
  assert.equal(logic.formatDurationSeconds(NaN), "—");
  assert.equal(logic.formatClock(0), "0:00.0");
  assert.equal(logic.formatClock(5), "0:05.0");
  assert.equal(logic.formatClock(65.4), "1:05.4");
  assert.equal(logic.formatClock(-1), "—");
  assert.equal(logic.formatMsClock(2500), "0:02.5");
  assert.equal(logic.formatRatioPercent(0.8889), "88.89%");
  assert.equal(logic.formatRatioPercent(0), "0%");
  assert.equal(logic.formatRatioPercent(1), "100%");
  assert.equal(logic.formatRatioPercent(null), "—");
  assert.equal(logic.formatPercentNumber(40), "40%");
  assert.equal(logic.formatPercentNumber(12.34), "12.3%");
});

test("computes proportional timeline widths", () => {
  const segments = [
    { start_ms: 0, end_ms: 1000, duration_ms: 1000, status: "wearing" },
    { start_ms: 1000, end_ms: 3000, duration_ms: 2000, status: "not_wearing" },
    { start_ms: 3000, end_ms: 5000, duration_ms: 2000, status: "unable" },
  ];
  const widths = segments.map((segment) => logic.segmentWidthPercent(segment, 5000));
  assert.deepEqual(widths, [20, 40, 40]);
  assert.equal(Math.round(widths.reduce((sum, value) => sum + value, 0)), 100);
  assert.equal(logic.segmentWidthPercent(segments[0], 0), 0);
  assert.equal(logic.segmentMidpointMs(segments[1]), 2000);
});

test("finds the covering segment at boundaries and fallbacks", () => {
  const segments = [
    { start_ms: 0, end_ms: 1000, duration_ms: 1000 },
    { start_ms: 1000, end_ms: 3000, duration_ms: 2000 },
    { start_ms: 3000, end_ms: 5000, duration_ms: 2000 },
  ];
  assert.equal(logic.findSegmentIndexAt(segments, 0), 0);
  assert.equal(logic.findSegmentIndexAt(segments, 999), 0);
  assert.equal(logic.findSegmentIndexAt(segments, 1000), 1);
  assert.equal(logic.findSegmentIndexAt(segments, 3000), 2);
  assert.equal(logic.findSegmentIndexAt(segments, 5000), 2);
  assert.equal(logic.findSegmentIndexAt(segments, 6000), 2);
  assert.equal(logic.findSegmentIndexAt([], 0), -1);
  assert.equal(logic.findSegmentIndexAt(segments, NaN), -1);
});

test("resolves click targets preferring evidence frames then nearest frame then midpoint", () => {
  const frames = [
    { timestamp_ms: 0, timestamp_s: 0 },
    { timestamp_ms: 2000, timestamp_s: 2 },
    { timestamp_ms: 4000, timestamp_s: 4 },
  ];
  const segments = [
    { start_ms: 0, end_ms: 1000, duration_ms: 1000, evidence_frames: [] },
    { start_ms: 1000, end_ms: 3000, duration_ms: 2000, evidence_frames: [1] },
    { start_ms: 3000, end_ms: 5000, duration_ms: 2000, evidence_frames: [99] },
  ];
  assert.deepEqual(logic.resolveJumpTarget(1, segments, frames, 5000), { timestampS: 2, frameIndex: 1 });
  assert.deepEqual(logic.resolveJumpTarget(2, segments, frames, 5000), { timestampS: 4, frameIndex: 2 });
  assert.deepEqual(logic.resolveJumpTarget(0, segments, frames, 5000), { timestampS: 0, frameIndex: 0 });
  assert.deepEqual(logic.resolveJumpTarget(0, segments, [], 5000), { timestampS: 0.5, frameIndex: null });
  assert.deepEqual(logic.resolveJumpTarget(9, segments, frames, 5000), { timestampS: null, frameIndex: null });
  assert.equal(logic.findNearestFrameIndex(frames, 3100), 2);
  assert.equal(logic.frameTimestampSeconds({ timestamp_ms: 2500 }), 2.5);
});

test("classifies a selected file as image or video before any upload", () => {
  for (const file of [
    { name: "photo.jpg", type: "image/jpeg" },
    { name: "photo.JPEG", type: "" },
    { name: "photo.png", type: "image/png" },
    { name: "photo.bmp", type: "image/x-ms-bmp" },
    { name: "photo.webp", type: "image/webp" },
    { name: "photo.jpg", type: "application/octet-stream" },
  ]) {
    assert.equal(logic.classifyInputFile(file), "image", JSON.stringify(file));
  }
  for (const file of [
    { name: "clip.mp4", type: "video/mp4" },
    { name: "clip.MP4", type: "" },
    { name: "clip.mp4", type: "application/mp4" },
    { name: "clip.mp4", type: "application/octet-stream" },
  ]) {
    assert.equal(logic.classifyInputFile(file), "video", JSON.stringify(file));
  }
  for (const file of [
    { name: "animation.gif", type: "image/gif" },
    { name: "clip.mov", type: "video/quicktime" },
    { name: "notes.txt", type: "text/plain" },
    { name: "archive.zip", type: "" },
    {},
  ]) {
    assert.equal(logic.classifyInputFile(file), null, JSON.stringify(file));
  }
  assert.equal(logic.classifyInputFile(null), null);
  assert.equal(logic.classifyInputFile(undefined), null);
  assert.equal(logic.classifyInputFile("photo.jpg"), null);
});

test("validates basic video selection hints before upload", () => {
  const limits = {
    max_upload_bytes: 104857600,
    min_duration_ms: 5000,
    max_duration_ms: 60000,
    max_long_edge: 1920,
    max_short_edge: 1080,
  };
  assert.equal(logic.validateVideoFile({ name: "clip.mp4", type: "video/mp4", size: 1024 }, limits), null);
  assert.equal(logic.validateVideoFile({ name: "clip.MP4", type: "", size: 1024 }, limits), null);
  assert.match(logic.validateVideoFile({ name: "clip.avi", type: "video/x-msvideo", size: 1024 }, limits), /仅支持 MP4/);
  assert.match(logic.validateVideoFile({ name: "empty.mp4", type: "video/mp4", size: 0 }, limits), /请选择/);
  assert.match(
    logic.validateVideoFile({ name: "big.mp4", type: "video/mp4", size: 104857601 }, limits),
    /100MB/,
  );
  const text = logic.describeVideoLimits(limits);
  assert.match(text, /5–60 秒/);
  assert.match(text, /100 MiB/);
  assert.match(text, /1080p/);
  assert.match(text, /1920/);
});
