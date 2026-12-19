"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const status = require("../dist/model-status.js");

const UNSAFE_INPUTS = [
  "",
  " ",
  " course1000_v1_20261219",
  "course1000_v1_20261219 ",
  "C:\\Users\\hao11\\weights\\goggles.pt",
  "C:/Users/hao11/weights/goggles.pt",
  "/home/user/weights/goggles.pt",
  "weights/goggles.pt",
  "..\\..\\weights\\goggles.pt",
  "../../etc/passwd",
  "https://example.com/models/goggles.pt",
  "cuda:0/../secret",
  "<script>alert(1)</script>",
];

test("exposes the browser global and CommonJS export", () => {
  assert.equal(globalThis.GogglesModelStatus, status);
  for (const name of [
    "modelVersionLabel",
    "trainingDatasetLabel",
    "deviceLabel",
    "statusLabel",
  ]) {
    assert.equal(typeof status[name], "function", name);
  }
});

test("maps model_version to whitelisted versions or explicit fallbacks", () => {
  assert.equal(status.modelVersionLabel("course1000-e06-seed123-demo"), "course1000-e06-seed123-demo");
  assert.equal(status.modelVersionLabel("f067beb27e23-reverse-v1"), "f067beb27e23-reverse-v1");
  assert.equal(status.modelVersionLabel("A.b_c-9"), "A.b_c-9");
  assert.equal(status.modelVersionLabel("a".repeat(64)), "a".repeat(64));
  assert.equal(status.modelVersionLabel("unregistered"), "未登记（自定义权重）");
  assert.equal(status.modelVersionLabel("a".repeat(65)), "未知");
  assert.equal(status.modelVersionLabel(""), "未知");
  assert.equal(status.modelVersionLabel("course300/20261216"), "未知");
});

test("never echoes non-whitelisted model_version paths or non-strings", () => {
  for (const input of UNSAFE_INPUTS) {
    const label = status.modelVersionLabel(input);
    assert.equal(label, "未知", JSON.stringify(input));
    assert.ok(!label.includes("/") && !label.includes("\\") && !label.includes("Users"));
  }
  for (const input of [null, undefined, 0, 12, true, {}, [], ["course300"], Symbol("x")]) {
    assert.equal(status.modelVersionLabel(input), "未知");
  }
});

test("maps training_dataset to whitelisted values or explicit fallbacks", () => {
  assert.equal(status.trainingDatasetLabel("course1000_v1_20261219"), "course1000_v1_20261219");
  assert.equal(status.trainingDatasetLabel("a".repeat(64)), "a".repeat(64));
  assert.equal(status.trainingDatasetLabel("unregistered"), "未登记/未提供");
  assert.equal(status.trainingDatasetLabel("a".repeat(65)), "未提供");
  assert.equal(status.trainingDatasetLabel("course1000_v1_20261219 "), "未提供");
});

test("never echoes non-whitelisted training_dataset paths or non-strings", () => {
  for (const input of UNSAFE_INPUTS) {
    const label = status.trainingDatasetLabel(input);
    assert.equal(label, "未提供", JSON.stringify(input));
    assert.ok(!label.includes("/") && !label.includes("\\") && !label.includes("Users"));
  }
  for (const input of [null, undefined, 0, 12, true, {}, [], ["course300"], Symbol("x")]) {
    assert.equal(status.trainingDatasetLabel(input), "未提供");
  }
});

test("maps device to CPU or GPU N（CUDA） and falls back to 未提供", () => {
  assert.equal(status.deviceLabel("cpu"), "CPU");
  assert.equal(status.deviceLabel("cuda:0"), "GPU 0（CUDA）");
  assert.equal(status.deviceLabel("cuda:1"), "GPU 1（CUDA）");
  assert.equal(status.deviceLabel("cuda:12"), "GPU 12（CUDA）");
  for (const input of [
    "cuda",
    "cuda:",
    "cuda:-1",
    "cuda:1.0",
    "cuda:01",
    "cuda: 0",
    "cuda:0 ",
    "CUDA:0",
    "CPU",
    "cpu ",
    "mps",
    "0",
    "GPU 0（CUDA）",
    "C:\\Users\\hao11\\cuda:0",
    "cuda:0/../secret",
  ]) {
    assert.equal(status.deviceLabel(input), "未提供", JSON.stringify(input));
  }
  for (const input of [null, undefined, 0, true, {}, [], ["cpu"]]) {
    assert.equal(status.deviceLabel(input), "未提供");
  }
});

test("maps status to 待加载/已加载/加载失败 and falls back to 未知", () => {
  assert.equal(status.statusLabel("standby"), "待加载");
  assert.equal(status.statusLabel("loaded"), "已加载");
  assert.equal(status.statusLabel("error"), "加载失败");
  for (const input of [
    "unknown",
    "LOADED",
    "loaded ",
    "unregistered",
    "C:\\Users\\hao11\\weights\\goggles.pt",
    "/home/user/weights/goggles.pt",
    "",
  ]) {
    assert.equal(status.statusLabel(input), "未知", JSON.stringify(input));
  }
  for (const input of [null, undefined, 0, true, {}, [], ["loaded"]]) {
    assert.equal(status.statusLabel(input), "未知");
  }
});
