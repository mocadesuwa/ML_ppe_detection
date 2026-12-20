"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const DIST = path.resolve(__dirname, "../dist");
const SRC = path.resolve(__dirname, "../src");
const MODEL_HTML = fs.readFileSync(path.join(DIST, "model.html"), "utf8");
const MODEL_JS = fs.readFileSync(path.join(DIST, "model.js"), "utf8");
const MODEL_TS = fs.readFileSync(path.join(SRC, "model.ts"), "utf8");
const INDEX_HTML = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
const STATUS = require("../dist/model-status.js");

const BASE_METADATA = {
  models: [{
    id: "yolo_two_stage",
    name: "双阶段 YOLO",
    run_name: "fixture",
    note: "fixture",
    version: "course1000-e06-seed123-demo",
    training_dataset: "course1000_v1_20261219",
    device: "cpu",
    status: "standby",
  }],
  max_upload_bytes: 8 * 1024 * 1024,
  server_preview: false,
};

function response(status, body) {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    async text() {
      return text;
    },
  };
}

function createElement(id) {
  const listeners = new Map();
  const element = {
    id,
    textContent: "",
    className: "",
    hidden: false,
    disabled: false,
    addEventListener(type, handler) {
      if (!listeners.has(type)) {
        listeners.set(type, []);
      }
      listeners.get(type).push(handler);
    },
    dispatch(type) {
      for (const handler of [...(listeners.get(type) || [])]) {
        handler({ preventDefault() {}, target: element });
      }
    },
  };
  return element;
}

function createHarness(handler, options = {}) {
  const elements = new Map();
  const fetchCalls = [];
  const documentObject = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, createElement(id));
      }
      return elements.get(id);
    },
  };
  const context = {
    console,
    document: documentObject,
    fetch: (url, init = {}) => {
      const record = {
        url: String(url),
        method: (init.method || "GET").toUpperCase(),
        cache: init.cache,
        signal: init.signal || null,
      };
      fetchCalls.push(record);
      try {
        return Promise.resolve(handler(record));
      } catch (error) {
        return Promise.reject(error);
      }
    },
    AbortController,
    setTimeout,
    clearTimeout,
    Promise,
    Object,
    Array,
    JSON,
    Math,
    Number,
    String,
    Boolean,
    Error,
    RegExp,
  };
  if (!options.withoutStatus) {
    context.GogglesModelStatus = STATUS;
  }
  vm.runInNewContext(MODEL_JS, context, { filename: "web/dist/model.js" });
  return {
    context,
    element(id) {
      return documentObject.getElementById(id);
    },
    fetchCalls,
  };
}

async function flush(rounds = 8) {
  for (let index = 0; index < rounds; index += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

test("model page static audit: direct page navigation, dynamic runtime hooks, truthful detailed content and folded archive", () => {
  const ids = [...MODEL_HTML.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(ids).size, ids.length, "duplicate id present");
  for (const id of [
    "theme-toggle", "theme-mode-label", "connection", "reconnect",
    "runtime-info", "runtime-version", "runtime-training", "runtime-device", "runtime-status",
    "overview", "page-title", "version-notes",
  ]) {
    assert.ok(ids.includes(id), `missing id ${id}`);
  }
  const scriptSources = [...MODEL_HTML.matchAll(/<script\b[^>]*src="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(scriptSources, ["/theme.js", "/model-status.js", "/model.js"]);
  assert.match(MODEL_HTML, /<script\b[^>]*src="\/model-status\.js"[^>]*defer/);
  assert.match(MODEL_HTML, /<script\b[^>]*src="\/model\.js"[^>]*defer/);
  assert.equal(MODEL_HTML.includes("training.js"), false);
  assert.equal(/<style\b/i.test(MODEL_HTML), false);
  assert.equal(/<script\b(?![^>]*\bsrc=)[^>]*>/i.test(MODEL_HTML), false);
  assert.equal(/\sstyle\s*=/i.test(MODEL_HTML), false);
  assert.equal(/data:/i.test(MODEL_HTML), false);
  assert.equal(/(?:src|href|action)\s*=\s*["']https?:\/\//i.test(MODEL_HTML), false);
  assert.equal(MODEL_HTML.replace('xmlns="http://www.w3.org/2000/svg"', "").includes("http://"), false);
  assert.equal(MODEL_HTML.replace('xmlns="http://www.w3.org/2000/svg"', "").includes("https://"), false);
  assert.equal(MODEL_HTML.includes("视频"), false);
  assert.equal(/video/i.test(MODEL_HTML), false);

  assert.match(MODEL_HTML, /<title>模型说明 · 护目镜佩戴识别<\/title>/);
  assert.match(MODEL_HTML, /<a class="brand" href="\/" aria-label="护目镜佩戴识别首页">/);
  assert.match(MODEL_HTML, /<nav class="topnav" aria-label="页面导航">[\s\S]*?<a href="\/">[\s\S]*?图片识别[\s\S]*?<a href="\/model\.html" aria-current="page">[\s\S]*?模型说明/);
  assert.match(INDEX_HTML, /<a href="\/model\.html">/);

  assert.match(MODEL_HTML, /<dl id="runtime-info" class="runtime-strip" aria-label="当前模型运行信息">/);
  assert.match(MODEL_HTML, /<dt>模型版本<\/dt>\s*<dd id="runtime-version">未知<\/dd>/);
  assert.match(MODEL_HTML, /<dt>数据集版本<\/dt>\s*<dd id="runtime-training">未提供<\/dd>/);
  assert.match(MODEL_HTML, /<dt>运行设备<\/dt>\s*<dd id="runtime-device">未提供<\/dd>/);
  assert.match(MODEL_HTML, /<dt>状态<\/dt>\s*<dd id="runtime-status">未知<\/dd>/);

  for (const required of [
    "现役 E06 seed123 · R13 规则",
    "护目镜二分类数据集 Course1000：1000 张",
    "训练 700 / 验证 150 / 测试 150",
    "佩戴 450 / 未佩戴 550",
    "端到端准确率（V2 验证集）",
    "94.00%（141/150）",
    "清洗版 V2 验证集；非独立测试集，现役模型未在 V2 上重训。",
    "人脸定位（人工审核框验证）",
    "43/45（95.56%）",
    "单独列示，不与端到端准确率混算",
    "不是独立盲测",
    "第一阶段 · 人脸定位", "第二阶段 · 裁剪与佩戴分类", "反向排除 · 普通眼镜复核",
    "YOLOv8n-face", "YOLO11n-cls", "weights/face.onnx", "weights/goggles.pt", "weights/reverse.pt",
    "0.45", "0.70", "0.75", "0.60", "0.50", "224 × 224",
    "ordinary_eyewear_veto", "yolo_low_confidence", "multiple_faces", "no_reliable_face",
    "face_too_small", "low_quality", "eye_occluded", "non_real_person", "yolo_classified",
    "定位后判定", "流程返回人脸框的样本子集", "141/150（94.00%）", "仅预标元数据",
    "PPT 案例诊断（非盲测）", "13/20（65.00%", "14/20（70.00%", "18/20（90.00%",
    "典型误判", "已知局限", "拍摄建议", "非生产门槛达标",
    "训练历史曾包含 16 条 train 冲突样本",
    "工作集为训练 700（323 / 377）、验证 150（61 / 89",
  ]) {
    assert.ok(MODEL_HTML.includes(required), `model page missing: ${required}`);
  }

  const archiveIndex = MODEL_HTML.indexOf('<details id="version-notes"');
  const archiveEnd = MODEL_HTML.indexOf("</details>", archiveIndex);
  assert.ok(archiveIndex > 0 && archiveEnd > archiveIndex);
  assert.equal(/<details id="version-notes"[^>]*\bopen\b/.test(MODEL_HTML), false);
  assert.match(MODEL_HTML, /<details id="version-notes" class="archive-notes">\s*<summary>技术说明与历史版本（归档）<\/summary>/);
  assert.ok(MODEL_HTML.includes("以下为早期版本的历史归档说明，不代表当前模型配置或现行指标"));
  const archive = MODEL_HTML.slice(archiveIndex, archiveEnd);
  for (const token of ["基线", "原改进版", "新训练版（debug_007，发布模型）", "低置信候选补检", "旋转对齐与补判", "主分类权重"]) {
    assert.ok(archive.includes(token), `archive token missing: ${token}`);
  }
  const current = MODEL_HTML.slice(0, archiveIndex) + MODEL_HTML.slice(archiveEnd);
  for (const stale of ["course300", "Course300", "300 张", "90.67%", "136/150", "117/150", "新训练模型", "基线方案"]) {
    assert.equal(current.includes(stale), false, `stale model copy: ${stale}`);
  }
  assert.equal(MODEL_HTML.includes('id="support"'), false);
  assert.equal(/<input\b[^>]*type="file"/.test(MODEL_HTML), false);
  assert.equal(MODEL_HTML.includes("上传照片"), false);
  assert.equal(MODEL_HTML.includes("识别结果"), false);

  for (const [name, source] of [["src/model.ts", MODEL_TS], ["dist/model.js", MODEL_JS]]) {
    assert.equal((source.match(/fetch\("\/api\/models"/g) || []).length, 1, name);
    assert.doesNotMatch(source, /\bsetInterval\s*\(/, name);
    assert.doesNotMatch(source, /localStorage|indexedDB|sessionStorage/i, name);
    assert.doesNotMatch(source, /innerHTML|outerHTML|insertAdjacentHTML/i, name);
    assert.doesNotMatch(source, /video-logic|\/api\/video/i, name);
  }
});

test("model runtime script fills dynamic metadata once and maps status safely", async () => {
  const harness = createHarness(() => response(200, BASE_METADATA));
  await flush(20);
  assert.equal(harness.element("runtime-version").textContent, "course1000-e06-seed123-demo");
  assert.equal(harness.element("runtime-training").textContent, "course1000_v1_20261219");
  assert.equal(harness.element("runtime-device").textContent, "CPU");
  assert.equal(harness.element("runtime-status").textContent, "待加载");
  assert.equal(harness.element("connection").textContent, "运行信息已同步");
  assert.equal(harness.element("connection").className, "connection connected");
  assert.equal(harness.element("reconnect").hidden, true);
  assert.equal(harness.fetchCalls.length, 1);
  assert.equal(harness.fetchCalls[0].url, "/api/models");
  assert.equal(harness.fetchCalls[0].method, "GET");
  assert.equal(harness.fetchCalls[0].cache, "no-store");
  assert.ok(harness.fetchCalls[0].signal);
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.equal(harness.fetchCalls.length, 1);

  const loaded = createHarness(() => response(200, {
    ...BASE_METADATA,
    models: [{ ...BASE_METADATA.models[0], status: "loaded" }],
  }));
  await flush(20);
  assert.equal(loaded.element("runtime-status").textContent, "已加载");
  assert.equal(loaded.element("connection").textContent, "运行信息已同步");
});

test("model runtime script shows fallback state on failure and retries on reconnect click", async () => {
  let calls = 0;
  const harness = createHarness(() => {
    calls += 1;
    if (calls === 1) {
      throw new Error("offline");
    }
    return response(200, {
      ...BASE_METADATA,
      models: [{ ...BASE_METADATA.models[0], status: "loaded" }],
    });
  });
  await flush(20);
  assert.equal(harness.element("runtime-version").textContent, "未知");
  assert.equal(harness.element("runtime-training").textContent, "未提供");
  assert.equal(harness.element("runtime-device").textContent, "未提供");
  assert.equal(harness.element("runtime-status").textContent, "未知");
  assert.equal(harness.element("connection").textContent, "未连接识别服务");
  assert.equal(harness.element("connection").className, "connection disconnected");
  assert.equal(harness.element("reconnect").hidden, false);
  assert.equal(harness.element("reconnect").disabled, false);
  assert.equal(harness.element("reconnect").textContent, "重试");
  assert.equal(harness.fetchCalls.length, 1);

  harness.element("reconnect").dispatch("click");
  await flush(20);
  assert.equal(harness.fetchCalls.length, 2);
  assert.equal(harness.element("runtime-status").textContent, "已加载");
  assert.equal(harness.element("connection").textContent, "运行信息已同步");
  assert.equal(harness.element("connection").className, "connection connected");
  assert.equal(harness.element("reconnect").hidden, true);

  const httpError = createHarness(() => response(500, { error: "busy" }));
  await flush(20);
  assert.equal(httpError.element("connection").textContent, "未连接识别服务");
  assert.equal(httpError.element("runtime-version").textContent, "未知");

  const badJson = createHarness(() => response(200, "not-json"));
  await flush(20);
  assert.equal(badJson.element("connection").className, "connection disconnected");
  assert.equal(badJson.element("runtime-status").textContent, "未知");

  const missingModel = createHarness(() => response(200, { models: [] }));
  await flush(20);
  assert.equal(missingModel.element("connection").textContent, "未连接识别服务");
  assert.equal(missingModel.element("runtime-version").textContent, "未知");
});

test("model runtime script maps unsafe metadata tokens to safe fallbacks without leaking paths", async () => {
  const harness = createHarness(() => response(200, {
    models: [{
      id: "yolo_two_stage",
      version: "C:\\Users\\hao11\\weights\\goggles.pt",
      training_dataset: "/home/user/private/train.csv",
      device: "cuda:0/../secret",
      status: "loaded ",
    }],
  }));
  await flush(20);
  assert.equal(harness.element("runtime-version").textContent, "未知");
  assert.equal(harness.element("runtime-training").textContent, "未提供");
  assert.equal(harness.element("runtime-device").textContent, "未提供");
  assert.equal(harness.element("runtime-status").textContent, "未知");
  assert.equal(harness.element("connection").textContent, "运行信息已同步");
  for (const id of ["runtime-version", "runtime-training", "runtime-device", "runtime-status"]) {
    const text = harness.element(id).textContent;
    assert.ok(!text.includes("/") && !text.includes("\\") && !text.includes("Users"), `${id}: ${text}`);
  }

  const withoutStatus = createHarness(() => response(200, BASE_METADATA), { withoutStatus: true });
  await flush(20);
  assert.equal(withoutStatus.element("runtime-version").textContent, "未知");
  assert.equal(withoutStatus.element("connection").textContent, "未连接识别服务");
});
