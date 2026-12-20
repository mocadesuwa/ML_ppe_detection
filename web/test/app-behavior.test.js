"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const DIST = path.resolve(__dirname, "../dist");
const SRC = path.resolve(__dirname, "../src");
const WEB_ROOT = path.resolve(__dirname, "..");
const APP_SOURCE = fs.readFileSync(path.join(DIST, "app.js"), "utf8");
const INDEX_HTML = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
const MODEL_HTML = fs.readFileSync(path.join(DIST, "model.html"), "utf8");
const MODEL_SOURCE = fs.readFileSync(path.join(DIST, "model.js"), "utf8");
const STYLE_CSS = fs.readFileSync(path.join(DIST, "style.css"), "utf8");
const APP_TS = fs.readFileSync(path.join(SRC, "app.ts"), "utf8");
const MODEL_TS = fs.readFileSync(path.join(SRC, "model.ts"), "utf8");
const README = fs.readFileSync(path.join(WEB_ROOT, "README.md"), "utf8");
const MODEL_STATUS = require("../dist/model-status.js");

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

const PATCH_BYTES = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d]);
const PATCH_BASE64 = Buffer.from(PATCH_BYTES).toString("base64");

const FULL_PREDICTION = {
  label: "wearing_goggles",
  reason: "yolo_classified",
  probabilities: { wearing_goggles: 0.92, not_wearing_goggles: 0.08 },
  image_size: { width: 640, height: 480 },
  elapsed_ms: 321,
  device: "cpu",
  face_box: [80, 60, 400, 400],
  eye_region_box: [120, 180, 360, 300],
  eye_patch: { mime: "image/png", width: 224, height: 224, base64: PATCH_BASE64 },
  thresholds: { wearing: 0.6, not_wearing: 0.5, reverse_wearing_protection: 0.75 },
};

function minimalPrediction(overrides = {}) {
  return {
    label: "unable_to_determine",
    reason: "no_reliable_face",
    image_size: { width: 640, height: 480 },
    elapsed_ms: 12,
    device: "cpu",
    ...overrides,
  };
}

function jsonResponse(status, body) {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    async text() {
      return text;
    },
    async json() {
      return JSON.parse(text);
    },
  };
}

function createHarness(options = {}) {
  const metadata = options.metadata || BASE_METADATA;
  const naturalSize = options.imageNaturalSize || { width: 640, height: 480 };
  let decodeFailures = options.decodeFailures || 0;
  let now = 0;
  let nextTimerId = 1;
  const timers = new Map();
  const elements = new Map();
  const rects = new Map();
  const fetchCalls = [];
  const createdUrls = [];
  const revokedUrls = [];
  const canvasRecords = [];
  const anchorDownloads = [];
  const documentListeners = new Map();
  const windowListeners = new Map();
  let blobSeq = 0;
  let unexpectedFetch = null;

  function fakeSetTimeout(fn, delay = 0, ...args) {
    const id = nextTimerId++;
    timers.set(id, { at: now + Math.max(0, Number(delay) || 0), fn, args });
    return id;
  }

  function fakeClearTimeout(id) {
    timers.delete(id);
  }

  async function flush() {
    for (let index = 0; index < 20; index += 1) {
      await new Promise((resolve) => setImmediate(resolve));
    }
  }

  async function advance(milliseconds) {
    const target = now + Math.max(0, milliseconds);
    for (;;) {
      let chosen = null;
      for (const [id, timer] of timers) {
        if (timer.at <= target && (!chosen || timer.at < chosen.timer.at
            || (timer.at === chosen.timer.at && id < chosen.id))) {
          chosen = { id, timer };
        }
      }
      if (!chosen) {
        break;
      }
      timers.delete(chosen.id);
      now = chosen.timer.at;
      chosen.timer.fn(...chosen.timer.args);
      await flush();
    }
    now = target;
    await flush();
  }

  function createElement(id, tagName = "DIV") {
    const tag = String(tagName).toUpperCase();
    const listeners = new Map();
    const attributes = new Map();
    const classes = new Set();
    const styleValues = new Map();
    const element = {
      id,
      tagName: tag,
      textContent: "",
      className: "",
      hidden: false,
      disabled: false,
      checked: false,
      open: false,
      value: "",
      href: "",
      download: "",
      title: "",
      tabIndex: 0,
      src: "",
      width: 0,
      height: 0,
      files: null,
      children: [],
      dataset: {},
      style: {
        setProperty(name, value) {
          styleValues.set(name, String(value));
        },
        removeProperty(name) {
          styleValues.delete(name);
        },
        getPropertyValue(name) {
          return styleValues.get(name) || "";
        },
      },
      classList: {
        add(...names) {
          for (const name of names) {
            classes.add(name);
          }
        },
        remove(...names) {
          for (const name of names) {
            classes.delete(name);
          }
        },
        toggle(name, force) {
          const want = force === undefined ? !classes.has(name) : Boolean(force);
          if (want) {
            classes.add(name);
          } else {
            classes.delete(name);
          }
          return want;
        },
        contains(name) {
          return classes.has(name);
        },
      },
      setAttribute(name, value) {
        attributes.set(name, String(value));
      },
      getAttribute(name) {
        return attributes.has(name) ? attributes.get(name) : null;
      },
      removeAttribute(name) {
        attributes.delete(name);
        if (name === "src") {
          element.src = "";
        }
        if (name === "href") {
          element.href = "";
        }
      },
      addEventListener(type, handler, settings) {
        if (!listeners.has(type)) {
          listeners.set(type, []);
        }
        listeners.get(type).push({ handler, once: Boolean(settings && settings.once) });
      },
      removeEventListener(type, handler) {
        const entries = listeners.get(type);
        if (!entries) {
          return;
        }
        listeners.set(type, entries.filter((entry) => entry.handler !== handler));
      },
      dispatch(type, event) {
        const entries = listeners.get(type) ? [...listeners.get(type)] : [];
        const defaultEvent = { preventDefault() {}, target: element };
        for (const entry of entries) {
          if (entry.once) {
            element.removeEventListener(type, entry.handler);
          }
          entry.handler(event || defaultEvent);
        }
      },
      append(...nodes) {
        for (const node of nodes) {
          element.children.push(node);
        }
      },
      appendChild(node) {
        element.children.push(node);
        return node;
      },
      removeChild(node) {
        const index = element.children.indexOf(node);
        if (index >= 0) {
          element.children.splice(index, 1);
        }
        return node;
      },
      replaceChildren(...nodes) {
        element.children = [];
        element.append(...nodes);
      },
      remove() {},
      contains() {
        return false;
      },
      focus() {},
      scrollIntoView() {},
      click() {
        if (tag === "A") {
          anchorDownloads.push({
            href: element.href,
            download: element.download,
          });
        }
        element.dispatch("click", { preventDefault() {}, target: element });
      },
      getBoundingClientRect() {
        const custom = rects.get(id);
        if (custom) {
          return {
            left: custom.left,
            top: custom.top,
            width: custom.width,
            height: custom.height,
            right: custom.left + custom.width,
            bottom: custom.top + custom.height,
          };
        }
        return { top: 0, bottom: 300, left: 0, right: 400, width: 400, height: 300 };
      },
    };

    if (tag === "CANVAS") {
      const calls = [];
      const context2d = {
        save() { calls.push({ type: "save" }); },
        restore() { calls.push({ type: "restore" }); },
        drawImage(...args) { calls.push({ type: "drawImage", args }); },
        fillRect(...args) { calls.push({ type: "fillRect", args }); },
        strokeRect(...args) { calls.push({ type: "strokeRect", args }); },
        set lineWidth(value) { calls.push({ type: "lineWidth", value }); },
        set strokeStyle(value) { calls.push({ type: "strokeStyle", value }); },
        set fillStyle(value) { calls.push({ type: "fillStyle", value }); },
      };
      element.getContext = (type) => (type === "2d" ? context2d : null);
      element.toBlob = (callback, mime) => {
        canvasRecords.push({
          width: element.width,
          height: element.height,
          mime,
          calls,
        });
        const blob = new Blob([Uint8Array.from([0x89, 0x50, 0x4e, 0x47])], { type: mime || "image/png" });
        callback(blob);
      };
    }

    return element;
  }

  const body = createElement("", "BODY");
  const documentObject = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, createElement(id, "DIV"));
      }
      return elements.get(id);
    },
    createElement(tag) {
      return createElement("", String(tag));
    },
    createElementNS(namespace, tag) {
      const created = createElement("", String(tag));
      created.namespaceURI = namespace;
      return created;
    },
    addEventListener(type, handler) {
      if (!documentListeners.has(type)) {
        documentListeners.set(type, []);
      }
      documentListeners.get(type).push(handler);
    },
    removeEventListener(type, handler) {
      const entries = documentListeners.get(type);
      if (entries) {
        documentListeners.set(type, entries.filter((item) => item !== handler));
      }
    },
    dispatch(type, event) {
      for (const handler of [...(documentListeners.get(type) || [])]) {
        handler(event);
      }
    },
    querySelectorAll() {
      return [];
    },
    body,
    documentElement: createElement("", "HTML"),
  };
  documentObject.documentElement.dataset.theme = "light";

  function fetchMock(url, init = {}) {
    const record = {
      url: String(url),
      method: (init.method || "GET").toUpperCase(),
      headers: init.headers || {},
      body: init.body,
      signal: init.signal || null,
      cache: init.cache,
    };
    fetchCalls.push(record);
    const signal = init.signal;
    const ignoreAbort = Boolean(options.ignoreAbortForPredict && record.url === "/api/predict");
    return new Promise((resolve, reject) => {
      let settled = false;
      const onAbort = () => {
        if (settled) {
          return;
        }
        settled = true;
        const abortError = new Error("The operation was aborted.");
        abortError.name = "AbortError";
        reject(abortError);
      };
      if (signal && !ignoreAbort) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }
      let produced;
      try {
        if (record.url === "/api/models" && !options.fetchHandler) {
          produced = jsonResponse(200, metadata);
        } else if (options.fetchHandler) {
          produced = options.fetchHandler(record, {
            metadata,
            jsonResponse,
            flush,
            advance,
          });
        } else {
          unexpectedFetch = record;
          throw new Error(`unexpected fetch: ${record.method} ${record.url}`);
        }
      } catch (error) {
        produced = Promise.reject(error);
      }
      Promise.resolve(produced).then((response) => {
        if (settled) {
          return;
        }
        settled = true;
        if (signal && !ignoreAbort) {
          signal.removeEventListener("abort", onAbort);
        }
        resolve(response);
      }, (error) => {
        if (settled) {
          return;
        }
        settled = true;
        if (signal && !ignoreAbort) {
          signal.removeEventListener("abort", onAbort);
        }
        reject(error);
      });
    });
  }

  const windowObject = {
    setTimeout: fakeSetTimeout,
    clearTimeout: fakeClearTimeout,
    innerHeight: 800,
    addEventListener(type, handler) {
      if (!windowListeners.has(type)) {
        windowListeners.set(type, []);
      }
      windowListeners.get(type).push(handler);
    },
    removeEventListener(type, handler) {
      const entries = windowListeners.get(type);
      if (entries) {
        windowListeners.set(type, entries.filter((item) => item !== handler));
      }
    },
  };

  class FakeImage {
    constructor() {
      this.naturalWidth = naturalSize.width;
      this.naturalHeight = naturalSize.height;
    }

    set src(value) {
      this._src = value;
    }

    get src() {
      return this._src;
    }

    async decode() {
      if (options.imageDecodeError) {
        throw new Error("cannot decode image");
      }
      if (decodeFailures > 0) {
        decodeFailures -= 1;
        throw new Error("cannot decode image");
      }
    }
  }

  const context = {
    console,
    document: documentObject,
    window: windowObject,
    location: { hostname: "127.0.0.1" },
    setTimeout: fakeSetTimeout,
    clearTimeout: fakeClearTimeout,
    setInterval() {
      throw new Error("setInterval must not be used by app.js");
    },
    clearInterval() {},
    fetch: fetchMock,
    AbortController,
    Blob,
    Promise,
    Object,
    Array,
    JSON,
    Math,
    Number,
    String,
    Boolean,
    RegExp,
    Uint8Array,
    Error,
    TypeError,
    SyntaxError,
    Date,
    atob(value) {
      return Buffer.from(String(value), "base64").toString("binary");
    },
    URLSearchParams,
    URL: {
      createObjectURL(blob) {
        blobSeq += 1;
        const url = `blob:test-${blobSeq}`;
        createdUrls.push({ url, blob });
        return url;
      },
      revokeObjectURL(url) {
        revokedUrls.push(url);
      },
    },
    Image: FakeImage,
    ResizeObserver: class FakeResizeObserver {
      constructor(callback) {
        this.callback = callback;
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    },
    crypto: {
      getRandomValues(array) {
        for (let index = 0; index < array.length; index += 1) {
          array[index] = (index * 7 + 3) % 256;
        }
        return array;
      }
    },
    GogglesModelStatus: MODEL_STATUS,
  };

  vm.runInNewContext(APP_SOURCE, context, { filename: "web/dist/app.js" });

  const harness = {
    context,
    document: documentObject,
    fetchCalls,
    get unexpectedFetch() {
      return unexpectedFetch;
    },
    element(id) {
      return documentObject.getElementById(id);
    },
    createdUrls,
    revokedUrls,
    canvasRecords,
    anchorDownloads,
    body,
    flush,
    advance,
    pendingTimerCount() {
      return timers.size;
    },
    setRect(id, rect) {
      rects.set(id, rect);
    },
    async selectFile(file) {
      const input = documentObject.getElementById("file");
      input.dispatch("change", { target: { files: [file], value: "" } });
      await flush();
    },
    async selectFiles(files) {
      const input = documentObject.getElementById("file");
      input.dispatch("change", { target: { files, value: "" } });
      await flush();
    },
    async selectCamera(file) {
      const input = documentObject.getElementById("camera-input");
      input.dispatch("change", { target: { files: [file], value: "" } });
      await flush();
    },
    async selectCameraFiles(files) {
      const input = documentObject.getElementById("camera-input");
      input.dispatch("change", { target: { files, value: "" } });
      await flush();
    },
    async selectImage(file = { name: "photo.jpg", type: "image/jpeg", size: 1024 }) {
      await harness.selectFile(file);
    },
    async dropFiles(files) {
      documentObject.getElementById("dropzone").dispatch("drop", {
        preventDefault() {},
        dataTransfer: { files },
      });
      await flush();
    },
    async pasteClipboard(clipboardData) {
      documentObject.dispatch("paste", {
        preventDefault() {},
        clipboardData,
      });
      await flush();
    },
    async pasteFiles(files) {
      await harness.pasteClipboard({ files });
    },
    dispatchDocumentEvent(type, event) {
      documentObject.dispatch(type, event);
    },
    dispatchWindowEvent(type, event = {}) {
      for (const handler of [...(windowListeners.get(type) || [])]) {
        handler(event);
      }
    },
    toggle(id, checked) {
      const element = documentObject.getElementById(id);
      element.checked = checked;
      element.dispatch("change", { target: element });
    },
  };

  return harness;
}

function withPredictRoute(handler, options = {}) {
  return createHarness({
    ...options,
    fetchHandler(record, context) {
      if (record.url === "/api/models" && !options.delegateModels) {
        return context.jsonResponse(200, options.metadata || BASE_METADATA);
      }
      return handler(record, context);
    },
  });
}

test("static audit: formal pure image page, unique ids, CSP-safe assets, no retired entries", () => {
  const ids = [...INDEX_HTML.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(ids).size, ids.length, "duplicate id present");
  for (const id of [
    "file", "camera-input", "choose", "camera-choose", "replace", "camera-replace", "clear",
    "dropzone", "empty-preview", "image-preview", "preview-stage", "preview", "overlay",
    "file-info", "filename", "file-details", "error", "formats",
    "visual-tools", "toggle-face", "toggle-eye", "box-note", "download-boxed", "download-note",
    "image-tools", "predict", "predict-text", "cancel",
    "result-card", "result-state", "result-zone", "result-title", "result-description",
    "probability-block", "probability-summary", "probability-bars", "wearing-score", "wearing-bar",
    "not-wearing-score", "not-wearing-bar", "reason-line", "reason-code", "thresholds-line",
    "result-meta", "dimensions", "timing", "device", "result-model-version", "result-model-status",
    "steps", "steps-summary", "steps-hint", "step-preview", "step-detect-summary", "step-face-box",
    "step-eye-box", "eye-patch", "eye-patch-missing", "eye-patch-meta", "step-classify-summary",
    "step-probabilities", "step-reason", "step-thresholds", "step-final-label",
    "step-final-reason", "step-final-meta", "step-final-model",
    "theme-toggle", "theme-mode-label", "connection", "reconnect",
  ]) {
    assert.ok(ids.includes(id), `missing id ${id}`);
  }
  for (const movedId of [
    "runtime-version", "runtime-training", "runtime-device", "runtime-status",
    "version-notes", "support", "runtime-info",
  ]) {
    assert.equal(ids.includes(movedId), false, `home should not contain ${movedId}`);
  }
  assert.match(INDEX_HTML, /<a class="brand" href="\/" aria-label="护目镜佩戴识别首页">/);
  assert.match(INDEX_HTML, /<nav class="topnav" aria-label="页面导航">[\s\S]*?<a href="\/" aria-current="page">[\s\S]*?图片识别[\s\S]*?<a href="\/model\.html">[\s\S]*?模型说明/);
  assert.equal(INDEX_HTML.includes('id="support"'), false);
  assert.equal(INDEX_HTML.includes("Course1000"), false);
  assert.equal(INDEX_HTML.includes("141/150"), false);
  assert.equal(INDEX_HTML.includes("43/45"), false);
  assert.equal(INDEX_HTML.includes("version-notes"), false);

  assert.equal((INDEX_HTML.match(/<input\b[^>]*type="file"/g) || []).length, 2);
  assert.equal(INDEX_HTML.includes(" multiple"), false);
  const fileInput = INDEX_HTML.match(/<input\b[^>]*id="file"[^>]*>/)[0];
  assert.match(fileInput, /type="file"/);
  assert.match(fileInput, /accept="image\/\*"/);
  assert.equal(fileInput.includes("capture"), false);
  const cameraInput = INDEX_HTML.match(/<input\b[^>]*id="camera-input"[^>]*>/)[0];
  assert.match(cameraInput, /type="file"/);
  assert.match(cameraInput, /accept="image\/\*"/);
  assert.match(cameraInput, /capture="environment"/);

  const scriptSources = [...INDEX_HTML.matchAll(/<script\b[^>]*src="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(scriptSources, ["/theme.js", "/model-status.js", "/app.js"]);
  assert.equal(INDEX_HTML.includes("training.js"), false);
  assert.equal(/<style\b/i.test(INDEX_HTML), false);
  assert.equal(/<script\b(?![^>]*\bsrc=)[^>]*>/i.test(INDEX_HTML), false);
  assert.equal(/\sstyle\s*=/i.test(INDEX_HTML), false);
  assert.equal(/data:/i.test(INDEX_HTML), false);
  assert.equal(/(?:src|href|action)\s*=\s*["']https?:\/\//i.test(INDEX_HTML), false);
  assert.equal(/@import|url\(\s*["']?https?:\/\//i.test(STYLE_CSS), false);
  assert.equal(INDEX_HTML.replace('xmlns="http://www.w3.org/2000/svg"', "").includes("http://"), false);
  assert.equal(INDEX_HTML.replace('xmlns="http://www.w3.org/2000/svg"', "").includes("https://"), false);
  assert.equal(/data:/i.test(STYLE_CSS), false);

  const stepsTag = INDEX_HTML.match(/<details\b[^>]*id="steps"[^>]*>/)[0];
  assert.equal(/\bopen\b/.test(stepsTag), false);
  assert.match(stepsTag, /aria-disabled="true"/);
  assert.match(INDEX_HTML, /<summary id="steps-summary"/);
  for (const label of ["① 原始图片", "② 人脸定位", "③ 实际眼部裁片", "④ 佩戴分类", "⑤ 最终结果"]) {
    assert.ok(INDEX_HTML.includes(label), label);
  }
  assert.match(INDEX_HTML, /<label class="box-toggle" for="toggle-face">[\s\S]*?人脸定位框[\s\S]*?<\/label>/);
  assert.match(INDEX_HTML, /<label class="box-toggle" for="toggle-eye">[\s\S]*?眼周区域[\s\S]*?<\/label>/);
  assert.match(INDEX_HTML, /box-swatch--face/);
  assert.match(INDEX_HTML, /box-swatch--eye/);

  // Home has no model/history archive; historical tokens live only on the model page.
  for (const current of [
    "基线", "原改进版", "新训练版（debug_007，发布模型）",
    "低置信候选补检", "旋转对齐与补判", "主分类权重",
  ]) {
    assert.equal(INDEX_HTML.includes(current), false, `home should not include ${current}`);
    assert.ok(MODEL_HTML.includes(current), `model.html missing historical token ${current}`);
  }
  for (const stale of ["尚未替换线上发布权重", "线上推理仍使用当前发布权重", "新训练模型", "基线方案"]) {
    assert.equal(INDEX_HTML.includes(stale), false, stale);
    assert.equal(MODEL_HTML.includes(stale), false, stale);
  }

  for (const [name, text] of [
    ["index.html", INDEX_HTML],
    ["model.html", MODEL_HTML],
    ["style.css", STYLE_CSS],
    ["README.md", README],
    ["src/app.ts", APP_TS],
    ["dist/app.js", APP_SOURCE],
    ["src/model.ts", MODEL_TS],
    ["dist/model.js", MODEL_SOURCE],
  ]) {
    assert.equal(/video/i.test(text), false, `${name}: video residue`);
    assert.equal(text.includes("视频"), false, `${name}: 视频 residue`);
  }
  for (const forbiddenId of [
    'id="video-file"', 'id="video-dropzone"', 'id="try-video"', 'id="video-analyze"',
    'id="training"', 'id="training-chart"', 'id="experiments"', 'id="data-details"',
  ]) {
    assert.equal(INDEX_HTML.includes(forbiddenId), false, forbiddenId);
  }
  assert.doesNotMatch(INDEX_HTML, /<video\b|<canvas\b[^>]*id=/i);

  for (const [name, source] of [["src/app.ts", APP_TS], ["dist/app.js", APP_SOURCE]]) {
    assert.equal((source.match(/"X-Model-Id":\s*"yolo_two_stage"/g) || []).length, 1, name);
    assert.equal((source.match(/X-Model-Id/g) || []).length, 1, name);
    assert.doesNotMatch(source, /\/api\/video|video-logic|GogglesVideo/i, name);
    assert.doesNotMatch(source, /\bsetInterval\s*\(/, name);
    assert.doesNotMatch(source, /localStorage|indexedDB|sessionStorage/i, name);
    assert.doesNotMatch(source, /innerHTML|outerHTML|insertAdjacentHTML/i, name);
    assert.doesNotMatch(source, /data:image/i, name);
    for (const hardcoded of ["0.70", "0.60", "0.75", "0.50"]) {
      assert.equal(source.includes(hardcoded), false, `${name}: hard-coded threshold ${hardcoded}`);
    }
    assert.equal((source.match(/URL\.createObjectURL\(/g) || []).length >= 3, true, name);
    assert.equal((source.match(/URL\.revokeObjectURL\(/g) || []).length >= 4, true, name);
  }
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/models"/g) || []).length, 2);
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/queue"/g) || []).length, 1);
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/predict"/g) || []).length, 1);
  assert.equal(APP_TS.includes("data:image"), false);
  assert.equal(APP_SOURCE.includes("/api/video"), false);
  assert.equal(APP_SOURCE.includes("runtime-version"), false);
  assert.equal(APP_SOURCE.includes("runtime-training"), false);
  assert.equal(APP_SOURCE.includes("runtime-device"), false);
  assert.equal(APP_SOURCE.includes("runtime-status"), false);
  for (const [name, source] of [["src/model.ts", MODEL_TS], ["dist/model.js", MODEL_SOURCE]]) {
    assert.equal((source.match(/fetch\("\/api\/models"/g) || []).length, 1, name);
    assert.equal((source.match(/\/api\/models/g) || []).length, 1, name);
    assert.doesNotMatch(source, /\bsetInterval\s*\(/, name);
    assert.doesNotMatch(source, /localStorage|indexedDB|sessionStorage/i, name);
    assert.doesNotMatch(source, /innerHTML|outerHTML|insertAdjacentHTML/i, name);
    assert.doesNotMatch(source, /\/api\/video|video-logic|GogglesVideo/i, name);
    assert.doesNotMatch(source, /0\.60|0\.50|0\.75|0\.70/, name);
  }
  assert.equal(fs.existsSync(path.join(DIST, "favicon.svg")), true);
  assert.equal(fs.existsSync(path.join(DIST, "wenkai-ui.woff2")), true);
  assert.equal(fs.existsSync(path.join(DIST, "training-summary.json")), true);
  assert.equal(fs.existsSync(path.join(DIST, "model.html")), true);
  assert.equal(fs.existsSync(path.join(DIST, "model.js")), true);
  assert.match(MODEL_HTML, /<script\b[^>]*src="\/theme\.js"/);
  assert.match(MODEL_HTML, /<script\b[^>]*src="\/model-status\.js"[^>]*defer/);
  assert.match(MODEL_HTML, /<script\b[^>]*src="\/model\.js"[^>]*defer/);
  assert.match(MODEL_HTML, /<nav class="topnav" aria-label="页面导航">[\s\S]*?<a href="\/">[\s\S]*?图片识别[\s\S]*?<a href="\/model\.html" aria-current="page">[\s\S]*?模型说明/);
  assert.match(STYLE_CSS, /\.topnav a\[aria-current="page"\]\s*\{/);
  assert.equal(/@media\s*\(max-width:\s*760px\)\s*\{[\s\S]*?\.topnav\s*\{\s*display:\s*none/s.test(STYLE_CSS), false);

  assert.match(STYLE_CSS, /@media\s*\(max-width:\s*900px\)/);
  assert.match(STYLE_CSS, /html\[data-theme="dark"\]/);
  assert.match(STYLE_CSS, /prefers-reduced-motion/);
  assert.match(STYLE_CSS, /:focus-visible/);
  assert.match(STYLE_CSS, /\.overlay-box--face/);
  assert.match(STYLE_CSS, /\.overlay-box--eye/);
  for (const outcome of [".is-wearing", ".is-not-wearing", ".is-uncertain", ".is-error"]) {
    assert.ok(STYLE_CSS.includes(outcome), outcome);
  }
  for (const token of ["--overlay-face", "--overlay-eye", "--positive", "--negative", "--unable"]) {
    assert.ok(STYLE_CSS.includes(token), token);
  }
  assert.equal(/\.result-card\s*\{[^}]*grid-template-columns/s.test(STYLE_CSS), false);
  // Regression: implicit grid tracks must not grow to the image's intrinsic size,
  // otherwise the <img> is clipped while the SVG overlay stays stage-sized.
  const previewStageRule = STYLE_CSS.match(/\.preview-stage\s*\{[^}]*\}/);
  assert.ok(previewStageRule, "preview-stage rule present");
  assert.match(previewStageRule[0], /display:\s*grid;/);
  assert.match(previewStageRule[0], /grid-template-rows:\s*minmax\(0,\s*1fr\);/);
  assert.match(previewStageRule[0], /grid-template-columns:\s*minmax\(0,\s*1fr\);/);
  assert.match(previewStageRule[0], /place-items:\s*center;/);
  assert.match(STYLE_CSS, /\.preview-stage img\s*\{[^}]*object-fit:\s*contain;/);
  assert.match(INDEX_HTML, /<section id="workspace" class="workspace"/);
  assert.match(INDEX_HTML, /id="progress"|id="result-zone"[^>]*aria-live="polite"/);
  assert.equal((INDEX_HTML.match(/<script\b[^>]*src=/g) || []).length, 3);
  assert.match(README, /npm run check/);
  assert.match(README, /npm test/);
  assert.match(README, /model-page/);
  assert.match(README, /frontend_split_20261220/);
});

test("home focuses on image recognition and model page carries detailed current model copy", () => {
  const overviewMatch = INDEX_HTML.match(/<section id="overview"[\s\S]*?<\/section>/);
  assert.ok(overviewMatch, "overview section present");
  const overview = overviewMatch[0];
  assert.match(overview, /<h1 id="page-title">护目镜佩戴识别<\/h1>/);
  assert.match(overview, /<p class="lead">请使用清晰的单人正面照，确保双眼可见。<\/p>/);
  assert.equal(overview.includes("eyebrow"), false);
  assert.equal(overview.includes("dataset-summary"), false);
  assert.equal(overview.includes("privacy-note"), false);
  assert.equal(overview.includes("runtime-info"), false);
  assert.equal(overview.includes("机器学习实验"), false);

  // Privacy note is one short sentence near the upload input; runtime strip moves into model info.
  const inputMatch = INDEX_HTML.match(/<article class="card input-card"[\s\S]*?<\/article>/);
  assert.ok(inputMatch, "input card present");
  const input = inputMatch[0];
  assert.match(input, /<h2>[\s\S]*?上传照片[\s\S]*?<\/h2>/);
  assert.match(input, /<p class="privacy-note">[\s\S]*?<span id="processing-note">[\s\S]*?<\/span>，不自动保存，也不会自动加入训练。<\/span>[\s\S]*?<\/p>/);
  assert.equal(input.includes("privacy-note__sep"), false);
  assert.match(input, /<p class="empty-preview__title">拖入、粘贴或选择一张照片<\/p>/);
  assert.equal(input.includes("empty-preview__hint"), false);
  assert.equal(input.includes("支持点击选择"), false);
  assert.match(input, /id="formats" class="formats">JPG \/ PNG \/ BMP \/ WebP · 最大 8 MiB<\/p>/);

  // Home has no model explanation or archived release copy.
  assert.equal(INDEX_HTML.includes('id="support"'), false);
  assert.equal(INDEX_HTML.includes("模型与判定说明"), false);
  assert.equal(INDEX_HTML.includes("Course1000"), false);
  assert.equal(INDEX_HTML.includes("94.00%"), false);
  assert.equal(INDEX_HTML.includes("version-notes"), false);

  // The independent model page owns the current model summary and detailed explanation.
  assert.ok(MODEL_HTML.includes('<main id="model-content" class="container model-page">'));
  assert.match(MODEL_HTML, /<dl id="runtime-info" class="runtime-strip" aria-label="当前模型运行信息">/);
  assert.match(MODEL_HTML, /<dt>模型版本<\/dt>\s*<dd id="runtime-version">未知<\/dd>/);
  assert.match(MODEL_HTML, /<dt>数据集版本<\/dt>\s*<dd id="runtime-training">未提供<\/dd>/);
  assert.match(MODEL_HTML, /<dt>运行设备<\/dt>\s*<dd id="runtime-device">未提供<\/dd>/);
  assert.match(MODEL_HTML, /<dt>状态<\/dt>\s*<dd id="runtime-status">未知<\/dd>/);
  assert.match(MODEL_HTML, /<span class="model-name">现役 E06 seed123 · R13 规则<\/span>/);

  const summaryMatch = MODEL_HTML.match(/<div class="model-summary"[\s\S]*?<\/div>\s*<div class="step-content">/);
  assert.ok(summaryMatch, "model summary block present");
  const summary = summaryMatch[0];
  for (const required of [
    "护目镜二分类数据集 Course1000：1000 张",
    "训练 700 / 验证 150 / 测试 150",
    "佩戴 450 / 未佩戴 550",
    "端到端准确率（V2 验证集）",
    "94.00%（141/150）",
    "清洗版 V2 验证集；非独立测试集，现役模型未在 V2 上重训。",
    "人脸定位（人工审核框验证）",
    "43/45",
    "单独列示，不与端到端准确率混算",
  ]) {
    assert.ok(summary.includes(required), `model summary missing: ${required}`);
  }
  assert.match(MODEL_HTML, /<h3>第一阶段 · 人脸定位<\/h3>\s*<span class="step-detail">YOLOv8n-face · weights\/face\.onnx<\/span>/);
  assert.match(MODEL_HTML, /<h3>第二阶段 · 裁剪与佩戴分类<\/h3>\s*<span class="step-detail">YOLO11n-cls · weights\/goggles\.pt<\/span>/);
  assert.match(MODEL_HTML, /<h3>反向排除 · 普通眼镜复核<\/h3>\s*<span class="step-detail">反向后验排除 · weights\/reverse\.pt<\/span>/);
  for (const required of [
    ">佩戴护目镜<", ">未佩戴护目镜<", ">无法判断<",
    "0.60", "0.50", "0.75", "0.70", "224 × 224",
    "ordinary_eyewear_veto", "yolo_low_confidence", "multiple_faces", "no_reliable_face",
    "face_too_small", "low_quality", "eye_occluded", "non_real_person", "yolo_classified",
    "43/45 = 95.56%", "不是独立盲测", "定位后判定（派生子集口径）", "仅预标元数据", "PPT 案例诊断（非盲测）",
    "13/20（65.00%", "14/20（70.00%", "18/20（90.00%",
    "典型误判", "拍摄建议",
  ]) {
    assert.ok(MODEL_HTML.includes(required), `model page missing: ${required}`);
  }
  assert.match(STYLE_CSS, /\.model-summary\s*\{/);
  assert.match(STYLE_CSS, /\.workspace > \.card\s*\{/);
  assert.match(STYLE_CSS, /\.model-page\s*\{/);
  assert.match(STYLE_CSS, /\.detail-table\s*\{/);

  // Right column empty state is concise; steps and visual tools stay hidden until a real result exists.
  const resultMatch = INDEX_HTML.match(/<article id="result-card"[\s\S]*?<\/article>/);
  assert.ok(resultMatch, "result card present");
  const result = resultMatch[0];
  assert.match(result, /<span id="result-state" class="status-pill" data-tone="idle" role="status" hidden><\/span>/);
  assert.match(result, /<p id="result-title" class="result-title" tabindex="-1"><\/p>/);
  assert.match(result, /<p id="result-description" class="result-description">提交照片后，这里会显示识别结果。<\/p>/);
  assert.match(result, /<details id="steps" class="steps" aria-disabled="true" hidden>/);
  assert.match(result, /<p id="steps-hint" class="steps-hint" hidden><\/p>/);
  assert.equal(result.includes("等待识别"), false);
  assert.equal(result.includes("选择、拖入、粘贴或拍摄一张单人照片后"), false);
  assert.equal(result.includes("提交识别后可查看识别步骤"), false);
  assert.equal(result.includes("引用当前预览的原始图片"), false);
  assert.equal(INDEX_HTML.includes("empty-preview__hint"), false);

  // Model page visible copy must not present retired course300 / old figures; archive stays folded.
  const archiveIndex = MODEL_HTML.indexOf('<details id="version-notes"');
  const archiveEnd = MODEL_HTML.indexOf("</details>", archiveIndex);
  assert.ok(archiveIndex > 0 && archiveEnd > archiveIndex);
  const currentHtml = MODEL_HTML.slice(0, archiveIndex) + MODEL_HTML.slice(archiveEnd);
  const currentText = currentHtml.replace(/<svg[\s\S]*?<\/svg>/g, " ").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
  for (const stale of ["course300", "Course300", "300 张", "90.67%", "136/150", "117/150", "新训练模型", "机器学习实验"]) {
    assert.equal(currentText.includes(stale), false, `stale current copy: ${stale}`);
  }
  for (const once of ["护目镜二分类数据集 Course1000：1000 张", "训练 700 / 验证 150 / 测试 150", "94.00%（141/150）", "43/45（95.56%）"]) {
    assert.ok(currentText.includes(once), `missing current copy: ${once}`);
  }
  assert.equal(currentText.includes("基线"), false);
  assert.equal(MODEL_HTML.includes("沿相同"), false);
  assert.match(MODEL_HTML, /<details id="version-notes" class="archive-notes">\s*<summary>技术说明与历史版本（归档）<\/summary>/);
  assert.match(MODEL_HTML, /以下为早期版本的历史归档说明，不代表当前模型配置或现行指标/);
  const archiveHtml = MODEL_HTML.slice(archiveIndex, archiveEnd);
  for (const historicalToken of ["基线", "原改进版", "新训练版（debug_007，发布模型）", "低置信候选补检", "旋转对齐与补判", "主分类权重"]) {
    assert.ok(archiveHtml.includes(historicalToken), `historical token missing: ${historicalToken}`);
  }
  assert.equal(/<details id="version-notes"[^>]*\bopen\b/.test(MODEL_HTML), false);
  for (const [name, page] of [["index.html", INDEX_HTML], ["model.html", MODEL_HTML]]) {
    const ids = [...page.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
    assert.equal(new Set(ids).size, ids.length, `${name}: duplicate id present`);
    assert.equal(/<style\b/i.test(page), false, `${name}: inline style tag`);
    assert.equal(/<script\b(?![^>]*\bsrc=)[^>]*>/i.test(page), false, `${name}: inline script`);
    assert.equal(/\sstyle\s*=/i.test(page), false, `${name}: style attribute`);
    assert.equal(/data:/i.test(page), false, `${name}: data URI`);
    assert.equal(/(?:src|href|action)\s*=\s*["']https?:\/\//i.test(page), false, `${name}: external link`);
    assert.equal(page.replace('xmlns="http://www.w3.org/2000/svg"', "").includes("http://"), false, `${name}: http`);
    assert.equal(page.replace('xmlns="http://www.w3.org/2000/svg"', "").includes("https://"), false, `${name}: https`);
  }
});

test("default state, model metadata, theme hooks and no premature requests", async () => {
  const harness = createHarness();
  await harness.flush();
  assert.equal(harness.element("connection").textContent, "本机服务已连接");
  assert.equal(harness.element("result-model-version").textContent, "course1000-e06-seed123-demo");
  assert.equal(harness.element("result-model-status").textContent, "待加载");
  assert.equal(harness.element("processing-note").textContent, "图片仅在本机处理");
  assert.equal(harness.element("formats").textContent, "JPG / PNG / BMP / WebP · 最大 8 MiB");
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  for (const id of [
    "image-preview", "file-info", "visual-tools", "image-tools", "error",
    "probability-block", "probability-bars", "reason-line", "thresholds-line", "result-meta",
  ]) {
    assert.equal(harness.element(id).hidden, true, id);
  }
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.element("result-card").dataset.outcome, "empty");
  assert.equal(harness.element("result-card").classList.contains("is-empty"), true);
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("result-state").textContent, "");
  assert.equal(harness.element("result-state").hidden, true);
  assert.equal(harness.element("result-description").textContent, "提交照片后，这里会显示识别结果。");
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("predict-text").textContent, "开始识别");
  assert.equal(harness.element("cancel").hidden, true);
  assert.equal(harness.element("steps").hidden, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.equal(harness.element("steps-hint").hidden, true);
  assert.equal(harness.element("steps-hint").textContent, "");
  assert.equal(harness.element("toggle-face").disabled, true);
  assert.equal(harness.element("toggle-face").checked, false);
  assert.equal(harness.element("toggle-eye").disabled, true);
  assert.equal(harness.element("toggle-eye").checked, false);
  assert.equal(harness.element("download-boxed").disabled, true);
  assert.equal(harness.fetchCalls.length, 1);
  assert.equal(harness.fetchCalls[0].url, "/api/models");
  assert.equal(harness.fetchCalls[0].method, "GET");
  assert.equal(harness.unexpectedFetch, null);
  assert.equal(harness.createdUrls.length, 0);

  await harness.advance(60000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 1);

  const remote = createHarness({ metadata: { ...BASE_METADATA, server_preview: true } });
  await remote.flush();
  assert.equal(remote.element("connection").textContent, "服务器已连接");
  assert.equal(remote.element("processing-note").textContent, "点击“开始识别”后上传，仅在服务器内存中处理");

  const limited = createHarness({
    metadata: { ...BASE_METADATA, max_upload_bytes: 2 * 1024 * 1024 },
  });
  await limited.flush();
  assert.equal(limited.element("formats").textContent, "JPG / PNG / BMP / WebP · 最大 2 MiB");

  const unsafeHarness = createHarness({
    metadata: {
      ...BASE_METADATA,
      models: [{
        ...BASE_METADATA.models[0],
        version: "C:\\Users\\hao11\\weights\\goggles.pt",
        training_dataset: "/home/user/private/train.csv",
        device: "cuda:0/../secret",
        status: "loaded ",
      }],
    },
  });
  await unsafeHarness.flush();
  assert.equal(unsafeHarness.element("result-model-version").textContent, "未知");
  assert.equal(unsafeHarness.element("result-model-status").textContent, "未知");
  for (const id of ["result-model-version", "result-model-status"]) {
    const text = unsafeHarness.element(id).textContent;
    assert.ok(!text.includes("/") && !text.includes("\\") && !text.includes("Users"), `${id}: ${text}`);
  }
  assert.equal(unsafeHarness.element("theme-toggle").id, "theme-toggle");
  assert.equal(unsafeHarness.element("theme-mode-label").textContent, "");
});

test("unified inputs: album picker, camera input, drag-drop and paste share validation and state", async () => {
  const harness = createHarness();
  await harness.flush();

  await harness.selectImage({ name: "album.jpg", type: "image/jpeg", size: 1024 });
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("empty-preview").hidden, true);
  assert.equal(harness.element("image-preview").hidden, false);
  assert.equal(harness.element("file-info").hidden, false);
  assert.equal(harness.element("image-tools").hidden, false);
  assert.equal(harness.element("visual-tools").hidden, true);
  assert.equal(harness.element("filename").textContent, "album.jpg");
  assert.equal(harness.element("file-details").textContent, "640 × 480 px · 1.0 KiB");
  assert.equal(harness.element("preview").width, 640);
  assert.equal(harness.element("preview").height, 480);
  assert.equal(String(harness.element("preview").src).startsWith("blob:test-"), true);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 0);
  const firstPreview = harness.element("preview").src;

  // Even a synthetic file name containing directory separators is displayed as a basename only.
  await harness.selectFile({ name: "C:\\Users\\hao11\\Pictures\\portrait.jpg", type: "image/jpeg", size: 1024 });
  assert.equal(harness.element("filename").textContent, "portrait.jpg");
  assert.equal(harness.element("filename").textContent.includes("Users"), false);
  assert.equal(harness.element("filename").textContent.includes("\\"), false);
  await harness.selectImage({ name: "album.jpg", type: "image/jpeg", size: 1024 });

  await harness.dropFiles([{ name: "dropped.png", type: "image/png", size: 2048 }]);
  assert.equal(harness.element("filename").textContent, "dropped.png");
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.revokedUrls.includes(firstPreview), true);
  const secondPreview = harness.element("preview").src;
  assert.notEqual(secondPreview, firstPreview);

  await harness.selectCamera({ name: "camera.jpg", type: "image/jpeg", size: 3072 });
  assert.equal(harness.element("filename").textContent, "camera.jpg");
  assert.equal(harness.revokedUrls.includes(secondPreview), true);
  const thirdPreview = harness.element("preview").src;

  await harness.pasteFiles([{ name: "pasted.webp", type: "image/webp", size: 4096 }]);
  assert.equal(harness.element("filename").textContent, "pasted.webp");
  assert.equal(harness.revokedUrls.includes(thirdPreview), true);
  const fourthPreview = harness.element("preview").src;

  // Clipboard items path (e.g. copied image data) uses the same acceptFile state machine.
  await harness.pasteClipboard({
    files: [],
    items: [{
      kind: "file",
      type: "image/png",
      getAsFile() {
        return { name: "clipboard.png", type: "image/png", size: 512 };
      },
    }],
  });
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.equal(harness.revokedUrls.includes(fourthPreview), true);
  const fifthPreview = harness.element("preview").src;
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 0);

  // Multiple files are rejected with an explicit message and the existing image is preserved.
  await harness.selectFiles([
    { name: "one.jpg", type: "image/jpeg", size: 1024 },
    { name: "two.jpg", type: "image/jpeg", size: 1024 },
  ]);
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /仅支持单张图片/);
  assert.match(harness.element("error").textContent, /已保留原图/);
  assert.equal(harness.revokedUrls.includes(fifthPreview), false);

  await harness.selectCameraFiles([
    { name: "c1.jpg", type: "image/jpeg", size: 1024 },
    { name: "c2.jpg", type: "image/jpeg", size: 1024 },
  ]);
  assert.match(harness.element("error").textContent, /仅支持单张图片/);

  await harness.dropFiles([
    { name: "one.jpg", type: "image/jpeg", size: 1024 },
    { name: "two.png", type: "image/png", size: 1024 },
  ]);
  assert.match(harness.element("error").textContent, /仅支持单张图片/);
  assert.equal(harness.element("filename").textContent, "clipboard.png");

  await harness.pasteFiles([
    { name: "one.jpg", type: "image/jpeg", size: 1024 },
    { name: "two.png", type: "image/png", size: 1024 },
  ]);
  assert.match(harness.element("error").textContent, /仅支持单张图片/);
  assert.equal(harness.element("filename").textContent, "clipboard.png");

  // Invalid sources (non-image / empty clipboard / empty drop) preserve an existing image.
  await harness.selectFile({ name: "notes.txt", type: "text/plain", size: 12 });
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.match(harness.element("error").textContent, /仅支持完整的静态 JPG、PNG、BMP、WebP 图片/);
  assert.match(harness.element("error").textContent, /已保留原图/);

  await harness.selectCamera({ name: "clip.mp4", type: "video/mp4", size: 2048 });
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.match(harness.element("error").textContent, /仅支持完整的静态/);
  assert.match(harness.element("error").textContent, /已保留原图/);
  assert.equal(harness.fetchCalls.filter((call) => call.method === "POST").length, 0);

  await harness.dropFiles([{ name: "movie.mp4", type: "video/mp4", size: 2048 }]);
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.match(harness.element("error").textContent, /仅支持完整的静态/);
  assert.match(harness.element("error").textContent, /已保留原图/);

  await harness.pasteFiles([]);
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.match(harness.element("error").textContent, /剪贴板中没有可用的图片/);
  assert.match(harness.element("error").textContent, /已保留原图/);

  await harness.dropFiles([]);
  assert.equal(harness.element("filename").textContent, "clipboard.png");
  assert.match(harness.element("error").textContent, /未检测到图片文件/);
  assert.match(harness.element("error").textContent, /已保留原图/);

  const emptyHarness = createHarness();
  await emptyHarness.flush();
  await emptyHarness.selectFile({ name: "clip.mp4", type: "video/mp4", size: 2048 });
  assert.equal(emptyHarness.element("dropzone").dataset.mode, "empty");
  assert.equal(emptyHarness.element("empty-preview").hidden, false);
  assert.equal(emptyHarness.element("error").hidden, false);
  assert.match(emptyHarness.element("error").textContent, /仅支持完整的静态/);
  await emptyHarness.dropFiles([
    { name: "one.jpg", type: "image/jpeg", size: 1024 },
    { name: "two.jpg", type: "image/jpeg", size: 1024 },
  ]);
  assert.equal(emptyHarness.element("dropzone").dataset.mode, "empty");
  assert.match(emptyHarness.element("error").textContent, /仅支持单张图片/);
  assert.equal(emptyHarness.fetchCalls.filter((call) => call.method === "POST").length, 0);
});

test("invalid, empty, non-image, oversized and undecodable files are rejected with recoverable state", async () => {
  const harness = createHarness();
  await harness.flush();

  await harness.selectFile({ name: "empty.jpg", type: "image/jpeg", size: 0 });
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /仅支持完整的静态 JPG、PNG、BMP、WebP 图片/);
  assert.match(harness.element("error").textContent, /不能为空文件/);

  await harness.selectFile({ name: "notes.txt", type: "text/plain", size: 10 });
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.match(harness.element("error").textContent, /仅支持完整的静态/);

  await harness.selectFile({ name: "huge.png", type: "image/png", size: 8 * 1024 * 1024 + 1 });
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.match(harness.element("error").textContent, /图片超过上传上限（8 MiB）/);

  const limited = createHarness({
    metadata: { ...BASE_METADATA, max_upload_bytes: 1024 * 1024 },
  });
  await limited.flush();
  await limited.selectFile({ name: "over.jpg", type: "image/jpeg", size: 1024 * 1024 + 1 });
  assert.match(limited.element("error").textContent, /上传上限（1 MiB）/);
  assert.equal(limited.element("dropzone").dataset.mode, "empty");

  const recover = createHarness({
    decodeFailures: 1,
    fetchHandler(record, context) {
      if (record.url === "/api/models") {
        return context.jsonResponse(200, BASE_METADATA);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await recover.flush();
  await recover.selectFile({ name: "broken.webp", type: "image/webp", size: 4096 });
  assert.equal(recover.element("dropzone").dataset.mode, "empty");
  assert.equal(recover.element("empty-preview").hidden, false);
  assert.equal(recover.element("image-preview").hidden, true);
  assert.equal(recover.element("file-info").hidden, true);
  assert.equal(recover.element("error").hidden, false);
  assert.match(recover.element("error").textContent, /图片无法预览/);
  for (const item of recover.createdUrls) {
    assert.equal(recover.revokedUrls.includes(item.url), true, item.url);
  }
  await recover.selectImage({ name: "good.png", type: "image/png", size: 2048 });
  assert.equal(recover.element("dropzone").dataset.mode, "filled");
  assert.equal(recover.element("filename").textContent, "good.png");
  assert.equal(recover.element("error").hidden, true);
  assert.equal(recover.element("predict").disabled, false);

  const existing = createHarness();
  await existing.flush();
  await existing.selectImage();
  const previewURL = existing.element("preview").src;
  await existing.selectFile({ name: "huge.png", type: "image/png", size: 8 * 1024 * 1024 + 1 });
  assert.equal(existing.element("filename").textContent, "photo.jpg");
  assert.equal(existing.element("dropzone").dataset.mode, "filled");
  assert.equal(existing.element("error").hidden, false);
  assert.match(existing.element("error").textContent, /图片超过上传上限/);
  assert.match(existing.element("error").textContent, /已保留原图/);
  assert.equal(existing.revokedUrls.includes(previewURL), false);
  await existing.selectImage({ name: "fresh.png", type: "image/png", size: 1024 });
  assert.equal(existing.element("filename").textContent, "fresh.png");
  assert.equal(existing.element("error").hidden, true);
  assert.equal(existing.revokedUrls.includes(previewURL), true);
});

test("explicit submit, duplicate-click guard, cancel button and busy controls", async () => {
  let predictResolve = null;
  const harness = withPredictRoute((record) => {
    if (record.url === "/api/predict" && record.method === "POST") {
      return new Promise((resolve) => {
        predictResolve = resolve;
      });
    }
    if (record.url === "/api/queue") {
      return jsonResponse(200, { ahead: null });
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  await harness.selectImage();
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 0);
  assert.equal(harness.element("predict").disabled, false);

  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);
  const predictCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.equal(predictCall.headers["X-Model-Id"], "yolo_two_stage");
  assert.equal(predictCall.headers["Content-Type"], "image/jpeg");
  assert.match(predictCall.headers["X-Queue-Id"], /^[0-9a-f]{32}$/);
  assert.equal(predictCall.body.name, "photo.jpg");
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("predict").dataset.mode, "busy");
  assert.equal(harness.element("cancel").hidden, false);
  assert.equal(harness.element("cancel").disabled, false);
  assert.equal(harness.element("replace").disabled, true);
  assert.equal(harness.element("choose").disabled, true);
  assert.equal(harness.element("camera-choose").disabled, true);
  assert.equal(harness.element("camera-replace").disabled, true);
  assert.equal(harness.element("clear").disabled, false);
  assert.equal(harness.element("result-zone").dataset.state, "busy");
  assert.equal(harness.element("result-card").dataset.outcome, "busy");
  assert.equal(harness.element("result-title").textContent, "正在识别");
  assert.equal(harness.element("result-description").textContent, "首次识别需加载模型，请稍候。");
  assert.equal(harness.element("result-state").hidden, false);
  assert.equal(harness.element("steps").hidden, true);
  assert.equal(harness.element("steps").open, false);

  // Duplicate submit is blocked while busy.
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);

  harness.element("cancel").click();
  await harness.flush();
  assert.equal(predictCall.signal.aborted, true);
  assert.equal(harness.element("result-zone").dataset.state, "cancelled");
  assert.equal(harness.element("result-card").dataset.outcome, "cancelled");
  assert.equal(harness.element("result-state").textContent, "已取消");
  assert.equal(harness.element("result-title").textContent, "已取消识别");
  assert.match(harness.element("result-description").textContent, /照片已保留/);
  assert.equal(harness.element("cancel").hidden, true);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("replace").disabled, false);
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);

  // Resolving the cancelled request late must not render anything.
  predictResolve(jsonResponse(200, FULL_PREDICTION));
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "cancelled");
  assert.equal(harness.element("result-title").textContent, "已取消识别");
  assert.equal(harness.element("probability-block").hidden, true);
});

test("replace and clear reset result, boxes, patches and steps; all ObjectURLs are revoked", async () => {
  const harness = withPredictRoute((record) => {
    if (record.url === "/api/predict") {
      return jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  const previewURL = harness.element("preview").src;
  const patchURL = harness.element("eye-patch").src;
  assert.ok(previewURL.startsWith("blob:test-"));
  assert.ok(patchURL.startsWith("blob:test-"));
  assert.notEqual(previewURL, patchURL);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "false");
  assert.equal(harness.element("eye-patch").hidden, false);
  assert.equal(harness.element("overlay").children.length, 2);

  await harness.selectImage({ name: "second.png", type: "image/png", size: 2048 });
  assert.equal(harness.revokedUrls.includes(previewURL), true);
  assert.equal(harness.revokedUrls.includes(patchURL), true);
  assert.equal(harness.element("filename").textContent, "second.png");
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.element("result-card").dataset.outcome, "empty");
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("result-meta").hidden, true);
  assert.equal(harness.element("steps").hidden, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.equal(harness.element("steps-hint").hidden, true);
  assert.equal(harness.element("steps-hint").textContent, "");
  assert.equal(harness.element("visual-tools").hidden, true);
  assert.equal(harness.element("eye-patch").hidden, true);
  assert.equal(harness.element("eye-patch").src, "");
  assert.equal(harness.element("eye-patch-missing").hidden, false);
  assert.equal(harness.element("overlay").children.length, 0);
  assert.equal(harness.element("toggle-face").disabled, true);
  assert.equal(harness.element("toggle-eye").disabled, true);
  assert.equal(harness.element("download-boxed").disabled, true);
  assert.equal(harness.element("step-preview").src, "");
  assert.equal(harness.element("result-title").textContent, "");

  harness.element("predict").click();
  await harness.flush();
  const previewURL2 = harness.element("preview").src;
  const patchURL2 = harness.element("eye-patch").src;
  harness.element("clear").click();
  await harness.flush();
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  for (const id of [
    "image-preview", "file-info", "visual-tools", "image-tools",
    "probability-block", "reason-line", "thresholds-line", "result-meta", "error",
  ]) {
    assert.equal(harness.element(id).hidden, true, id);
  }
  assert.equal(harness.element("filename").textContent, "");
  assert.equal(harness.element("file-details").textContent, "");
  assert.equal(harness.element("preview").src, "");
  assert.equal(harness.element("step-preview").src, "");
  assert.equal(harness.element("eye-patch").src, "");
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("overlay").children.length, 0);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.ok(harness.revokedUrls.includes(previewURL2));
  assert.ok(harness.revokedUrls.includes(patchURL2));
  assert.equal(harness.element("result-state").textContent, "");
  assert.equal(harness.element("result-state").hidden, true);

  await harness.selectImage({ name: "third.jpg", type: "image/jpeg", size: 1024 });
  harness.element("predict").click();
  await harness.flush();
  const previewURL3 = harness.element("preview").src;
  const patchURL3 = harness.element("eye-patch").src;
  harness.dispatchWindowEvent("pagehide");
  await harness.flush();
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("file-info").hidden, true);
  assert.equal(harness.element("visual-tools").hidden, true);
  assert.equal(harness.element("image-tools").hidden, true);
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.element("preview").src, "");
  assert.equal(harness.element("filename").textContent, "");
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.ok(harness.revokedUrls.includes(previewURL3));
  assert.ok(harness.revokedUrls.includes(patchURL3));

  await harness.selectImage({ name: "fourth.jpg", type: "image/jpeg", size: 1024 });
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("filename").textContent, "fourth.jpg");
  assert.equal(harness.element("predict").disabled, false);
});

test("three outcome states use text, class, aria and palette; probabilities and thresholds are truthful", async () => {
  const loadedMetadata = {
    ...BASE_METADATA,
    models: [{ ...BASE_METADATA.models[0], status: "loaded" }],
  };
  const responses = [
    FULL_PREDICTION,
    minimalPrediction({
      label: "not_wearing_goggles",
      reason: "yolo_classified",
      probabilities: { wearing_goggles: 0.17, not_wearing_goggles: 0.83 },
      elapsed_ms: 94.5,
      device: "cuda:0",
    }),
    minimalPrediction({
      label: "unable_to_determine",
      reason: "no_reliable_face",
      probabilities: { wearing_goggles: 0.9234, not_wearing_goggles: 0.0766 },
      face_box: null,
      eye_region_box: null,
      eye_patch: null,
      thresholds: null,
    }),
    minimalPrediction({
      label: "not_wearing_goggles",
      reason: "ordinary_eyewear_veto",
      face_box: [10, 20, 300, 420],
      eye_region_box: [40, 120, 280, 280],
    }),
  ];
  let index = 0;
  let modelsCalls = 0;
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/models") {
      modelsCalls += 1;
      return context.jsonResponse(200, modelsCalls === 1 ? BASE_METADATA : loadedMetadata);
    }
    if (record.url === "/api/predict") {
      const response = responses[Math.min(index, responses.length - 1)];
      index += 1;
      return context.jsonResponse(200, response);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { metadata: BASE_METADATA, delegateModels: true });
  await harness.flush();
  await harness.selectImage();

  // Wearing with probabilities and thresholds.
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  assert.equal(harness.element("result-zone").dataset.label, "wearing_goggles");
  assert.equal(harness.element("result-card").dataset.outcome, "wearing");
  assert.equal(harness.element("result-card").classList.contains("is-wearing"), true);
  assert.equal(harness.element("result-card").classList.contains("is-not-wearing"), false);
  assert.equal(harness.element("result-state").dataset.tone, "ok");
  assert.equal(harness.element("result-state").textContent, "识别完成");
  assert.equal(harness.element("result-title").textContent, "佩戴护目镜");
  assert.match(harness.element("result-description").textContent, /护目镜佩戴判断/);
  assert.equal(harness.element("probability-block").hidden, false);
  assert.equal(harness.element("probability-summary").textContent, "佩戴概率 92%（未佩戴 8%）");
  assert.equal(harness.element("wearing-score").textContent, "92%");
  assert.equal(harness.element("not-wearing-score").textContent, "8%");
  assert.equal(harness.element("wearing-bar").getAttribute("aria-valuenow"), "92");
  assert.equal(harness.element("not-wearing-bar").getAttribute("aria-valuenow"), "8");
  assert.equal(harness.element("wearing-bar").classList.contains("is-selected"), true);
  assert.equal(harness.element("not-wearing-bar").classList.contains("is-selected"), false);
  assert.equal(harness.element("reason-line").hidden, false);
  assert.equal(harness.element("reason-code").textContent, "yolo_classified");
  assert.equal(harness.element("thresholds-line").hidden, false);
  assert.equal(
    harness.element("thresholds-line").textContent,
    "佩戴判定阈值 0.60 / 未佩戴 0.50 / 反向强佩戴保护 0.75",
  );
  assert.equal(harness.element("dimensions").textContent, "640 × 480 px");
  assert.equal(harness.element("timing").textContent, "321 ms");
  assert.equal(harness.element("device").textContent, "cpu");
  assert.equal(harness.element("result-meta").hidden, false);
  assert.equal(harness.element("result-model-version").textContent, "course1000-e06-seed123-demo");
  assert.equal(harness.element("result-model-status").textContent, "已加载");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 2);
  assert.equal(harness.element("predict-text").textContent, "再次识别");

  // Not wearing without thresholds: no threshold numbers displayed.
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "negative");
  assert.equal(harness.element("result-zone").dataset.label, "not_wearing_goggles");
  assert.equal(harness.element("result-card").dataset.outcome, "not-wearing");
  assert.equal(harness.element("result-card").classList.contains("is-not-wearing"), true);
  assert.equal(harness.element("result-state").dataset.tone, "warn");
  assert.equal(harness.element("result-title").textContent, "未佩戴护目镜");
  assert.equal(harness.element("probability-summary").textContent, "佩戴概率 17%（未佩戴 83%）");
  assert.equal(harness.element("wearing-bar").classList.contains("is-selected"), false);
  assert.equal(harness.element("not-wearing-bar").classList.contains("is-selected"), true);
  assert.equal(harness.element("timing").textContent, "94.5 ms");
  assert.equal(harness.element("device").textContent, "cuda:0");
  assert.equal(harness.element("thresholds-line").hidden, true);
  assert.equal(harness.element("thresholds-line").textContent, "");

  // Unable with rounded real probabilities but no boxes/thresholds.
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "uncertain");
  assert.equal(harness.element("result-card").dataset.outcome, "uncertain");
  assert.equal(harness.element("result-card").classList.contains("is-uncertain"), true);
  assert.equal(harness.element("result-state").dataset.tone, "idle");
  assert.equal(harness.element("result-state").textContent, "无法判断");
  assert.equal(harness.element("result-title").textContent, "无法判断");
  assert.equal(harness.element("probability-summary").textContent, "佩戴概率 92%（未佩戴 8%）");
  assert.equal(harness.element("wearing-score").textContent, "92%");
  assert.equal(harness.element("not-wearing-score").textContent, "8%");
  assert.equal(harness.element("reason-code").textContent, "no_reliable_face");
  assert.match(harness.element("result-description").textContent, /正面清晰、光线充足、避免遮挡/);
  assert.equal(harness.element("thresholds-line").hidden, true);
  assert.equal(harness.element("toggle-face").disabled, true);
  assert.equal(harness.element("toggle-eye").disabled, true);
  assert.equal(harness.element("overlay").children.length, 0);

  // ordinary_eyewear_veto may omit probabilities: never fabricate 0%/100%.
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "negative");
  assert.equal(harness.element("probability-block").hidden, false);
  assert.equal(harness.element("probability-summary").textContent, "本次未返回概率");
  assert.equal(harness.element("probability-bars").hidden, true);
  assert.equal(harness.element("wearing-score").textContent, "—");
  assert.equal(harness.element("not-wearing-score").textContent, "—");
  assert.equal(harness.element("wearing-bar").getAttribute("aria-valuenow"), "0");
  assert.equal(harness.element("not-wearing-score").textContent.includes("%"), false);
  assert.equal(harness.element("reason-code").textContent, "ordinary_eyewear_veto");
  assert.match(harness.element("result-description").textContent, /普通眼镜、太阳镜不算护目镜/);
  assert.equal(harness.element("thresholds-line").hidden, true);
  assert.equal(harness.element("toggle-face").disabled, false);
  assert.equal(harness.element("toggle-face").checked, true);
  assert.equal(harness.element("toggle-eye").disabled, false);
  assert.equal(harness.element("toggle-eye").checked, true);
  assert.equal(harness.element("overlay").children.length, 2);
});

test("reason hint table covers every code plus unknown fallback and keeps raw reason code", async () => {
  const cases = [
    ["yolo_classified", "wearing_goggles", "护目镜佩戴判断"],
    ["yolo_low_confidence", "unable_to_determine", "改善光线与拍摄角度"],
    ["ordinary_eyewear_veto", "not_wearing_goggles", "普通眼镜、太阳镜不算护目镜"],
    ["multiple_faces", "unable_to_determine", "请上传单人正面照"],
    ["no_reliable_face", "unable_to_determine", "正面清晰、光线充足、避免遮挡"],
    ["face_too_small", "unable_to_determine", "靠近拍摄"],
    ["face_too_small", "unable_to_determine", "更高分辨率"],
    ["low_quality", "unable_to_determine", "重拍清晰照片"],
    ["eye_occluded", "unable_to_determine", "避免"],
    ["eye_occluded", "unable_to_determine", "遮挡眼部"],
    ["non_real_person", "unable_to_determine", "请上传真人照片"],
    ["some_future_reason", "unable_to_determine", "原始原因代码"],
  ];
  let cursor = 0;
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      const item = cases[Math.min(cursor, cases.length - 1)];
      cursor += 1;
      return context.jsonResponse(200, minimalPrediction({ label: item[1], reason: item[0] }));
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  await harness.selectImage();
  const seen = new Map();
  for (const [code, label, phrase] of cases) {
    harness.element("predict").click();
    await harness.flush();
    assert.equal(harness.element("reason-code").textContent, code);
    assert.equal(harness.element("result-zone").dataset.label, label);
    const description = harness.element("result-description").textContent;
    assert.ok(description.includes(phrase), `${code}: ${description}`);
    seen.set(code, description);
    assert.match(harness.element("step-reason").textContent, new RegExp(`原因代码：${code}`));
  }
  assert.ok(seen.get("ordinary_eyewear_veto").includes("普通眼镜、太阳镜不算护目镜"));
  assert.ok(seen.get("multiple_faces").includes("请上传单人正面照"));
  assert.ok(seen.get("no_reliable_face").includes("正面清晰、光线充足、避免遮挡"));
  assert.ok(seen.get("face_too_small").includes("靠近拍摄"));
  assert.ok(seen.get("low_quality").includes("重拍清晰照片"));
  assert.ok(seen.get("eye_occluded").includes("避免"));
  assert.ok(seen.get("non_real_person").includes("请上传真人照片"));
  assert.equal(seen.get("some_future_reason").includes("原始原因代码"), true);
  assert.equal(cursor, cases.length);

  const noReason = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      const { reason, ...rest } = minimalPrediction();
      return context.jsonResponse(200, rest);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await noReason.flush();
  await noReason.selectImage();
  noReason.element("predict").click();
  await noReason.flush();
  assert.equal(noReason.element("reason-code").textContent, "未提供");
  assert.match(noReason.element("result-description").textContent, /原始原因代码/);
  assert.equal(noReason.element("step-final-reason").textContent, "reason：未提供");
});

test("real boxes: toggles, null disabling, legend and contain/letterbox coordinate mapping", async () => {
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { imageNaturalSize: { width: 640, height: 480 } });
  await harness.flush();

  // Portrait image in a wide stage -> pillarbox/letterbox offset on the left/right.
  harness.setRect("preview-stage", { left: 0, top: 0, width: 640, height: 360 });
  const portraitPrediction = {
    ...FULL_PREDICTION,
    image_size: { width: 480, height: 640 },
    face_box: [100, 100, 300, 400],
    eye_region_box: [150, 220, 350, 340],
  };
  const portrait = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, portraitPrediction);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { imageNaturalSize: { width: 480, height: 640 } });
  await portrait.flush();
  portrait.setRect("preview-stage", { left: 0, top: 0, width: 640, height: 360 });
  await portrait.selectImage();
  portrait.element("predict").click();
  await portrait.flush();
  assert.equal(portrait.element("toggle-face").disabled, false);
  assert.equal(portrait.element("toggle-face").checked, true);
  assert.equal(portrait.element("toggle-eye").disabled, false);
  assert.equal(portrait.element("toggle-eye").checked, true);
  assert.equal(portrait.element("overlay").getAttribute("viewBox"), "0 0 640 360");
  const portraitRects = portrait.element("overlay").children;
  assert.equal(portraitRects.length, 2);
  assert.equal(portraitRects[0].getAttribute("data-box"), "eye");
  assert.equal(portraitRects[1].getAttribute("data-box"), "face");
  assert.equal(portraitRects[0].getAttribute("class"), "overlay-box overlay-box--eye");
  assert.equal(portraitRects[1].getAttribute("class"), "overlay-box overlay-box--face");
  assert.equal(portraitRects[0].getAttribute("vector-effect"), "non-scaling-stroke");
  // display rect: width 270, height 360, left 185; scale 0.5625.
  const nearly = (actual, expected, label) => {
    assert.ok(Math.abs(parseFloat(actual) - expected) < 0.02, `${label}: ${actual} vs ${expected}`);
  };
  nearly(portraitRects[1].getAttribute("x"), 185 + 100 * 0.5625, "face x");
  nearly(portraitRects[1].getAttribute("y"), 100 * 0.5625, "face y");
  nearly(portraitRects[1].getAttribute("width"), 200 * 0.5625, "face w");
  nearly(portraitRects[1].getAttribute("height"), 300 * 0.5625, "face h");
  nearly(portraitRects[0].getAttribute("x"), 185 + 150 * 0.5625, "eye x");
  nearly(portraitRects[0].getAttribute("y"), 220 * 0.5625, "eye y");
  nearly(portraitRects[0].getAttribute("width"), 200 * 0.5625, "eye w");
  nearly(portraitRects[0].getAttribute("height"), 120 * 0.5625, "eye h");

  // Toggle independently; both off disables the boxed download and prompts to enable one.
  portrait.toggle("toggle-eye", false);
  assert.equal(portrait.element("overlay").children.length, 1);
  assert.equal(portrait.element("overlay").children[0].getAttribute("data-box"), "face");
  assert.equal(portrait.element("download-boxed").disabled, false);
  portrait.toggle("toggle-face", false);
  assert.equal(portrait.element("overlay").children.length, 0);
  assert.equal(portrait.element("overlay").getAttribute("viewBox"), "0 0 1 1");
  assert.equal(portrait.element("download-boxed").disabled, true);
  assert.match(portrait.element("download-note").textContent, /请先开启至少一个真实定位框/);
  portrait.toggle("toggle-eye", true);
  assert.equal(portrait.element("download-boxed").disabled, false);
  assert.equal(portrait.element("download-note").textContent, "按原图分辨率导出带框 PNG。");

  // Window resize recomputes the contain mapping.
  portrait.setRect("preview-stage", { left: 10, top: 20, width: 480, height: 640 });
  portrait.dispatchWindowEvent("resize");
  assert.equal(portrait.element("overlay").getAttribute("viewBox"), "0 0 480 640");
  nearly(portrait.element("overlay").children[0].getAttribute("x"), 150, "resized eye x");
  nearly(portrait.element("overlay").children[0].getAttribute("y"), 220, "resized eye y");

  // Landscape image in a tall stage -> top/bottom letterbox.
  const landscape = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { imageNaturalSize: { width: 640, height: 480 } });
  await landscape.flush();
  landscape.setRect("preview-stage", { left: 0, top: 0, width: 320, height: 480 });
  await landscape.selectImage();
  landscape.element("predict").click();
  await landscape.flush();
  assert.equal(landscape.element("overlay").getAttribute("viewBox"), "0 0 320 480");
  const landscapeRects = landscape.element("overlay").children;
  // display rect: width 320, height 240, top 120; scale 0.5.
  nearly(landscapeRects[1].getAttribute("x"), 40, "landscape face x");
  nearly(landscapeRects[1].getAttribute("y"), 150, "landscape face y");
  nearly(landscapeRects[1].getAttribute("width"), 160, "landscape face w");
  nearly(landscapeRects[1].getAttribute("height"), 170, "landscape face h");
  nearly(landscapeRects[0].getAttribute("x"), 60, "landscape eye x");
  nearly(landscapeRects[0].getAttribute("y"), 210, "landscape eye y");

  // Partial boxes: only face returned -> eye toggle disabled and clearly explained.
  const partial = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, {
        ...FULL_PREDICTION,
        eye_region_box: null,
        eye_patch: null,
      });
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await partial.flush();
  await partial.selectImage();
  partial.element("predict").click();
  await partial.flush();
  assert.equal(partial.element("toggle-face").disabled, false);
  assert.equal(partial.element("toggle-face").checked, true);
  assert.equal(partial.element("toggle-eye").disabled, true);
  assert.equal(partial.element("toggle-eye").checked, false);
  assert.equal(partial.element("overlay").children.length, 1);
  assert.equal(partial.element("overlay").children[0].getAttribute("data-box"), "face");
  assert.equal(
    partial.element("box-note").textContent,
    "本次结果未返回眼周区域，仅显示人脸框。",
  );
  assert.equal(partial.element("download-boxed").disabled, false);

  // No real boxes: toggles disabled, no overlay, download disabled and explained.
  const none = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, minimalPrediction({
        label: "unable_to_determine",
        reason: "no_reliable_face",
        face_box: null,
        eye_region_box: null,
        eye_patch: null,
      }));
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await none.flush();
  await none.selectImage();
  none.element("predict").click();
  await none.flush();
  assert.equal(none.element("toggle-face").disabled, true);
  assert.equal(none.element("toggle-eye").disabled, true);
  assert.equal(none.element("toggle-face").checked, false);
  assert.equal(none.element("toggle-eye").checked, false);
  assert.equal(none.element("overlay").children.length, 0);
  assert.equal(none.element("box-note").textContent, "本次结果未返回人脸框或眼周区域。");
  assert.equal(none.element("download-boxed").disabled, true);
  assert.equal(none.element("download-note").textContent, "本次结果未返回定位框，无法生成带框图片。");

  // Previous harness sanity: full portrait result was rendered.
  assert.equal(harness.element("toggle-face").disabled, true);
});

test("boxed PNG download: enable rules, native canvas draw, colors, safe filename and URL revocation", async () => {
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { imageNaturalSize: { width: 640, height: 480 } });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("download-boxed").disabled, false);
  assert.equal(harness.element("download-note").textContent, "按原图分辨率导出带框 PNG。");
  assert.equal(harness.anchorDownloads.length, 0);
  assert.equal(harness.canvasRecords.length, 0);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);

  harness.element("download-boxed").click();
  await harness.flush();
  assert.equal(harness.canvasRecords.length, 1);
  const first = harness.canvasRecords[0];
  assert.equal(first.width, 640);
  assert.equal(first.height, 480);
  assert.equal(first.mime, "image/png");
  const drawImage = first.calls.find((call) => call.type === "drawImage");
  assert.ok(drawImage);
  assert.equal(drawImage.args[0], harness.element("preview"));
  assert.deepEqual(drawImage.args.slice(1), [0, 0, 640, 480]);
  const lineWidths = first.calls.filter((call) => call.type === "lineWidth").map((call) => call.value);
  assert.deepEqual(lineWidths, [3, 3]);
  const strokeColors = first.calls.filter((call) => call.type === "strokeStyle").map((call) => call.value);
  assert.deepEqual(strokeColors, ["#be185d", "#0e7490"]);
  const fills = first.calls.filter((call) => call.type === "fillRect");
  assert.equal(fills.length, 1);
  assert.deepEqual(fills[0].args, [120, 180, 240, 120]);
  const strokes = first.calls.filter((call) => call.type === "strokeRect");
  assert.equal(strokes.length, 2);
  assert.deepEqual(strokes[0].args, [120, 180, 240, 120]);
  assert.deepEqual(strokes[1].args, [80, 60, 320, 340]);
  assert.equal(harness.anchorDownloads.length, 1);
  const download = harness.anchorDownloads[0];
  assert.match(download.download, /^goggles-result-\d+\.png$/);
  assert.equal(download.download.includes("photo"), false);
  assert.equal(download.href.startsWith("blob:test-"), true);
  assert.equal(harness.body.children.length, 0);
  const downloadBlob = harness.createdUrls.find((item) => item.url === download.href);
  assert.ok(downloadBlob);
  assert.equal(downloadBlob.blob.type, "image/png");
  assert.equal(harness.revokedUrls.includes(download.href), false);
  await harness.advance(1000);
  assert.ok(harness.revokedUrls.includes(download.href));
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);

  // Dark theme keeps page colors.
  harness.document.documentElement.dataset.theme = "dark";
  harness.element("download-boxed").click();
  await harness.flush();
  assert.equal(harness.canvasRecords.length, 2);
  const darkStrokeColors = harness.canvasRecords[1].calls
    .filter((call) => call.type === "strokeStyle").map((call) => call.value);
  assert.deepEqual(darkStrokeColors, ["#f472b6", "#38bdf8"]);
  harness.document.documentElement.dataset.theme = "light";

  // Eye toggled off -> only face drawn; both off -> disabled and nothing generated.
  harness.toggle("toggle-eye", false);
  harness.element("download-boxed").click();
  await harness.flush();
  assert.equal(harness.canvasRecords.length, 3);
  assert.equal(harness.canvasRecords[2].calls.filter((call) => call.type === "fillRect").length, 0);
  assert.equal(harness.canvasRecords[2].calls.filter((call) => call.type === "strokeRect").length, 1);
  const strokesOnly = harness.canvasRecords[2].calls.filter((call) => call.type === "strokeRect");
  assert.deepEqual(strokesOnly[0].args, [80, 60, 320, 340]);
  harness.toggle("toggle-face", false);
  assert.equal(harness.element("download-boxed").disabled, true);
  assert.equal(harness.element("download-note").textContent, "请先开启至少一个真实定位框。");
  harness.element("download-boxed").click();
  await harness.flush();
  assert.equal(harness.canvasRecords.length, 3);

  // New selection clears download affordance.
  await harness.selectImage({ name: "next.png", type: "image/png", size: 1024 });
  assert.equal(harness.element("download-boxed").disabled, true);
  assert.equal(harness.element("visual-tools").hidden, true);
  assert.equal(harness.element("download-note").textContent, "识别后可下载带框结果图。");
});

test("collapsible steps: closed by default, locked without result, 5 real steps, blob patch and reset", async () => {
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  assert.equal(harness.element("steps").hidden, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");

  let prevented = null;
  harness.element("steps-summary").dispatch("click", {
    preventDefault() {
      prevented = true;
    },
  });
  assert.equal(prevented, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").hidden, true);
  assert.equal(harness.element("steps-hint").hidden, true);
  assert.equal(harness.element("steps-hint").textContent, "");

  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("steps").hidden, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "false");
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps-hint").hidden, true);
  assert.equal(harness.element("steps-hint").textContent, "");
  assert.equal(harness.element("visual-tools").hidden, false);

  let resultPrevented = false;
  harness.element("steps-summary").dispatch("click", {
    preventDefault() {
      resultPrevented = true;
    },
  });
  assert.equal(resultPrevented, false);
  harness.element("steps").open = true;

  const previewURL = harness.element("preview").src;
  assert.equal(harness.element("step-preview").src, previewURL);
  assert.equal(harness.element("step-detect-summary").textContent, "已定位唯一人脸。");
  assert.equal(harness.element("step-face-box").textContent, "face_box：[80, 60, 400, 400]");
  assert.equal(harness.element("step-eye-box").textContent, "eye_region_box：[120, 180, 360, 300]");
  const patchImg = harness.element("eye-patch");
  assert.equal(patchImg.hidden, false);
  assert.ok(patchImg.src.startsWith("blob:test-"));
  assert.equal(patchImg.src.startsWith("data:"), false);
  assert.equal(harness.element("eye-patch-missing").hidden, true);
  assert.equal(harness.element("eye-patch-meta").textContent, "224 × 224 · PNG");
  const patchEntry = harness.createdUrls.find((item) => item.url === patchImg.src);
  assert.ok(patchEntry);
  assert.equal(patchEntry.blob.type, "image/png");
  const patchBytes = new Uint8Array(await patchEntry.blob.arrayBuffer());
  assert.deepEqual([...patchBytes], [...PATCH_BYTES]);
  assert.equal(harness.element("step-classify-summary").textContent, "模型返回两类概率。");
  assert.equal(harness.element("step-probabilities").textContent, "佩戴概率 92%（未佩戴 8%）");
  assert.match(harness.element("step-reason").textContent, /原因代码：yolo_classified/);
  assert.match(harness.element("step-reason").textContent, /护目镜佩戴判断/);
  assert.equal(
    harness.element("step-thresholds").textContent,
    "判定阈值：佩戴判定阈值 0.60 / 未佩戴 0.50 / 反向强佩戴保护 0.75",
  );
  assert.equal(harness.element("step-final-label").textContent, "佩戴护目镜");
  assert.equal(harness.element("step-final-reason").textContent, "reason：yolo_classified");
  assert.equal(harness.element("step-final-meta").textContent, "321 ms · cpu · 640 × 480 px");
  assert.match(harness.element("step-final-model").textContent, /course1000-e06-seed123-demo/);
  assert.match(harness.element("step-final-model").textContent, /待加载/);

  // New selection revokes patch blob and resets the details panel.
  const patchURL = patchImg.src;
  await harness.selectImage({ name: "other.png", type: "image/png", size: 1024 });
  assert.equal(harness.revokedUrls.includes(patchURL), true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.equal(harness.element("steps").hidden, true);
  assert.equal(harness.element("steps-hint").hidden, true);
  assert.equal(harness.element("steps-hint").textContent, "");
  assert.equal(harness.element("visual-tools").hidden, true);
  assert.equal(harness.element("eye-patch").hidden, true);
  assert.equal(harness.element("eye-patch").src, "");
  assert.equal(harness.element("eye-patch-missing").hidden, false);
  assert.equal(harness.element("step-preview").src, "");
  assert.equal(harness.element("step-face-box").textContent, "");
  assert.equal(harness.element("step-probabilities").textContent, "");

  // Null patch / null boxes never fabricate crops or coordinates.
  const nullCase = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(200, minimalPrediction({
        label: "unable_to_determine",
        reason: "no_reliable_face",
        probabilities: undefined,
        face_box: null,
        eye_region_box: null,
        eye_patch: null,
        thresholds: undefined,
      }));
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await nullCase.flush();
  await nullCase.selectImage();
  nullCase.element("predict").click();
  await nullCase.flush();
  assert.equal(nullCase.element("step-detect-summary").textContent, "未定位到唯一人脸（原因：no_reliable_face）。");
  assert.equal(nullCase.element("step-face-box").textContent, "face_box：null（未返回真实人脸框）");
  assert.equal(nullCase.element("step-eye-box").textContent, "eye_region_box：null（未返回真实眼周区域）");
  assert.equal(nullCase.element("eye-patch").hidden, true);
  assert.equal(nullCase.element("eye-patch").src, "");
  assert.equal(nullCase.element("eye-patch-missing").hidden, false);
  assert.equal(nullCase.element("eye-patch-missing").textContent, "本次未生成/未提供眼部裁片");
  assert.equal(nullCase.element("eye-patch-meta").textContent, "");
  assert.equal(nullCase.element("step-classify-summary").textContent, "本次未返回概率。");
  assert.equal(nullCase.element("step-probabilities").textContent, "本次未返回概率");
  assert.equal(nullCase.element("step-thresholds").textContent, "本次未返回阈值信息。");
  assert.equal(nullCase.element("step-final-label").textContent, "无法判断");
  assert.equal(nullCase.element("step-final-reason").textContent, "reason：no_reliable_face");
  // Only the preview blob URL exists; no fake patch blob was created.
  assert.equal(nullCase.createdUrls.length, 1);
  assert.equal(nullCase.createdUrls[0].url, nullCase.element("preview").src);
});

test("aborted and late old responses never overwrite a new image or a newer result", async () => {
  let resolveOld = null;
  let resolveSecond = null;
  let callCount = 0;
  const harness = withPredictRoute((record) => {
    if (record.url === "/api/predict") {
      callCount += 1;
      return new Promise((resolve) => {
        if (callCount === 1) {
          resolveOld = resolve;
        } else {
          resolveSecond = resolve;
        }
      });
    }
    if (record.url === "/api/queue") {
      return jsonResponse(200, { ahead: null });
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { ignoreAbortForPredict: true });
  await harness.flush();
  await harness.selectImage({ name: "old.jpg", type: "image/jpeg", size: 1024 });
  const oldPreview = harness.element("preview").src;
  harness.element("predict").click();
  await harness.flush();
  const oldCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.equal(callCount, 1);

  // Select a new image while the old request is pending: old signal aborted, new state clean.
  await harness.selectImage({ name: "new.png", type: "image/png", size: 2048 });
  assert.equal(oldCall.signal.aborted, true);
  assert.equal(harness.element("filename").textContent, "new.png");
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict-text").textContent, "开始识别");

  // The stale response arrives late and must be ignored completely.
  resolveOld(jsonResponse(200, { ...FULL_PREDICTION, label: "wearing_goggles" }));
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("result-meta").hidden, true);
  assert.equal(harness.element("toggle-face").disabled, true);
  assert.equal(harness.element("overlay").children.length, 0);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.equal(harness.element("filename").textContent, "new.png");
  assert.equal(harness.createdUrls.length, 2);
  assert.equal(harness.createdUrls[0].url, oldPreview);
  assert.equal(harness.revokedUrls.includes(oldPreview), true);
  assert.equal(harness.createdUrls[1].url, harness.element("preview").src);

  // New request for the new image, then an even older stale error must not alter it.
  harness.element("predict").click();
  await harness.flush();
  assert.equal(callCount, 2);
  const secondCall = harness.fetchCalls.filter((call) => call.url === "/api/predict")[1];
  assert.equal(secondCall.body.name, "new.png");
  resolveSecond(jsonResponse(200, minimalPrediction({
    label: "not_wearing_goggles",
    reason: "yolo_classified",
    probabilities: { wearing_goggles: 0.2, not_wearing_goggles: 0.8 },
  })));
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "negative");
  assert.equal(harness.element("result-title").textContent, "未佩戴护目镜");

  // Another selection, stale rejection with AbortError/TypeError must be ignored.
  let rejectThird = null;
  const third = withPredictRoute((record) => {
    if (record.url === "/api/predict") {
      return new Promise((resolve, reject) => {
        rejectThird = reject;
      });
    }
    if (record.url === "/api/queue") {
      return jsonResponse(200, { ahead: null });
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { ignoreAbortForPredict: true });
  await third.flush();
  await third.selectImage({ name: "a.jpg", type: "image/jpeg", size: 1024 });
  third.element("predict").click();
  await third.flush();
  await third.selectImage({ name: "b.jpg", type: "image/jpeg", size: 1024 });
  assert.equal(third.element("filename").textContent, "b.jpg");
  const abortError = new Error("aborted late");
  abortError.name = "AbortError";
  rejectThird(abortError);
  await third.flush();
  assert.equal(third.element("filename").textContent, "b.jpg");
  assert.equal(third.element("result-zone").dataset.state, "empty");
  assert.equal(third.element("result-title").textContent, "");
  assert.equal(third.element("error").hidden, true);
  assert.equal(third.element("predict").disabled, false);
});

test("queue polling shows ahead counts without hard-coded timeout and stops after completion or cancel", async () => {
  let predictResolve = null;
  const aheadValues = [2, 0];
  let modelsCalls = 0;
  const loaded = { ...BASE_METADATA, models: [{ ...BASE_METADATA.models[0], status: "loaded" }] };
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/models") {
      modelsCalls += 1;
      return context.jsonResponse(200, modelsCalls === 1 ? BASE_METADATA : loaded);
    }
    if (record.url === "/api/queue") {
      return context.jsonResponse(200, { ahead: aheadValues.length ? aheadValues.shift() : null });
    }
    if (record.url === "/api/predict") {
      return new Promise((resolve) => {
        predictResolve = resolve;
      });
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { delegateModels: true });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  const predictCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.ok(predictCall);
  assert.match(predictCall.headers["X-Queue-Id"], /^[0-9a-f]{32}$/);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);
  assert.equal(harness.element("result-title").textContent, "正在识别");

  await harness.advance(749);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);
  await harness.advance(1);
  const queueCalls = harness.fetchCalls.filter((call) => call.url === "/api/queue");
  assert.equal(queueCalls.length, 1);
  assert.equal(queueCalls[0].headers["X-Queue-Id"], predictCall.headers["X-Queue-Id"]);
  assert.equal(harness.element("result-state").textContent, "排队中");
  assert.equal(harness.element("result-title").textContent, "前方还有 2 个任务");
  const queueText = harness.element("result-description").textContent;
  assert.match(queueText, /轮到你时会自动开始/);
  assert.match(queueText, /可随时取消/);
  assert.doesNotMatch(queueText, /30\s*秒|最多等待/);
  assert.equal(harness.element("predict").disabled, true);
  assert.match(harness.element("predict-text").textContent, /前方 2 个任务/);
  assert.equal(harness.element("cancel").hidden, false);

  await harness.advance(750);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 2);
  assert.equal(harness.element("result-title").textContent, "正在识别");
  await harness.advance(10000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 2);

  predictResolve(jsonResponse(200, FULL_PREDICTION));
  await harness.flush();
  assert.equal(harness.element("result-title").textContent, "佩戴护目镜");
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict-text").textContent, "再次识别");
  assert.equal(harness.element("cancel").hidden, true);
  assert.equal(modelsCalls, 2);
  assert.equal(harness.element("result-model-status").textContent, "已加载");
  await harness.advance(30000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 2);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 2);
  assert.equal(harness.unexpectedFetch, null);

  const cancelHarness = withPredictRoute((record) => {
    if (record.url === "/api/queue") {
      return jsonResponse(200, { ahead: 3 });
    }
    if (record.url === "/api/predict") {
      return new Promise(() => {});
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await cancelHarness.flush();
  await cancelHarness.selectImage();
  cancelHarness.element("predict").click();
  await cancelHarness.flush();
  await cancelHarness.advance(750);
  const queuedCall = cancelHarness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.equal(queuedCall.signal.aborted, false);
  cancelHarness.element("cancel").click();
  await cancelHarness.flush();
  assert.equal(queuedCall.signal.aborted, true);
  assert.equal(cancelHarness.element("result-zone").dataset.state, "cancelled");
  assert.equal(cancelHarness.element("predict").disabled, false);
  await cancelHarness.advance(10000);
  assert.equal(cancelHarness.fetchCalls.filter((call) => call.url === "/api/queue").length, 1);
  assert.equal(cancelHarness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);
});

test("503/429/timeout/network/non-JSON/non-2xx errors clear stale results and allow retry without reselect", async () => {
  async function runLimited(status, errorText) {
    let predictCalls = 0;
    const harness = withPredictRoute((record, context) => {
      if (record.url === "/api/predict") {
        predictCalls += 1;
        if (predictCalls === 1) {
          return context.jsonResponse(status, errorText === null ? null : { error: errorText });
        }
        return context.jsonResponse(200, FULL_PREDICTION);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    });
    await harness.flush();
    await harness.selectImage();
    harness.element("predict").click();
    await harness.flush();
    return { harness, getPredictCalls: () => predictCalls };
  }

  for (const serverError of [
    "识别队列已满，请稍后重新识别。",
    "当前排队图片过多，请稍后重新识别。",
  ]) {
    const full = await runLimited(503, serverError);
    assert.equal(full.harness.element("result-zone").dataset.state, "error");
    assert.equal(full.harness.element("result-card").dataset.outcome, "error");
    assert.equal(full.harness.element("result-card").classList.contains("is-error"), true);
    assert.equal(full.harness.element("result-state").dataset.tone, "warn");
    assert.equal(full.harness.element("result-state").textContent, "请稍候");
    assert.equal(full.harness.element("result-title").textContent, "识别服务繁忙");
    assert.ok(full.harness.element("result-description").textContent.includes(serverError));
    assert.match(full.harness.element("result-description").textContent, /当前图片已保留/);
    assert.match(full.harness.element("result-description").textContent, /重新识别/);
    assert.equal(full.harness.element("predict").disabled, false);
    assert.equal(full.harness.element("predict-text").textContent, "重新识别");
    assert.equal(full.harness.element("probability-block").hidden, true);
    assert.equal(full.harness.element("result-meta").hidden, true);
    assert.equal(full.harness.element("steps").open, false);
    assert.equal(full.harness.element("steps").getAttribute("aria-disabled"), "true");
    assert.equal(full.harness.element("download-boxed").disabled, true);
    await full.harness.advance(5000);
    assert.equal(full.harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);

    full.harness.element("predict").click();
    await full.harness.flush();
    assert.equal(full.getPredictCalls(), 2);
    assert.equal(full.harness.element("result-title").textContent, "佩戴护目镜");
    assert.equal(full.harness.element("result-zone").dataset.state, "positive");
    assert.equal(full.harness.element("predict-text").textContent, "再次识别");
  }

  const timeout = await runLimited(503, "排队已超过 60 秒，请稍后重新识别。");
  assert.equal(timeout.harness.element("result-title").textContent, "排队超时");
  assert.match(timeout.harness.element("result-description").textContent, /排队已超过 60 秒，请稍后重新识别。/);
  assert.match(timeout.harness.element("result-description").textContent, /当前图片已保留/);
  assert.equal(timeout.harness.element("predict").disabled, false);
  assert.equal(timeout.harness.element("predict-text").textContent, "重新识别");

  const limited = await runLimited(429, "too many requests");
  assert.equal(limited.harness.element("result-title").textContent, "请求过于频繁");
  assert.equal(limited.harness.element("result-state").textContent, "请求过于频繁");
  assert.match(limited.harness.element("result-description").textContent, /同一网络请求较多/);
  assert.match(limited.harness.element("result-description").textContent, /当前图片已保留/);
  assert.equal(limited.harness.element("predict").disabled, false);
  assert.equal(limited.harness.element("predict-text").textContent, "重新识别");

  const plain503 = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      return context.jsonResponse(503, "Service temporarily unavailable");
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await plain503.flush();
  await plain503.selectImage();
  plain503.element("predict").click();
  await plain503.flush();
  assert.equal(plain503.element("result-title").textContent, "识别服务繁忙");
  assert.match(plain503.element("result-description").textContent, /Service temporarily unavailable/);
  assert.match(plain503.element("result-description").textContent, /当前图片已保留/);

  // Non-2xx JSON error text, plain error text, and stale result clearing.
  let non2xxCalls = 0;
  const non2xx = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      non2xxCalls += 1;
      if (non2xxCalls === 1) {
        return context.jsonResponse(200, FULL_PREDICTION);
      }
      if (non2xxCalls === 2) {
        return context.jsonResponse(500, { error: "服务处理请求失败。" });
      }
      if (non2xxCalls === 3) {
        return context.jsonResponse(413, "请选择不超过8MB的图片。");
      }
      return context.jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await non2xx.flush();
  await non2xx.selectImage();
  non2xx.element("predict").click();
  await non2xx.flush();
  assert.equal(non2xx.element("result-state").textContent, "识别完成");
  assert.equal(non2xx.element("probability-block").hidden, false);

  non2xx.element("predict").click();
  await non2xx.flush();
  assert.equal(non2xx.element("result-zone").dataset.state, "error");
  assert.equal(non2xx.element("result-state").dataset.tone, "danger");
  assert.equal(non2xx.element("result-state").textContent, "未完成");
  assert.equal(non2xx.element("result-title").textContent, "本次未完成识别");
  assert.match(non2xx.element("result-description").textContent, /服务处理请求失败。/);
  assert.match(non2xx.element("result-description").textContent, /当前图片已保留，可点击“重新识别”。/);
  assert.equal(non2xx.element("probability-block").hidden, true);
  assert.equal(non2xx.element("result-meta").hidden, true);
  assert.equal(non2xx.element("steps").getAttribute("aria-disabled"), "true");
  assert.equal(non2xx.element("overlay").children.length, 0);
  assert.equal(non2xx.element("download-boxed").disabled, true);

  non2xx.element("predict").click();
  await non2xx.flush();
  assert.match(non2xx.element("result-description").textContent, /请选择不超过8MB的图片。/);
  assert.equal(non2xx.element("predict-text").textContent, "重新识别");

  non2xx.element("predict").click();
  await non2xx.flush();
  assert.equal(non2xx.element("result-zone").dataset.state, "positive");
});

test("malformed JSON, malformed predictions and malformed explain metadata fail closed and recover", async () => {
  let calls = 0;
  const payloads = [
    "<html>not json</html>",
    { label: "unexpected_label", image_size: { width: 1, height: 1 }, elapsed_ms: 1, device: "cpu" },
    { ...FULL_PREDICTION, face_box: [500, 60, 400, 400] },
    { ...FULL_PREDICTION, face_box: [400, 60, 80, 400] },
    { ...FULL_PREDICTION, eye_region_box: [120, 180, 700, 300] },
    { ...FULL_PREDICTION, eye_patch: { mime: "image/jpeg", width: 224, height: 224, base64: PATCH_BASE64 } },
    { ...FULL_PREDICTION, eye_patch: { mime: "image/png", width: 224, height: 224, base64: "not-base64!" } },
    { ...FULL_PREDICTION, eye_patch: { mime: "image/png", width: 224, height: 224, base64: PATCH_BASE64 }, eye_region_box: null },
    { ...FULL_PREDICTION, thresholds: { wearing: 1.2, not_wearing: 0.5, reverse_wearing_protection: 0.75 } },
    { ...FULL_PREDICTION, thresholds: "bad" },
    FULL_PREDICTION,
  ];
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      const payload = payloads[Math.min(calls, payloads.length - 1)];
      calls += 1;
      return context.jsonResponse(200, payload);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  await harness.selectImage();

  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "error");
  assert.match(harness.element("result-description").textContent, /服务返回内容无法读取/);
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("download-boxed").disabled, true);

  for (let index = 1; index < payloads.length - 1; index += 1) {
    harness.element("predict").click();
    await harness.flush();
    assert.equal(harness.element("result-zone").dataset.state, "error", `payload ${index}`);
    assert.equal(harness.element("result-title").textContent, "本次未完成识别", `payload ${index}`);
    assert.match(harness.element("result-description").textContent, /识别结果格式无效/, `payload ${index}`);
    assert.equal(harness.element("probability-block").hidden, true, `payload ${index}`);
    assert.equal(harness.element("result-meta").hidden, true, `payload ${index}`);
    assert.equal(harness.element("overlay").children.length, 0, `payload ${index}`);
    assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true", `payload ${index}`);
    assert.equal(harness.element("download-boxed").disabled, true, `payload ${index}`);
    assert.equal(harness.element("predict").disabled, false, `payload ${index}`);
    assert.equal(harness.element("predict-text").textContent, "重新识别", `payload ${index}`);
  }
  assert.equal(calls, payloads.length - 1);
  harness.element("predict").click();
  await harness.flush();
  assert.equal(calls, payloads.length);
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  assert.equal(harness.element("result-title").textContent, "佩戴护目镜");
  assert.equal(harness.element("overlay").children.length, 2);
});

test("network disconnect shows clear recovery text, reconnect and retry work without reselect", async () => {
  let predictCalls = 0;
  let modelsCalls = 0;
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/models") {
      modelsCalls += 1;
      return context.jsonResponse(200, BASE_METADATA);
    }
    if (record.url === "/api/predict") {
      predictCalls += 1;
      if (predictCalls === 1) {
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      return context.jsonResponse(200, FULL_PREDICTION);
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  }, { delegateModels: true });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 1);
  assert.equal(harness.element("connection").textContent, "本机服务连接中断");
  assert.equal(harness.element("connection").className, "connection disconnected");
  assert.equal(harness.element("reconnect").hidden, false);
  assert.equal(harness.element("result-zone").dataset.state, "error");
  assert.equal(harness.element("result-card").dataset.outcome, "error");
  assert.equal(harness.element("result-title").textContent, "本次未完成识别");
  assert.match(harness.element("result-description").textContent, /无法连接识别服务或请求超时/);
  assert.match(harness.element("result-description").textContent, /重新连接/);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict-text").textContent, "重新识别");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("steps").open, false);

  harness.element("reconnect").click();
  await harness.flush();
  assert.equal(modelsCalls, 2);
  assert.equal(harness.element("connection").textContent, "本机服务已连接");
  assert.equal(harness.element("reconnect").hidden, true);
  assert.equal(harness.element("result-zone").dataset.state, "empty");
  assert.equal(harness.element("filename").textContent, "photo.jpg");

  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 2);
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  assert.equal(harness.element("result-title").textContent, "佩戴护目镜");
  assert.equal(harness.element("connection").textContent, "本机服务已连接");

  const bodyFailure = withPredictRoute((record) => {
    if (record.url === "/api/predict") {
      return {
        ok: true,
        status: 200,
        async text() {
          throw new TypeError("network interrupted while reading body");
        },
      };
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await bodyFailure.flush();
  await bodyFailure.selectImage();
  bodyFailure.element("predict").click();
  await bodyFailure.flush();
  assert.equal(bodyFailure.element("result-zone").dataset.state, "error");
  assert.equal(bodyFailure.element("connection").textContent, "本机服务连接中断");
  assert.match(bodyFailure.element("result-description").textContent, /无法连接识别服务或请求超时/);
  assert.match(bodyFailure.element("result-description").textContent, /重新连接/);
  assert.equal(bodyFailure.element("predict").disabled, false);
});

test("after an error the old result, boxes, patch and steps stay hidden and never leak", async () => {
  let calls = 0;
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      calls += 1;
      if (calls === 1) {
        return context.jsonResponse(200, FULL_PREDICTION);
      }
      return context.jsonResponse(200, { label: "invalid", image_size: { width: 1, height: 1 }, elapsed_ms: 1, device: "cpu" });
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  const firstPreview = harness.element("preview").src;
  const firstPatch = harness.element("eye-patch").src;
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  assert.equal(harness.element("overlay").children.length, 2);

  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "error");
  assert.equal(harness.element("result-title").textContent, "本次未完成识别");
  assert.equal(harness.element("probability-block").hidden, true);
  assert.equal(harness.element("result-meta").hidden, true);
  assert.equal(harness.element("thresholds-line").hidden, true);
  assert.equal(harness.element("reason-line").hidden, true);
  assert.equal(harness.element("steps").open, false);
  assert.equal(harness.element("steps").getAttribute("aria-disabled"), "true");
  assert.equal(harness.element("eye-patch").hidden, true);
  assert.equal(harness.element("eye-patch").src, "");
  assert.equal(harness.element("overlay").children.length, 0);
  assert.equal(harness.element("toggle-face").disabled, true);
  assert.equal(harness.element("download-boxed").disabled, true);
  assert.equal(harness.revokedUrls.includes(firstPatch), true);
  assert.equal(harness.revokedUrls.includes(firstPreview), false);
  assert.equal(harness.element("preview").src, firstPreview);
});

test("model status metadata is preserved and only approved API routes are requested", async () => {
  let predictCalls = 0;
  const harness = withPredictRoute((record, context) => {
    if (record.url === "/api/predict") {
      predictCalls += 1;
      return context.jsonResponse(200, minimalPrediction({
        label: "unable_to_determine",
        reason: "no_reliable_face",
      }));
    }
    throw new Error(`unexpected ${record.method} ${record.url}`);
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 1);
  assert.equal(harness.element("result-model-version").textContent, "course1000-e06-seed123-demo");
  assert.equal(harness.element("result-model-status").textContent, "待加载");
  assert.deepEqual(
    harness.fetchCalls.map((call) => `${call.method} ${call.url}`),
    ["GET /api/models", "POST /api/predict", "GET /api/models"],
  );
  assert.equal(harness.unexpectedFetch, null);
  assert.equal(harness.fetchCalls.some((call) => call.url.includes("/video")), false);
  assert.equal(harness.fetchCalls.some((call) => call.url.includes("multipart")), false);
  assert.equal(harness.fetchCalls.some((call) => call.headers["X-Model-Id"] && call.headers["X-Model-Id"] !== "yolo_two_stage"), false);
});
