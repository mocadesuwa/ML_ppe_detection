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
const STYLE_CSS = fs.readFileSync(path.join(DIST, "style.css"), "utf8");
const APP_TS = fs.readFileSync(path.join(SRC, "app.ts"), "utf8");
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

const PREDICTION = {
  label: "wearing_goggles",
  reason: "yolo_classified",
  probabilities: { wearing_goggles: 0.92, not_wearing_goggles: 0.08 },
  image_size: { width: 640, height: 480 },
  elapsed_ms: 321,
  device: "cpu",
};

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
  let now = 0;
  let nextTimerId = 1;
  const timers = new Map();
  const elements = new Map();
  const fetchCalls = [];
  const createdUrls = [];
  const revokedUrls = [];
  let blobSeq = 0;

  function fakeSetTimeout(fn, delay = 0, ...args) {
    const id = nextTimerId++;
    timers.set(id, { at: now + Math.max(0, Number(delay) || 0), fn, args });
    return id;
  }

  function fakeClearTimeout(id) {
    timers.delete(id);
  }

  async function flush() {
    for (let index = 0; index < 12; index += 1) {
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
    const listeners = new Map();
    const attributes = new Map();
    const classes = new Set();
    const styleValues = new Map();
    const element = {
      id,
      tagName,
      textContent: "",
      className: "",
      hidden: false,
      disabled: false,
      value: "",
      href: "",
      title: "",
      tabIndex: 0,
      src: "",
      width: 0,
      height: 0,
      children: [],
      options: [],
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
        for (const entry of entries) {
          if (entry.once) {
            element.removeEventListener(type, entry.handler);
          }
          entry.handler(event || { preventDefault() {}, target: element });
        }
      },
      append(...nodes) {
        for (const node of nodes) {
          element.children.push(node);
        }
      },
      replaceChildren(...nodes) {
        element.children = [];
        element.append(...nodes);
      },
      querySelectorAll() {
        return [];
      },
      querySelector() {
        return null;
      },
      contains() {
        return false;
      },
      focus() {},
      scrollIntoView() {},
      click() {
        element.dispatch("click", { preventDefault() {}, target: element });
      },
      getBoundingClientRect() {
        return { top: 0, bottom: 100, left: 0, right: 300, width: 300, height: 100 };
      },
      pause() {},
      load() {},
    };
    return element;
  }

  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, createElement(id, "DIV"));
      }
      return elements.get(id);
    },
    createElement(tag) {
      return createElement("", String(tag).toUpperCase());
    },
    addEventListener() {},
    querySelectorAll() {
      return [];
    },
    documentElement: createElement("", "HTML"),
  };

  let unexpectedFetch = null;
  function fetchMock(url, init = {}) {
    const record = {
      url: String(url),
      method: (init.method || "GET").toUpperCase(),
      headers: init.headers || {},
      body: init.body,
      signal: init.signal || null,
      keepalive: Boolean(init.keepalive),
    };
    fetchCalls.push(record);
    const signal = init.signal;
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
      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }
      let produced;
      try {
        if (url === "/api/models" && !options.fetchHandler) {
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
        if (signal) {
          signal.removeEventListener("abort", onAbort);
        }
        resolve(response);
      }, (error) => {
        if (settled) {
          return;
        }
        settled = true;
        if (signal) {
          signal.removeEventListener("abort", onAbort);
        }
        reject(error);
      });
    });
  }

  const windowListeners = new Map();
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
    removeEventListener() {},
  };

  const context = {
    console,
    document,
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
    Image: class FakeImage {
      constructor() {
        this.naturalWidth = 640;
        this.naturalHeight = 480;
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
      }
    },
    crypto: {
      getRandomValues(array) {
        for (let index = 0; index < array.length; index += 1) {
          array[index] = (index * 7 + 3) % 256;
        }
        return array;
      },
    },
    IntersectionObserver: class FakeIntersectionObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
    GogglesModelStatus: MODEL_STATUS,
  };

  vm.runInNewContext(APP_SOURCE, context, { filename: "web/dist/app.js" });

  return {
    context,
    document,
    fetchCalls,
    get unexpectedFetch() {
      return unexpectedFetch;
    },
    element(id) {
      return document.getElementById(id);
    },
    createdUrls,
    revokedUrls,
    flush,
    advance,
    pendingTimerCount() {
      return timers.size;
    },
    async selectFile(file) {
      const input = document.getElementById("file");
      input.dispatch("change", {
        target: {
          files: [file],
          value: "",
        },
      });
      await flush();
    },
    async selectImage(file = { name: "photo.jpg", type: "image/jpeg", size: 1024 }) {
      await this.selectFile(file);
    },
    async dropFiles(files) {
      document.getElementById("dropzone").dispatch("drop", {
        preventDefault() {},
        dataTransfer: { files },
      });
      await flush();
    },
    dispatchWindowEvent(type, event = {}) {
      for (const handler of windowListeners.get(type) || []) {
        handler(event);
      }
    },
  };
}

test("static audit: pure image single window with no retired media UI, scripts or routes", () => {
  assert.equal((INDEX_HTML.match(/<input\b[^>]*type="file"/g) || []).length, 1);
  assert.equal((INDEX_HTML.match(/<script\b[^>]*src=/g) || []).length, 4);
  for (const id of ["file", "choose", "workspace", "result-card"]) {
    assert.equal((INDEX_HTML.match(new RegExp(`\\bid="${id}"`, "g")) || []).length, 1, id);
  }
  for (const removed of [
    'id="try-image"', 'id="try-video"', 'id="video-dropzone"', 'id="video-empty-preview"',
    'id="video-choose"', 'id="video-file"', 'id="video-result-card"', 'id="video-filename"',
    'id="video-replace"', 'id="video-clear"', 'id="video-player"', 'id="video-preview"',
    'id="video-options"', 'id="video-tools"', 'id="video-result-panel"', 'id="result-image-panel"',
  ]) {
    assert.equal(INDEX_HTML.includes(removed), false, removed);
  }
  const inputTag = INDEX_HTML.match(/<input\b[^>]*type="file"[^>]*>/)[0];
  for (const token of [".jpg", ".jpeg", ".png", ".bmp", ".webp"]) {
    assert.ok(inputTag.includes(token), token);
  }
  assert.equal(/\.mp4|video\//i.test(inputTag), false, inputTag);
  const chooseTag = INDEX_HTML.match(/<button\b[^>]*id="choose"[^>]*>[\s\S]*?<\/button>/)[0];
  assert.match(chooseTag, /type="button"/);
  assert.match(chooseTag, /选择图片/);
  assert.match(INDEX_HTML, /<section id="workspace" class="workspace"/);
  assert.match(INDEX_HTML, /<p id="formats" class="formats">JPG \/ PNG \/ BMP \/ WebP · 最大 8 MiB<\/p>/);
  for (const id of [
    "empty-preview", "image-preview", "file-info", "image-tools", "error", "result-card",
    "result-zone", "result-state", "scores", "download",
  ]) {
    assert.match(INDEX_HTML, new RegExp(`id="${id}"`), id);
  }
  for (const id of ["image-preview", "file-info", "image-tools", "result-card", "view-result", "error"]) {
    const start = INDEX_HTML.indexOf(`id="${id}"`);
    const open = INDEX_HTML.lastIndexOf("<", start);
    const end = INDEX_HTML.indexOf(">", start);
    assert.match(INDEX_HTML.slice(open, end), /\bhidden\b/, id);
  }
  assert.match(INDEX_HTML, /<nav class="topnav"[\s\S]*?href="#workspace"[\s\S]*?href="#support"[\s\S]*?<\/nav>/);
  assert.equal((INDEX_HTML.match(/<select\b[^>]*\bid="([^"]+)"/g) || []).length, 2);
  assert.doesNotMatch(INDEX_HTML, /<input\b[^>]*type="radio"/i);
  assert.doesNotMatch(INDEX_HTML, /\bid="[^"]*model[^"]*"/i);
  assert.doesNotMatch(INDEX_HTML, /\/api\/models\/|\/api\/switch|\/api\/model\//);

  for (const [name, text] of [
    ["index.html", INDEX_HTML],
    ["style.css", STYLE_CSS],
    ["README.md", README],
  ]) {
    assert.equal(/video/i.test(text), false, `${name}: video residue`);
    assert.equal(text.includes("视频"), false, `${name}: 视频 residue`);
  }
  for (const [name, source] of [["src/app.ts", APP_TS], ["dist/app.js", APP_SOURCE]]) {
    assert.equal((source.match(/"X-Model-Id":\s*"yolo_two_stage"/g) || []).length, 1, name);
    assert.equal((source.match(/X-Model-Id/g) || []).length, 1, name);
    assert.doesNotMatch(source, /\/api\/video|GogglesVideoLogic|video-player|video-result|video-tools|video-options|video-analyze|video-cancel|video-dropzone|video-file|video-error|video-local-note|startVideoAnalysis|cancelVideoTask|pollVideoTask|video-logic/i, name);
    assert.doesNotMatch(source, /\bsetInterval\s*\(/, name);
    assert.doesNotMatch(source, /最多等待\s*30\s*秒/, name);
  }
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/models"/g) || []).length, 2);
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/queue"/g) || []).length, 1);
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/predict"/g) || []).length, 1);
  assert.equal(APP_SOURCE.includes("/api/video"), false);
  assert.equal(fs.existsSync(path.join(SRC, "video-logic.ts")), false);
  assert.equal(fs.existsSync(path.join(DIST, "video-logic.js")), false);
  assert.equal(fs.existsSync(path.join(WEB_ROOT, "test", "video-logic.test.js")), false);
  for (const id of ["runtime-version", "runtime-training", "runtime-device", "runtime-status"]) {
    assert.match(INDEX_HTML, new RegExp(`id="${id}"`), id);
  }
  const scriptSources = [...INDEX_HTML.matchAll(/<script\b[^>]*src="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(scriptSources, ["/theme.js", "/model-status.js", "/app.js", "/training.js"]);
});

test("default state is one empty image upload window with no preview, tools or result", async () => {
  const harness = createHarness();
  await harness.flush();
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  for (const id of ["image-preview", "file-info", "image-tools", "result-card", "error", "view-result"]) {
    assert.equal(harness.element(id).hidden, true, id);
  }
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("filename").textContent, "");
  assert.equal(harness.fetchCalls.length, 1);
  assert.equal(harness.fetchCalls[0].url, "/api/models");
  assert.equal(harness.unexpectedFetch, null);
});

test("loads runtime info from /api/models once, whitelists values and never leaks paths", async () => {
  const harness = createHarness();
  await harness.flush();
  assert.equal(harness.element("connection").textContent, "本机服务已连接");
  assert.equal(harness.element("runtime-version").textContent, "course1000-e06-seed123-demo");
  assert.equal(harness.element("runtime-training").textContent, "course1000_v1_20261219");
  assert.equal(harness.element("runtime-device").textContent, "CPU");
  assert.equal(harness.element("runtime-status").textContent, "待加载");
  assert.equal(harness.element("processing-note").textContent, "图片仅在本机处理");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 1);

  await harness.advance(60000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 1);

  const remote = createHarness({
    metadata: { ...BASE_METADATA, server_preview: true },
  });
  await remote.flush();
  assert.equal(remote.element("connection").textContent, "服务器已连接");
  assert.equal(remote.element("processing-note").textContent, "点击识别后上传，仅在服务器内存中处理");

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
  assert.equal(unsafeHarness.element("runtime-version").textContent, "未知");
  assert.equal(unsafeHarness.element("runtime-training").textContent, "未提供");
  assert.equal(unsafeHarness.element("runtime-device").textContent, "未提供");
  assert.equal(unsafeHarness.element("runtime-status").textContent, "未知");
  for (const id of ["runtime-version", "runtime-training", "runtime-device", "runtime-status"]) {
    const text = unsafeHarness.element(id).textContent;
    assert.ok(!text.includes("/") && !text.includes("\\") && !text.includes("Users"), `${id}: ${text}`);
  }
});

test("image selection shows preview and only explicit submission runs predict and renders result", async () => {
  let predictCalls = 0;
  const metadata = { ...BASE_METADATA, models: [{ ...BASE_METADATA.models[0], status: "loaded" }] };
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url === "/api/predict" && record.method === "POST") {
        predictCalls += 1;
        return jsonResponse(200, PREDICTION);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("empty-preview").hidden, true);
  assert.equal(harness.element("image-preview").hidden, false);
  assert.equal(harness.element("file-info").hidden, false);
  assert.equal(harness.element("image-tools").hidden, false);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.element("file-details").textContent, "640 × 480 px · 1.0 KiB");
  assert.equal(harness.element("preview").width, 640);
  assert.equal(harness.element("preview").height, 480);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict-text").textContent, "开始识别");
  assert.equal(predictCalls, 0);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 0);

  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 1);
  const predictCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.equal(predictCall.headers["X-Model-Id"], "yolo_two_stage");
  assert.match(predictCall.headers["X-Queue-Id"], /^[0-9a-f]{32}$/);
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  assert.equal(harness.element("result-state").textContent, "识别完成");
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
  assert.equal(harness.element("result-description").textContent, "已找到人脸，并完成护目镜佩戴分类。");
  assert.equal(harness.element("wearing-score").textContent, "92.0%");
  assert.equal(harness.element("not-wearing-score").textContent, "8.0%");
  assert.equal(harness.element("wearing-bar").getAttribute("aria-valuenow"), "92.0");
  assert.equal(harness.element("dimensions").textContent, "640 × 480 px");
  assert.equal(harness.element("timing").textContent, "本次耗时 0.32 秒 · cpu");
  assert.equal(harness.element("download").hidden, false);
  assert.ok(String(harness.element("download").href).startsWith("blob:test-"));
  assert.equal(harness.element("predict-text").textContent, "再次识别");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 2);
  assert.equal(harness.fetchCalls.some((call) => call.url.startsWith("/api/video")), false);
});

test("video and unsupported files are rejected via picker and drag-drop, including alongside images", async () => {
  const harness = createHarness();
  await harness.flush();

  await harness.selectFile({ name: "clip.mp4", type: "video/mp4", size: 1024 });
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /仅支持 JPG、PNG、BMP、WebP 静态图片，不支持视频/);
  assert.equal(harness.fetchCalls.filter((call) => call.method === "POST").length, 0);

  await harness.dropFiles([{ name: "clip.mp4", type: "video/mp4", size: 1024 }]);
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /不支持视频/);
  assert.equal(harness.fetchCalls.filter((call) => call.method === "POST").length, 0);

  await harness.selectFile({ name: "notes.txt", type: "text/plain", size: 10 });
  assert.match(harness.element("error").textContent, /请选择完整的静态 JPG、PNG、BMP 或 WebP 照片/);

  await harness.selectImage();
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("error").hidden, true);
  const beforeCalls = harness.fetchCalls.length;
  await harness.selectFile({ name: "movie.webm", type: "", size: 2048 });
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /不支持视频/);
  assert.match(harness.element("error").textContent, /已保留原图/);
  assert.equal(harness.fetchCalls.length, beforeCalls);

  await harness.dropFiles([
    { name: "one.jpg", type: "image/jpeg", size: 1024 },
    { name: "clip.mp4", type: "video/mp4", size: 1024 },
  ]);
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /每次请只放入一张单人照片/);
  assert.equal(harness.fetchCalls.filter((call) => call.method === "POST").length, 0);

  await harness.dropFiles([{ name: "dropped.png", type: "image/png", size: 2048 }]);
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("filename").textContent, "dropped.png");
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.fetchCalls.filter((call) => call.method === "POST").length, 0);
});

test("invalid, empty, oversized and corrupt images keep recoverable errors and preserve an existing photo", async () => {
  const harness = createHarness();
  await harness.flush();
  await harness.selectFile({ name: "empty.jpg", type: "image/jpeg", size: 0 });
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /请选择完整的静态 JPG、PNG、BMP 或 WebP 照片/);

  await harness.selectFile({ name: "huge.png", type: "image/png", size: 8 * 1024 * 1024 + 1 });
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.match(harness.element("error").textContent, /图片超过上传上限/);

  await harness.selectImage();
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("error").hidden, true);
  const previewURL = harness.createdUrls[0].url;
  await harness.selectFile({ name: "huge.png", type: "image/png", size: 8 * 1024 * 1024 + 1 });
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /图片超过上传上限/);
  assert.match(harness.element("error").textContent, /已保留原图/);
  assert.equal(harness.revokedUrls.includes(previewURL), false);

  const corrupt = createHarness({
    imageDecodeError: true,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, BASE_METADATA);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await corrupt.flush();
  await corrupt.selectImage({ name: "broken.webp", type: "image/webp", size: 4096 });
  assert.equal(corrupt.element("dropzone").dataset.mode, "empty");
  assert.equal(corrupt.element("empty-preview").hidden, false);
  assert.equal(corrupt.element("image-preview").hidden, true);
  assert.equal(corrupt.element("file-info").hidden, true);
  assert.equal(corrupt.element("result-card").hidden, true);
  assert.equal(corrupt.element("error").hidden, false);
  assert.match(corrupt.element("error").textContent, /图片无法预览/);
  for (const item of corrupt.createdUrls) {
    assert.ok(corrupt.revokedUrls.includes(item.url), item.url);
  }
  await corrupt.selectImage(); // corrupt harness still fails, but error clears before failing again
  assert.match(corrupt.element("error").textContent, /图片无法预览/);
});

test("clear and pagehide release preview/result URLs and reset the single window for reuse", async () => {
  const harness = createHarness({
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, BASE_METADATA);
      if (record.url === "/api/predict" && record.method === "POST") {
        return jsonResponse(200, PREDICTION);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  const previewURL = harness.createdUrls[0].url;
  const resultURL = harness.element("download").href;
  assert.ok(previewURL.startsWith("blob:test-"));
  assert.ok(resultURL.startsWith("blob:test-"));

  harness.element("clear").click();
  await harness.flush();
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("file-info").hidden, true);
  assert.equal(harness.element("image-tools").hidden, true);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.element("filename").textContent, "");
  assert.equal(harness.element("file-details").textContent, "");
  assert.equal(harness.element("preview").src, "");
  assert.equal(harness.element("download").hidden, true);
  assert.equal(harness.element("download").getAttribute("href"), null);
  assert.equal(harness.element("view-label").textContent, "查看结果");
  assert.ok(harness.revokedUrls.includes(previewURL));
  assert.ok(harness.revokedUrls.includes(resultURL));

  await harness.selectImage({ name: "second.png", type: "image/png", size: 2048 });
  harness.element("predict").click();
  await harness.flush();
  const previewURL2 = harness.element("preview").src;
  const resultURL2 = harness.element("download").href;
  assert.equal(harness.element("filename").textContent, "second.png");
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
  harness.dispatchWindowEvent("pagehide");
  await harness.flush();
  assert.equal(harness.element("dropzone").dataset.mode, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("file-info").hidden, true);
  assert.equal(harness.element("image-tools").hidden, true);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.element("preview").src, "");
  assert.equal(harness.element("filename").textContent, "");
  assert.equal(harness.element("file-details").textContent, "");
  assert.equal(harness.element("download").hidden, true);
  assert.equal(harness.element("download").getAttribute("href"), null);
  assert.equal(harness.element("predict").disabled, true);
  assert.ok(harness.revokedUrls.includes(previewURL2));
  assert.ok(harness.revokedUrls.includes(resultURL2));

  await harness.selectImage({ name: "third.jpg", type: "image/jpeg", size: 1024 });
  assert.equal(harness.element("dropzone").dataset.mode, "filled");
  assert.equal(harness.element("filename").textContent, "third.jpg");
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("result-card").hidden, true);
});

test("queue polling shows accurate copy without hard-coded seconds, only polls the queued request, and stops at execution/completion", async () => {
  let predictResolve;
  const queueAheads = [2, 0];
  const models = { ...BASE_METADATA, models: [{ ...BASE_METADATA.models[0], status: "loaded" }] };
  let modelsCallCount = 0;
  const harness = createHarness({
    fetchHandler(record) {
      if (record.url === "/api/models") {
        modelsCallCount += 1;
        return jsonResponse(200, modelsCallCount === 1 ? BASE_METADATA : models);
      }
      if (record.url === "/api/queue") {
        return jsonResponse(200, { ahead: queueAheads.length ? queueAheads.shift() : null });
      }
      if (record.url === "/api/predict") {
        return new Promise((resolve) => {
          predictResolve = resolve;
        });
      }
      throw new Error(`unexpected ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  assert.equal(harness.element("predict").disabled, false);

  harness.element("predict").click();
  await harness.flush();
  const predictCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.ok(predictCall);
  assert.equal(predictCall.headers["X-Model-Id"], "yolo_two_stage");
  assert.match(predictCall.headers["X-Queue-Id"], /^[0-9a-f]{32}$/);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);
  assert.equal(harness.element("result-title").textContent, "模型正在查看照片");

  await harness.advance(749);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);
  await harness.advance(1);
  const queueCalls = harness.fetchCalls.filter((call) => call.url === "/api/queue");
  assert.equal(queueCalls.length, 1);
  assert.equal(queueCalls[0].headers["X-Queue-Id"], predictCall.headers["X-Queue-Id"]);
  assert.equal(harness.element("result-state").textContent, "排队中");
  assert.equal(harness.element("result-title").textContent, "前方还有 2 个识别任务");
  const queueText = harness.element("result-description").textContent;
  assert.match(queueText, /轮到你时会自动识别/);
  assert.match(queueText, /可随时取消排队/);
  assert.match(queueText, /取消后会保留照片/);
  assert.doesNotMatch(queueText, /30\s*秒|最多等待/);
  assert.equal(harness.element("predict").disabled, false);
  assert.match(harness.element("predict-text").textContent, /前方 2 个任务/);
  assert.match(harness.element("predict-text").textContent, /取消排队/);

  await harness.advance(750);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 2);
  assert.equal(harness.element("result-title").textContent, "模型正在查看照片");
  await harness.advance(10000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 2);

  predictResolve(jsonResponse(200, PREDICTION));
  await harness.flush();
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict-text").textContent, "再次识别");
  assert.equal(modelsCallCount, 2);
  assert.equal(harness.element("runtime-status").textContent, "已加载");
  await harness.advance(30000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 2);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 2);
  assert.equal(harness.unexpectedFetch, null);
});

test("cancel while queued aborts the pending predict request and stops queue polling", async () => {
  let queueSeen = 0;
  const harness = createHarness({
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, BASE_METADATA);
      if (record.url === "/api/queue") {
        queueSeen += 1;
        return jsonResponse(200, { ahead: 3 });
      }
      if (record.url === "/api/predict") return new Promise(() => {});
      throw new Error(`unexpected ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  await harness.advance(750);
  assert.equal(queueSeen, 1);
  assert.equal(harness.element("predict").dataset.mode, "busy");
  assert.match(harness.element("predict-text").textContent, /取消排队/);

  const predictCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.equal(predictCall.signal.aborted, false);
  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCall.signal.aborted, true);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict").dataset.mode, "idle");
  assert.equal(harness.element("predict-text").textContent, "开始识别");
  assert.equal(harness.element("result-card").hidden, true);
  await harness.advance(10000);
  assert.equal(queueSeen, 1);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/predict").length, 1);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 1);
});

test("image 503/429 responses keep server errors, show recovery hints and allow retry", async () => {
  async function runLimited(status, errorText) {
    let predictCalls = 0;
    const harness = createHarness({
      fetchHandler(record) {
        if (record.url === "/api/models") return jsonResponse(200, BASE_METADATA);
        if (record.url === "/api/predict") {
          predictCalls += 1;
          if (predictCalls === 1) {
            return jsonResponse(status, errorText === null ? null : { error: errorText });
          }
          return jsonResponse(200, PREDICTION);
        }
        throw new Error(`unexpected ${record.url}`);
      },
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
    assert.equal(full.harness.element("result-title").textContent, "识别服务繁忙");
    assert.ok(full.harness.element("result-description").textContent.includes(serverError));
    assert.match(full.harness.element("result-description").textContent, /当前图片已保留/);
    assert.match(full.harness.element("result-description").textContent, /重新识别/);
    assert.equal(full.harness.element("predict").disabled, false);
    assert.equal(full.harness.element("predict-text").textContent, "重新识别");
    await full.harness.advance(5000);
    assert.equal(full.harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);

    full.harness.element("predict").click();
    await full.harness.flush();
    assert.equal(full.getPredictCalls(), 2);
    assert.equal(full.harness.element("result-title").textContent, "已佩戴护目镜");
  }

  const timeout = await runLimited(503, "排队已超过 60 秒，请稍后重新识别。");
  assert.equal(timeout.harness.element("result-title").textContent, "排队超时");
  assert.match(timeout.harness.element("result-description").textContent, /排队已超过 60 秒，请稍后重新识别。/);
  assert.match(timeout.harness.element("result-description").textContent, /当前图片已保留/);
  assert.equal(timeout.harness.element("predict").disabled, false);
  assert.equal(timeout.harness.element("predict-text").textContent, "重新识别");

  const limited = await runLimited(429, "too many requests");
  assert.equal(limited.harness.element("result-title").textContent, "请求过于频繁");
  assert.match(limited.harness.element("result-description").textContent, /同一网络请求较多/);
  assert.match(limited.harness.element("result-description").textContent, /当前图片已保留/);
  assert.equal(limited.harness.element("predict").disabled, false);
  assert.equal(limited.harness.element("predict-text").textContent, "重新识别");
});

test("image disconnect/timeout shows clear recovery text and allows retry", async () => {
  let predictCalls = 0;
  const harness = createHarness({
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, BASE_METADATA);
      if (record.url === "/api/predict") {
        predictCalls += 1;
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 1);
  assert.equal(harness.element("connection").textContent, "本机服务连接中断");
  assert.equal(harness.element("connection").className, "connection disconnected");
  assert.match(harness.element("result-description").textContent, /无法连接识别服务或请求超时/);
  assert.match(harness.element("result-description").textContent, /重新连接/);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("predict-text").textContent, "重新识别");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/queue").length, 0);
});

test("invalid predict response hides stale result sections and malformed payloads are recoverable", async () => {
  let calls = 0;
  const harness = createHarness({
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, BASE_METADATA);
      if (record.url === "/api/predict") {
        calls += 1;
        if (calls === 1) return jsonResponse(200, { label: "unexpected_label", image_size: { width: 1, height: 1 }, elapsed_ms: 1, device: "cpu" });
        return jsonResponse(200, PREDICTION);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "error");
  assert.equal(harness.element("result-title").textContent, "本次未完成识别");
  assert.match(harness.element("result-description").textContent, /识别结果格式无效/);
  assert.equal(harness.element("scores").hidden, true);
  assert.equal(harness.element("download").hidden, true);
  assert.equal(harness.element("predict").disabled, false);
  harness.element("predict").click();
  await harness.flush();
  assert.equal(harness.element("result-zone").dataset.state, "positive");
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
});
