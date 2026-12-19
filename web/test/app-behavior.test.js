"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const DIST = path.resolve(__dirname, "../dist");
const SRC = path.resolve(__dirname, "../src");
const APP_SOURCE = fs.readFileSync(path.join(DIST, "app.js"), "utf8");
const INDEX_HTML = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
const APP_TS = fs.readFileSync(path.join(SRC, "app.ts"), "utf8");
const VIDEO_LOGIC = require("../dist/video-logic.js");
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
  video: null,
};

const VIDEO_CAPABILITIES = {
  max_upload_bytes: 100 * 1024 * 1024,
  min_duration_ms: 5000,
  max_duration_ms: 60000,
  max_long_edge: 1920,
  max_short_edge: 1080,
  default_sample_fps: 5,
  supported_sample_fps: [2, 5],
  max_sample_fps: 10,
  default_method: "hysteresis",
  methods: ["hysteresis", "voting"],
  max_active_tasks: 1,
  max_queued_tasks: 2,
};

const PREDICTION = {
  label: "wearing_goggles",
  reason: "yolo_classified",
  probabilities: { wearing_goggles: 0.92, not_wearing_goggles: 0.08 },
  image_size: { width: 640, height: 480 },
  elapsed_ms: 321,
  device: "cpu",
};

const VIDEO_RESULT = {
  video: { duration_ms: 10000, duration_s: 10, fps: 25, width: 640, height: 360, sample_fps: 5 },
  sample_fps: 5,
  aggregation: { method: "hysteresis" },
  overall: { status: "wearing_throughout", reason: "wearing" },
  durations_ms: { wearing: 10000, not_wearing: 0, unable: 0 },
  durations_s: { wearing: 10, not_wearing: 0, unable: 0 },
  valid_coverage: 1,
  valid_wearing_rate: 1,
  segments: [{ start_ms: 0, end_ms: 10000, duration_ms: 10000, status: "wearing", reason: "wearing" }],
  frames: [{
    frame_index: 0,
    timestamp_ms: 0,
    timestamp_s: 0,
    width: 640,
    height: 360,
    face_box: [10, 10, 100, 100],
    label: "wearing_goggles",
    status: "wearing",
    reason: "wearing",
  }],
  resources: {
    processing_elapsed_ms: 1200,
    sampled_frames: 1,
    pipeline_device: "cpu",
    frame_device_counts: { cpu: 1 },
  },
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
      readyState: 0,
      currentTime: 0,
      duration: 10,
      videoWidth: 640,
      videoHeight: 360,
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
          if (tagName === "SELECT") {
            element.options.push(node);
          }
        }
      },
      replaceChildren(...nodes) {
        element.children = [];
        if (tagName === "SELECT") {
          element.options = [];
        }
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
      load() {
        if (tagName === "VIDEO") {
          fakeSetTimeout(() => element.dispatch(options.videoMetadataError ? "error" : "loadedmetadata", {}), 0);
        }
      },
    };
    return element;
  }

  const specialTags = {
    "video-sample-fps": "SELECT",
    "video-method": "SELECT",
    "curve-run": "SELECT",
    "curve-metric": "SELECT",
    "video-player": "VIDEO",
  };
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, createElement(id, specialTags[id] || "DIV"));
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
    GogglesVideoLogic: VIDEO_LOGIC,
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
    async selectVideo(file = { name: "clip.mp4", type: "video/mp4", size: 1024 }) {
      await this.selectFile(file);
      await advance(0);
      await flush();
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

test("static audit: single fixed inference model with no model switching UI or S2/multi-model residue", () => {
  const selectIds = [...INDEX_HTML.matchAll(/<select\b[^>]*\bid="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(selectIds.sort(), ["curve-metric", "curve-run", "video-method", "video-sample-fps"].sort());
  assert.doesNotMatch(INDEX_HTML, /<input\b[^>]*type="radio"/i);
  assert.doesNotMatch(INDEX_HTML, /\bid="[^"]*model[^"]*"/i);
  assert.doesNotMatch(INDEX_HTML, /\/api\/models\/|\/api\/switch|\/api\/model\//);
  for (const [name, source] of [["index.html", INDEX_HTML], ["src/app.ts", APP_TS], ["dist/app.js", APP_SOURCE]]) {
    assert.doesNotMatch(source, /S2\b|ensemble|多模型|模型切换|切换模型|选择模型|模型选择|multi-model/i, name);
  }
  assert.equal((APP_TS.match(/"X-Model-Id":\s*"yolo_two_stage"/g) || []).length, 1);
  assert.equal((APP_TS.match(/X-Model-Id/g) || []).length, 1);
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/models"/g) || []).length, 2);
  assert.equal((APP_SOURCE.match(/fetch\("\/api\/queue"/g) || []).length, 1);
  assert.doesNotMatch(APP_TS, /\bsetInterval\s*\(/);
  assert.doesNotMatch(APP_SOURCE, /\bsetInterval\s*\(/);
  assert.doesNotMatch(APP_TS, /最多等待\s*30\s*秒/);
  assert.doesNotMatch(APP_SOURCE, /最多等待\s*30\s*秒/);
  for (const id of ["runtime-version", "runtime-training", "runtime-device", "runtime-status"]) {
    assert.match(INDEX_HTML, new RegExp(`id="${id}"`), id);
  }
});

test("loads runtime info from /api/models once, whitelists values and never leaks paths", async () => {
  const harness = createHarness();
  await harness.flush();
  assert.equal(harness.element("connection").textContent, "本机服务已连接");
  assert.equal(harness.element("runtime-version").textContent, "course1000-e06-seed123-demo");
  assert.equal(harness.element("runtime-training").textContent, "course1000_v1_20261219");
  assert.equal(harness.element("runtime-device").textContent, "CPU");
  assert.equal(harness.element("runtime-status").textContent, "待加载");
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 1);

  await harness.advance(60000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/models").length, 1);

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

test("queue polling shows accurate copy without hard-coded seconds, only polls the queued request, and stops at execution/completion", async () => {
  let predictResolve;
  const queueAheads = [2, 0];
  const models = { ...BASE_METADATA, models: [{ ...BASE_METADATA.models[0], status: "loaded" }] };
  let modelsCallCount = 0;
  const harness = createHarness({
    fetchHandler(record) {
      if (record.url === "/api/models") {
        modelsCallCount += 1;
        return jsonResponse(200, modelsCallCount === 1
          ? BASE_METADATA
          : models);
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
      if (record.url === "/api/models") {
        return jsonResponse(200, BASE_METADATA);
      }
      if (record.url === "/api/queue") {
        queueSeen += 1;
        return jsonResponse(200, { ahead: 3 });
      }
      if (record.url === "/api/predict") {
        return new Promise(() => {});
      }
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
        if (record.url === "/api/models") {
          return jsonResponse(200, BASE_METADATA);
        }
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
      if (record.url === "/api/models") {
        return jsonResponse(200, BASE_METADATA);
      }
      if (record.url === "/api/predict") {
        predictCalls += 1;
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      throw new Error(`unexpected ${record.url}`);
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

test("video 503 keeps server error with retention hint and re-enables retry", async () => {
  const metadata = { ...BASE_METADATA, video: VIDEO_CAPABILITIES };
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") {
        return jsonResponse(200, metadata);
      }
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        return jsonResponse(503, { error: "视频分析队列已满，请稍后再试。" });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectVideo();
  assert.equal(harness.element("video-analyze").disabled, false);
  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(harness.element("video-result-zone").dataset.state, "error");
  assert.equal(
    harness.element("video-result-title").textContent,
    "视频分析服务繁忙",
    harness.element("video-result-description").textContent,
  );
  const description = harness.element("video-result-description").textContent;
  assert.match(description, /视频分析队列已满，请稍后再试。/);
  assert.match(description, /当前视频已保留/);
  assert.match(description, /再次分析/);
  assert.equal(harness.element("video-analyze").disabled, false);
  assert.equal(harness.element("video-analyze-text").textContent, "再次分析");
  await harness.advance(10000);
  assert.equal(harness.fetchCalls.filter((call) => call.url.startsWith("/api/video/")).length, 0);
});

test("video polling uses 650ms only for the active task and stops on completion and cancel", async () => {
  const metadata = { ...BASE_METADATA, video: VIDEO_CAPABILITIES };
  let pollIndex = 0;
  const pollResponses = [
    { task_id: "task-1", status: "queued", queue_position: 1 },
    {
      task_id: "task-1",
      status: "processing",
      progress: {
        stage: "analyzing",
        percent: 50,
        sampled_frames: 5,
        timestamp_ms: 1000,
        duration_ms: 10000,
      },
      video: { duration_ms: 10000 },
    },
    { task_id: "task-1", status: "succeeded", result: VIDEO_RESULT },
  ];
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") {
        return jsonResponse(200, metadata);
      }
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        return jsonResponse(202, pollResponses[0]);
      }
      if (record.url === "/api/video/task-1" && record.method === "GET") {
        const snapshot = pollResponses[pollIndex];
        pollIndex += 1;
        return jsonResponse(200, snapshot);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectVideo();
  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/video/task-1").length, 0);
  assert.equal(
    harness.element("video-result-title").textContent,
    "视频任务排队中",
    harness.element("video-result-description").textContent,
  );

  await harness.advance(649);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/video/task-1").length, 0);
  await harness.advance(1);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/video/task-1").length, 1);
  assert.equal(harness.element("video-result-title").textContent, "视频任务排队中");
  await harness.advance(650);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/video/task-1").length, 2);
  assert.equal(harness.element("video-result-title").textContent, "正在分析视频");
  assert.match(harness.element("video-result-description").textContent, /逐帧分析/);
  await harness.advance(650);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/video/task-1").length, 3);
  assert.equal(harness.element("video-result-title").textContent, "全程佩戴");
  assert.equal(harness.element("video-analyze").disabled, false);
  assert.equal(harness.element("video-analyze-text").textContent, "再次分析");
  await harness.advance(10000);
  assert.equal(harness.fetchCalls.filter((call) => call.url === "/api/video/task-1").length, 3);

  let cancelPollIndex = 0;
  const cancelHarness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") {
        return jsonResponse(200, metadata);
      }
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        return jsonResponse(202, { task_id: "task-2", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-2" && record.method === "GET") {
        cancelPollIndex += 1;
        return jsonResponse(200, { task_id: "task-2", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-2" && record.method === "DELETE") {
        return jsonResponse(200, { task_id: "task-2", status: "cancelled" });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await cancelHarness.flush();
  await cancelHarness.selectVideo();
  cancelHarness.element("video-analyze").click();
  await cancelHarness.flush();
  await cancelHarness.advance(650);
  assert.equal(cancelPollIndex, 1);
  assert.equal(cancelHarness.element("video-cancel").hidden, false);
  cancelHarness.element("video-cancel").click();
  await cancelHarness.flush();
  assert.equal(cancelHarness.element("video-result-state").textContent, "已取消");
  assert.equal(cancelHarness.element("video-result-title").textContent, "已取消视频分析");
  assert.equal(cancelHarness.element("video-analyze").disabled, false);
  await cancelHarness.advance(10000);
  assert.equal(cancelPollIndex, 1);
  assert.equal(cancelHarness.fetchCalls.filter((call) => call.method === "DELETE").length, 1);
});

test("video polling disconnects after three consecutive failures with clear connection status", async () => {
  const metadata = { ...BASE_METADATA, video: VIDEO_CAPABILITIES };
  let polls = 0;
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") {
        return jsonResponse(200, metadata);
      }
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        return jsonResponse(202, { task_id: "task-3", status: "processing", progress: { stage: "analyzing", percent: 0, sampled_frames: 0, timestamp_ms: 0, duration_ms: 10000 } });
      }
      if (record.url === "/api/video/task-3" && record.method === "GET") {
        polls += 1;
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectVideo();
  harness.element("video-analyze").click();
  await harness.flush();
  await harness.advance(650);
  assert.equal(polls, 1);
  await harness.advance(650);
  assert.equal(polls, 2);
  await harness.advance(650);
  assert.equal(polls, 3);
  assert.equal(harness.element("video-result-zone").dataset.state, "error");
  assert.equal(harness.element("video-result-title").textContent, "视频分析未完成");
  assert.match(harness.element("video-result-description").textContent, /无法连接本机识别服务/);
  assert.equal(harness.element("connection").textContent, "本机服务连接中断");
  assert.equal(harness.element("video-analyze").disabled, false);
  await harness.advance(10000);
  assert.equal(polls, 3);
});

function videoMetadata() {
  return { ...BASE_METADATA, video: VIDEO_CAPABILITIES };
}

test("static audit: one unified window accepts both images and videos and routes by type", () => {
  assert.equal((INDEX_HTML.match(/<input\b[^>]*type="file"/g) || []).length, 1);
  for (const id of ["file", "choose", "workspace", "result-card"]) {
    assert.equal((INDEX_HTML.match(new RegExp(`\\bid="${id}"`, "g")) || []).length, 1, id);
  }
  for (const removed of [
    'id="try-image"', 'id="try-video"', 'id="video-dropzone"', 'id="video-empty-preview"',
    'id="video-choose"', 'id="video-file"', 'id="video-result-card"', 'id="video-filename"',
    'id="video-replace"', 'id="video-clear"',
  ]) {
    assert.equal(INDEX_HTML.includes(removed), false, removed);
  }
  const inputTag = INDEX_HTML.match(/<input\b[^>]*type="file"[^>]*>/)[0];
  for (const token of [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mp4", "video/mp4", "image/jpeg"]) {
    assert.ok(inputTag.includes(token), token);
  }
  const chooseTag = INDEX_HTML.match(/<button\b[^>]*id="choose"[^>]*>[\s\S]*?<\/button>/)[0];
  assert.match(chooseTag, /type="button"/);
  assert.match(chooseTag, /选择图片或短视频/);
  assert.match(INDEX_HTML, /<section id="workspace" class="workspace"/);
  for (const id of [
    "empty-preview", "image-preview", "video-preview", "file-info", "image-tools", "video-options",
    "video-local-note", "video-error", "video-tools", "result-image-panel", "result-video-panel",
    "result-state", "video-result-state", "result-heading-title", "result-heading-icon",
  ]) {
    assert.match(INDEX_HTML, new RegExp(`id="${id}"`), id);
  }
  for (const id of [
    "image-preview", "video-preview", "file-info", "image-tools", "video-options",
    "video-local-note", "video-tools", "result-image-panel", "result-video-panel", "video-cancel",
  ]) {
    const start = INDEX_HTML.indexOf(`id="${id}"`);
    const open = INDEX_HTML.lastIndexOf("<", start);
    const end = INDEX_HTML.indexOf(">", start);
    assert.match(INDEX_HTML.slice(open, end), /\bhidden\b/, id);
  }
  assert.match(INDEX_HTML, /<span id="video-result-state" class="status-pill" hidden>/);
  assert.match(INDEX_HTML, /<nav class="topnav"[\s\S]*?href="#workspace"[\s\S]*?href="#support"[\s\S]*?<\/nav>/);
  assert.doesNotMatch(INDEX_HTML, /href="#try-(?:image|video)"/);
  for (const [name, source] of [["src/app.ts", APP_TS], ["dist/app.js", APP_SOURCE]]) {
    assert.match(source, /VideoLogic\.classifyInputFile\(/, name);
    assert.doesNotMatch(source, /video-dropzone|video-file|video-result-card|try-video|nav-video/, name);
  }
});

test("unified window defaults to one empty upload zone and adapts when video is unavailable", async () => {
  const metadata = videoMetadata();
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  assert.equal(harness.element("workspace").dataset.kind, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  assert.equal(harness.element("file-info").hidden, true);
  for (const id of [
    "image-preview", "video-preview", "image-tools", "video-options", "video-local-note",
    "video-tools", "result-card", "result-image-panel", "result-video-panel",
    "result-state", "video-result-state", "video-cancel", "view-result",
  ]) {
    assert.equal(harness.element(id).hidden, true, id);
  }
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("video-analyze").disabled, true);
  assert.match(harness.element("formats").textContent, /图片/);
  assert.match(harness.element("formats").textContent, /MP4/);
  assert.match(harness.element("empty-hint").textContent, /MP4/);
  assert.equal(harness.fetchCalls.length, 1);

  const imageOnly = createHarness();
  await imageOnly.flush();
  assert.match(imageOnly.element("formats").textContent, /JPG/);
  assert.doesNotMatch(imageOnly.element("formats").textContent, /MP4/);
  assert.match(imageOnly.element("empty-hint").textContent, /单人照片/);
});

test("unified window routes image and video in one window with no crosstalk and no implicit resubmit", async () => {
  const metadata = videoMetadata();
  let predictCalls = 0;
  let videoPostCalls = 0;
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url === "/api/predict" && record.method === "POST") {
        predictCalls += 1;
        return jsonResponse(200, PREDICTION);
      }
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        videoPostCalls += 1;
        return jsonResponse(202, { task_id: "task-flow-1", status: "succeeded", result: VIDEO_RESULT });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  assert.equal(harness.element("workspace").dataset.kind, "image");
  assert.equal(harness.element("image-preview").hidden, false);
  assert.equal(harness.element("video-preview").hidden, true);
  assert.equal(harness.element("image-tools").hidden, false);
  assert.equal(harness.element("video-tools").hidden, true);
  assert.equal(harness.element("video-options").hidden, true);
  assert.equal(harness.element("video-local-note").hidden, true);
  assert.equal(harness.element("file-info").hidden, false);
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.element("file-details").textContent, "640 × 480 px · 1.0 KiB");
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("result-image-panel").hidden, false);
  assert.equal(harness.element("result-video-panel").hidden, true);
  assert.equal(harness.element("result-state").hidden, false);
  assert.equal(harness.element("video-result-state").hidden, true);
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("video-analyze").disabled, true);
  assert.equal(harness.element("result-heading-title").textContent, "识别结果");
  assert.equal(harness.element("result-heading-icon").getAttribute("href"), "#i-goggles-check");
  assert.equal(predictCalls, 0);
  assert.equal(videoPostCalls, 0);

  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 1);
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("result-image-panel").hidden, false);
  assert.equal(harness.element("result-video-panel").hidden, true);
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
  assert.equal(harness.element("result-state").textContent, "识别完成");
  assert.equal(harness.element("video-result-title").textContent, "");
  assert.equal(harness.element("result-heading-title").textContent, "识别结果");
  const imagePreviewURL = harness.createdUrls[0].url;
  const imageDownloadURL = harness.element("download").href;
  assert.ok(imagePreviewURL.startsWith("blob:test-"));
  assert.ok(imageDownloadURL.startsWith("blob:test-"));

  await harness.selectVideo();
  assert.equal(videoPostCalls, 0);
  assert.equal(harness.element("workspace").dataset.kind, "video");
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("video-preview").hidden, false);
  assert.equal(harness.element("image-tools").hidden, true);
  assert.equal(harness.element("video-tools").hidden, false);
  assert.equal(harness.element("video-options").hidden, false);
  assert.equal(harness.element("video-local-note").hidden, false);
  assert.equal(harness.element("file-info").hidden, false);
  assert.equal(harness.element("filename").textContent, "clip.mp4");
  assert.match(harness.element("file-details").textContent, /10 秒 · 640 × 360 px/);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("result-image-panel").hidden, true);
  assert.equal(harness.element("result-video-panel").hidden, false);
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("download").hidden, true);
  assert.equal(harness.element("download").getAttribute("href"), null);
  assert.equal(harness.element("video-result-title").textContent, "");
  assert.equal(harness.element("result-state").hidden, true);
  assert.equal(harness.element("video-result-state").hidden, false);
  assert.equal(harness.element("predict").disabled, true);
  assert.equal(harness.element("video-analyze").disabled, false);
  assert.equal(harness.element("result-heading-title").textContent, "视频分析结果");
  assert.equal(harness.element("result-heading-icon").getAttribute("href"), "#i-video");
  assert.ok(harness.revokedUrls.includes(imagePreviewURL));
  assert.ok(harness.revokedUrls.includes(imageDownloadURL));
  assert.equal(predictCalls, 1);
  const videoPreviewURL = harness.element("video-player").src;
  assert.ok(videoPreviewURL.startsWith("blob:test-"));

  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(videoPostCalls, 1);
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("result-image-panel").hidden, true);
  assert.equal(harness.element("result-video-panel").hidden, false);
  assert.equal(harness.element("video-result-title").textContent, "全程佩戴");
  assert.equal(harness.element("video-result-state").textContent, "分析完成");
  assert.equal(harness.element("result-state").textContent, "");
  assert.equal(harness.element("video-analyze-text").textContent, "再次分析");
  assert.equal(harness.element("result-title").textContent, "");
  const videoDownloadURL = harness.element("video-download").href;
  assert.ok(videoDownloadURL.startsWith("blob:test-"));

  await harness.selectImage({ name: "second.png", type: "image/png", size: 2048 });
  assert.equal(harness.element("workspace").dataset.kind, "image");
  assert.equal(harness.element("image-preview").hidden, false);
  assert.equal(harness.element("video-preview").hidden, true);
  assert.equal(harness.element("image-tools").hidden, false);
  assert.equal(harness.element("video-tools").hidden, true);
  assert.equal(harness.element("video-options").hidden, true);
  assert.equal(harness.element("video-local-note").hidden, true);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("result-video-panel").hidden, true);
  assert.equal(harness.element("result-image-panel").hidden, false);
  assert.equal(harness.element("video-result-title").textContent, "");
  assert.equal(harness.element("video-download").hidden, true);
  assert.equal(harness.element("filename").textContent, "second.png");
  assert.equal(harness.element("predict").disabled, false);
  assert.equal(harness.element("video-analyze").disabled, true);
  assert.equal(predictCalls, 1);
  assert.equal(videoPostCalls, 1);
  assert.ok(harness.revokedUrls.includes(videoPreviewURL));
  assert.ok(harness.revokedUrls.includes(videoDownloadURL));
  assert.equal(harness.element("video-player").src, "");

  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 2);
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
  assert.equal(harness.element("result-card").hidden, false);
});

test("selecting a video while image prediction is pending aborts it and ignores late results", async () => {
  const metadata = videoMetadata();
  let resolvePredict = null;
  let predictCalls = 0;
  let videoPostCalls = 0;
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url === "/api/predict" && record.method === "POST") {
        predictCalls += 1;
        return new Promise((resolve) => {
          resolvePredict = resolve;
        });
      }
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        videoPostCalls += 1;
        return jsonResponse(202, { task_id: "task-video-1", status: "succeeded", result: VIDEO_RESULT });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  const predictCall = harness.fetchCalls.find((call) => call.url === "/api/predict");
  assert.ok(predictCall);
  assert.equal(predictCall.signal.aborted, false);
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("result-zone").dataset.state, "busy");

  await harness.selectVideo();
  assert.equal(predictCall.signal.aborted, true);
  assert.equal(predictCalls, 1);
  assert.equal(videoPostCalls, 0);
  assert.equal(harness.element("workspace").dataset.kind, "video");
  assert.equal(harness.element("image-tools").hidden, true);
  assert.equal(harness.element("video-tools").hidden, false);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("video-result-title").textContent, "");

  resolvePredict(jsonResponse(200, PREDICTION));
  await harness.flush();
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("video-result-title").textContent, "");
  assert.equal(harness.element("workspace").dataset.kind, "video");
  assert.equal(harness.element("video-analyze").disabled, false);
  assert.equal(predictCalls, 1);
  assert.equal(videoPostCalls, 0);

  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(videoPostCalls, 1);
  assert.equal(harness.element("video-result-title").textContent, "全程佩戴");
  assert.equal(harness.element("result-card").hidden, false);
});

test("switching file type during active video analysis cancels the server task and stops polling", async () => {
  const metadata = videoMetadata();
  let videoPostCalls = 0;
  let pollCalls = 0;
  let deleteCalls = 0;
  let predictCalls = 0;
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        videoPostCalls += 1;
        return jsonResponse(202, { task_id: "task-live", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-live" && record.method === "GET") {
        pollCalls += 1;
        return jsonResponse(200, { task_id: "task-live", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-live" && record.method === "DELETE") {
        deleteCalls += 1;
        return jsonResponse(200, { task_id: "task-live", status: "cancelled" });
      }
      if (record.url === "/api/predict" && record.method === "POST") {
        predictCalls += 1;
        return jsonResponse(200, PREDICTION);
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectVideo();
  const videoPreviewURL = harness.element("video-player").src;
  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(videoPostCalls, 1);
  assert.equal(harness.element("result-card").hidden, false);
  await harness.advance(650);
  assert.equal(pollCalls, 1);

  await harness.selectImage();
  await harness.flush();
  assert.equal(deleteCalls, 1);
  assert.equal(predictCalls, 0);
  assert.equal(harness.element("workspace").dataset.kind, "image");
  assert.equal(harness.element("image-preview").hidden, false);
  assert.equal(harness.element("image-tools").hidden, false);
  assert.equal(harness.element("video-preview").hidden, true);
  assert.equal(harness.element("video-tools").hidden, true);
  assert.equal(harness.element("video-options").hidden, true);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("video-result-title").textContent, "");
  assert.equal(harness.element("result-title").textContent, "");
  assert.equal(harness.element("video-player").src, "");
  assert.ok(harness.revokedUrls.includes(videoPreviewURL));

  await harness.advance(5000);
  assert.equal(pollCalls, 1);
  assert.equal(videoPostCalls, 1);
  assert.equal(deleteCalls, 1);
  assert.equal(predictCalls, 0);

  harness.element("predict").click();
  await harness.flush();
  assert.equal(predictCalls, 1);
  assert.equal(harness.element("result-title").textContent, "已佩戴护目镜");
  assert.equal(harness.element("result-card").hidden, false);
});

test("explicit video cancel keeps the video preview, shows cancelled state and never auto-restarts", async () => {
  const metadata = videoMetadata();
  let videoPostCalls = 0;
  let pollCalls = 0;
  let deleteCalls = 0;
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        videoPostCalls += 1;
        return jsonResponse(202, { task_id: "task-cancel", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-cancel" && record.method === "GET") {
        pollCalls += 1;
        return jsonResponse(200, { task_id: "task-cancel", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-cancel" && record.method === "DELETE") {
        deleteCalls += 1;
        return jsonResponse(200, { task_id: "task-cancel", status: "cancelled" });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectVideo();
  harness.element("video-analyze").click();
  await harness.flush();
  await harness.advance(650);
  assert.equal(pollCalls, 1);
  assert.equal(harness.element("video-cancel").hidden, false);

  harness.element("video-cancel").click();
  await harness.flush();
  assert.equal(deleteCalls, 1);
  assert.equal(harness.element("workspace").dataset.kind, "video");
  assert.equal(harness.element("video-preview").hidden, false);
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("result-image-panel").hidden, true);
  assert.equal(harness.element("result-video-panel").hidden, false);
  assert.equal(harness.element("video-result-zone").dataset.state, "cancelled");
  assert.equal(harness.element("video-result-title").textContent, "已取消视频分析");
  assert.equal(harness.element("video-cancel").hidden, true);
  assert.equal(harness.element("video-analyze").disabled, false);
  assert.equal(harness.element("video-analyze-text").textContent, "再次分析");

  await harness.advance(10000);
  assert.equal(videoPostCalls, 1);
  assert.equal(pollCalls, 1);
  assert.equal(deleteCalls, 1);

  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(videoPostCalls, 2);
});

test("selecting another video while the previous task is cancelling waits for cleanup before posting", async () => {
  const metadata = videoMetadata();
  let videoPostCalls = 0;
  let resolveDelete = null;
  const order = [];
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        videoPostCalls += 1;
        order.push(`post-${videoPostCalls}`);
        if (videoPostCalls === 1) {
          return jsonResponse(202, { task_id: "task-old", status: "queued", queue_position: 1 });
        }
        return jsonResponse(202, { task_id: "task-new", status: "succeeded", result: VIDEO_RESULT });
      }
      if (record.url === "/api/video/task-old" && record.method === "GET") {
        return jsonResponse(200, { task_id: "task-old", status: "queued", queue_position: 1 });
      }
      if (record.url === "/api/video/task-old" && record.method === "DELETE") {
        order.push("delete-request");
        return new Promise((resolve) => {
          resolveDelete = () => {
            order.push("delete-finished");
            resolve(jsonResponse(200, { task_id: "task-old", status: "cancelled" }));
          };
        });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectVideo();
  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(videoPostCalls, 1);

  await harness.selectVideo({ name: "next.mp4", type: "video/mp4", size: 2048 });
  await harness.flush();
  assert.deepEqual(order, ["post-1", "delete-request"]);
  assert.equal(harness.element("workspace").dataset.kind, "video");
  assert.equal(harness.element("filename").textContent, "next.mp4");
  assert.equal(harness.element("result-card").hidden, true);

  harness.element("video-analyze").click();
  await harness.flush();
  assert.equal(videoPostCalls, 1);
  assert.equal(harness.element("video-analyze-text").textContent, "上传校验中…");

  resolveDelete();
  await harness.flush();
  assert.equal(videoPostCalls, 2);
  assert.deepEqual(order, ["post-1", "delete-request", "delete-finished", "post-2"]);
  assert.equal(harness.element("result-card").hidden, false);
  assert.equal(harness.element("video-result-title").textContent, "全程佩戴");
});

test("clear and pagehide release preview/result object URLs and cancel active server work", async () => {
  const metadata = videoMetadata();
  let deleteCalls = [];
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url === "/api/predict" && record.method === "POST") return jsonResponse(200, PREDICTION);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  harness.element("predict").click();
  await harness.flush();
  const imagePreviewURL = harness.createdUrls[0].url;
  const imageResultURL = harness.element("download").href;
  harness.element("clear").click();
  await harness.flush();
  assert.equal(harness.element("workspace").dataset.kind, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  assert.equal(harness.element("file-info").hidden, true);
  assert.equal(harness.element("image-tools").hidden, true);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("error").hidden, true);
  assert.ok(harness.revokedUrls.includes(imagePreviewURL));
  assert.ok(harness.revokedUrls.includes(imageResultURL));

  const videoHarness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      if (record.url.startsWith("/api/video?") && record.method === "POST") {
        return jsonResponse(202, { task_id: "task-page", status: "processing", progress: { stage: "analyzing", percent: 10, sampled_frames: 1, timestamp_ms: 0, duration_ms: 10000 } });
      }
      if (record.url === "/api/video/task-page" && record.method === "GET") {
        return jsonResponse(200, { task_id: "task-page", status: "processing", progress: { stage: "analyzing", percent: 10, sampled_frames: 1, timestamp_ms: 0, duration_ms: 10000 } });
      }
      if (record.url === "/api/video/task-page" && record.method === "DELETE") {
        deleteCalls.push(record);
        return jsonResponse(200, { task_id: "task-page", status: "cancelled" });
      }
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await videoHarness.flush();
  await videoHarness.selectVideo();
  const videoPreviewURL = videoHarness.element("video-player").src;
  videoHarness.element("video-analyze").click();
  await videoHarness.flush();
  await videoHarness.advance(650);
  const pollsBefore = videoHarness.fetchCalls.filter((call) => call.url === "/api/video/task-page" && call.method === "GET").length;
  assert.equal(pollsBefore, 1);

  videoHarness.dispatchWindowEvent("pagehide");
  await videoHarness.flush();
  assert.ok(videoHarness.revokedUrls.includes(videoPreviewURL));
  assert.equal(videoHarness.element("video-player").src, "");
  assert.equal(deleteCalls.length, 1);
  assert.equal(deleteCalls[0].method, "DELETE");
  assert.equal(deleteCalls[0].keepalive, true);
  await videoHarness.advance(5000);
  assert.equal(videoHarness.fetchCalls.filter((call) => call.url === "/api/video/task-page" && call.method === "GET").length, 1);
});

test("drop routes a single file by type and rejects multiple files without changing the current preview", async () => {
  const metadata = videoMetadata();
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectImage();
  await harness.dropFiles([
    { name: "one.jpg", type: "image/jpeg", size: 1024 },
    { name: "two.mp4", type: "video/mp4", size: 1024 },
  ]);
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /每次请只放入一个图片或视频文件/);
  assert.equal(harness.element("workspace").dataset.kind, "image");
  assert.equal(harness.element("filename").textContent, "photo.jpg");
  assert.equal(harness.element("image-preview").hidden, false);

  await harness.dropFiles([{ name: "dropped.mp4", type: "video/mp4", size: 1024 }]);
  await harness.advance(0);
  await harness.flush();
  assert.equal(harness.element("workspace").dataset.kind, "video");
  assert.equal(harness.element("video-preview").hidden, false);
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("filename").textContent, "dropped.mp4");
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.fetchCalls.filter((call) => call.url.startsWith("/api/video")).length, 0);
});

test("invalid files show recoverable errors in the unified empty state", async () => {
  const metadata = videoMetadata();
  const harness = createHarness({
    metadata,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await harness.flush();
  await harness.selectFile({ name: "notes.txt", type: "text/plain", size: 12 });
  assert.equal(harness.element("workspace").dataset.kind, "empty");
  assert.equal(harness.element("empty-preview").hidden, false);
  assert.equal(harness.element("image-preview").hidden, true);
  assert.equal(harness.element("video-preview").hidden, true);
  assert.equal(harness.element("result-card").hidden, true);
  assert.equal(harness.element("error").hidden, false);
  assert.match(harness.element("error").textContent, /仅支持 JPG、PNG、BMP、WebP 图片或 MP4 短视频/);

  await harness.selectImage();
  assert.equal(harness.element("error").hidden, true);
  assert.equal(harness.element("workspace").dataset.kind, "image");
  assert.equal(harness.element("image-preview").hidden, false);
  assert.equal(harness.element("predict").disabled, false);

  const corruptImage = createHarness({
    metadata,
    imageDecodeError: true,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await corruptImage.flush();
  await corruptImage.selectImage();
  assert.equal(corruptImage.element("workspace").dataset.kind, "empty");
  assert.equal(corruptImage.element("error").hidden, false);
  assert.match(corruptImage.element("error").textContent, /图片无法预览/);
  assert.equal(corruptImage.element("image-preview").hidden, true);
  assert.equal(corruptImage.element("file-info").hidden, true);
  assert.equal(corruptImage.element("result-card").hidden, true);
  for (const item of corruptImage.createdUrls) {
    assert.ok(corruptImage.revokedUrls.includes(item.url), item.url);
  }

  const corruptVideo = createHarness({
    metadata,
    videoMetadataError: true,
    fetchHandler(record) {
      if (record.url === "/api/models") return jsonResponse(200, metadata);
      throw new Error(`unexpected ${record.method} ${record.url}`);
    },
  });
  await corruptVideo.flush();
  await corruptVideo.selectVideo();
  assert.equal(corruptVideo.element("workspace").dataset.kind, "empty");
  assert.equal(corruptVideo.element("error").hidden, false);
  assert.match(corruptVideo.element("error").textContent, /视频无法在浏览器中预览/);
  assert.equal(corruptVideo.element("video-preview").hidden, true);
  assert.equal(corruptVideo.element("video-tools").hidden, true);
  assert.equal(corruptVideo.element("video-options").hidden, true);
  assert.equal(corruptVideo.element("file-info").hidden, true);
  assert.equal(corruptVideo.element("result-card").hidden, true);
  for (const item of corruptVideo.createdUrls) {
    assert.ok(corruptVideo.revokedUrls.includes(item.url), item.url);
  }
});
