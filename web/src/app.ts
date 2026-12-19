"use strict";

(() => {
  interface Elements {
    connection: HTMLElement;
    reconnect: HTMLButtonElement;
    "processing-note": HTMLElement;
    workspace: HTMLElement;
    dropzone: HTMLElement;
    choose: HTMLButtonElement;
    "empty-preview": HTMLElement;
    "image-preview": HTMLElement;
    preview: HTMLImageElement;
    "file-info": HTMLElement;
    filename: HTMLElement;
    "file-details": HTMLElement;
    replace: HTMLButtonElement;
    clear: HTMLButtonElement;
    file: HTMLInputElement;
    error: HTMLElement;
    "image-tools": HTMLElement;
    predict: HTMLButtonElement;
    "predict-text": HTMLElement;
    "view-result": HTMLButtonElement;
    "view-label": HTMLElement;
    "result-state": HTMLElement;
    "result-zone": HTMLElement;
    "result-card": HTMLElement;
    "result-title": HTMLElement;
    "result-description": HTMLElement;
    scores: HTMLElement;
    "wearing-score": HTMLElement;
    "wearing-bar": HTMLElement;
    "not-wearing-score": HTMLElement;
    "not-wearing-bar": HTMLElement;
    "score-note": HTMLElement;
    "result-footer": HTMLElement;
    "result-meta": HTMLElement;
    dimensions: HTMLElement;
    timing: HTMLElement;
    download: HTMLAnchorElement;
    "runtime-version": HTMLElement;
    "runtime-training": HTMLElement;
    "runtime-device": HTMLElement;
    "runtime-status": HTMLElement;
  }

  interface ModelsMetadata {
    models: Array<{
      id: string;
      name: string;
      run_name: string;
      note: string;
      version?: string;
      training_dataset?: string;
      device?: string;
      status?: string;
    }>;
    max_upload_bytes: number;
    server_preview: boolean;
  }

  interface GogglesModelStatus {
    modelVersionLabel(value: unknown): string;
    trainingDatasetLabel(value: unknown): string;
    deviceLabel(value: unknown): string;
    statusLabel(value: unknown): string;
  }

  const ModelStatus = (globalThis as unknown as { GogglesModelStatus?: GogglesModelStatus }).GogglesModelStatus;

  interface Prediction {
    label: "wearing_goggles" | "not_wearing_goggles" | "unable_to_determine";
    reason?: string;
    probabilities?: { wearing_goggles: number; not_wearing_goggles: number };
    image_size: { width: number; height: number };
    elapsed_ms: number;
    device: string;
  }

  function isPrediction(value: unknown): value is Prediction {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return false;
    }
    const result = value as Record<string, unknown>;
    const { label, image_size: size, probabilities, elapsed_ms: elapsed, device, reason } = result;
    if (label !== "wearing_goggles" && label !== "not_wearing_goggles" && label !== "unable_to_determine") {
      return false;
    }
    if (!size || typeof size !== "object" || Array.isArray(size)) {
      return false;
    }
    const { width, height } = size as Record<string, unknown>;
    const positiveInt = (n: unknown): boolean => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
    if (!positiveInt(width) || !positiveInt(height)
        || typeof elapsed !== "number" || !Number.isFinite(elapsed) || elapsed < 0
        || typeof device !== "string" || device.length === 0
        || (reason !== undefined && typeof reason !== "string")) {
      return false;
    }
    if (probabilities === undefined) {
      return true;
    }
    if (!probabilities || typeof probabilities !== "object" || Array.isArray(probabilities)) {
      return false;
    }
    const scores = probabilities as Record<string, unknown>;
    return ["wearing_goggles", "not_wearing_goggles"].every((key) => {
      const score = scores[key];
      return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
    });
  }

  function element<K extends keyof Elements>(id: K): Elements[K];
  function element(id: string): HTMLElement;
  function element(id: string): HTMLElement {
    return document.getElementById(id)!;
  }

  const acceptedTypes = new Set([
    "image/jpeg", "image/png", "image/bmp", "image/x-ms-bmp", "image/webp",
  ]);
  // Pages opened through a proxy or public address upload to a remote server.
  const loopbackHosts = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
  const externalEntry = !loopbackHosts.has(location.hostname);
  let file: File | null = null;
  let previewURL: string | null = null;
  let resultURL: string | null = null;
  let controller: AbortController | null = null;
  let requestId = 0;
  let selectionId = 0;
  let busy = false;
  let ahead = 0;
  let reading = false;
  let connecting = false;
  let metadataReady = false;
  let serviceName = "识别服务";
  let connectionError = false;
  let maxUploadBytes = 8 * 1024 * 1024;
  let hasOutcome = false;
  let runtimeSeq = 0;

  function updateResultLink() {
    const title = element("result-title").getBoundingClientRect();
    const reason = element("result-description").getBoundingClientRect();
    const visible = title.top >= 0 && reason.bottom <= window.innerHeight;
    element("view-result").hidden = !hasOutcome || visible;
  }

  function updateControls() {
    const waiting = busy && ahead > 0;
    element("predict").disabled = !file || !metadataReady || (busy && !waiting) || reading || connecting;
    const retry = element("result-zone").dataset.state === "error";
    const action = retry ? "重新识别" : hasOutcome ? "再次识别" : "开始识别";
    const pending = waiting ? `前方 ${ahead} 个任务 · 取消排队` : "识别中…";
    element("predict-text").textContent = busy ? pending : reading ? "正在读取…" : action;
    element("predict").dataset.mode = busy || reading ? "busy" : "idle";
    element("reconnect").disabled = busy || connecting;
    element("reconnect").textContent = connecting ? "正在连接…" : "重新连接";
    element("result-zone").setAttribute("aria-busy", String(busy || reading));
  }

  function setConnection(online: boolean, message: string) {
    if (element("connection").textContent !== message) {
      element("connection").textContent = message;
    }
    element("connection").className = "connection " + (online ? "connected" : "disconnected");
    element("reconnect").hidden = online;
  }

  function applyRuntimeInfo(model: ModelsMetadata["models"][number] | undefined): void {
    element("runtime-version").textContent = ModelStatus
      ? ModelStatus.modelVersionLabel(model ? model.version : undefined) : "未知";
    element("runtime-training").textContent = ModelStatus
      ? ModelStatus.trainingDatasetLabel(model ? model.training_dataset : undefined) : "未提供";
    element("runtime-device").textContent = ModelStatus
      ? ModelStatus.deviceLabel(model ? model.device : undefined) : "未提供";
    element("runtime-status").textContent = ModelStatus
      ? ModelStatus.statusLabel(model ? model.status : undefined) : "未知";
  }

  function applyRuntimeMetadata(metadata: ModelsMetadata | null | undefined, seq: number): void {
    if (seq !== runtimeSeq) {
      return;
    }
    const models = metadata && Array.isArray(metadata.models) ? metadata.models : [];
    const model = models.find((item) => item && item.id === "yolo_two_stage");
    applyRuntimeInfo(model);
  }

  async function refreshRuntimeInfo(): Promise<void> {
    const seq = ++runtimeSeq;
    const timeoutController = new AbortController();
    const timeout = setTimeout(() => timeoutController.abort(), 4000);
    try {
      const response = await fetch("/api/models", {
        cache: "no-store",
        signal: timeoutController.signal,
      });
      if (!response.ok) {
        return;
      }
      const metadata = (await response.json()) as ModelsMetadata;
      applyRuntimeMetadata(metadata, seq);
    } catch {
      // Silent refresh: keep existing runtime info and never alter result or queue state.
    } finally {
      clearTimeout(timeout);
    }
  }

  function setResultState(state: string) {
    element("result-zone").dataset.state = state;
    element("result-card").hidden = state === "empty";
  }

  function setResultTone(tone: string) {
    element("result-state").dataset.tone = tone;
  }

  function clearResult() {
    hasOutcome = false;
    element("view-result").hidden = true;
    element("error").hidden = true;
    setResultState("empty");
    element("result-state").textContent = "";
    element("result-title").textContent = "";
    element("result-description").textContent = "";
    for (const prefix of ["wearing", "not-wearing"]) {
      element(prefix + "-score").textContent = "—";
      element(prefix + "-bar").style.removeProperty("--score");
      element(prefix + "-bar").classList.remove("is-selected");
      element(prefix + "-bar").setAttribute("aria-valuenow", "0");
    }
    element("scores").hidden = true;
    element("score-note").hidden = true;
    element("result-meta").hidden = true;
    element("result-footer").hidden = true;
    element("download").hidden = true;
    element("download").removeAttribute("href");
    if (resultURL) {
      URL.revokeObjectURL(resultURL);
      resultURL = null;
    }
  }

  function withRecoveryHint(message: string, hint: string): string {
    const trimmed = message.trim();
    if (!trimmed) {
      return hint;
    }
    return /[。！？.!?]$/.test(trimmed) ? trimmed + hint : `${trimmed}。${hint}`;
  }

  function syncSelectionUi() {
    const filled = Boolean(file);
    element("empty-preview").hidden = filled;
    element("image-preview").hidden = !filled;
    element("file-info").hidden = !filled;
    element("image-tools").hidden = !filled;
    element("dropzone").dataset.mode = filled ? "filled" : "empty";
  }

  function showError(message: string) {
    cancelRequest();
    clearResult();
    element("error").textContent = file ? message + " 已保留原图，请重新选择。" : message;
    element("error").hidden = false;
    syncSelectionUi();
    updateControls();
  }

  function cancelRequest() {
    requestId += 1;
    if (controller) {
      controller.abort();
      controller = null;
    }
    busy = false;
    ahead = 0;
  }

  async function setFile(nextFile: File | null) {
    const current = ++selectionId;
    reading = false;
    if (!nextFile) {
      cancelRequest();
      file = null;
      connectionError = false;
      element("preview").removeAttribute("src");
      if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
      }
      element("filename").textContent = "";
      element("file-details").textContent = "";
      clearResult();
      element("error").textContent = "";
      element("error").hidden = true;
      element("dropzone").classList.remove("is-dragging");
      syncSelectionUi();
      updateControls();
      return;
    }
    const supported = acceptedTypes.has(nextFile.type)
      || /\.(jpe?g|png|bmp|webp)$/i.test(nextFile.name);
    const disallowedMedia = nextFile.type.toLowerCase().startsWith("video/")
      || /\.(mp4|mov|avi|mkv|webm|m4v|mpeg|mpg)$/i.test(nextFile.name);
    if (!supported || nextFile.size === 0) {
      showError(disallowedMedia
        ? "仅支持 JPG、PNG、BMP、WebP 静态图片，不支持视频，请重新选择。"
        : "请选择完整的静态 JPG、PNG、BMP 或 WebP 照片。");
      return;
    }
    if (nextFile.size > maxUploadBytes) {
      showError("图片超过上传上限，请先将图片缩小至 8 MiB 以内。");
      return;
    }
    reading = true;
    element("error").hidden = true;
    updateControls();
    let candidateURL: string | null = URL.createObjectURL(nextFile);
    const candidate = new Image();
    candidate.src = candidateURL;
    try {
      await candidate.decode();
      if (current !== selectionId) {
        return;
      }
      cancelRequest();
      connectionError = false;
      if (previewURL) {
        URL.revokeObjectURL(previewURL);
      }
      previewURL = candidateURL;
      candidateURL = null;
      file = nextFile;
      reading = false;
      const preview = element("preview");
      preview.src = previewURL;
      preview.width = candidate.naturalWidth;
      preview.height = candidate.naturalHeight;
      element("filename").textContent = file.name;
      element("file-details").textContent = candidate.naturalWidth + " × "
        + candidate.naturalHeight + " px · " + (file.size / 1024).toFixed(1) + " KiB";
      clearResult();
      element("error").textContent = "";
      element("error").hidden = true;
      syncSelectionUi();
    } catch {
      if (current === selectionId) {
        showError("图片无法预览，请检查文件是否完整，或重新导出为静态图片。");
      }
    } finally {
      if (candidateURL) {
        URL.revokeObjectURL(candidateURL);
      }
      if (current === selectionId) {
        reading = false;
        updateControls();
      }
    }
  }

  function renderResult(result: Prediction) {
    if (!["wearing_goggles", "not_wearing_goggles", "unable_to_determine"].includes(result.label)) {
      throw new Error("模型返回的类别不符合当前任务，请联系服务运行者。");
    }
    const reasons: Record<string, string> = {
      no_reliable_face: "未找到清晰人脸。请正对镜头重拍，确保整张脸在画面内。",
      multiple_faces: "检测到多张脸。请裁剪照片，只保留要识别的人。",
      yolo_low_confidence: "已找到人脸，但眼部证据不足。请改善光线，避开镜片反光后重拍。",
      yolo_classified: "已找到人脸，并完成护目镜佩戴分类。",
      ordinary_eyewear_veto: "复核发现普通眼镜特征。普通眼镜不计为护目镜。",
    };
    const wearing = result.label === "wearing_goggles";
    const uncertain = result.label === "unable_to_determine";
    setResultState(uncertain ? "uncertain" : wearing ? "positive" : "negative");
    setResultTone(uncertain ? "idle" : wearing ? "ok" : "warn");
    element("result-state").textContent = uncertain ? "证据不足" : "识别完成";
    element("result-title").textContent = uncertain
      ? "无法判断" : wearing ? "已佩戴护目镜" : "未佩戴护目镜";
    const description = result.reason
      ? reasons[result.reason] ?? "请查看识别结果中的判定原因。" : file!.name;
    element("result-description").textContent = description;
    const probabilities = result.probabilities;
    element("scores").hidden = !probabilities;
    element("score-note").hidden = !probabilities;
    if (probabilities) {
      for (const [prefix, key] of [
        ["wearing", "wearing_goggles"],
        ["not-wearing", "not_wearing_goggles"],
      ] as const) {
        const percent = probabilities[key] * 100;
        element(prefix + "-score").textContent = percent.toFixed(1) + "%";
        element(prefix + "-bar").style.setProperty("--score", percent + "%");
        element(prefix + "-bar").classList.toggle("is-selected", result.label === key);
        element(prefix + "-bar").setAttribute("aria-valuenow", percent.toFixed(1));
      }
    }
    element("dimensions").textContent = result.image_size.width + " × "
      + result.image_size.height + " px";
    element("timing").textContent = "本次耗时 " + (result.elapsed_ms / 1000).toFixed(2)
      + " 秒 · " + result.device;
    element("result-meta").hidden = false;
    element("result-footer").hidden = false;
    resultURL = URL.createObjectURL(
      new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }),
    );
    element("download").href = resultURL;
    element("download").hidden = false;
  }

  async function watchQueue(id: string, signal: AbortSignal) {
    while (!signal.aborted) {
      await new Promise((resolve) => setTimeout(resolve, 750));
      if (signal.aborted) {
        return;
      }
      try {
        const response = await fetch("/api/queue", {
          headers: { "X-Queue-Id": id },
          signal,
        });
        const status = await response.json();
        if (signal.aborted || !Number.isInteger(status.ahead) || status.ahead < 0) {
          continue;
        }
        ahead = status.ahead;
        if (ahead === 0) {
          element("result-state").textContent = "识别中";
          element("result-title").textContent = "模型正在查看照片";
          element("result-description").textContent = "请保持页面打开，完成后会自动显示结果。";
          updateControls();
          return;
        }
        element("result-state").textContent = "排队中";
        element("result-title").textContent = `前方还有 ${ahead} 个识别任务`;
        element("result-description").textContent =
          "轮到你时会自动识别；请保持页面打开，可随时取消排队，取消后会保留照片。";
        updateControls();
      } catch {
        // A failed status lookup must not interrupt the original prediction.
      }
    }
  }

  async function predict() {
    if (!file || !metadataReady || busy || reading || connecting) {
      return;
    }
    const current = ++requestId;
    controller = new AbortController();
    const queueId = Array.from(crypto.getRandomValues(new Uint8Array(16)),
      (byte) => byte.toString(16).padStart(2, "0")).join("");
    busy = true;
    connectionError = false;
    clearResult();
    setResultState("busy");
    setResultTone("busy");
    element("scores").hidden = true;
    element("result-state").textContent = "识别中";
    element("result-title").textContent = "模型正在查看照片";
    element("result-description").textContent = "首次识别需要加载模型，可能稍慢。请保持页面打开。";
    updateControls();
    let receivedResponse = false;
    try {
      void watchQueue(queueId, controller.signal);
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": file.type || "application/octet-stream",
          "X-Model-Id": "yolo_two_stage",
          "X-Queue-Id": queueId,
        },
        body: file,
        signal: controller.signal,
      });
      receivedResponse = true;
      if (response.status === 503 || response.status === 429) {
        const limited = response.status === 429;
        const detail: { error?: unknown } | null = limited
          ? null
          : await response.json().catch(() => null) as { error?: unknown } | null;
        if (current === requestId) {
          setConnection(true, serviceName + "已连接");
          setResultState("error");
          setResultTone("warn");
          element("result-state").textContent = "请稍候";
          const serverError = detail && typeof detail.error === "string" ? detail.error.trim() : "";
          element("result-title").textContent = limited
            ? "请求过于频繁"
            : /超时|已超过/.test(serverError) ? "排队超时" : "识别服务繁忙";
          const message = limited
            ? "同一网络请求较多，请稍后重新识别。"
            : serverError || "当前识别服务繁忙，请稍后重新识别。";
          element("result-description").textContent = withRecoveryHint(
            message,
            "当前图片已保留，可稍后点击“重新识别”。",
          );
        }
        return;
      }
      const result: unknown = await response.json();
      if (current !== requestId) {
        return;
      }
      setConnection(true, serviceName + "已连接");
      if (!response.ok) {
        const detail = result && typeof result === "object" && "error" in result ? result.error : null;
        throw new Error(typeof detail === "string" && detail ? detail : "识别失败，请稍后再试。");
      }
      if (!isPrediction(result)) {
        throw new Error("识别结果格式无效，未显示佩戴结论。");
      }
      renderResult(result);
      void refreshRuntimeInfo();
    } catch (error) {
      const failure = error as { name?: string; message?: string };
      if (current === requestId && failure.name !== "AbortError") {
        clearResult();
        connectionError = !receivedResponse && error instanceof TypeError;
        const message = connectionError
          ? "无法连接识别服务或请求超时。请检查网络，点击“重新连接”后再试。"
          : error instanceof SyntaxError
            ? "服务返回内容无法读取，请稍后点击“重新识别”。"
            : failure.message || "本次识别失败，请稍后再试。";
        setResultState("error");
        setResultTone("danger");
        element("scores").hidden = true;
        element("score-note").hidden = true;
        element("result-state").textContent = "未完成";
        element("result-title").textContent = "本次未完成识别";
        element("result-description").textContent = message;
        if (connectionError) {
          setConnection(false, serviceName + "连接中断");
        }
      }
    } finally {
      if (current === requestId) {
        controller?.abort();
        ahead = 0;
        busy = false;
        controller = null;
        hasOutcome = true;
        element("view-label").textContent =
          element("result-zone").dataset.state === "error" ? "查看原因" : "查看结果";
        updateControls();
        updateResultLink();
      }
    }
  }

  async function connect() {
    if (connecting || busy) {
      return;
    }
    connecting = true;
    element("connection").textContent = "正在连接识别服务";
    element("connection").className = "connection";
    updateControls();
    const timeoutController = new AbortController();
    const timeout = setTimeout(() => timeoutController.abort(), 10000);
    try {
      const response = await fetch("/api/models", { signal: timeoutController.signal });
      if (!response.ok) {
        throw new Error("服务未就绪");
      }
      const metadata = (await response.json()) as ModelsMetadata;
      const model = metadata.models.find((item) => item.id === "yolo_two_stage");
      if (!model) {
        throw new Error("服务没有提供双阶段 YOLO");
      }
      runtimeSeq += 1;
      applyRuntimeInfo(model);
      serviceName = metadata.server_preview || externalEntry ? "服务器" : "本机服务";
      element("processing-note").textContent = metadata.server_preview || externalEntry
        ? "点击识别后上传，仅在服务器内存中处理"
        : "图片仅在本机处理";
      metadataReady = true;
      maxUploadBytes = metadata.max_upload_bytes || maxUploadBytes;
      setConnection(true, serviceName + "已连接");
      if (connectionError) {
        clearResult();
        connectionError = false;
      }
    } catch {
      metadataReady = false;
      setConnection(false, serviceName + "未连接");
      element("runtime-status").textContent = "未连接";
    } finally {
      clearTimeout(timeout);
      connecting = false;
      updateControls();
    }
  }

  element("choose").addEventListener("click", () => element("file").click());
  element("replace").addEventListener("click", () => element("file").click());
  element("clear").addEventListener("click", () => {
    void setFile(null);
    element("choose").focus();
  });
  element("file").addEventListener("change", (event) => {
    const input = event.target as HTMLInputElement;
    const selected = input.files ? input.files[0] : undefined;
    input.value = "";
    if (selected) {
      void setFile(selected);
    }
  });
  for (const type of ["dragenter", "dragover"]) {
    element("dropzone").addEventListener(type, (event) => {
      event.preventDefault();
      element("dropzone").classList.add("is-dragging");
    });
  }
  element("dropzone").addEventListener("dragleave", (event) => {
    if (!element("dropzone").contains(event.relatedTarget as Node | null)) {
      element("dropzone").classList.remove("is-dragging");
    }
  });
  element("dropzone").addEventListener("drop", (event) => {
    event.preventDefault();
    element("dropzone").classList.remove("is-dragging");
    const files = event.dataTransfer ? event.dataTransfer.files : null;
    if (!files || files.length !== 1) {
      selectionId += 1;
      reading = false;
      showError("每次请只放入一张单人照片。");
      return;
    }
    void setFile(files[0]);
  });
  for (const type of ["dragover", "drop"]) {
    window.addEventListener(type, (event) => event.preventDefault());
  }
  element("predict").addEventListener("click", () => {
    if (busy && ahead > 0) {
      cancelRequest();
      clearResult();
      updateControls();
      return;
    }
    void predict();
  });
  element("view-result").addEventListener("click", () => {
    element("result-title").focus({ preventScroll: true });
    element("result-zone").scrollIntoView({ block: "center" });
  });
  const resultObserver = new IntersectionObserver(updateResultLink, { threshold: [0, 1] });
  resultObserver.observe(element("result-description"));
  resultObserver.observe(element("result-title"));
  window.addEventListener("resize", updateResultLink);
  element("reconnect").addEventListener("click", connect);
  window.addEventListener("pagehide", () => {
    selectionId += 1;
    cancelRequest();
    reading = false;
    file = null;
    connectionError = false;
    element("preview").removeAttribute("src");
    if (previewURL) {
      URL.revokeObjectURL(previewURL);
      previewURL = null;
    }
    if (resultURL) {
      URL.revokeObjectURL(resultURL);
      resultURL = null;
    }
    clearResult();
    element("error").textContent = "";
    element("error").hidden = true;
    element("filename").textContent = "";
    element("file-details").textContent = "";
    element("dropzone").classList.remove("is-dragging");
    syncSelectionUi();
    updateControls();
  });
  clearResult();
  syncSelectionUi();
  updateControls();
  connect();
})();
