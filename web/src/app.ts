"use strict";

(() => {
  interface Elements {
    connection: HTMLElement;
    reconnect: HTMLButtonElement;
    "processing-note": HTMLElement;
    dropzone: HTMLElement;
    choose: HTMLButtonElement;
    "camera-choose": HTMLButtonElement;
    "empty-preview": HTMLElement;
    "image-preview": HTMLElement;
    "preview-stage": HTMLElement;
    preview: HTMLImageElement;
    overlay: SVGSVGElement;
    "file-info": HTMLElement;
    filename: HTMLElement;
    "file-details": HTMLElement;
    replace: HTMLButtonElement;
    "camera-replace": HTMLButtonElement;
    clear: HTMLButtonElement;
    file: HTMLInputElement;
    "camera-input": HTMLInputElement;
    error: HTMLElement;
    formats: HTMLElement;
    "visual-tools": HTMLElement;
    "toggle-face": HTMLInputElement;
    "toggle-eye": HTMLInputElement;
    "box-note": HTMLElement;
    "download-boxed": HTMLButtonElement;
    "download-note": HTMLElement;
    "image-tools": HTMLElement;
    predict: HTMLButtonElement;
    "predict-text": HTMLElement;
    cancel: HTMLButtonElement;
    "result-card": HTMLElement;
    "result-state": HTMLElement;
    "result-zone": HTMLElement;
    "result-title": HTMLElement;
    "result-description": HTMLElement;
    "probability-block": HTMLElement;
    "probability-summary": HTMLElement;
    "probability-bars": HTMLElement;
    "wearing-score": HTMLElement;
    "wearing-bar": HTMLElement;
    "not-wearing-score": HTMLElement;
    "not-wearing-bar": HTMLElement;
    "reason-line": HTMLElement;
    "reason-code": HTMLElement;
    "thresholds-line": HTMLElement;
    "result-meta": HTMLElement;
    dimensions: HTMLElement;
    timing: HTMLElement;
    device: HTMLElement;
    "result-model-version": HTMLElement;
    "result-model-status": HTMLElement;
    steps: HTMLDetailsElement;
    "steps-summary": HTMLElement;
    "steps-hint": HTMLElement;
    "step-preview": HTMLImageElement;
    "step-detect-summary": HTMLElement;
    "step-face-box": HTMLElement;
    "step-eye-box": HTMLElement;
    "eye-patch": HTMLImageElement;
    "eye-patch-missing": HTMLElement;
    "eye-patch-meta": HTMLElement;
    "step-classify-summary": HTMLElement;
    "step-probabilities": HTMLElement;
    "step-reason": HTMLElement;
    "step-thresholds": HTMLElement;
    "step-final-label": HTMLElement;
    "step-final-reason": HTMLElement;
    "step-final-meta": HTMLElement;
    "step-final-model": HTMLElement;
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

  type Box = [number, number, number, number];
  type OutcomeLabel = "wearing_goggles" | "not_wearing_goggles" | "unable_to_determine";

  interface EyePatch {
    mime: "image/png";
    width: number;
    height: number;
    base64: string;
  }

  interface Thresholds {
    wearing: number;
    not_wearing: number;
    reverse_wearing_protection: number;
  }

  interface Prediction {
    label: OutcomeLabel;
    reason?: string;
    probabilities?: { wearing_goggles: number; not_wearing_goggles: number };
    image_size: { width: number; height: number };
    elapsed_ms: number;
    device: string;
    face_box?: Box | null;
    eye_region_box?: Box | null;
    eye_patch?: EyePatch | null;
    thresholds?: Thresholds | null;
  }

  interface RectLike {
    left: number;
    top: number;
    width: number;
    height: number;
  }

  function isSafeInteger(value: unknown): value is number {
    return typeof value === "number" && Number.isSafeInteger(value);
  }

  function isOptionalBox(value: unknown, width: number, height: number): value is Box | null | undefined {
    if (value === undefined || value === null) {
      return true;
    }
    if (!Array.isArray(value) || value.length !== 4) {
      return false;
    }
    const [x1, y1, x2, y2] = value as unknown[];
    if (!isSafeInteger(x1) || !isSafeInteger(y1) || !isSafeInteger(x2) || !isSafeInteger(y2)) {
      return false;
    }
    return x1 >= 0 && y1 >= 0 && x2 <= width && y2 <= height && x1 < x2 && y1 < y2;
  }

  function isOptionalEyePatch(value: unknown): value is EyePatch | null | undefined {
    if (value === undefined || value === null) {
      return true;
    }
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return false;
    }
    const patch = value as Record<string, unknown>;
    if (patch.mime !== "image/png") {
      return false;
    }
    if (!isSafeInteger(patch.width) || patch.width <= 0 || patch.width > 2048
        || !isSafeInteger(patch.height) || patch.height <= 0 || patch.height > 2048) {
      return false;
    }
    const base64 = patch.base64;
    if (typeof base64 !== "string" || base64.length === 0 || base64.length > 512 * 1024
        || base64.length % 4 !== 0) {
      return false;
    }
    return /^[A-Za-z0-9+/]+={0,2}$/.test(base64);
  }

  function isOptionalThresholds(value: unknown): value is Thresholds | null | undefined {
    if (value === undefined || value === null) {
      return true;
    }
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return false;
    }
    const thresholds = value as Record<string, unknown>;
    return ["wearing", "not_wearing", "reverse_wearing_protection"].every((key) => {
      const score = thresholds[key];
      return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
    });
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
    if (!isSafeInteger(width) || width <= 0 || !isSafeInteger(height) || height <= 0) {
      return false;
    }
    if (typeof elapsed !== "number" || !Number.isFinite(elapsed) || elapsed < 0
        || typeof device !== "string" || device.length === 0
        || (reason !== undefined && typeof reason !== "string")) {
      return false;
    }
    if (probabilities !== undefined) {
      if (!probabilities || typeof probabilities !== "object" || Array.isArray(probabilities)) {
        return false;
      }
      const scores = probabilities as Record<string, unknown>;
      const validScores = ["wearing_goggles", "not_wearing_goggles"].every((key) => {
        const score = scores[key];
        return typeof score === "number" && Number.isFinite(score) && score >= 0 && score <= 1;
      });
      if (!validScores) {
        return false;
      }
    }
    const faceBox = result.face_box;
    const eyeBox = result.eye_region_box;
    if (!isOptionalBox(faceBox, width, height) || !isOptionalBox(eyeBox, width, height)) {
      return false;
    }
    if (!isOptionalEyePatch(result.eye_patch) || !isOptionalThresholds(result.thresholds)) {
      return false;
    }
    const hasPatch = result.eye_patch !== undefined && result.eye_patch !== null;
    if (hasPatch && (!faceBox || !eyeBox)) {
      return false;
    }
    return true;
  }

  function element<K extends keyof Elements>(id: K): Elements[K];
  function element(id: string): HTMLElement;
  function element(id: string): HTMLElement {
    return document.getElementById(id)!;
  }

  const acceptedTypes = new Set([
    "image/jpeg", "image/png", "image/bmp", "image/x-ms-bmp", "image/webp",
  ]);
  const acceptedExtension = /\.(jpe?g|png|bmp|webp)$/i;
  const MAX_PATCH_BYTES = 512 * 1024;
  // Pages opened through a proxy or public address upload to a remote server.
  const loopbackHosts = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
  const externalEntry = !loopbackHosts.has(location.hostname);

  const REASON_HINTS: Record<string, string> = {
    yolo_classified: "已定位人脸并完成护目镜佩戴判断。",
    yolo_low_confidence: "分类置信度不足，无法确定是否佩戴护目镜。请改善光线与拍摄角度，确保双眼清晰后重拍。",
    ordinary_eyewear_veto: "复核判定为普通眼镜或太阳镜。普通眼镜、太阳镜不算护目镜；如实际佩戴护目镜，请调整拍摄角度避免镜框遮挡后重拍。",
    multiple_faces: "检测到多张人脸。请上传单人正面照，裁剪照片只保留要识别的一人。",
    no_reliable_face: "未找到可靠人脸。请上传正面清晰、光线充足、避免遮挡的单人照片。",
    face_too_small: "人脸区域过小。请靠近拍摄，或改用更高分辨率的照片后重试。",
    low_quality: "图片质量不足。请重拍清晰照片，避免模糊、过暗或强光。",
    eye_occluded: "眼部被遮挡。请避免口罩、手、头发或镜片反光遮挡眼部，调整后重拍。",
    non_real_person: "未检测到真实人物。请上传真人照片，不要使用卡通、雕塑或屏幕翻拍。",
  };
  const UNKNOWN_REASON_HINT = "请核对下方原始原因代码；如持续无法判断，请更换一张清晰的单人正面照重试。";

  const BOX_COLORS: Record<"light" | "dark", { face: string; eye: string }> = {
    light: { face: "#0e7490", eye: "#be185d" },
    dark: { face: "#38bdf8", eye: "#f472b6" },
  };

  let file: File | null = null;
  let previewURL: string | null = null;
  let patchURL: string | null = null;
  let imageNaturalWidth = 0;
  let imageNaturalHeight = 0;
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
  let runtimeSeq = 0;
  let currentResult: Prediction | null = null;
  let faceBox: Box | null = null;
  let eyeBox: Box | null = null;
  let currentModelVersion = "未知";
  let currentModelStatus = "未知";
  let currentModelTraining = "未提供";
  let currentModelDevice = "未提供";
  const activeDownloadURLs = new Set<string>();
  let overlayResizeObserver: ResizeObserver | null = null;

  function formatLimitMiB(bytes: number): string {
    const mib = bytes / (1024 * 1024);
    return Number.isInteger(mib) ? String(mib) : String(Number(mib.toFixed(1)));
  }

  function updateFormatsText(): void {
    element("formats").textContent = "JPG / PNG / BMP / WebP · 最大 " + formatLimitMiB(maxUploadBytes) + " MiB";
  }

  function updateControls(): void {
    const hasFile = Boolean(file);
    const waiting = busy && ahead > 0;
    element("predict").disabled = !hasFile || !metadataReady || busy || reading || connecting;
    const retry = element("result-zone").dataset.state === "error";
    const action = retry ? "重新识别" : currentResult ? "再次识别" : "开始识别";
    const pending = waiting ? `前方 ${ahead} 个任务` : "识别中…";
    element("predict-text").textContent = busy ? pending : reading ? "正在读取…" : action;
    element("predict").dataset.mode = busy || reading ? "busy" : "idle";
    element("cancel").hidden = !busy;
    element("cancel").disabled = !busy;
    element("choose").disabled = busy;
    element("camera-choose").disabled = busy;
    element("replace").disabled = busy;
    element("camera-replace").disabled = busy;
    element("clear").disabled = false;
    element("reconnect").disabled = busy || connecting;
    element("reconnect").textContent = connecting ? "正在连接…" : "重新连接";
    element("result-zone").setAttribute("aria-busy", String(busy || reading));
  }

  function setConnection(online: boolean, message: string): void {
    const node = element("connection");
    if (node.textContent !== message) {
      node.textContent = message;
    }
    node.className = "connection " + (online ? "connected" : "disconnected");
    element("reconnect").hidden = online;
  }

  function syncModelInfoInResult(): void {
    element("result-model-version").textContent = currentModelVersion;
    element("result-model-status").textContent = currentModelStatus;
    element("step-final-model").textContent =
      `模型版本：${currentModelVersion} · 状态：${currentModelStatus}`;
  }

  function applyRuntimeInfo(model: ModelsMetadata["models"][number] | undefined): void {
    currentModelVersion = ModelStatus
      ? ModelStatus.modelVersionLabel(model ? model.version : undefined) : "未知";
    currentModelTraining = ModelStatus
      ? ModelStatus.trainingDatasetLabel(model ? model.training_dataset : undefined) : "未提供";
    currentModelDevice = ModelStatus
      ? ModelStatus.deviceLabel(model ? model.device : undefined) : "未提供";
    currentModelStatus = ModelStatus
      ? ModelStatus.statusLabel(model ? model.status : undefined) : "未知";
    element("runtime-version").textContent = currentModelVersion;
    element("runtime-training").textContent = currentModelTraining;
    element("runtime-device").textContent = currentModelDevice;
    element("runtime-status").textContent = currentModelStatus;
    syncModelInfoInResult();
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
      const metadata = JSON.parse(await response.text()) as ModelsMetadata;
      applyRuntimeMetadata(metadata, seq);
    } catch {
      // Silent refresh: keep existing runtime info and never alter result or queue state.
    } finally {
      clearTimeout(timeout);
    }
  }

  function withRecoveryHint(message: string, hint: string): string {
    const trimmed = message.trim();
    if (!trimmed) {
      return hint;
    }
    return /[。！？.!?]$/.test(trimmed) ? trimmed + hint : `${trimmed}。${hint}`;
  }

  function reasonHint(reason: string | undefined): string {
    if (reason && typeof REASON_HINTS[reason] === "string") {
      return REASON_HINTS[reason];
    }
    return UNKNOWN_REASON_HINT;
  }

  function reasonCode(reason: string | undefined): string {
    return reason && reason.length > 0 ? reason : "未提供";
  }

  function labelDisplay(label: OutcomeLabel): string {
    if (label === "wearing_goggles") {
      return "佩戴护目镜";
    }
    if (label === "not_wearing_goggles") {
      return "未佩戴护目镜";
    }
    return "无法判断";
  }

  function formatPercent(score: number): string {
    return `${Math.round(score * 100)}%`;
  }

  function probabilitySummary(result: Prediction): string {
    if (!result.probabilities) {
      return "本次未返回概率";
    }
    return `佩戴概率 ${formatPercent(result.probabilities.wearing_goggles)}`
      + `（未佩戴 ${formatPercent(result.probabilities.not_wearing_goggles)}）`;
  }

  function formatThreshold(value: number): string {
    const scaled = value * 100;
    if (Math.abs(scaled - Math.round(scaled)) < 1e-9) {
      return value.toFixed(2);
    }
    return String(Number(value.toFixed(4)));
  }

  function formatThresholds(thresholds: Thresholds): string {
    return `佩戴判定阈值 ${formatThreshold(thresholds.wearing)}`
      + ` / 未佩戴 ${formatThreshold(thresholds.not_wearing)}`
      + ` / 反向强佩戴保护 ${formatThreshold(thresholds.reverse_wearing_protection)}`;
  }

  function clampBox(box: Box | null, size: { width: number; height: number }): Box | null {
    if (!box) {
      return null;
    }
    const x1 = Math.max(0, Math.min(size.width, box[0]));
    const y1 = Math.max(0, Math.min(size.height, box[1]));
    const x2 = Math.max(0, Math.min(size.width, box[2]));
    const y2 = Math.max(0, Math.min(size.height, box[3]));
    if (!(x2 > x1) || !(y2 > y1)) {
      return null;
    }
    return [x1, y1, x2, y2];
  }

  function computeContainRect(container: RectLike, imageWidth: number, imageHeight: number): RectLike {
    if (!(container.width > 0) || !(container.height > 0) || !(imageWidth > 0) || !(imageHeight > 0)) {
      return { left: container.left, top: container.top, width: 0, height: 0 };
    }
    const scale = Math.min(container.width / imageWidth, container.height / imageHeight);
    const width = imageWidth * scale;
    const height = imageHeight * scale;
    return {
      left: container.left + (container.width - width) / 2,
      top: container.top + (container.height - height) / 2,
      width,
      height,
    };
  }

  function mapBoxToStage(
    box: Box,
    boxImageSize: { width: number; height: number },
    naturalSize: { width: number; height: number },
    container: RectLike,
  ): RectLike | null {
    const clamped = clampBox(box, boxImageSize);
    if (!clamped) {
      return null;
    }
    const display = computeContainRect(container, naturalSize.width, naturalSize.height);
    if (!(display.width > 0) || !(display.height > 0)) {
      return null;
    }
    const renderImageW = naturalSize.width > 0 ? naturalSize.width : boxImageSize.width;
    const renderImageH = naturalSize.height > 0 ? naturalSize.height : boxImageSize.height;
    const sx = display.width / renderImageW;
    const sy = display.height / renderImageH;
    const offsetX = display.left - container.left;
    const offsetY = display.top - container.top;
    const scaleX = sx * (renderImageW / boxImageSize.width);
    const scaleY = sy * (renderImageH / boxImageSize.height);
    return {
      left: offsetX + clamped[0] * scaleX,
      top: offsetY + clamped[1] * scaleY,
      width: (clamped[2] - clamped[0]) * scaleX,
      height: (clamped[3] - clamped[1]) * scaleY,
    };
  }

  function clearOverlay(): void {
    const overlay = element("overlay");
    if (!overlay) {
      return;
    }
    overlay.replaceChildren();
    overlay.setAttribute("viewBox", "0 0 1 1");
  }

  function appendOverlayRect(
    overlay: SVGSVGElement,
    box: Box,
    result: Prediction,
    container: RectLike,
    kind: "face" | "eye",
  ): void {
    const natural = {
      width: imageNaturalWidth > 0 ? imageNaturalWidth : result.image_size.width,
      height: imageNaturalHeight > 0 ? imageNaturalHeight : result.image_size.height,
    };
    const mapped = mapBoxToStage(box, result.image_size, natural, container);
    if (!mapped) {
      return;
    }
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", mapped.left.toFixed(2));
    rect.setAttribute("y", mapped.top.toFixed(2));
    rect.setAttribute("width", mapped.width.toFixed(2));
    rect.setAttribute("height", mapped.height.toFixed(2));
    rect.setAttribute("rx", "2");
    rect.setAttribute("class", `overlay-box overlay-box--${kind}`);
    rect.setAttribute("data-box", kind);
    rect.setAttribute("vector-effect", "non-scaling-stroke");
    overlay.append(rect);
  }

  function renderOverlay(): void {
    const overlay = element("overlay");
    if (!overlay) {
      return;
    }
    overlay.replaceChildren();
    overlay.setAttribute("viewBox", "0 0 1 1");
    if (!currentResult || (!faceBox && !eyeBox)) {
      return;
    }
    const showFace = Boolean(faceBox) && element("toggle-face").checked;
    const showEye = Boolean(eyeBox) && element("toggle-eye").checked;
    if (!showFace && !showEye) {
      return;
    }
    const stageRect = element("preview-stage").getBoundingClientRect();
    const container: RectLike = {
      left: stageRect.left,
      top: stageRect.top,
      width: stageRect.width,
      height: stageRect.height,
    };
    if (!(container.width > 0) || !(container.height > 0)) {
      return;
    }
    overlay.setAttribute("viewBox", `0 0 ${container.width} ${container.height}`);
    overlay.setAttribute("preserveAspectRatio", "none");
    if (showEye && eyeBox) {
      appendOverlayRect(overlay, eyeBox, currentResult, container, "eye");
    }
    if (showFace && faceBox) {
      appendOverlayRect(overlay, faceBox, currentResult, container, "face");
    }
  }

  function updateBoxNote(): void {
    const note = element("box-note");
    if (!currentResult) {
      note.textContent = "识别后可切换显示真实定位框。";
      return;
    }
    const hasFace = Boolean(faceBox);
    const hasEye = Boolean(eyeBox);
    if (!hasFace && !hasEye) {
      note.textContent = "本次结果未返回人脸框或眼周区域。";
    } else if (!hasFace) {
      note.textContent = "本次结果未返回人脸框，仅显示眼周区域。";
    } else if (!hasEye) {
      note.textContent = "本次结果未返回眼周区域，仅显示人脸框。";
    } else {
      note.textContent = "仅切换叠加显示，不改变识别结果。";
    }
  }

  function updateDownloadState(): void {
    const button = element("download-boxed");
    const note = element("download-note");
    if (!currentResult) {
      button.disabled = true;
      note.textContent = "识别后可下载带框结果图。";
      return;
    }
    const hasFace = Boolean(faceBox);
    const hasEye = Boolean(eyeBox);
    if (!hasFace && !hasEye) {
      button.disabled = true;
      note.textContent = "本次结果未返回定位框，无法生成带框图片。";
      return;
    }
    const showFace = hasFace && element("toggle-face").checked;
    const showEye = hasEye && element("toggle-eye").checked;
    if (!showFace && !showEye) {
      button.disabled = true;
      note.textContent = "请先开启至少一个真实定位框。";
      return;
    }
    button.disabled = false;
    note.textContent = "按原图分辨率导出带框 PNG。";
  }

  function revokePatchURL(): void {
    if (patchURL) {
      URL.revokeObjectURL(patchURL);
      patchURL = null;
    }
  }

  function setOutcomeClass(outcome: string): void {
    const card = element("result-card");
    card.dataset.outcome = outcome;
    const classes = [
      "is-empty", "is-busy", "is-wearing", "is-not-wearing",
      "is-uncertain", "is-error", "is-cancelled",
    ];
    card.classList.remove(...classes);
    card.classList.add("is-" + outcome);
  }

  function resetResultData(): void {
    currentResult = null;
    faceBox = null;
    eyeBox = null;
    revokePatchURL();
    clearOverlay();
    element("visual-tools").hidden = true;
    const faceToggle = element("toggle-face");
    const eyeToggle = element("toggle-eye");
    faceToggle.disabled = true;
    faceToggle.checked = false;
    eyeToggle.disabled = true;
    eyeToggle.checked = false;
    updateBoxNote();
    updateDownloadState();

    element("result-zone").removeAttribute("data-label");
    element("probability-block").hidden = true;
    element("probability-summary").textContent = "";
    element("probability-bars").hidden = true;
    for (const prefix of ["wearing", "not-wearing"]) {
      element(prefix + "-score").textContent = "—";
      const bar = element(prefix + "-bar");
      bar.style.removeProperty("--score");
      bar.classList.remove("is-selected");
      bar.setAttribute("aria-valuenow", "0");
    }
    element("reason-line").hidden = true;
    element("reason-code").textContent = "";
    element("thresholds-line").hidden = true;
    element("thresholds-line").textContent = "";
    element("result-meta").hidden = true;
    element("dimensions").textContent = "";
    element("timing").textContent = "";
    element("device").textContent = "";
    element("result-model-version").textContent = "";
    element("result-model-status").textContent = "";

    element("steps").open = false;
    element("steps").hidden = true;
    element("steps").setAttribute("aria-disabled", "true");
    element("steps-hint").hidden = true;
    element("steps-hint").textContent = "";
    element("step-preview").removeAttribute("src");
    element("step-detect-summary").textContent = "";
    element("step-face-box").textContent = "";
    element("step-eye-box").textContent = "";
    const patchImage = element("eye-patch");
    patchImage.removeAttribute("src");
    patchImage.hidden = true;
    element("eye-patch-missing").hidden = false;
    element("eye-patch-missing").textContent = "本次未生成/未提供眼部裁片";
    element("eye-patch-meta").textContent = "";
    element("step-classify-summary").textContent = "";
    element("step-probabilities").textContent = "";
    element("step-reason").textContent = "";
    element("step-thresholds").textContent = "";
    element("step-final-label").textContent = "";
    element("step-final-reason").textContent = "";
    element("step-final-meta").textContent = "";
    element("step-final-model").textContent = "";
  }

  function showEmptyResult(): void {
    resetResultData();
    setOutcomeClass("empty");
    element("result-zone").dataset.state = "empty";
    element("result-state").dataset.tone = "idle";
    element("result-state").textContent = "";
    element("result-state").hidden = true;
    element("result-title").textContent = "";
    element("result-description").textContent = file
      ? "点击“开始识别”查看结果。"
      : "提交照片后，这里会显示识别结果。";
  }

  function showBusyResult(): void {
    resetResultData();
    setOutcomeClass("busy");
    element("result-zone").dataset.state = "busy";
    element("result-state").dataset.tone = "busy";
    element("result-state").textContent = "识别中";
    element("result-state").hidden = false;
    element("result-title").textContent = "正在识别";
    element("result-description").textContent = "首次识别需加载模型，请稍候。";
  }

  function showCancelledResult(): void {
    resetResultData();
    setOutcomeClass("cancelled");
    element("result-zone").dataset.state = "cancelled";
    element("result-state").dataset.tone = "idle";
    element("result-state").textContent = "已取消";
    element("result-state").hidden = false;
    element("result-title").textContent = "已取消识别";
    element("result-description").textContent = "照片已保留，可重新提交。";
  }

  function showErrorResult(title: string, description: string, tone: string, stateText: string): void {
    resetResultData();
    setOutcomeClass("error");
    element("result-state").hidden = false;
    element("result-zone").dataset.state = "error";
    element("result-state").dataset.tone = tone;
    element("result-state").textContent = stateText;
    element("result-title").textContent = title;
    element("result-description").textContent = description;
  }

  function createPatchURL(patch: EyePatch): string | null {
    try {
      const binary = atob(patch.base64);
      if (binary.length === 0 || binary.length > MAX_PATCH_BYTES) {
        return null;
      }
      const bytes = new Uint8Array(binary.length);
      for (let index = 0; index < binary.length; index += 1) {
        bytes[index] = binary.charCodeAt(index);
      }
      const blob = new Blob([bytes], { type: "image/png" });
      return URL.createObjectURL(blob);
    } catch {
      return null;
    }
  }

  function configureVisualResult(result: Prediction): void {
    faceBox = result.face_box ? clampBox(result.face_box, result.image_size) : null;
    eyeBox = result.eye_region_box ? clampBox(result.eye_region_box, result.image_size) : null;
    const faceToggle = element("toggle-face");
    const eyeToggle = element("toggle-eye");
    faceToggle.disabled = !faceBox;
    faceToggle.checked = Boolean(faceBox);
    eyeToggle.disabled = !eyeBox;
    eyeToggle.checked = Boolean(eyeBox);
    updateBoxNote();
    renderOverlay();
    updateDownloadState();
  }

  function renderResult(result: Prediction): void {
    resetResultData();
    currentResult = result;
    faceBox = result.face_box ? clampBox(result.face_box, result.image_size) : null;
    eyeBox = result.eye_region_box ? clampBox(result.eye_region_box, result.image_size) : null;

    const wearing = result.label === "wearing_goggles";
    const notWearing = result.label === "not_wearing_goggles";
    const uncertain = result.label === "unable_to_determine";
    const outcome = wearing ? "wearing" : notWearing ? "not-wearing" : "uncertain";
    setOutcomeClass(outcome);
    element("result-zone").dataset.state = wearing ? "positive" : notWearing ? "negative" : "uncertain";
    element("result-zone").dataset.label = result.label;
    element("result-state").dataset.tone = wearing ? "ok" : notWearing ? "warn" : "idle";
    element("result-state").textContent = uncertain ? "无法判断" : "识别完成";
    element("result-state").hidden = false;
    element("result-title").textContent = labelDisplay(result.label);
    element("result-description").textContent = reasonHint(result.reason);

    const probabilities = result.probabilities;
    element("probability-block").hidden = false;
    element("probability-summary").textContent = probabilitySummary(result);
    element("probability-bars").hidden = !probabilities;
    for (const [prefix, key] of [
      ["wearing", "wearing_goggles"],
      ["not-wearing", "not_wearing_goggles"],
    ] as const) {
      const score = probabilities ? probabilities[key] : null;
      const bar = element(prefix + "-bar");
      if (score === null) {
        element(prefix + "-score").textContent = "—";
        bar.style.removeProperty("--score");
        bar.classList.remove("is-selected");
        bar.setAttribute("aria-valuenow", "0");
      } else {
        const percent = Math.round(score * 100);
        element(prefix + "-score").textContent = formatPercent(score);
        bar.style.setProperty("--score", (score * 100).toFixed(1) + "%");
        bar.classList.toggle("is-selected", result.label === key);
        bar.setAttribute("aria-valuenow", String(percent));
      }
    }
    element("reason-code").textContent = reasonCode(result.reason);
    element("reason-line").hidden = false;
    if (result.thresholds) {
      element("thresholds-line").textContent = formatThresholds(result.thresholds);
      element("thresholds-line").hidden = false;
    } else {
      element("thresholds-line").textContent = "";
      element("thresholds-line").hidden = true;
    }

    element("dimensions").textContent = `${result.image_size.width} × ${result.image_size.height} px`;
    element("timing").textContent = `${result.elapsed_ms} ms`;
    element("device").textContent = result.device;
    element("result-meta").hidden = false;
    syncModelInfoInResult();

    element("steps-hint").hidden = true;
    element("steps-hint").textContent = "";
    element("steps").hidden = false;
    element("steps").setAttribute("aria-disabled", "false");
    if (previewURL) {
      element("step-preview").src = previewURL;
    }
    if (faceBox) {
      element("step-detect-summary").textContent = "已定位唯一人脸。";
      element("step-face-box").textContent = `face_box：[${faceBox.join(", ")}]`;
    } else {
      element("step-detect-summary").textContent =
        `未定位到唯一人脸（原因：${reasonCode(result.reason)}）。`;
      element("step-face-box").textContent = "face_box：null（未返回真实人脸框）";
    }
    if (eyeBox) {
      element("step-eye-box").textContent = `eye_region_box：[${eyeBox.join(", ")}]`;
    } else {
      element("step-eye-box").textContent = "eye_region_box：null（未返回真实眼周区域）";
    }

    const patchImage = element("eye-patch");
    if (result.eye_patch) {
      patchURL = createPatchURL(result.eye_patch);
    } else {
      patchURL = null;
    }
    if (patchURL && result.eye_patch) {
      patchImage.src = patchURL;
      patchImage.hidden = false;
      element("eye-patch-missing").hidden = true;
      element("eye-patch-meta").textContent =
        `${result.eye_patch.width} × ${result.eye_patch.height} · PNG`;
    } else {
      patchImage.removeAttribute("src");
      patchImage.hidden = true;
      element("eye-patch-missing").hidden = false;
      element("eye-patch-missing").textContent = "本次未生成/未提供眼部裁片";
      element("eye-patch-meta").textContent = "";
    }

    element("step-classify-summary").textContent = probabilities
      ? "模型返回两类概率。"
      : "本次未返回概率。";
    element("step-probabilities").textContent = probabilitySummary(result);
    element("step-reason").textContent =
      `原因代码：${reasonCode(result.reason)}。${reasonHint(result.reason)}`;
    element("step-thresholds").textContent = result.thresholds
      ? `判定阈值：${formatThresholds(result.thresholds)}`
      : "本次未返回阈值信息。";

    element("step-final-label").textContent = labelDisplay(result.label);
    element("step-final-reason").textContent = `reason：${reasonCode(result.reason)}`;
    element("step-final-meta").textContent =
      `${result.elapsed_ms} ms · ${result.device} · ${result.image_size.width} × ${result.image_size.height} px`;
    syncModelInfoInResult();

    configureVisualResult(result);
    element("visual-tools").hidden = false;
  }

  function syncSelectionUi(): void {
    const filled = Boolean(file);
    element("empty-preview").hidden = filled;
    element("image-preview").hidden = !filled;
    element("file-info").hidden = !filled;
    element("visual-tools").hidden = !(filled && currentResult);
    element("image-tools").hidden = !filled;
    element("dropzone").dataset.mode = filled ? "filled" : "empty";
    if (!filled) {
      element("preview").removeAttribute("src");
    }
  }

  function cancelRequest(): void {
    requestId += 1;
    if (controller) {
      controller.abort();
      controller = null;
    }
    busy = false;
    ahead = 0;
  }

  function showSelectionError(message: string): void {
    selectionId += 1;
    cancelRequest();
    reading = false;
    showEmptyResult();
    const full = file ? message + " 已保留原图，请重新选择。" : message;
    element("error").textContent = full;
    element("error").hidden = false;
    syncSelectionUi();
    updateControls();
  }

  function clearSelection(focusChoose: boolean): void {
    selectionId += 1;
    cancelRequest();
    reading = false;
    connectionError = false;
    file = null;
    imageNaturalWidth = 0;
    imageNaturalHeight = 0;
    element("preview").removeAttribute("src");
    if (previewURL) {
      URL.revokeObjectURL(previewURL);
      previewURL = null;
    }
    element("filename").textContent = "";
    element("file-details").textContent = "";
    element("error").textContent = "";
    element("error").hidden = true;
    element("dropzone").classList.remove("is-dragging");
    showEmptyResult();
    syncSelectionUi();
    updateControls();
    if (focusChoose) {
      element("choose").focus();
    }
  }

  function supportedFile(candidate: File): boolean {
    return acceptedTypes.has(candidate.type) || acceptedExtension.test(candidate.name);
  }

  function safeFileName(name: string): string {
    const parts = name.split(/[\\/]/);
    const base = parts[parts.length - 1] || "";
    return base.length > 0 ? base : "未命名图片";
  }

  async function selectFile(nextFile: File | null): Promise<void> {
    const current = ++selectionId;
    cancelRequest();
    reading = false;
    if (!nextFile) {
      clearSelection(false);
      return;
    }
    showEmptyResult();
    if (!supportedFile(nextFile) || nextFile.size === 0) {
      showSelectionError("仅支持完整的静态 JPG、PNG、BMP、WebP 图片（单张，且不能为空文件），请重新选择。");
      return;
    }
    if (nextFile.size > maxUploadBytes) {
      showSelectionError(
        `图片超过上传上限（${formatLimitMiB(maxUploadBytes)} MiB），请先压缩或缩小图片后重试。`,
      );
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
      imageNaturalWidth = candidate.naturalWidth;
      imageNaturalHeight = candidate.naturalHeight;
      reading = false;
      const preview = element("preview");
      preview.src = previewURL;
      preview.width = candidate.naturalWidth;
      preview.height = candidate.naturalHeight;
      element("filename").textContent = safeFileName(file.name);
      element("file-details").textContent =
        `${candidate.naturalWidth} × ${candidate.naturalHeight} px · ${(file.size / 1024).toFixed(1)} KiB`;
      element("error").textContent = "";
      element("error").hidden = true;
      showEmptyResult();
      syncSelectionUi();
      updateControls();
    } catch {
      if (current === selectionId) {
        reading = false;
        showSelectionError("图片无法预览，请检查文件是否完整，或重新导出为静态图片。");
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

  function acceptFiles(files: File[], kind: "select" | "drop" | "paste"): void {
    if (files.length === 0) {
      if (kind === "paste") {
        showSelectionError("剪贴板中没有可用的图片，请复制一张静态图片后再按 Ctrl+V 粘贴。");
      } else if (kind === "drop") {
        showSelectionError("未检测到图片文件，请拖入一张静态 JPG、PNG、BMP 或 WebP 照片。");
      }
      return;
    }
    if (files.length > 1) {
      showSelectionError("仅支持单张图片，请一次只选择、拖入或粘贴一张照片。");
      return;
    }
    void selectFile(files[0]);
  }

  function filesFromInput(input: HTMLInputElement): File[] {
    const files: File[] = [];
    if (input.files) {
      for (let index = 0; index < input.files.length; index += 1) {
        const item = input.files[index];
        if (item) {
          files.push(item);
        }
      }
    }
    input.value = "";
    return files;
  }

  function filesFromClipboard(data: DataTransfer | null | undefined): File[] {
    const files: File[] = [];
    if (!data) {
      return files;
    }
    if (data.files && data.files.length > 0) {
      for (let index = 0; index < data.files.length; index += 1) {
        const item = data.files[index];
        if (item) {
          files.push(item);
        }
      }
      return files;
    }
    if (data.items) {
      for (let index = 0; index < data.items.length; index += 1) {
        const item = data.items[index];
        if (item && item.kind === "file" && typeof item.getAsFile === "function") {
          const extracted = item.getAsFile();
          if (extracted) {
            files.push(extracted);
          }
        }
      }
    }
    return files;
  }

  function extractErrorMessage(text: string): string {
    const trimmed = text.trim();
    if (!trimmed) {
      return "";
    }
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const detail = (parsed as Record<string, unknown>).error;
        if (typeof detail === "string" && detail.trim()) {
          return detail.trim();
        }
      }
    } catch {
      // Plain-text error body; use it directly below.
    }
    return trimmed.length > 300 ? trimmed.slice(0, 300) : trimmed;
  }

  async function watchQueue(
    id: string,
    signal: AbortSignal,
    currentRequest: number,
    currentSelection: number,
  ): Promise<void> {
    while (!signal.aborted) {
      await new Promise((resolve) => setTimeout(resolve, 750));
      if (signal.aborted || currentRequest !== requestId || currentSelection !== selectionId || !busy) {
        return;
      }
      try {
        const response = await fetch("/api/queue", {
          headers: { "X-Queue-Id": id },
          signal,
        });
        if (!response.ok) {
          continue;
        }
        const payload = JSON.parse(await response.text()) as { ahead?: unknown };
        if (signal.aborted || currentRequest !== requestId || currentSelection !== selectionId || !busy) {
          return;
        }
        const aheadValue = payload ? payload.ahead : null;
        if (typeof aheadValue !== "number" || !Number.isInteger(aheadValue) || aheadValue < 0) {
          continue;
        }
        ahead = aheadValue;
        if (ahead === 0) {
          element("result-zone").dataset.state = "busy";
          element("result-state").textContent = "识别中";
          element("result-title").textContent = "正在识别";
          element("result-description").textContent = "请保持页面打开，完成后自动显示结果。";
          updateControls();
          return;
        }
        element("result-zone").dataset.state = "busy";
        element("result-state").textContent = "排队中";
        element("result-title").textContent = `前方还有 ${ahead} 个任务`;
        element("result-description").textContent = "轮到你时会自动开始，可随时取消。";
        updateControls();
      } catch {
        // A failed status lookup must not interrupt the original prediction.
      }
    }
  }

  async function predict(): Promise<void> {
    if (!file || !metadataReady || busy || reading || connecting) {
      return;
    }
    const current = ++requestId;
    const selected = selectionId;
    const activeController = new AbortController();
    controller = activeController;
    const queueId = Array.from(crypto.getRandomValues(new Uint8Array(16)),
      (byte) => byte.toString(16).padStart(2, "0")).join("");
    busy = true;
    ahead = 0;
    connectionError = false;
    showBusyResult();
    updateControls();
    try {
      void watchQueue(queueId, activeController.signal, current, selected);
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": file.type || "application/octet-stream",
          "X-Model-Id": "yolo_two_stage",
          "X-Queue-Id": queueId,
        },
        body: file,
        signal: activeController.signal,
      });
      if (current !== requestId || selected !== selectionId) {
        return;
      }
      if (response.status === 503 || response.status === 429) {
        const limited = response.status === 429;
        let serverError = "";
        if (!limited) {
          const raw = await response.text().catch(() => "");
          serverError = extractErrorMessage(raw);
        }
        if (current !== requestId || selected !== selectionId) {
          return;
        }
        setConnection(true, serviceName + "已连接");
        const timedOut = /超时|已超过/.test(serverError);
        const title = limited ? "请求过于频繁" : timedOut ? "排队超时" : "识别服务繁忙";
        const message = limited
          ? "同一网络请求较多，请稍后重新识别。"
          : serverError || "当前识别服务繁忙，请稍后重新识别。";
        showErrorResult(
          title,
          withRecoveryHint(message, "当前图片已保留，可稍后点击“重新识别”。"),
          "warn",
          limited ? "请求过于频繁" : "请稍候",
        );
        return;
      }
      const rawText = await response.text();
      if (current !== requestId || selected !== selectionId) {
        return;
      }
      if (!response.ok) {
        const detail = extractErrorMessage(rawText);
        throw new Error(detail || `识别失败（HTTP ${response.status}），请稍后重试。`);
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        throw new SyntaxError("invalid json");
      }
      if (!isPrediction(parsed)) {
        throw new Error("识别结果格式无效，未显示佩戴结论。");
      }
      setConnection(true, serviceName + "已连接");
      renderResult(parsed);
      void refreshRuntimeInfo();
    } catch (error) {
      const failure = error as { name?: string; message?: string };
      if (failure.name === "AbortError") {
        return;
      }
      if (current !== requestId || selected !== selectionId) {
        return;
      }
      connectionError = error instanceof TypeError;
      const message = connectionError
        ? "无法连接识别服务或请求超时。请检查网络，点击“重新连接”后再试。"
        : error instanceof SyntaxError
          ? "服务返回内容无法读取，请稍后点击“重新识别”。"
          : failure.message || "本次识别失败，请稍后再试。";
      showErrorResult(
        "本次未完成识别",
        withRecoveryHint(message, "当前图片已保留，可点击“重新识别”。"),
        "danger",
        "未完成",
      );
      if (connectionError) {
        setConnection(false, serviceName + "连接中断");
      }
    } finally {
      if (current === requestId) {
        activeController.abort();
        if (controller === activeController) {
          controller = null;
        }
        ahead = 0;
        busy = false;
        updateControls();
      }
    }
  }

  function cancelActive(): void {
    if (!busy) {
      return;
    }
    cancelRequest();
    showCancelledResult();
    updateControls();
  }

  function currentTheme(): "light" | "dark" {
    const root = document.documentElement;
    return root && root.dataset && root.dataset.theme === "dark" ? "dark" : "light";
  }

  function hexToRgba(hex: string, alpha: number): string {
    const clean = hex.replace("#", "");
    const red = parseInt(clean.slice(0, 2), 16);
    const green = parseInt(clean.slice(2, 4), 16);
    const blue = parseInt(clean.slice(4, 6), 16);
    return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
  }

  function drawOverlayBox(
    context: CanvasRenderingContext2D,
    box: Box,
    imageSize: { width: number; height: number },
    targetWidth: number,
    targetHeight: number,
    color: string,
    lineWidth: number,
    fill: boolean,
  ): void {
    const clamped = clampBox(box, imageSize);
    if (!clamped) {
      return;
    }
    const scaleX = targetWidth / imageSize.width;
    const scaleY = targetHeight / imageSize.height;
    const x = clamped[0] * scaleX;
    const y = clamped[1] * scaleY;
    const width = (clamped[2] - clamped[0]) * scaleX;
    const height = (clamped[3] - clamped[1]) * scaleY;
    context.save();
    context.lineWidth = lineWidth;
    context.strokeStyle = color;
    if (fill) {
      context.fillStyle = hexToRgba(color, 0.14);
      context.fillRect(x, y, width, height);
    }
    context.strokeRect(x, y, width, height);
    context.restore();
  }

  function triggerDownload(url: string, filename: string): void {
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.setAttribute("rel", "noopener");
    const body = document.body;
    if (body && typeof body.appendChild === "function") {
      body.appendChild(link);
    }
    link.click();
    if (body && typeof body.removeChild === "function") {
      body.removeChild(link);
    }
  }

  function handleDownloadBoxed(): void {
    if (!currentResult || !file || !previewURL) {
      updateDownloadState();
      return;
    }
    const result = currentResult;
    const showFace = Boolean(faceBox) && element("toggle-face").checked;
    const showEye = Boolean(eyeBox) && element("toggle-eye").checked;
    if (!showFace && !showEye) {
      updateDownloadState();
      return;
    }
    const width = imageNaturalWidth || result.image_size.width;
    const height = imageNaturalHeight || result.image_size.height;
    if (!(width > 0) || !(height > 0)) {
      return;
    }
    const note = element("download-note");
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
    if (!context) {
      note.textContent = "当前浏览器无法生成带框图片，请更新浏览器后重试。";
      return;
    }
    try {
      context.drawImage(element("preview"), 0, 0, width, height);
    } catch {
      note.textContent = "读取当前图片失败，请重新选择照片后再试。";
      return;
    }
    const colors = BOX_COLORS[currentTheme()];
    const lineWidth = Math.max(2, Math.round(Math.min(width, height) * 0.006));
    if (showEye && eyeBox) {
      drawOverlayBox(context, eyeBox, result.image_size, width, height, colors.eye, lineWidth, true);
    }
    if (showFace && faceBox) {
      drawOverlayBox(context, faceBox, result.image_size, width, height, colors.face, lineWidth, false);
    }
    if (typeof canvas.toBlob !== "function") {
      note.textContent = "当前浏览器无法导出 PNG，请更新浏览器后重试。";
      return;
    }
    const tokenSelection = selectionId;
    const tokenRequest = requestId;
    canvas.toBlob((blob: Blob | null) => {
      if (tokenSelection !== selectionId || tokenRequest !== requestId || !currentResult) {
        return;
      }
      if (!blob) {
        note.textContent = "生成带框图片失败，请点击重试。";
        return;
      }
      const url = URL.createObjectURL(blob);
      activeDownloadURLs.add(url);
      const filename = `goggles-result-${Date.now()}.png`;
      triggerDownload(url, filename);
      setTimeout(() => {
        if (activeDownloadURLs.has(url)) {
          URL.revokeObjectURL(url);
          activeDownloadURLs.delete(url);
        }
      }, 1000);
    }, "image/png");
  }

  async function connect(): Promise<void> {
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
      const response = await fetch("/api/models", {
        cache: "no-store",
        signal: timeoutController.signal,
      });
      if (!response.ok) {
        throw new Error("service not ready");
      }
      const metadata = JSON.parse(await response.text()) as ModelsMetadata;
      const models = metadata && Array.isArray(metadata.models) ? metadata.models : [];
      const model = models.find((item) => item && item.id === "yolo_two_stage");
      if (!model) {
        throw new Error("missing model");
      }
      runtimeSeq += 1;
      applyRuntimeInfo(model);
      if (isSafeInteger(metadata.max_upload_bytes) && metadata.max_upload_bytes > 0) {
        maxUploadBytes = metadata.max_upload_bytes;
      }
      updateFormatsText();
      serviceName = metadata.server_preview || externalEntry ? "服务器" : "本机服务";
      element("processing-note").textContent = metadata.server_preview || externalEntry
        ? "点击“开始识别”后上传，仅在服务器内存中处理"
        : "图片仅在本机处理";
      metadataReady = true;
      setConnection(true, serviceName + "已连接");
      if (connectionError) {
        connectionError = false;
        if (element("result-zone").dataset.state === "error") {
          showEmptyResult();
        }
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

  function resetForUnload(): void {
    selectionId += 1;
    cancelRequest();
    reading = false;
    connectionError = false;
    file = null;
    imageNaturalWidth = 0;
    imageNaturalHeight = 0;
    element("preview").removeAttribute("src");
    if (previewURL) {
      URL.revokeObjectURL(previewURL);
      previewURL = null;
    }
    for (const url of activeDownloadURLs) {
      URL.revokeObjectURL(url);
    }
    activeDownloadURLs.clear();
    element("filename").textContent = "";
    element("file-details").textContent = "";
    element("error").textContent = "";
    element("error").hidden = true;
    element("dropzone").classList.remove("is-dragging");
    showEmptyResult();
    syncSelectionUi();
    updateControls();
  }

  element("choose").addEventListener("click", () => element("file").click());
  element("camera-choose").addEventListener("click", () => element("camera-input").click());
  element("replace").addEventListener("click", () => element("file").click());
  element("camera-replace").addEventListener("click", () => element("camera-input").click());
  element("clear").addEventListener("click", () => clearSelection(true));
  for (const id of ["file", "camera-input"] as const) {
    element(id).addEventListener("change", (event) => {
      const input = event.target as HTMLInputElement;
      const selected = filesFromInput(input);
      if (selected.length === 0) {
        return;
      }
      if (selected.length > 1) {
        showSelectionError("仅支持单张图片，请一次只选择一张照片。");
        return;
      }
      void selectFile(selected[0]);
    });
  }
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
    const transfer = event.dataTransfer;
    const files: File[] = [];
    if (transfer && transfer.files) {
      for (let index = 0; index < transfer.files.length; index += 1) {
        const item = transfer.files[index];
        if (item) {
          files.push(item);
        }
      }
    }
    acceptFiles(files, "drop");
  });
  for (const type of ["dragover", "drop"]) {
    window.addEventListener(type, (event) => event.preventDefault());
  }
  document.addEventListener("paste", (event) => {
    const clipboard = (event as ClipboardEvent).clipboardData;
    if (!clipboard) {
      return;
    }
    event.preventDefault();
    acceptFiles(filesFromClipboard(clipboard), "paste");
  });
  element("predict").addEventListener("click", () => {
    void predict();
  });
  element("cancel").addEventListener("click", () => cancelActive());
  for (const id of ["toggle-face", "toggle-eye"] as const) {
    element(id).addEventListener("change", () => {
      renderOverlay();
      updateDownloadState();
    });
  }
  element("download-boxed").addEventListener("click", () => handleDownloadBoxed());
  element("steps-summary").addEventListener("click", (event) => {
    if (!currentResult) {
      event.preventDefault();
      element("steps").open = false;
      element("steps-hint").hidden = true;
      element("steps-hint").textContent = "";
    }
  });
  element("reconnect").addEventListener("click", () => {
    void connect();
  });
  element("preview").addEventListener("load", () => renderOverlay());
  window.addEventListener("resize", () => renderOverlay());
  window.addEventListener("pagehide", () => resetForUnload());
  if (typeof ResizeObserver !== "undefined") {
    overlayResizeObserver = new ResizeObserver(() => renderOverlay());
    overlayResizeObserver.observe(element("preview-stage"));
  }

  updateFormatsText();
  element("error").hidden = true;
  showEmptyResult();
  syncSelectionUi();
  updateControls();
  void connect();
})();
