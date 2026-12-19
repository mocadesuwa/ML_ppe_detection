"use strict";

(() => {
  interface Elements {
    connection: HTMLElement;
    reconnect: HTMLButtonElement;
    "processing-note": HTMLElement;
    dropzone: HTMLElement;
    choose: HTMLButtonElement;
    "empty-preview": HTMLElement;
    "image-preview": HTMLElement;
    preview: HTMLImageElement;
    filename: HTMLElement;
    "file-details": HTMLElement;
    replace: HTMLButtonElement;
    clear: HTMLButtonElement;
    file: HTMLInputElement;
    error: HTMLElement;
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
    workspace: HTMLElement;
    "empty-hint": HTMLElement;
    formats: HTMLElement;
    "file-info": HTMLElement;
    "image-tools": HTMLElement;
    "video-tools": HTMLElement;
    "video-options": HTMLElement;
    "video-local-note": HTMLElement;
    "result-image-panel": HTMLElement;
    "result-video-panel": HTMLElement;
    "result-heading-title": HTMLElement;
    "result-heading-icon": SVGUseElement;
    "video-preview": HTMLElement;
    "video-player": HTMLVideoElement;
    "video-face-overlay": HTMLElement;
    "video-face-box": HTMLElement;
    "video-sample-fps": HTMLSelectElement;
    "video-method": HTMLSelectElement;
    "video-limits": HTMLElement;
    "video-error": HTMLElement;
    "video-cancel": HTMLButtonElement;
    "video-analyze": HTMLButtonElement;
    "video-analyze-text": HTMLElement;
    "video-result-state": HTMLElement;
    "video-result-zone": HTMLElement;
    "video-result-title": HTMLElement;
    "video-result-description": HTMLElement;
    "video-progress-panel": HTMLElement;
    "video-progress-stage": HTMLElement;
    "video-progress-percent": HTMLElement;
    "video-progress-bar": HTMLElement;
    "video-progress-fill": HTMLElement;
    "video-progress-detail": HTMLElement;
    "video-result-body": HTMLElement;
    "video-duration-wearing": HTMLElement;
    "video-duration-not-wearing": HTMLElement;
    "video-duration-unable": HTMLElement;
    "video-coverage": HTMLElement;
    "video-wearing-rate": HTMLElement;
    "video-timeline": HTMLElement;
    "video-timeline-caption": HTMLElement;
    "video-segments": HTMLElement;
    "video-detail-empty": HTMLElement;
    "video-detail-content": HTMLElement;
    "video-detail-segment": HTMLElement;
    "video-detail-segment-status": HTMLElement;
    "video-detail-segment-reason": HTMLElement;
    "video-detail-evidence": HTMLElement;
    "video-detail-time": HTMLElement;
    "video-detail-label": HTMLElement;
    "video-detail-reason": HTMLElement;
    "video-detail-confidence": HTMLElement;
    "video-detail-probabilities": HTMLElement;
    "video-detail-facebox": HTMLElement;
    "video-detail-meta": HTMLElement;
    "video-frames": HTMLElement;
    "video-frames-count": HTMLElement;
    "video-result-footer": HTMLElement;
    "video-result-meta": HTMLElement;
    "video-result-dimensions": HTMLElement;
    "video-result-timing": HTMLElement;
    "video-download": HTMLAnchorElement;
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
    video?: VideoCapabilities | null;
  }

  interface VideoCapabilities {
    max_upload_bytes: number;
    min_duration_ms: number;
    max_duration_ms: number;
    max_long_edge: number;
    max_short_edge: number;
    default_sample_fps: number;
    supported_sample_fps: number[];
    max_sample_fps: number;
    default_method: string;
    methods: string[];
    max_active_tasks: number;
    max_queued_tasks: number;
  }

  interface VideoProgress {
    stage?: string;
    percent?: number;
    sampled_frames?: number;
    timestamp_ms?: number;
    duration_ms?: number;
    frame_index?: number;
    pipeline_device?: string | null;
    frame_device?: string | null;
  }

  interface VideoFrame {
    frame_index: number;
    timestamp_ms: number;
    timestamp_s?: number;
    width: number;
    height: number;
    face_box?: number[] | null;
    label: string;
    status: string;
    status_cn?: string;
    reason: string;
    reason_cn?: string;
    confidence?: number | null;
    probabilities?: Record<string, number>;
    elapsed_ms?: number;
    pipeline_elapsed_ms?: number | null;
    encoded_bytes?: number;
    device?: string | null;
  }

  interface VideoSegment {
    start_ms: number;
    end_ms: number;
    duration_ms: number;
    start_s: number;
    end_s: number;
    duration_s: number;
    status: string;
    status_cn?: string;
    reason: string;
    reason_cn?: string;
    reasons?: string[];
    evidence_frames?: number[];
  }

  interface VideoOverall {
    status: string;
    status_cn?: string;
    reason: string;
    reason_cn?: string;
  }

  interface VideoResult {
    video?: {
      duration_ms?: number;
      duration_s?: number;
      fps?: number;
      frame_count?: number;
      width?: number;
      height?: number;
      container?: string;
      sample_fps?: number;
    };
    sample_fps?: number;
    aggregation?: { method?: string; config?: Record<string, unknown> };
    overall: VideoOverall;
    durations_ms: Record<string, number>;
    durations_s?: Record<string, number>;
    valid_coverage: number;
    valid_wearing_rate: number | null;
    longest_unable_ms?: number;
    total_duration_ms?: number;
    segments: VideoSegment[];
    frames: VideoFrame[];
    resources?: {
      processing_elapsed_ms?: number;
      peak_memory_mb?: number | null;
      sampled_frames?: number;
      requested_device?: string | null;
      pipeline_device?: string | null;
      frame_device_counts?: Record<string, number>;
      fallback?: {
        attempted_frames?: number;
        adopted_frames?: number;
        skipped_near_blank_frames?: number;
        skipped_dark_frames?: number;
      };
    };
  }

  interface VideoTaskSnapshot {
    task_id: string;
    status: string;
    queue_position?: number | null;
    created_at?: string | null;
    started_at?: string | null;
    finished_at?: string | null;
    elapsed_ms?: number;
    sample_fps?: number;
    method?: string;
    progress?: VideoProgress | null;
    video?: VideoResult["video"] | null;
    result?: VideoResult | null;
    error?: { message?: string; code?: string } | null;
  }

  interface VideoLogicApi {
    overallStatusLabel(status: unknown, fallback?: unknown): string;
    isOverallStatus(status: unknown): boolean;
    frameStatusLabel(status: unknown, fallback?: unknown): string;
    stageLabel(stage: unknown): string;
    methodLabel(method: unknown): string;
    deviceLabel(device: unknown): string;
    formatDeviceSummary(resources: unknown): string;
    reasonLabel(reason: unknown, fallback?: unknown): string;
    formatBytes(bytes: unknown): string;
    formatDurationSeconds(seconds: unknown): string;
    formatClock(seconds: unknown): string;
    formatMsClock(milliseconds: unknown): string;
    formatRatioPercent(ratio: unknown): string;
    formatPercentNumber(percent: unknown): string;
    segmentWidthPercent(segment: unknown, totalMs: unknown): number;
    findSegmentIndexAt(segments: unknown, timestampMs: unknown): number;
    frameTimestampMs(frame: unknown): number | null;
    frameTimestampSeconds(frame: unknown): number | null;
    resolveJumpTarget(
      segmentIndex: number,
      segments: unknown,
      frames: unknown,
      totalMs: unknown,
    ): { timestampS: number | null; frameIndex: number | null };
    classifyInputFile(
      file: { name?: unknown; type?: unknown; size?: unknown } | null | undefined,
    ): "image" | "video" | null;
    validateVideoFile(
      file: { name?: unknown; type?: unknown; size?: unknown } | null | undefined,
      limits: VideoCapabilities | null | undefined,
    ): string | null;
    describeVideoLimits(limits: VideoCapabilities | null | undefined): string;
  }

  const VideoLogic = (globalThis as unknown as { GogglesVideoLogic?: VideoLogicApi }).GogglesVideoLogic as VideoLogicApi;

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

  type InputKind = "empty" | "image" | "video";
  let activeKind: InputKind = "empty";
  let pendingDetachedVideoCancel: Promise<void> | null = null;

  let videoCapabilities: VideoCapabilities | null = null;
  let videoFile: File | null = null;
  let videoObjectURL: string | null = null;
  let videoDownloadURL: string | null = null;
  let videoRunId = 0;
  let videoReading = false;
  let videoBusy = false;
  let videoCancelling = false;
  let videoHasOutcome = false;
  let videoActiveTaskId: string | null = null;
  let videoUploadController: AbortController | null = null;
  let videoPollController: AbortController | null = null;
  let videoCancelController: AbortController | null = null;
  let videoPollTimer: number | null = null;
  let videoPollResolve: (() => void) | null = null;
  let videoCurrentResult: VideoResult | null = null;
  let videoCurrentSnapshot: VideoTaskSnapshot | null = null;
  let videoActiveSegmentIndex: number | null = null;
  let videoActiveFrameIndex: number | null = null;

  function updateResultLink() {
    const title = element("result-title").getBoundingClientRect();
    const reason = element("result-description").getBoundingClientRect();
    const visible = title.top >= 0 && reason.bottom <= window.innerHeight;
    element("view-result").hidden = !hasOutcome || visible;
  }

  function updateControls() {
    const waiting = busy && ahead > 0;
    element("predict").disabled = activeKind !== "image" || !file || !metadataReady
      || (busy && !waiting) || reading || connecting;
    const retry = element("result-zone").dataset.state === "error";
    const action = retry ? "重新识别" : hasOutcome ? "再次识别" : "开始识别";
    const pending = waiting ? `前方 ${ahead} 个任务 · 取消排队` : "识别中…";
    element("predict-text").textContent = busy ? pending : reading ? "正在读取…" : action;
    element("predict").dataset.mode = busy || reading ? "busy" : "idle";
    element("reconnect").disabled = busy || connecting || videoBusy;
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
      // Silent refresh: keep existing runtime info and never alter result, queue or video state.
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

  function updateResultHeading(kind: InputKind) {
    const video = kind === "video";
    element("result-heading-title").textContent = video ? "视频分析结果" : "识别结果";
    element("result-heading-icon").setAttribute("href", video ? "#i-video" : "#i-goggles-check");
  }

  function syncWorkspaceVisibility() {
    const empty = activeKind === "empty";
    const image = activeKind === "image";
    const video = activeKind === "video";
    element("empty-preview").hidden = !empty;
    element("image-preview").hidden = !image;
    element("video-preview").hidden = !video;
    element("file-info").hidden = empty || reading || (video && videoReading);
    element("image-tools").hidden = !image;
    element("video-options").hidden = !video;
    element("video-local-note").hidden = !video;
    element("video-tools").hidden = !video;
    element("result-image-panel").hidden = !image;
    element("result-video-panel").hidden = !video;
    element("result-state").hidden = !image;
    element("video-result-state").hidden = !video;
    updateResultHeading(activeKind);
    element("dropzone").dataset.kind = activeKind;
    element("workspace").dataset.kind = activeKind;
    if (!video) {
      setVideoBannerError(null);
    } else {
      element("error").textContent = "";
      element("error").hidden = true;
    }
  }

  function setInputMode(kind: InputKind) {
    activeKind = kind;
    syncWorkspaceVisibility();
    updateControls();
    updateVideoControls();
  }

  function showSelectionError(message: string) {
    if (activeKind === "video") {
      setVideoBannerError(message);
    } else {
      setVideoBannerError(null);
      element("error").textContent = message;
      element("error").hidden = false;
    }
    updateControls();
    updateVideoControls();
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

  function releaseImageSelectionState() {
    cancelRequest();
    reading = false;
    file = null;
    connectionError = false;
    element("preview").removeAttribute("src");
    if (previewURL) {
      URL.revokeObjectURL(previewURL);
      previewURL = null;
    }
    clearResult();
    element("error").textContent = "";
    element("error").hidden = true;
    updateControls();
  }

  function requestDetachedVideoCancel(taskId: string): void {
    const cleanup = fetch(`/api/video/${encodeURIComponent(taskId)}`, { method: "DELETE" })
      .then((response) => {
        if (response && typeof response.text === "function") {
          return response.text().catch(() => "");
        }
        return "";
      })
      .then(() => undefined)
      .catch(() => undefined)
      .finally(() => {
        if (pendingDetachedVideoCancel === cleanup) {
          pendingDetachedVideoCancel = null;
        }
      });
    pendingDetachedVideoCancel = cleanup;
  }

  function detachVideoRequestsForReset(): void {
    const taskId = videoActiveTaskId;
    const active = videoBusy || videoCancelling;
    stopVideoRequests();
    if (taskId && active) {
      requestDetachedVideoCancel(taskId);
    }
  }

  function releaseVideoSelectionState() {
    detachVideoRequestsForReset();
    videoReading = false;
    videoBusy = false;
    videoCancelling = false;
    videoActiveTaskId = null;
    videoFile = null;
    videoHasOutcome = false;
    setVideoBannerError(null);
    const player = element("video-player");
    try {
      player.pause();
    } catch {
      // Ignore pause failures for an unloaded preview.
    }
    player.removeAttribute("src");
    try {
      player.load();
    } catch {
      // Ignore preview reset failures when the media element is unavailable.
    }
    if (videoObjectURL) {
      URL.revokeObjectURL(videoObjectURL);
      videoObjectURL = null;
    }
    hideVideoFaceOverlay();
    clearVideoResult();
    updateVideoControls();
  }

  async function selectInputFile(nextFile: File | null): Promise<void> {
    const current = ++selectionId;
    releaseImageSelectionState();
    releaseVideoSelectionState();
    element("result-card").hidden = true;
    element("error").textContent = "";
    element("error").hidden = true;
    element("video-error").textContent = "";
    element("video-error").hidden = true;
    element("filename").textContent = "";
    element("file-details").textContent = "";
    element("dropzone").classList.remove("is-dragging");
    element("dropzone").dataset.mode = "empty";
    setInputMode("empty");
    if (!nextFile) {
      return;
    }
    const kind = VideoLogic.classifyInputFile({
      name: nextFile.name,
      type: nextFile.type,
      size: nextFile.size,
    });
    if (kind === "image") {
      await loadImageSelection(nextFile, current);
      return;
    }
    if (kind === "video") {
      await loadVideoSelection(nextFile, current);
      return;
    }
    showSelectionError("仅支持 JPG、PNG、BMP、WebP 图片或 MP4 短视频，请重新选择。");
  }

  async function loadImageSelection(nextFile: File, current: number): Promise<void> {
    if (nextFile.size <= 0) {
      showSelectionError("请选择完整的静态 JPG、PNG、BMP 或 WebP 照片。");
      return;
    }
    if (nextFile.size > maxUploadBytes) {
      showSelectionError("图片超过上传上限，请先将图片缩小至 8 MiB 以内。");
      return;
    }
    reading = true;
    updateControls();
    const candidateURL = URL.createObjectURL(nextFile);
    const candidate = new Image();
    candidate.src = candidateURL;
    try {
      await candidate.decode();
      if (current !== selectionId) {
        return;
      }
      reading = false;
      connectionError = false;
      previewURL = candidateURL;
      file = nextFile;
      const preview = element("preview");
      preview.src = previewURL;
      preview.width = candidate.naturalWidth;
      preview.height = candidate.naturalHeight;
      element("filename").textContent = file.name;
      element("file-details").textContent = candidate.naturalWidth + " × "
        + candidate.naturalHeight + " px · " + (file.size / 1024).toFixed(1) + " KiB";
      element("dropzone").dataset.mode = "filled";
      setInputMode("image");
      cancelRequest();
    } catch {
      if (current === selectionId) {
        reading = false;
        file = null;
        element("preview").removeAttribute("src");
        element("dropzone").dataset.mode = "empty";
        setInputMode("empty");
        showSelectionError("图片无法预览，请检查文件是否完整，或重新导出为静态图片。");
      }
    } finally {
      if (previewURL !== candidateURL) {
        URL.revokeObjectURL(candidateURL);
      }
      if (current === selectionId && reading) {
        reading = false;
        updateControls();
      }
    }
  }

  async function loadVideoSelection(nextFile: File, current: number): Promise<void> {
    if (!videoCapabilities) {
      showSelectionError(metadataReady
        ? "当前服务未启用视频分析。"
        : "视频分析能力尚未就绪，请稍后再试。");
      return;
    }
    const problem = VideoLogic.validateVideoFile({
      name: nextFile.name,
      type: nextFile.type,
      size: nextFile.size,
    }, videoCapabilities);
    if (problem) {
      showSelectionError(problem);
      return;
    }
    let candidateURL: string | null = URL.createObjectURL(nextFile);
    const player = element("video-player");
    try {
      videoReading = true;
      element("dropzone").dataset.mode = "filled";
      setInputMode("video");
      player.src = candidateURL;
      player.load();
      const info = await waitForVideoMetadata(player, 8000);
      if (current !== selectionId) {
        return;
      }
      videoObjectURL = candidateURL;
      candidateURL = null;
      videoFile = nextFile;
      videoReading = false;
      videoHasOutcome = false;
      videoCurrentResult = null;
      videoCurrentSnapshot = null;
      clearVideoResult();
      element("result-card").hidden = true;
      element("filename").textContent = nextFile.name;
      element("file-details").textContent =
        `${VideoLogic.formatBytes(nextFile.size)} · 时长 ${VideoLogic.formatDurationSeconds(info.duration)} · `
        + `${info.width} × ${info.height} px`;
      element("dropzone").dataset.mode = "filled";
      setInputMode("video");
    } catch {
      if (current === selectionId) {
        videoReading = false;
        videoFile = null;
        try {
          player.pause();
        } catch {
          // Ignore pause failures for an unloaded preview.
        }
        player.removeAttribute("src");
        try {
          player.load();
        } catch {
          // Ignore preview reset failures when the media element is unavailable.
        }
        clearVideoResult();
        element("result-card").hidden = true;
        element("filename").textContent = "";
        element("file-details").textContent = "";
        element("dropzone").dataset.mode = "empty";
        setInputMode("empty");
        showSelectionError("视频无法在浏览器中预览，请确认文件完整且为浏览器支持的 MP4 编码（如 H.264）。");
      }
    } finally {
      if (candidateURL) {
        URL.revokeObjectURL(candidateURL);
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

  function isVideoTaskStatus(value: unknown): value is string {
    return value === "queued" || value === "processing" || value === "succeeded"
      || value === "failed" || value === "cancelled";
  }

  function isTerminalVideoStatus(value: unknown): boolean {
    return value === "succeeded" || value === "failed" || value === "cancelled";
  }

  function isVideoCapabilities(value: unknown): value is VideoCapabilities {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return false;
    }
    const caps = value as Record<string, unknown>;
    for (const key of [
      "max_upload_bytes", "min_duration_ms", "max_duration_ms", "max_long_edge",
      "max_short_edge", "default_sample_fps", "max_sample_fps", "max_active_tasks",
    ]) {
      if (typeof caps[key] !== "number" || !Number.isFinite(caps[key] as number) || (caps[key] as number) <= 0) {
        return false;
      }
    }
    if (typeof caps.max_queued_tasks !== "number" || !Number.isFinite(caps.max_queued_tasks)
        || caps.max_queued_tasks < 0) {
      return false;
    }
    if (!Array.isArray(caps.supported_sample_fps) || !Array.isArray(caps.methods)) {
      return false;
    }
    if (typeof caps.default_method !== "string" || !caps.default_method) {
      return false;
    }
    return true;
  }

  async function parseJsonSafely(response: Response): Promise<{ ok: boolean; value: unknown }> {
    try {
      const text = await response.text();
      return { ok: true, value: text ? JSON.parse(text) as unknown : null };
    } catch {
      return { ok: false, value: null };
    }
  }

  function errorMessageFromPayload(payload: unknown, fallback: string): string {
    if (payload && typeof payload === "object" && !Array.isArray(payload)) {
      const record = payload as Record<string, unknown>;
      const message = typeof record.error === "string" && record.error.trim() ? record.error.trim() : "";
      const code = typeof record.code === "string" && record.code.trim() ? record.code.trim() : "";
      if (message) {
        return code ? `${message}（错误码：${code}）` : message;
      }
    }
    return fallback;
  }

  function setVideoBannerError(message: string | null) {
    const banner = element("video-error");
    if (message) {
      banner.textContent = message;
      banner.hidden = false;
    } else {
      banner.textContent = "";
      banner.hidden = true;
    }
  }

  function setVideoResultVisual(state: string, tone: string, stateText: string) {
    element("video-result-zone").dataset.state = state;
    element("video-result-zone").setAttribute("aria-busy", String(videoBusy || videoReading));
    element("video-result-state").dataset.tone = tone;
    element("video-result-state").textContent = stateText;
  }

  function updateVideoProgressUI(options: {
    stage: string;
    percent: number | null;
    indeterminate: boolean;
    detail: string;
  }) {
    element("video-progress-panel").hidden = false;
    element("video-progress-stage").textContent = options.stage;
    const fill = element("video-progress-fill");
    const bar = element("video-progress-bar");
    if (options.indeterminate) {
      element("video-progress-percent").textContent = "…";
      fill.classList.add("is-indeterminate");
      fill.style.width = "";
      bar.removeAttribute("aria-valuenow");
      bar.setAttribute("aria-valuetext", options.stage);
    } else {
      const percent = typeof options.percent === "number" && Number.isFinite(options.percent)
        ? Math.min(100, Math.max(0, options.percent)) : 0;
      element("video-progress-percent").textContent = VideoLogic.formatPercentNumber(percent);
      fill.classList.remove("is-indeterminate");
      fill.style.width = percent + "%";
      bar.setAttribute("aria-valuenow", String(Math.round(percent * 10) / 10));
      bar.setAttribute("aria-valuetext", VideoLogic.formatPercentNumber(percent));
    }
    element("video-progress-detail").textContent = options.detail;
  }

  function resetVideoDetailFields() {
    for (const id of [
      "video-detail-segment", "video-detail-segment-status", "video-detail-segment-reason",
      "video-detail-evidence", "video-detail-time", "video-detail-label", "video-detail-reason",
      "video-detail-confidence", "video-detail-probabilities", "video-detail-facebox",
      "video-detail-meta",
    ] as const) {
      element(id).textContent = "—";
    }
    element("video-detail-empty").hidden = false;
    element("video-detail-content").hidden = true;
    element("video-face-overlay").hidden = true;
    const box = element("video-face-box");
    box.style.left = "";
    box.style.top = "";
    box.style.width = "";
    box.style.height = "";
  }

  function clearVideoResult() {
    videoCurrentResult = null;
    videoCurrentSnapshot = null;
    videoActiveSegmentIndex = null;
    videoActiveFrameIndex = null;
    resetVideoDetailFields();
    element("video-result-zone").dataset.state = "empty";
    element("video-result-zone").setAttribute("aria-busy", String(videoBusy || videoReading));
    element("video-result-state").textContent = "";
    element("video-result-state").dataset.tone = "idle";
    element("video-result-title").textContent = "";
    element("video-result-description").textContent = "";
    element("video-progress-panel").hidden = true;
    element("video-progress-fill").classList.remove("is-indeterminate");
    element("video-progress-fill").style.width = "";
    element("video-result-body").hidden = true;
    element("video-result-footer").hidden = true;
    element("video-result-meta").hidden = true;
    element("video-result-dimensions").textContent = "";
    element("video-result-timing").textContent = "";
    element("video-download").hidden = true;
    element("video-download").removeAttribute("href");
    if (videoDownloadURL) {
      URL.revokeObjectURL(videoDownloadURL);
      videoDownloadURL = null;
    }
    element("video-timeline").replaceChildren();
    element("video-segments").replaceChildren();
    element("video-frames").replaceChildren();
    element("video-timeline-caption").textContent = "";
    element("video-frames-count").textContent = "—";
    for (const id of [
      "video-duration-wearing", "video-duration-not-wearing", "video-duration-unable",
      "video-coverage", "video-wearing-rate",
    ] as const) {
      element(id).textContent = "—";
    }
  }

  function updateVideoControls() {
    const metadataLocked = !videoCapabilities || !metadataReady;
    const locked = videoBusy || videoReading || videoCancelling;
    const analyze = element("video-analyze");
    analyze.disabled = activeKind !== "video" || !videoFile || metadataLocked || locked;
    analyze.dataset.mode = videoBusy || videoReading ? "busy" : "idle";
    element("video-analyze-text").textContent = videoBusy
      ? videoActiveTaskId
        ? videoCancelling ? "正在取消…" : "分析中…"
        : "上传校验中…"
      : videoReading ? "正在读取…" : videoHasOutcome ? "再次分析" : "开始视频分析";
    const cancel = element("video-cancel");
    cancel.hidden = !(activeKind === "video" && videoBusy && videoActiveTaskId);
    cancel.disabled = videoCancelling;
    cancel.textContent = videoCancelling ? "正在取消…" : "取消分析";
    for (const id of ["video-sample-fps", "video-method"] as const) {
      element(id).disabled = locked || metadataLocked || activeKind !== "video";
    }
    element("video-result-zone").setAttribute("aria-busy", String(videoBusy || videoReading));
  }

  function populateVideoOptions(caps: VideoCapabilities) {
    const fpsSelect = element("video-sample-fps");
    const previousFps = fpsSelect.value;
    const fpsValues: number[] = [];
    if (Array.isArray(caps.supported_sample_fps)) {
      for (const value of caps.supported_sample_fps) {
        if (typeof value === "number" && Number.isFinite(value) && value > 0 && !fpsValues.includes(value)) {
          fpsValues.push(value);
        }
      }
    }
    const defaultFps = typeof caps.default_sample_fps === "number" && Number.isFinite(caps.default_sample_fps)
      && caps.default_sample_fps > 0 ? caps.default_sample_fps : 5;
    if (!fpsValues.includes(defaultFps)) {
      fpsValues.unshift(defaultFps);
    }
    fpsSelect.replaceChildren();
    for (const fps of fpsValues) {
      const option = document.createElement("option");
      option.value = String(fps);
      option.textContent = `${fps} FPS`;
      fpsSelect.append(option);
    }
    const fpsExists = (value: string): boolean => Array.from(fpsSelect.options).some((option) => option.value === value);
    const desiredFps = previousFps && fpsExists(previousFps) ? previousFps : String(defaultFps);
    fpsSelect.value = fpsExists(desiredFps) ? desiredFps : String(fpsValues[0]);

    const methodSelect = element("video-method");
    const previousMethod = methodSelect.value;
    const methods: string[] = [];
    if (Array.isArray(caps.methods)) {
      for (const value of caps.methods) {
        if (typeof value === "string" && value && !methods.includes(value)) {
          methods.push(value);
        }
      }
    }
    if (typeof caps.default_method === "string" && caps.default_method && !methods.includes(caps.default_method)) {
      methods.unshift(caps.default_method);
    }
    if (methods.length === 0) {
      methods.push("hysteresis");
    }
    methodSelect.replaceChildren();
    for (const method of methods) {
      const option = document.createElement("option");
      option.value = method;
      option.textContent = VideoLogic.methodLabel(method);
      methodSelect.append(option);
    }
    const methodExists = (value: string): boolean => Array.from(methodSelect.options).some((option) => option.value === value);
    const desiredMethod = previousMethod && methodExists(previousMethod)
      ? previousMethod
      : typeof caps.default_method === "string" && caps.default_method ? caps.default_method : methods[0];
    methodSelect.value = methodExists(desiredMethod) ? desiredMethod : methods[0];
  }

  function applyVideoAvailability(caps: VideoCapabilities | null) {
    videoCapabilities = caps;
    const available = caps !== null;
    const imageMiB = maxUploadBytes / (1024 * 1024);
    const imageLimit = Number.isInteger(imageMiB) ? String(imageMiB) : imageMiB.toFixed(1);
    const imageFormats = `图片 JPG / PNG / BMP / WebP · 最大 ${imageLimit} MiB`;
    if (caps) {
      populateVideoOptions(caps);
      const minSeconds = Math.round(caps.min_duration_ms / 1000);
      const maxSeconds = Math.round(caps.max_duration_ms / 1000);
      const maxMiB = Math.round(caps.max_upload_bytes / (1024 * 1024));
      element("formats").textContent =
        `${imageFormats}\n视频 MP4 · ${minSeconds}–${maxSeconds} 秒 · 最大 ${maxMiB} MiB · 最高 ${caps.max_short_edge}p`;
      element("empty-hint").textContent = "或将单人照片或 MP4 短视频拖到这里";
      element("video-limits").textContent =
        `${VideoLogic.describeVideoLimits(caps)}。同时最多 ${caps.max_active_tasks} 个活动任务、`
        + `${caps.max_queued_tasks} 个排队任务；默认采样 ${caps.default_sample_fps} FPS、`
        + `${VideoLogic.methodLabel(caps.default_method)}。`;
    } else {
      element("formats").textContent = imageFormats;
      element("empty-hint").textContent = "或将单人照片拖到这里";
      element("video-limits").textContent = "当前服务未启用视频分析。";
      if (activeKind === "video") {
        void selectInputFile(null);
      }
    }
    updateVideoControls();
  }

  function clearVideoPollTimer() {
    if (videoPollTimer !== null) {
      window.clearTimeout(videoPollTimer);
      videoPollTimer = null;
    }
    if (videoPollResolve) {
      const resolve = videoPollResolve;
      videoPollResolve = null;
      resolve();
    }
  }

  function waitVideoPollDelay(milliseconds: number): Promise<void> {
    return new Promise<void>((resolve) => {
      videoPollResolve = resolve;
      videoPollTimer = window.setTimeout(() => {
        videoPollTimer = null;
        videoPollResolve = null;
        resolve();
      }, milliseconds);
    });
  }

  function stopVideoRequests() {
    videoRunId += 1;
    clearVideoPollTimer();
    for (const controller of [videoUploadController, videoPollController, videoCancelController]) {
      if (controller) {
        try {
          controller.abort();
        } catch {
          // Ignore abort errors while resetting the page state.
        }
      }
    }
    videoUploadController = null;
    videoPollController = null;
    videoCancelController = null;
    videoBusy = false;
    videoCancelling = false;
    videoActiveTaskId = null;
  }

  function isVideoResult(value: unknown): value is VideoResult {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return false;
    }
    const record = value as Record<string, unknown>;
    const overall = record.overall;
    if (!overall || typeof overall !== "object" || Array.isArray(overall)) {
      return false;
    }
    const overallRecord = overall as Record<string, unknown>;
    if (typeof overallRecord.status !== "string" || !VideoLogic.isOverallStatus(overallRecord.status)) {
      return false;
    }
    if (typeof overallRecord.reason !== "string") {
      return false;
    }
    const durations = record.durations_ms;
    if (!durations || typeof durations !== "object" || Array.isArray(durations)) {
      return false;
    }
    for (const key of ["wearing", "not_wearing", "unable"]) {
      const valueForKey = (durations as Record<string, unknown>)[key];
      if (typeof valueForKey !== "number" || !Number.isFinite(valueForKey)) {
        return false;
      }
    }
    if (typeof record.valid_coverage !== "number" || !Number.isFinite(record.valid_coverage)) {
      return false;
    }
    const rate = record.valid_wearing_rate;
    if (rate !== null && (typeof rate !== "number" || !Number.isFinite(rate))) {
      return false;
    }
    if (!Array.isArray(record.segments) || record.segments.length === 0) {
      return false;
    }
    if (!Array.isArray(record.frames)) {
      return false;
    }
    for (const segment of record.segments) {
      if (!segment || typeof segment !== "object" || Array.isArray(segment)) {
        return false;
      }
      const item = segment as Record<string, unknown>;
      if (typeof item.start_ms !== "number" || typeof item.end_ms !== "number"
          || typeof item.status !== "string" || typeof item.reason !== "string") {
        return false;
      }
      if (item.status !== "wearing" && item.status !== "not_wearing" && item.status !== "unable") {
        return false;
      }
    }
    for (const frame of record.frames) {
      if (!frame || typeof frame !== "object" || Array.isArray(frame)) {
        return false;
      }
      const item = frame as Record<string, unknown>;
      if (typeof item.status !== "string" || typeof item.label !== "string"
          || VideoLogic.frameTimestampSeconds(frame) === null) {
        return false;
      }
    }
    return true;
  }

  function segmentReasonText(segment: VideoSegment): string {
    const primary = VideoLogic.reasonLabel(segment.reason, segment.reason_cn);
    const rawList = Array.isArray(segment.reasons)
      ? segment.reasons.filter((item): item is string => typeof item === "string" && item.length > 0)
      : [];
    const mapped = rawList.map((item) => VideoLogic.reasonLabel(item));
    const unique = mapped.filter((item, index) => item && item !== "—" && mapped.indexOf(item) === index);
    if (unique.length > 1) {
      return `${primary}（涉及：${unique.join("、")}）`;
    }
    return primary || "—";
  }

  function resultTotalMs(result: VideoResult): number {
    const videoMs = result.video && typeof result.video.duration_ms === "number" ? result.video.duration_ms : null;
    if (videoMs !== null && Number.isFinite(videoMs) && videoMs > 0) {
      return videoMs;
    }
    const total = typeof result.total_duration_ms === "number" ? result.total_duration_ms : null;
    if (total !== null && Number.isFinite(total) && total > 0) {
      return total;
    }
    const last = result.segments[result.segments.length - 1];
    return last && typeof last.end_ms === "number" && Number.isFinite(last.end_ms) ? last.end_ms : 0;
  }

  function durationSecondsFor(result: VideoResult, key: "wearing" | "not_wearing" | "unable"): number | null {
    if (result.durations_s && typeof result.durations_s[key] === "number"
        && Number.isFinite(result.durations_s[key])) {
      return result.durations_s[key];
    }
    const milliseconds = result.durations_ms[key];
    return typeof milliseconds === "number" && Number.isFinite(milliseconds) ? milliseconds / 1000 : null;
  }

  function seekVideoPlayer(seconds: number) {
    const player = element("video-player");
    const target = typeof seconds === "number" && Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
    const apply = (): void => {
      try {
        player.currentTime = target;
      } catch {
        // Ignore seek errors when the local preview is not ready.
      }
    };
    if (player.readyState >= 1) {
      apply();
    } else {
      player.addEventListener("loadedmetadata", apply, { once: true });
      apply();
    }
  }

  function hideVideoFaceOverlay() {
    element("video-face-overlay").hidden = true;
    const box = element("video-face-box");
    box.style.left = "";
    box.style.top = "";
    box.style.width = "";
    box.style.height = "";
  }

  function updateVideoFaceOverlay(frame: VideoFrame) {
    const box = frame.face_box;
    if (Array.isArray(box) && box.length === 4
        && box.every((value) => typeof value === "number" && Number.isFinite(value))
        && frame.width > 0 && frame.height > 0) {
      const [x1, y1, x2, y2] = box;
      const clamp = (value: number): number => Math.max(0, Math.min(100, value));
      const left = clamp((x1 / frame.width) * 100);
      const top = clamp((y1 / frame.height) * 100);
      const right = clamp((x2 / frame.width) * 100);
      const bottom = clamp((y2 / frame.height) * 100);
      const boxElement = element("video-face-box");
      boxElement.style.left = left + "%";
      boxElement.style.top = top + "%";
      boxElement.style.width = Math.max(0, right - left) + "%";
      boxElement.style.height = Math.max(0, bottom - top) + "%";
      element("video-face-overlay").hidden = false;
    } else {
      hideVideoFaceOverlay();
    }
  }

  function clearFrameDetailFields() {
    for (const id of [
      "video-detail-time", "video-detail-label", "video-detail-reason",
      "video-detail-confidence", "video-detail-probabilities", "video-detail-facebox",
      "video-detail-meta",
    ] as const) {
      element(id).textContent = "—";
    }
    hideVideoFaceOverlay();
  }

  function renderFrameDetail(result: VideoResult, frameIndex: number) {
    const frame = result.frames[frameIndex];
    if (!frame) {
      clearFrameDetailFields();
      return;
    }
    element("video-detail-empty").hidden = true;
    element("video-detail-content").hidden = false;
    const timestampS = VideoLogic.frameTimestampSeconds(frame);
    element("video-detail-time").textContent = timestampS !== null
      ? `${VideoLogic.formatClock(timestampS)}（${VideoLogic.formatDurationSeconds(timestampS)}，timestamp_ms=${String(frame.timestamp_ms)}）`
      : "—";
    const statusText = VideoLogic.frameStatusLabel(frame.status, frame.status_cn);
    element("video-detail-label").textContent =
      `${statusText}（label=${String(frame.label)}，status=${String(frame.status)}）`;
    const reasonText = VideoLogic.reasonLabel(frame.reason, frame.reason_cn);
    element("video-detail-reason").textContent =
      frame.reason ? `${reasonText}（${String(frame.reason)}）` : reasonText;
    element("video-detail-confidence").textContent =
      typeof frame.confidence === "number" && Number.isFinite(frame.confidence)
        ? frame.confidence.toFixed(4) : "—";
    const probabilities = frame.probabilities && typeof frame.probabilities === "object"
      && !Array.isArray(frame.probabilities)
      ? Object.entries(frame.probabilities)
        .filter((entry): entry is [string, number] => typeof entry[1] === "number" && Number.isFinite(entry[1]))
      : [];
    element("video-detail-probabilities").textContent = probabilities.length
      ? probabilities.map(([key, value]) => `${key}=${value.toFixed(4)}`).join("，")
      : "—";
    const box = frame.face_box;
    if (Array.isArray(box) && box.length === 4) {
      element("video-detail-facebox").textContent =
        `[${box.map((value) => String(value)).join(", ")}]（画面 ${String(frame.width)}×${String(frame.height)}）`;
    } else {
      element("video-detail-facebox").textContent = "—（后端未返回人脸框）";
    }
    updateVideoFaceOverlay(frame);
    const metaParts = [`frame_index ${String(frame.frame_index)}`];
    if (typeof frame.elapsed_ms === "number" && Number.isFinite(frame.elapsed_ms)) {
      metaParts.push(`单帧 ${frame.elapsed_ms.toFixed(2)} ms`);
    }
    if (typeof frame.pipeline_elapsed_ms === "number" && Number.isFinite(frame.pipeline_elapsed_ms)) {
      metaParts.push(`管线 ${frame.pipeline_elapsed_ms.toFixed(2)} ms`);
    }
    if (typeof frame.encoded_bytes === "number" && Number.isFinite(frame.encoded_bytes)) {
      metaParts.push(`${Math.round(frame.encoded_bytes)} 字节`);
    }
    if (typeof frame.device === "string" && frame.device) {
      metaParts.push(`设备 ${VideoLogic.deviceLabel(frame.device)}`);
    }
    element("video-detail-meta").textContent = metaParts.join(" · ");
  }

  function renderSegmentDetail(result: VideoResult, segmentIndex: number) {
    const segment = result.segments[segmentIndex];
    if (!segment) {
      return;
    }
    element("video-detail-empty").hidden = true;
    element("video-detail-content").hidden = false;
    const startSeconds = typeof segment.start_s === "number" ? segment.start_s : segment.start_ms / 1000;
    const endSeconds = typeof segment.end_s === "number" ? segment.end_s : segment.end_ms / 1000;
    const durationSeconds = typeof segment.duration_s === "number"
      ? segment.duration_s : (segment.end_ms - segment.start_ms) / 1000;
    element("video-detail-segment").textContent =
      `片段 ${segmentIndex + 1} / ${result.segments.length} · ${VideoLogic.formatClock(startSeconds)}–${VideoLogic.formatClock(endSeconds)}（${VideoLogic.formatDurationSeconds(durationSeconds)}）`;
    const statusText = VideoLogic.frameStatusLabel(segment.status, segment.status_cn);
    element("video-detail-segment-status").textContent = `${statusText}（${String(segment.status)}）`;
    element("video-detail-segment-reason").textContent = segmentReasonText(segment);
    const evidence = Array.isArray(segment.evidence_frames) ? segment.evidence_frames : [];
    element("video-detail-evidence").textContent = evidence.length
      ? `采样帧下标 ${evidence.map((value) => String(value)).join("、")}`
      : "该片段没有采样帧（如起始空档）";
  }

  function updateVideoSelectionHighlights() {
    element("video-timeline").querySelectorAll<HTMLButtonElement>(".video-segment").forEach((button) => {
      const active = Number(button.dataset.segmentIndex) === videoActiveSegmentIndex;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    element("video-segments").querySelectorAll<HTMLButtonElement>(".video-segment-item").forEach((button) => {
      const active = Number(button.dataset.segmentIndex) === videoActiveSegmentIndex;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    element("video-frames").querySelectorAll<HTMLButtonElement>(".video-frame-chip").forEach((button) => {
      const active = Number(button.dataset.frameIndex) === videoActiveFrameIndex;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }

  function selectVideoFrame(frameIndex: number, jump: boolean) {
    const result = videoCurrentResult;
    if (!result) {
      return;
    }
    const frame = result.frames[frameIndex];
    if (!frame) {
      return;
    }
    videoActiveFrameIndex = frameIndex;
    const timestampS = VideoLogic.frameTimestampSeconds(frame);
    if (jump && timestampS !== null) {
      seekVideoPlayer(timestampS);
    }
    const timestampMs = VideoLogic.frameTimestampMs(frame);
    const segmentIndex = timestampMs !== null
      ? VideoLogic.findSegmentIndexAt(result.segments, timestampMs) : -1;
    if (segmentIndex >= 0) {
      videoActiveSegmentIndex = segmentIndex;
      renderSegmentDetail(result, segmentIndex);
    } else {
      videoActiveSegmentIndex = null;
      element("video-detail-segment").textContent = "—";
      element("video-detail-segment-status").textContent = "—";
      element("video-detail-segment-reason").textContent = "—";
      element("video-detail-evidence").textContent = "—";
    }
    renderFrameDetail(result, frameIndex);
    updateVideoSelectionHighlights();
  }

  function selectVideoSegment(segmentIndex: number, jump: boolean) {
    const result = videoCurrentResult;
    if (!result) {
      return;
    }
    const segment = result.segments[segmentIndex];
    if (!segment) {
      return;
    }
    videoActiveSegmentIndex = segmentIndex;
    const target = VideoLogic.resolveJumpTarget(segmentIndex, result.segments, result.frames, resultTotalMs(result));
    if (jump && target.timestampS !== null) {
      seekVideoPlayer(target.timestampS);
    }
    if (target.frameIndex !== null) {
      videoActiveFrameIndex = target.frameIndex;
      renderFrameDetail(result, target.frameIndex);
    } else {
      videoActiveFrameIndex = null;
      clearFrameDetailFields();
    }
    renderSegmentDetail(result, segmentIndex);
    updateVideoSelectionHighlights();
  }

  function renderVideoResult(result: VideoResult, snapshot: VideoTaskSnapshot) {
    videoCurrentResult = result;
    videoCurrentSnapshot = snapshot;
    videoActiveSegmentIndex = null;
    videoActiveFrameIndex = null;
    const overall = result.overall;
    const label = VideoLogic.overallStatusLabel(overall.status, overall.status_cn);
    const visual = overall.status === "wearing_throughout"
      ? { state: "positive", tone: "ok", pill: "分析完成" }
      : overall.status === "not_wearing_segment"
        ? { state: "negative", tone: "warn", pill: "分析完成" }
        : overall.status === "not_wearing_throughout"
          ? { state: "negative", tone: "warn", pill: "分析完成" }
          : { state: "uncertain", tone: "idle", pill: "证据不足" };
    element("video-result-zone").dataset.state = visual.state;
    element("video-result-zone").setAttribute("aria-busy", "false");
    element("video-result-state").dataset.tone = visual.tone;
    element("video-result-state").textContent = visual.pill;
    element("video-result-title").textContent = label;
    element("video-result-description").textContent =
      VideoLogic.reasonLabel(overall.reason, overall.reason_cn);
    element("video-progress-panel").hidden = true;
    element("video-result-body").hidden = false;
    element("video-result-footer").hidden = false;
    resetVideoDetailFields();

    element("video-duration-wearing").textContent =
      VideoLogic.formatDurationSeconds(durationSecondsFor(result, "wearing"));
    element("video-duration-not-wearing").textContent =
      VideoLogic.formatDurationSeconds(durationSecondsFor(result, "not_wearing"));
    element("video-duration-unable").textContent =
      VideoLogic.formatDurationSeconds(durationSecondsFor(result, "unable"));
    element("video-coverage").textContent = VideoLogic.formatRatioPercent(result.valid_coverage);
    element("video-wearing-rate").textContent = VideoLogic.formatRatioPercent(result.valid_wearing_rate);

    const totalMs = resultTotalMs(result);
    const timeline = element("video-timeline");
    timeline.replaceChildren();
    const segmentList = element("video-segments");
    segmentList.replaceChildren();
    result.segments.forEach((segment, index) => {
      const statusText = VideoLogic.frameStatusLabel(segment.status, segment.status_cn);
      const reasonText = segmentReasonText(segment);
      const startSeconds = typeof segment.start_s === "number" ? segment.start_s : segment.start_ms / 1000;
      const endSeconds = typeof segment.end_s === "number" ? segment.end_s : segment.end_ms / 1000;
      const timeRange = `${VideoLogic.formatClock(startSeconds)}–${VideoLogic.formatClock(endSeconds)}`;
      const button = document.createElement("button");
      button.type = "button";
      button.className = `video-segment video-segment--${segment.status}`;
      button.style.width = VideoLogic.segmentWidthPercent(segment, totalMs) + "%";
      button.dataset.segmentIndex = String(index);
      button.dataset.status = segment.status;
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label",
        `时间线片段 ${index + 1}：${statusText}，${timeRange}，原因：${reasonText}；点击跳转到对应时刻`);
      button.title = `${statusText} · ${timeRange} · ${reasonText}`;
      const segmentLabel = document.createElement("span");
      segmentLabel.className = "video-segment__label";
      segmentLabel.textContent = `${statusText} ${timeRange}`;
      button.append(segmentLabel);
      button.addEventListener("click", () => selectVideoSegment(index, true));
      timeline.append(button);

      const item = document.createElement("button");
      item.type = "button";
      item.className = `video-segment-item video-segment-item--${segment.status}`;
      item.dataset.segmentIndex = String(index);
      item.setAttribute("aria-pressed", "false");
      item.setAttribute("aria-label",
        `片段 ${index + 1}：${statusText}，${timeRange}，原因：${reasonText}；点击跳转到对应时刻`);
      const time = document.createElement("span");
      time.className = "video-segment-item__time";
      time.textContent = `${timeRange}（${VideoLogic.formatDurationSeconds(
        typeof segment.duration_s === "number" ? segment.duration_s : (segment.end_ms - segment.start_ms) / 1000,
      )}）`;
      const status = document.createElement("strong");
      status.className = "video-segment-item__status";
      status.textContent = statusText;
      const reason = document.createElement("span");
      reason.className = "video-segment-item__reason";
      reason.textContent = reasonText;
      item.append(time, status, reason);
      item.addEventListener("click", () => selectVideoSegment(index, true));
      segmentList.append(item);
    });
    element("video-timeline-caption").textContent =
      `共 ${result.segments.length} 段 · 总时长 ${VideoLogic.formatDurationSeconds(totalMs / 1000)} · 点击色块或下方片段可跳转本地预览并查看详情`;

    const framesContainer = element("video-frames");
    framesContainer.replaceChildren();
    result.frames.forEach((frame, index) => {
      const statusText = VideoLogic.frameStatusLabel(frame.status, frame.status_cn);
      const timestampS = VideoLogic.frameTimestampSeconds(frame);
      const clock = timestampS !== null ? VideoLogic.formatClock(timestampS) : "—";
      const reasonText = VideoLogic.reasonLabel(frame.reason, frame.reason_cn);
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `video-frame-chip video-frame-chip--${frame.status}`;
      chip.dataset.frameIndex = String(index);
      chip.setAttribute("aria-pressed", "false");
      chip.setAttribute("aria-label",
        `采样帧 ${index + 1}，时间 ${clock}，${statusText}，原因：${reasonText}；点击跳转到对应时刻`);
      chip.title = `${statusText} · ${clock} · ${reasonText}`;
      chip.textContent = `#${String(frame.frame_index)} · ${clock} · ${statusText}`;
      chip.addEventListener("click", () => selectVideoFrame(index, true));
      framesContainer.append(chip);
    });
    element("video-frames-count").textContent = `${result.frames.length} 帧`;

    const metaParts: string[] = [];
    if (result.video) {
      if (typeof result.video.width === "number" && typeof result.video.height === "number") {
        metaParts.push(`${result.video.width} × ${result.video.height} px`);
      }
      const durationSeconds = typeof result.video.duration_s === "number"
        ? result.video.duration_s
        : typeof result.video.duration_ms === "number" ? result.video.duration_ms / 1000 : null;
      if (durationSeconds !== null) {
        metaParts.push(`时长 ${VideoLogic.formatDurationSeconds(durationSeconds)}`);
      }
      if (typeof result.video.fps === "number") {
        metaParts.push(`${result.video.fps} fps`);
      }
      if (typeof result.video.sample_fps === "number") {
        metaParts.push(`采样 ${result.video.sample_fps} FPS`);
      }
    }
    if (typeof result.sample_fps === "number") {
      metaParts.push(`采样帧率 ${result.sample_fps} FPS`);
    }
    if (result.aggregation && typeof result.aggregation.method === "string") {
      metaParts.push(`方法 ${VideoLogic.methodLabel(result.aggregation.method)}`);
    }
    element("video-result-dimensions").textContent = metaParts.join(" · ");
    const timingParts: string[] = [];
    if (result.resources) {
      if (typeof result.resources.processing_elapsed_ms === "number"
          && Number.isFinite(result.resources.processing_elapsed_ms)) {
        timingParts.push(`分析耗时 ${(result.resources.processing_elapsed_ms / 1000).toFixed(2)} 秒`);
      }
      const sampled = typeof result.resources.sampled_frames === "number"
        ? result.resources.sampled_frames : result.frames.length;
      timingParts.push(`采样 ${sampled} 帧`);
      if (typeof result.resources.peak_memory_mb === "number"
          && Number.isFinite(result.resources.peak_memory_mb)) {
        timingParts.push(`峰值内存 ${result.resources.peak_memory_mb} MB`);
      }
      const deviceSummary = VideoLogic.formatDeviceSummary(result.resources);
      if (deviceSummary) {
        timingParts.push(deviceSummary);
      }
    }
    element("video-result-timing").textContent = timingParts.join(" · ");
    element("video-result-meta").hidden = metaParts.length === 0 && timingParts.length === 0;

    if (videoDownloadURL) {
      URL.revokeObjectURL(videoDownloadURL);
    }
    videoDownloadURL = URL.createObjectURL(
      new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }),
    );
    element("video-download").href = videoDownloadURL;
    element("video-download").hidden = false;
    updateVideoSelectionHighlights();
  }

  function renderVideoErrorState(message: string, title: string) {
    element("video-progress-panel").hidden = true;
    element("video-result-body").hidden = true;
    element("video-result-footer").hidden = true;
    element("video-result-meta").hidden = true;
    element("video-download").hidden = true;
    element("video-result-zone").dataset.state = "error";
    element("video-result-zone").setAttribute("aria-busy", "false");
    element("video-result-state").dataset.tone = "danger";
    element("video-result-state").textContent = "未完成";
    element("video-result-title").textContent = title;
    element("video-result-description").textContent = message;
  }

  function renderVideoCancelledState() {
    element("video-progress-panel").hidden = true;
    element("video-result-body").hidden = true;
    element("video-result-footer").hidden = true;
    element("video-result-meta").hidden = true;
    element("video-download").hidden = true;
    element("video-result-zone").dataset.state = "cancelled";
    element("video-result-zone").setAttribute("aria-busy", "false");
    element("video-result-state").dataset.tone = "idle";
    element("video-result-state").textContent = "已取消";
    element("video-result-title").textContent = "已取消视频分析";
    element("video-result-description").textContent =
      "任务已取消并释放并发名额，服务端临时文件已清理；可以重新点击“再次分析”或更换视频。";
  }

  function describeSnapshotError(error: unknown): string {
    if (error && typeof error === "object" && !Array.isArray(error)) {
      const record = error as Record<string, unknown>;
      const message = typeof record.message === "string" && record.message.trim()
        ? record.message.trim() : "视频分析失败，请稍后重试。";
      const code = typeof record.code === "string" && record.code.trim() ? record.code.trim() : "";
      return code ? `${message}（错误码：${code}）` : message;
    }
    return "视频分析失败，请稍后重试。";
  }

  function applyRunningVideoSnapshot(snapshot: VideoTaskSnapshot) {
    videoCurrentSnapshot = snapshot;
    const progress = snapshot.progress && typeof snapshot.progress === "object" ? snapshot.progress : null;
    const videoMeta = snapshot.video && typeof snapshot.video === "object" ? snapshot.video : null;
    if (snapshot.status === "queued") {
      const position = typeof snapshot.queue_position === "number" && Number.isInteger(snapshot.queue_position)
        ? snapshot.queue_position : null;
      setVideoResultVisual("busy", "busy", "排队中");
      element("video-result-title").textContent = "视频任务排队中";
      element("video-result-description").textContent = position !== null && position > 0
        ? `当前排队序号 ${position}，空闲后会按顺序自动开始分析。`
        : "等待空闲分析名额，轮到时自动开始。";
      updateVideoProgressUI({
        stage: "排队中",
        percent: null,
        indeterminate: true,
        detail: position !== null ? `排队序号 ${position}；可随时取消排队任务。` : "等待分析名额；可随时取消。",
      });
      return;
    }
    if (snapshot.status === "processing") {
      const stageRaw = progress && typeof progress.stage === "string" ? progress.stage : "analyzing";
      const stage = VideoLogic.stageLabel(stageRaw);
      const percent = progress && typeof progress.percent === "number" && Number.isFinite(progress.percent)
        ? progress.percent : 0;
      const sampled = progress && typeof progress.sampled_frames === "number"
        && Number.isFinite(progress.sampled_frames) ? progress.sampled_frames : 0;
      const timestampMs = progress && typeof progress.timestamp_ms === "number"
        && Number.isFinite(progress.timestamp_ms) ? progress.timestamp_ms : 0;
      const durationMs = progress && typeof progress.duration_ms === "number"
        && Number.isFinite(progress.duration_ms) && progress.duration_ms > 0
        ? progress.duration_ms
        : videoMeta && typeof videoMeta.duration_ms === "number" ? videoMeta.duration_ms : 0;
      setVideoResultVisual("busy", "busy", "分析中");
      element("video-result-title").textContent = "正在分析视频";
      element("video-result-description").textContent =
        `阶段：${stage}；已采样 ${sampled} 帧。请保持页面打开，完成后会自动显示时间线结果。`;
      const detailParts = [
        stage,
        `已采样 ${sampled} 帧`,
        `当前 ${VideoLogic.formatMsClock(timestampMs)} / ${VideoLogic.formatMsClock(durationMs)}`,
      ];
      if (progress && typeof progress.frame_index === "number" && Number.isFinite(progress.frame_index)) {
        detailParts.push(`源帧 #${progress.frame_index}`);
      }
      const pipelineDevice = progress && typeof progress.pipeline_device === "string"
        ? progress.pipeline_device.trim() : "";
      const frameDevice = progress && typeof progress.frame_device === "string"
        ? progress.frame_device.trim() : "";
      if (frameDevice && (!pipelineDevice || frameDevice.toLowerCase() !== pipelineDevice.toLowerCase())) {
        detailParts.push(`本帧设备 ${VideoLogic.deviceLabel(frameDevice)}`);
      }
      if (pipelineDevice) {
        detailParts.push(`分类器设备 ${VideoLogic.deviceLabel(pipelineDevice)}`);
      }
      updateVideoProgressUI({ stage, percent, indeterminate: false, detail: detailParts.join(" · ") });
      return;
    }
    if (snapshot.status === "succeeded") {
      element("video-progress-panel").hidden = true;
    }
  }

  function settleVideoRun(snapshot: VideoTaskSnapshot, runId: number) {
    if (runId !== videoRunId || !videoBusy) {
      return;
    }
    videoBusy = false;
    videoCancelling = false;
    videoActiveTaskId = null;
    clearVideoPollTimer();
    videoUploadController = null;
    videoPollController = null;
    videoCancelController = null;
    videoRunId += 1;
    videoHasOutcome = true;
    videoCurrentSnapshot = snapshot;
    if (snapshot.status === "succeeded") {
      if (isVideoResult(snapshot.result)) {
        renderVideoResult(snapshot.result, snapshot);
      } else {
        renderVideoErrorState("视频结果格式无效，未显示结论。", "视频结果异常");
      }
    } else if (snapshot.status === "failed") {
      renderVideoErrorState(describeSnapshotError(snapshot.error), "视频分析失败");
    } else if (snapshot.status === "cancelled") {
      renderVideoCancelledState();
    } else {
      renderVideoErrorState("视频任务状态异常，未显示结论。", "视频结果异常");
    }
    updateVideoControls();
    void refreshRuntimeInfo();
  }

  function failVideoRun(runId: number, title: string, message: string) {
    if (runId !== videoRunId || !videoBusy) {
      return;
    }
    videoBusy = false;
    videoCancelling = false;
    videoActiveTaskId = null;
    clearVideoPollTimer();
    videoUploadController = null;
    videoPollController = null;
    videoCancelController = null;
    videoRunId += 1;
    videoHasOutcome = true;
    renderVideoErrorState(message, title);
    updateVideoControls();
    void refreshRuntimeInfo();
  }

  async function pollVideoTask(taskId: string, runId: number): Promise<void> {
    let consecutiveFailures = 0;
    while (runId === videoRunId && videoBusy && videoActiveTaskId === taskId) {
      await waitVideoPollDelay(650);
      if (runId !== videoRunId || !videoBusy || videoActiveTaskId !== taskId) {
        return;
      }
      const controller = new AbortController();
      videoPollController = controller;
      let response: Response;
      try {
        response = await fetch(`/api/video/${encodeURIComponent(taskId)}`, { signal: controller.signal });
      } catch (error) {
        if (runId !== videoRunId || !videoBusy) {
          return;
        }
        const failure = error as { name?: string; message?: string };
        if (failure.name === "AbortError") {
          return;
        }
        consecutiveFailures += 1;
        if (consecutiveFailures >= 3) {
          const networkError = Object.assign(new Error("视频任务状态查询中断。"), {
            connectionLost: true,
          });
          throw networkError;
        }
        continue;
      } finally {
        if (videoPollController === controller) {
          videoPollController = null;
        }
      }
      const parsed = await parseJsonSafely(response);
      if (runId !== videoRunId || !videoBusy) {
        return;
      }
      if (!response.ok) {
        const message = errorMessageFromPayload(parsed.value, `视频任务状态查询失败（HTTP ${response.status}）。`);
        throw new Error(message);
      }
      if (!parsed.ok || !parsed.value || typeof parsed.value !== "object" || Array.isArray(parsed.value)) {
        throw new Error("服务返回内容无法读取，请稍后重试。");
      }
      const snapshot = parsed.value as VideoTaskSnapshot;
      if (snapshot.task_id !== taskId || !isVideoTaskStatus(snapshot.status)) {
        throw new Error("视频任务状态响应格式无效。");
      }
      consecutiveFailures = 0;
      if (isTerminalVideoStatus(snapshot.status)) {
        settleVideoRun(snapshot, runId);
        return;
      }
      if (!videoCancelling) {
        applyRunningVideoSnapshot(snapshot);
      }
    }
  }

  async function startVideoAnalysis() {
    if (!VideoLogic || activeKind !== "video" || !videoFile || !videoCapabilities || !metadataReady
        || videoBusy || videoReading || videoCancelling) {
      return;
    }
    const selectedFile = videoFile;
    const caps = videoCapabilities;
    const runId = ++videoRunId;
    const pendingDetached = pendingDetachedVideoCancel;
    videoBusy = true;
    videoCancelling = false;
    videoHasOutcome = false;
    videoActiveTaskId = null;
    setVideoBannerError(null);
    clearVideoResult();
    element("result-card").hidden = false;
    setVideoResultVisual("busy", "busy", "上传中");
    element("video-result-title").textContent = "正在上传并校验视频";
    element("video-result-description").textContent = "视频仅上传到本机服务，校验通过后会自动开始分析。";
    updateVideoProgressUI({
      stage: "正在上传并校验视频",
      percent: null,
      indeterminate: true,
      detail: "正在上传视频并检查 MP4 容器、时长与分辨率…",
    });
    updateVideoControls();
    const sampleFps = element("video-sample-fps").value || String(caps.default_sample_fps);
    const method = element("video-method").value || caps.default_method;
    const uploadController = new AbortController();
    videoUploadController = uploadController;
    let responseReceived = false;
    let taskCreated = false;
    try {
      if (pendingDetached) {
        await pendingDetached;
        if (runId !== videoRunId || !videoBusy) {
          return;
        }
      }
      const query = new URLSearchParams({ sample_fps: sampleFps, method });
      const response = await fetch(`/api/video?${query.toString()}`, {
        method: "POST",
        headers: { "Content-Type": "video/mp4" },
        body: selectedFile,
        signal: uploadController.signal,
      });
      responseReceived = true;
      const parsed = await parseJsonSafely(response);
      if (runId !== videoRunId || !videoBusy) {
        if (response.ok && parsed.ok && parsed.value && typeof parsed.value === "object"
            && !Array.isArray(parsed.value)) {
          const stale = parsed.value as Partial<VideoTaskSnapshot>;
          if (typeof stale.task_id === "string" && /^[A-Za-z0-9_-]{1,128}$/.test(stale.task_id)
              && typeof stale.status === "string" && isVideoTaskStatus(stale.status)
              && !isTerminalVideoStatus(stale.status)) {
            requestDetachedVideoCancel(stale.task_id);
          }
        }
        return;
      }
      setConnection(true, serviceName + "已连接");
      if (!response.ok) {
        const baseMessage = errorMessageFromPayload(parsed.value, `视频分析请求失败（HTTP ${response.status}）。`);
        const busy = response.status === 503 || response.status === 429;
        const message = busy
          ? withRecoveryHint(baseMessage, "当前视频已保留，可稍后点击“再次分析”。")
          : baseMessage;
        failVideoRun(runId, busy ? "视频分析服务繁忙" : "未能开始视频分析", message);
        return;
      }
      if (!parsed.ok || !parsed.value || typeof parsed.value !== "object" || Array.isArray(parsed.value)) {
        failVideoRun(runId, "未能开始视频分析", "服务返回内容无法读取，请稍后重试。");
        return;
      }
      const snapshot = parsed.value as VideoTaskSnapshot;
      if (typeof snapshot.task_id !== "string" || !/^[A-Za-z0-9_-]{1,128}$/.test(snapshot.task_id)
          || !isVideoTaskStatus(snapshot.status)) {
        failVideoRun(runId, "未能开始视频分析", "视频任务响应格式无效。");
        return;
      }
      videoUploadController = null;
      taskCreated = true;
      videoActiveTaskId = snapshot.task_id;
      if (isTerminalVideoStatus(snapshot.status)) {
        settleVideoRun(snapshot, runId);
        return;
      }
      applyRunningVideoSnapshot(snapshot);
      updateVideoControls();
      await pollVideoTask(snapshot.task_id, runId);
    } catch (error) {
      if (runId !== videoRunId || !videoBusy) {
        return;
      }
      const failure = error as { name?: string; message?: string };
      if (failure.name === "AbortError") {
        return;
      }
      const lostConnection = (failure as { connectionLost?: boolean }).connectionLost === true;
      const connectionIssue = lostConnection
        || (error instanceof TypeError && !(failure.message && /[\u4e00-\u9fff]/.test(failure.message)));
      const message = connectionIssue
        ? taskCreated
          ? "无法连接本机识别服务，视频任务状态查询中断。"
          : "无法连接本机识别服务或上传超时，请检查服务是否运行后重试。"
        : failure.message || "视频分析失败，请稍后重试。";
      failVideoRun(runId, taskCreated ? "视频分析未完成" : "未能开始视频分析", message);
      if (connectionIssue) {
        setConnection(false, serviceName + "连接中断");
      }
    } finally {
      if (runId === videoRunId) {
        videoUploadController = null;
      }
    }
  }

  async function cancelVideoTask() {
    if (!videoBusy || !videoActiveTaskId || videoCancelling) {
      return;
    }
    const taskId = videoActiveTaskId;
    const runId = videoRunId;
    videoCancelling = true;
    updateVideoControls();
    element("video-result-description").textContent = "正在取消视频分析，等待服务端清理临时文件…";
    const controller = new AbortController();
    videoCancelController = controller;
    let received = false;
    try {
      const response = await fetch(`/api/video/${encodeURIComponent(taskId)}`, {
        method: "DELETE",
        signal: controller.signal,
      });
      received = true;
      const parsed = await parseJsonSafely(response);
      if (runId !== videoRunId || !videoBusy) {
        return;
      }
      if (!response.ok) {
        const message = errorMessageFromPayload(parsed.value, `取消视频任务失败（HTTP ${response.status}）。`);
        throw new Error(message);
      }
      if (!parsed.ok || !parsed.value || typeof parsed.value !== "object" || Array.isArray(parsed.value)) {
        throw new Error("服务返回内容无法读取，取消结果未知，任务可能仍在进行。");
      }
      const snapshot = parsed.value as VideoTaskSnapshot;
      if (snapshot.task_id !== taskId || !isVideoTaskStatus(snapshot.status)) {
        throw new Error("取消响应格式无效，任务可能仍在进行。");
      }
      if (isTerminalVideoStatus(snapshot.status)) {
        settleVideoRun(snapshot, runId);
        return;
      }
      videoCancelling = false;
      applyRunningVideoSnapshot(snapshot);
      setVideoBannerError("取消请求未立即完成，任务仍在进行，请稍后重试。");
      updateVideoControls();
    } catch (error) {
      if (runId !== videoRunId || !videoBusy) {
        return;
      }
      const failure = error as { name?: string; message?: string };
      if (failure.name === "AbortError") {
        return;
      }
      videoCancelling = false;
      const networkError = !received && error instanceof TypeError;
      const message = networkError
        ? "无法连接本机识别服务，取消请求未送达，任务可能仍在进行。"
        : failure.message || "取消视频分析失败，请稍后重试。";
      setVideoBannerError(message);
      updateVideoControls();
    } finally {
      if (videoCancelController === controller) {
        videoCancelController = null;
      }
    }
  }

  function waitForVideoMetadata(
    player: HTMLVideoElement,
    timeoutMs: number,
  ): Promise<{ duration: number; width: number; height: number }> {
    return new Promise((resolve, reject) => {
      let settled = false;
      let timer = 0;
      const cleanup = (): void => {
        window.clearTimeout(timer);
        player.removeEventListener("loadedmetadata", onLoaded);
        player.removeEventListener("error", onError);
      };
      const finish = (ok: boolean, value: { duration: number; width: number; height: number } | Error): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        if (ok) {
          resolve(value as { duration: number; width: number; height: number });
        } else {
          reject(value as Error);
        }
      };
      const read = (): void => {
        const duration = player.duration;
        const width = player.videoWidth;
        const height = player.videoHeight;
        if (!Number.isFinite(duration) || duration <= 0 || width <= 0 || height <= 0) {
          finish(false, new Error("invalid metadata"));
          return;
        }
        finish(true, { duration, width, height });
      };
      const onLoaded = (): void => read();
      const onError = (): void => finish(false, new Error("decode error"));
      player.addEventListener("loadedmetadata", onLoaded);
      player.addEventListener("error", onError);
      timer = window.setTimeout(() => finish(false, new Error("timeout")), timeoutMs);
    });
  }

  async function connect() {
    if (connecting || busy || videoBusy) {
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
        ? "点击识别后上传，仅在服务器中处理"
        : "图片与视频仅在本机处理";
      metadataReady = true;
      maxUploadBytes = metadata.max_upload_bytes || maxUploadBytes;
      const video = isVideoCapabilities(metadata.video) ? metadata.video : null;
      applyVideoAvailability(video);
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
      updateVideoControls();
    }
  }

  element("choose").addEventListener("click", () => element("file").click());
  element("replace").addEventListener("click", () => element("file").click());
  element("clear").addEventListener("click", () => {
    void selectInputFile(null);
    element("choose").focus();
  });
  element("file").addEventListener("change", (event) => {
    const input = event.target as HTMLInputElement;
    const selected = input.files ? input.files[0] : undefined;
    input.value = "";
    if (selected) {
      void selectInputFile(selected);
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
      showSelectionError("每次请只放入一个图片或视频文件。");
      return;
    }
    void selectInputFile(files[0]);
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
  element("video-analyze").addEventListener("click", () => {
    void startVideoAnalysis();
  });
  element("video-cancel").addEventListener("click", () => {
    void cancelVideoTask();
  });
  window.addEventListener("pagehide", () => {
    selectionId += 1;
    cancelRequest();
    if (previewURL) {
      URL.revokeObjectURL(previewURL);
      previewURL = null;
    }
    if (resultURL) {
      URL.revokeObjectURL(resultURL);
      resultURL = null;
    }
    const activeVideoTask = videoActiveTaskId;
    const activeVideoRun = videoBusy || videoCancelling;
    stopVideoRequests();
    const player = element("video-player");
    try {
      player.pause();
    } catch {
      // Ignore pause failures during page unload.
    }
    player.removeAttribute("src");
    if (videoObjectURL) {
      URL.revokeObjectURL(videoObjectURL);
      videoObjectURL = null;
    }
    if (videoDownloadURL) {
      URL.revokeObjectURL(videoDownloadURL);
      videoDownloadURL = null;
    }
    if (activeVideoTask && activeVideoRun) {
      try {
        void fetch(`/api/video/${encodeURIComponent(activeVideoTask)}`, {
          method: "DELETE",
          keepalive: true,
        }).catch(() => undefined);
      } catch {
        // Best-effort cancellation on unload only.
      }
    }
  });
  clearResult();
  setInputMode("empty");
  connect();
})();
