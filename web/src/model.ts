"use strict";

(() => {
  interface ModelItem {
    id?: unknown;
    version?: unknown;
    training_dataset?: unknown;
    device?: unknown;
    status?: unknown;
  }

  interface ModelsMetadata {
    models?: ModelItem[];
  }

  interface GogglesModelStatus {
    modelVersionLabel(value: unknown): string;
    trainingDatasetLabel(value: unknown): string;
    deviceLabel(value: unknown): string;
    statusLabel(value: unknown): string;
  }

  const ModelStatus = (globalThis as unknown as { GogglesModelStatus?: GogglesModelStatus }).GogglesModelStatus;

  function element(id: string): HTMLElement | null {
    return document.getElementById(id);
  }

  function setText(id: string, text: string): void {
    const node = element(id);
    if (node) {
      node.textContent = text;
    }
  }

  function setConnection(online: boolean, message: string): void {
    const node = element("connection");
    if (!node) {
      return;
    }
    node.textContent = message;
    node.className = "connection " + (online ? "connected" : "disconnected");
  }

  function applyPlaceholders(): void {
    setText("runtime-version", "未知");
    setText("runtime-training", "未提供");
    setText("runtime-device", "未提供");
    setText("runtime-status", "未知");
  }

  function applyModel(model: ModelItem | undefined): boolean {
    if (!model || !ModelStatus) {
      return false;
    }
    setText("runtime-version", ModelStatus.modelVersionLabel(model.version));
    setText("runtime-training", ModelStatus.trainingDatasetLabel(model.training_dataset));
    setText("runtime-device", ModelStatus.deviceLabel(model.device));
    setText("runtime-status", ModelStatus.statusLabel(model.status));
    return true;
  }

  let loading = false;

  async function refreshRuntimeInfo(): Promise<void> {
    if (loading) {
      return;
    }
    loading = true;
    const reconnect = element("reconnect") as HTMLButtonElement | null;
    if (reconnect) {
      reconnect.hidden = true;
      reconnect.disabled = true;
      reconnect.textContent = "正在重试…";
    }
    setConnection(false, "正在读取运行信息");
    const connection = element("connection");
    if (connection) {
      connection.className = "connection";
    }
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    try {
      const response = await fetch("/api/models", {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error("metadata not ready");
      }
      const metadata = JSON.parse(await response.text()) as ModelsMetadata;
      const models = metadata && Array.isArray(metadata.models) ? metadata.models : [];
      const model = models.find((item) => item && item.id === "yolo_two_stage");
      if (!applyModel(model)) {
        throw new Error("missing model");
      }
      setConnection(true, "运行信息已同步");
    } catch {
      applyPlaceholders();
      setConnection(false, "未连接识别服务");
      if (reconnect) {
        reconnect.hidden = false;
      }
    } finally {
      clearTimeout(timeout);
      loading = false;
      if (reconnect) {
        reconnect.disabled = false;
        reconnect.textContent = "重试";
      }
    }
  }

  const reconnect = element("reconnect");
  if (reconnect) {
    reconnect.addEventListener("click", () => {
      void refreshRuntimeInfo();
    });
  }

  applyPlaceholders();
  void refreshRuntimeInfo();
})();
