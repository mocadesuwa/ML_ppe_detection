"use strict";
(() => {
    const ModelStatus = globalThis.GogglesModelStatus;
    function element(id) {
        return document.getElementById(id);
    }
    function setText(id, text) {
        const node = element(id);
        if (node) {
            node.textContent = text;
        }
    }
    function setConnection(online, message) {
        const node = element("connection");
        if (!node) {
            return;
        }
        node.textContent = message;
        node.className = "connection " + (online ? "connected" : "disconnected");
    }
    function applyPlaceholders() {
        setText("runtime-version", "未知");
        setText("runtime-training", "未提供");
        setText("runtime-device", "未提供");
        setText("runtime-status", "未知");
    }
    function applyModel(model) {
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
    async function refreshRuntimeInfo() {
        if (loading) {
            return;
        }
        loading = true;
        const reconnect = element("reconnect");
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
            const metadata = JSON.parse(await response.text());
            const models = metadata && Array.isArray(metadata.models) ? metadata.models : [];
            const model = models.find((item) => item && item.id === "yolo_two_stage");
            if (!applyModel(model)) {
                throw new Error("missing model");
            }
            setConnection(true, "运行信息已同步");
        }
        catch {
            applyPlaceholders();
            setConnection(false, "未连接识别服务");
            if (reconnect) {
                reconnect.hidden = false;
            }
        }
        finally {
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
