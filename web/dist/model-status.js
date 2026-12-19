"use strict";
(() => {
    const SAFE_TOKEN_PATTERN = /^[A-Za-z0-9._-]{1,64}$/;
    function isSafeToken(value) {
        return typeof value === "string" && SAFE_TOKEN_PATTERN.test(value);
    }
    function modelVersionLabel(value) {
        if (typeof value !== "string") {
            return "未知";
        }
        if (value === "unregistered") {
            return "未登记（自定义权重）";
        }
        return isSafeToken(value) ? value : "未知";
    }
    function trainingDatasetLabel(value) {
        if (typeof value !== "string") {
            return "未提供";
        }
        if (value === "unregistered") {
            return "未登记/未提供";
        }
        return isSafeToken(value) ? value : "未提供";
    }
    function deviceLabel(value) {
        if (typeof value !== "string") {
            return "未提供";
        }
        if (value === "cpu") {
            return "CPU";
        }
        const match = /^cuda:(0|[1-9]\d*)$/.exec(value);
        if (match) {
            return `GPU ${match[1]}（CUDA）`;
        }
        return "未提供";
    }
    function statusLabel(value) {
        if (typeof value !== "string") {
            return "未知";
        }
        if (value === "standby") {
            return "待加载";
        }
        if (value === "loaded") {
            return "已加载";
        }
        if (value === "error") {
            return "加载失败";
        }
        return "未知";
    }
    const api = typeof exports === "object" && exports !== null
        ? exports
        : {};
    api.modelVersionLabel = modelVersionLabel;
    api.trainingDatasetLabel = trainingDatasetLabel;
    api.deviceLabel = deviceLabel;
    api.statusLabel = statusLabel;
    const scope = globalThis;
    scope.GogglesModelStatus = api;
})();
