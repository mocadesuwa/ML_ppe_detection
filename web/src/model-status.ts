"use strict";

declare const exports: Record<string, unknown> | undefined;

(() => {
  const SAFE_TOKEN_PATTERN = /^[A-Za-z0-9._-]{1,64}$/;

  function isSafeToken(value: unknown): value is string {
    return typeof value === "string" && SAFE_TOKEN_PATTERN.test(value);
  }

  function modelVersionLabel(value: unknown): string {
    if (typeof value !== "string") {
      return "未知";
    }
    if (value === "unregistered") {
      return "未登记（自定义权重）";
    }
    return isSafeToken(value) ? value : "未知";
  }

  function trainingDatasetLabel(value: unknown): string {
    if (typeof value !== "string") {
      return "未提供";
    }
    if (value === "unregistered") {
      return "未登记/未提供";
    }
    return isSafeToken(value) ? value : "未提供";
  }

  function deviceLabel(value: unknown): string {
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

  function statusLabel(value: unknown): string {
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
    : {} as Record<string, unknown>;
  api.modelVersionLabel = modelVersionLabel;
  api.trainingDatasetLabel = trainingDatasetLabel;
  api.deviceLabel = deviceLabel;
  api.statusLabel = statusLabel;

  const scope = globalThis as unknown as { GogglesModelStatus?: Record<string, unknown> };
  scope.GogglesModelStatus = api;
})();
