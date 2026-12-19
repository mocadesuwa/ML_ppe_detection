"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.VideoTaskManager = void 0;
const node_crypto_1 = require("node:crypto");
const node_fs_1 = require("node:fs");
const promises_1 = require("node:fs/promises");
const node_os_1 = require("node:os");
const node_path_1 = require("node:path");
const application_1 = require("./application");
const protocol_1 = require("./protocol");
// Keep only the most recent terminal task records (including their results) so
// finished videos cannot grow the in-memory Map without bound. Active and queued
// tasks are never evicted.
const MAX_TERMINAL_TASKS = 16;
const INITIAL_PROGRESS = (durationMs) => ({
    stage: "queued",
    percent: 0,
    sampled_frames: 0,
    timestamp_ms: 0,
    duration_ms: durationMs,
    frame_index: 0,
});
class VideoTaskManager {
    backend;
    log;
    maxQueued = protocol_1.VIDEO_MAX_QUEUED_TASKS;
    tempRoot;
    active = null;
    queue = [];
    tasks = new Map();
    terminalOrder = [];
    activeUploads = 0;
    uploadWaiters = [];
    shuttingDown = false;
    shutdownPromise = null;
    constructor(options) {
        this.backend = options.backend;
        this.log = options.log;
        const parent = options.tempParent ?? (0, node_os_1.tmpdir)();
        (0, node_fs_1.mkdirSync)(parent, { recursive: true });
        this.tempRoot = (0, node_fs_1.mkdtempSync)((0, node_path_1.join)(parent, "goggles-video-"));
    }
    /** Reserve one of the bounded active/queued/upload slots. */
    tryReserveUpload() {
        if (this.shuttingDown) {
            return false;
        }
        const total = (this.active ? 1 : 0) + this.queue.length + this.activeUploads;
        if (total >= protocol_1.VIDEO_MAX_ACTIVE_TASKS + this.maxQueued) {
            return false;
        }
        this.activeUploads += 1;
        return true;
    }
    releaseUploadReservation() {
        if (this.activeUploads > 0) {
            this.activeUploads -= 1;
        }
        this.notifyUploadWaiters();
    }
    createUploadDirectory() {
        if (this.shuttingDown) {
            throw new application_1.ApplicationError(503, "服务正在关闭，无法创建视频任务。");
        }
        const directory = (0, node_fs_1.mkdtempSync)((0, node_path_1.join)(this.tempRoot, "task-"));
        const filePath = (0, node_path_1.join)(directory, `upload-${(0, node_crypto_1.randomUUID)()}.mp4`);
        return { directory, filePath };
    }
    async discardDirectory(directory) {
        await this.removeDirectory(directory);
    }
    registerTask(input) {
        if (this.activeUploads > 0) {
            this.activeUploads -= 1;
            this.notifyUploadWaiters();
        }
        let resolveTerminal;
        const terminalPromise = new Promise((resolve) => {
            resolveTerminal = resolve;
        });
        const record = {
            id: (0, node_crypto_1.randomUUID)(),
            status: "queued",
            createdAt: Date.now(),
            startedAt: null,
            finishedAt: null,
            sampleFps: input.options.sampleFps,
            method: input.options.method,
            progress: INITIAL_PROGRESS(input.video.duration_ms),
            video: input.video,
            directory: input.directory,
            filePath: input.filePath,
            result: null,
            error: null,
            handle: null,
            finishPromise: null,
            cancelRequested: false,
            resolveTerminal,
            terminalPromise,
        };
        this.tasks.set(record.id, record);
        this.queue.push(record);
        this.dispatch();
        return this.snapshot(record);
    }
    getTask(id) {
        const record = this.tasks.get(id);
        return record ? this.snapshot(record) : null;
    }
    async cancelTask(id) {
        const record = this.tasks.get(id);
        if (!record) {
            return null;
        }
        if (record.status === "queued" && !record.finishPromise) {
            const index = this.queue.indexOf(record);
            if (index !== -1) {
                this.queue.splice(index, 1);
            }
            record.cancelRequested = true;
            await this.finishRecord(record, "cancelled");
            return this.snapshot(record);
        }
        if (record.status === "processing") {
            record.cancelRequested = true;
            if (record.handle) {
                void record.handle.cancel().catch((error) => {
                    this.log?.(`video: cancel request failed: ${error.message}`);
                });
            }
            await record.terminalPromise;
            return this.snapshot(record);
        }
        return this.snapshot(record);
    }
    /** Stop accepting tasks, cancel running work, and remove all temp files. */
    shutdown() {
        if (this.shutdownPromise) {
            return this.shutdownPromise;
        }
        this.shuttingDown = true;
        this.shutdownPromise = (async () => {
            await this.waitForUploads();
            const queued = this.queue.splice(0, this.queue.length);
            const finishing = [];
            for (const record of queued) {
                record.cancelRequested = true;
                finishing.push(this.finishRecord(record, "cancelled"));
            }
            if (this.active) {
                const record = this.active;
                record.cancelRequested = true;
                if (record.handle) {
                    try {
                        void record.handle.cancel().catch((error) => {
                            this.log?.(`video: shutdown cancel failed: ${error.message}`);
                        });
                    }
                    catch (error) {
                        this.log?.(`video: shutdown cancel failed: ${error.message}`);
                    }
                }
                finishing.push(record.terminalPromise);
            }
            await Promise.all(finishing);
            await this.removeDirectory(this.tempRoot);
        })();
        return this.shutdownPromise;
    }
    snapshot(record) {
        let queuePosition = null;
        if (record.status === "queued") {
            const index = this.queue.indexOf(record);
            queuePosition = index >= 0 ? index + 1 : null;
        }
        const end = record.finishedAt ?? Date.now();
        const elapsed = record.startedAt === null ? 0 : Math.max(0, end - record.startedAt);
        return {
            task_id: record.id,
            status: record.status,
            queue_position: queuePosition,
            created_at: new Date(record.createdAt).toISOString(),
            started_at: record.startedAt === null ? null : new Date(record.startedAt).toISOString(),
            finished_at: record.finishedAt === null ? null : new Date(record.finishedAt).toISOString(),
            elapsed_ms: Math.round(elapsed),
            sample_fps: record.sampleFps,
            method: record.method,
            progress: { ...record.progress },
            video: { ...record.video },
            result: record.result,
            error: record.error ? { ...record.error } : null,
        };
    }
    dispatch() {
        if (this.shuttingDown || this.active) {
            return;
        }
        while (this.queue.length > 0) {
            const record = this.queue.shift();
            if (record.status !== "queued" || record.finishPromise) {
                continue;
            }
            this.active = record;
            record.status = "processing";
            record.startedAt = Date.now();
            // The engine's first event is "validating"; do not report the queued
            // stage while the task is already processing and waiting for it.
            record.progress = { ...record.progress, stage: "validating" };
            const handlers = {
                onProgress: (event) => {
                    if (record.finishPromise || record.status !== "processing") {
                        return;
                    }
                    record.progress = { ...event };
                },
                onResult: (result) => {
                    if (record.finishPromise) {
                        return;
                    }
                    if (record.progress.stage !== "completed") {
                        record.progress = {
                            stage: "completed",
                            percent: 100,
                            sampled_frames: result.frames.length,
                            timestamp_ms: result.video.duration_ms,
                            duration_ms: result.video.duration_ms,
                            frame_index: 0,
                        };
                    }
                    void this.finishRecord(record, "succeeded", result);
                },
                onError: (error) => {
                    if (record.finishPromise) {
                        return;
                    }
                    const detail = this.describeError(error);
                    void this.finishRecord(record, "failed", undefined, detail);
                },
                onCancelled: () => {
                    if (record.finishPromise) {
                        return;
                    }
                    void this.finishRecord(record, "cancelled");
                },
            };
            try {
                record.handle = this.backend.startVideoAnalysis(record.id, record.filePath, { sampleFps: record.sampleFps, method: record.method }, handlers);
            }
            catch (error) {
                const detail = this.describeError(error);
                void this.finishRecord(record, "failed", undefined, detail);
            }
            break;
        }
    }
    describeError(error) {
        if (error instanceof application_1.ApplicationError) {
            return {
                message: error.message,
                ...(error.code ? { code: error.code } : {}),
            };
        }
        this.log?.(`video: unexpected task failure: ${error?.message ?? String(error)}`);
        return {
            code: "analysis_failed",
            message: "视频分析失败，请检查服务窗口中的提示。",
        };
    }
    finishRecord(record, outcome, result, error) {
        if (record.finishPromise) {
            return record.finishPromise;
        }
        record.finishPromise = (async () => {
            await this.removeDirectory(record.directory);
            record.finishedAt = Date.now();
            if (outcome === "succeeded") {
                record.result = result ?? null;
            }
            if (outcome === "failed") {
                record.error = error ?? { code: "analysis_failed", message: "视频分析失败，请检查服务窗口中的提示。" };
            }
            record.status = outcome;
            if (this.active === record) {
                this.active = null;
            }
            record.handle = null;
            this.recordTerminal(record);
            record.resolveTerminal();
            this.dispatch();
        })();
        return record.finishPromise;
    }
    recordTerminal(record) {
        this.terminalOrder.push(record.id);
        while (this.terminalOrder.length > MAX_TERMINAL_TASKS) {
            const oldestId = this.terminalOrder.shift();
            if (oldestId === undefined) {
                break;
            }
            const oldest = this.tasks.get(oldestId);
            if (oldest && this.isTerminalStatus(oldest.status)) {
                this.tasks.delete(oldestId);
            }
        }
    }
    isTerminalStatus(status) {
        return status === "succeeded" || status === "failed" || status === "cancelled";
    }
    async removeDirectory(directory) {
        try {
            await (0, promises_1.rm)(directory, {
                recursive: true,
                force: true,
                maxRetries: 10,
                retryDelay: 100,
            });
        }
        catch (error) {
            this.log?.(`video: cannot remove temporary directory: ${error.message}`);
        }
    }
    notifyUploadWaiters() {
        if (this.activeUploads !== 0) {
            return;
        }
        const waiters = this.uploadWaiters.splice(0, this.uploadWaiters.length);
        for (const resolve of waiters) {
            resolve();
        }
    }
    waitForUploads() {
        if (this.activeUploads === 0) {
            return Promise.resolve();
        }
        return new Promise((resolve) => {
            this.uploadWaiters.push(resolve);
        });
    }
}
exports.VideoTaskManager = VideoTaskManager;
