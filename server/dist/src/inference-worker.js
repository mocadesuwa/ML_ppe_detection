"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.InferenceWorker = void 0;
const node_crypto_1 = require("node:crypto");
const node_child_process_1 = require("node:child_process");
const application_1 = require("./application");
const protocol_1 = require("./protocol");
const DEFAULT_HANDSHAKE_TIMEOUT_MS = 60_000;
const DEFAULT_PREDICT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RESTARTS = 3;
const DEFAULT_RESTART_BACKOFF_MS = 500;
const RESTART_BACKOFF_MAX_MS = 5_000;
const DEFAULT_STABLE_RESET_MS = 30_000;
const STOP_TIMEOUT_MS = 5_000;
const STOPPED_ERROR_MESSAGE = "识别服务已停止。";
const STOPPED_FOR_REQUESTS_MESSAGE = "识别服务已停止，请重新启动。";
const RECOVERY_PENDING_ERROR = "识别进程意外退出，正在恢复，请稍后重试。";
const RECOVERY_BUSY_ERROR = "识别服务正在恢复，请稍后重试。";
const RECOVERY_TIMEOUT_ERROR = "识别进程无响应，正在重启恢复，请稍后重试。";
const RECOVERY_FAILED_ERROR = "识别服务恢复失败，请重启本机服务。";
function formatDuration(milliseconds) {
    return milliseconds % 1000 === 0
        ? `${milliseconds / 1000} 秒`
        : `${milliseconds} 毫秒`;
}
function formatHandshakeDuration(milliseconds) {
    return milliseconds % 1000 === 0
        ? `${milliseconds / 1000}秒`
        : `${milliseconds}毫秒`;
}
function predictTimeoutError(timeoutMs) {
    return new application_1.ApplicationError(504, `识别超时（超过 ${formatDuration(timeoutMs)}），请稍后重新识别。`);
}
class InferenceWorker {
    options;
    session = null;
    phase = "starting";
    generationCounter = 0;
    stopping = false;
    closed = false;
    metadataValue = null;
    failureError = null;
    restartAttempts = 0;
    restartTimer = null;
    closePromise = null;
    readyPromise;
    resolveReady;
    rejectReady;
    initialReadySettled = false;
    predictTimeoutMs;
    maxRestarts;
    restartBackoffMs;
    stableResetMs;
    constructor(options) {
        this.options = options;
        this.predictTimeoutMs = options.predictTimeoutMs ?? DEFAULT_PREDICT_TIMEOUT_MS;
        this.maxRestarts = options.maxRestarts ?? DEFAULT_MAX_RESTARTS;
        this.restartBackoffMs = options.restartBackoffMs ?? DEFAULT_RESTART_BACKOFF_MS;
        this.stableResetMs = options.stableResetMs ?? DEFAULT_STABLE_RESET_MS;
        let resolveReady;
        let rejectReady;
        this.readyPromise = new Promise((resolve, reject) => {
            resolveReady = resolve;
            rejectReady = reject;
        });
        this.resolveReady = resolveReady;
        this.rejectReady = rejectReady;
        this.spawnSession();
    }
    ready() {
        return this.readyPromise;
    }
    metadata() {
        if (!this.metadataValue) {
            throw new application_1.ApplicationError(500, "识别服务尚未就绪。");
        }
        if (this.phase === "failed" && this.failureError) {
            throw this.failureError;
        }
        return this.metadataValue;
    }
    queryMetadata() {
        if (this.stopping || this.closed || this.phase === "closed") {
            return Promise.reject(new application_1.ApplicationError(500, STOPPED_FOR_REQUESTS_MESSAGE));
        }
        if (this.phase === "failed") {
            return Promise.reject(this.failureError ?? new application_1.ApplicationError(503, RECOVERY_FAILED_ERROR));
        }
        if (this.phase === "recovering") {
            return Promise.reject(new application_1.ApplicationError(503, RECOVERY_BUSY_ERROR));
        }
        const session = this.session;
        if (!session || !this.metadataValue || this.phase !== "ready"
            || session.dead || session.closedHandled) {
            return Promise.reject(new application_1.ApplicationError(500, STOPPED_FOR_REQUESTS_MESSAGE));
        }
        const id = (0, node_crypto_1.randomUUID)();
        return new Promise((resolve, reject) => {
            session.metadataPending.set(id, { resolve, reject });
            try {
                session.child.stdin.write((0, protocol_1.encodeJsonFrame)({ op: "metadata", id }), (error) => {
                    if (!error) {
                        return;
                    }
                    const entry = session.metadataPending.get(id);
                    if (entry) {
                        session.metadataPending.delete(id);
                        entry.reject(new application_1.ApplicationError(500, "无法向识别进程发送请求。"));
                    }
                    if (this.isActiveSession(session)) {
                        this.log(`worker: metadata write error: ${error.message}`);
                        this.handleTransportFailure(session, new application_1.ApplicationError(500, "识别进程连接已中断。"));
                    }
                });
            }
            catch (error) {
                session.metadataPending.delete(id);
                reject(new application_1.ApplicationError(500, `无法向识别进程发送请求：${error.message}`));
            }
        });
    }
    predict(modelId, content, signal) {
        if (this.stopping || this.closed || this.phase === "closed") {
            return Promise.reject(new application_1.ApplicationError(500, STOPPED_FOR_REQUESTS_MESSAGE));
        }
        if (this.phase === "failed") {
            return Promise.reject(this.failureError ?? new application_1.ApplicationError(503, RECOVERY_FAILED_ERROR));
        }
        if (this.phase === "recovering") {
            return Promise.reject(new application_1.ApplicationError(503, RECOVERY_BUSY_ERROR));
        }
        const session = this.session;
        if (!session || this.phase !== "ready" || !session.readyReceived
            || session.dead || session.closedHandled) {
            return Promise.reject(new application_1.ApplicationError(500, "识别服务尚未就绪。"));
        }
        if (!this.metadataValue || !Buffer.isBuffer(content) || content.length === 0
            || content.length > this.metadataValue.max_upload_bytes) {
            return Promise.reject(new application_1.ApplicationError(413, "请选择不超过8MB的图片。"));
        }
        if (signal?.aborted) {
            return Promise.reject(new Error("请求已中断。"));
        }
        const id = (0, node_crypto_1.randomUUID)();
        const header = {
            op: "predict",
            id,
            model: modelId,
            meta_len: 0,
            image_len: content.length,
        };
        const frame = Buffer.concat([(0, protocol_1.encodeJsonFrame)(header), content]);
        const timeoutMs = this.predictTimeoutMs;
        return new Promise((resolve, reject) => {
            let timer = null;
            let cleaned = false;
            const onAbort = () => {
                const entry = session.pending.get(id);
                if (!entry) {
                    return;
                }
                session.pending.delete(id);
                entry.cleanup();
                reject(new Error("请求已中断。"));
            };
            const cleanup = () => {
                if (cleaned) {
                    return;
                }
                cleaned = true;
                if (timer) {
                    clearTimeout(timer);
                    timer = null;
                }
                signal?.removeEventListener("abort", onAbort);
            };
            const onTimeout = () => {
                const entry = session.pending.get(id);
                if (!entry) {
                    return;
                }
                session.pending.delete(id);
                entry.cleanup();
                entry.reject(predictTimeoutError(timeoutMs));
                if (this.session === session && !session.dead && !session.closedHandled
                    && !this.stopping) {
                    this.log(`worker: prediction timed out after ${timeoutMs}ms; terminating generation ${session.generation}`);
                    this.startRecovery(session, "predict timeout", new application_1.ApplicationError(503, RECOVERY_TIMEOUT_ERROR));
                }
            };
            session.pending.set(id, { resolve, reject, cleanup });
            signal?.addEventListener("abort", onAbort, { once: true });
            timer = setTimeout(onTimeout, timeoutMs);
            try {
                session.child.stdin.write(frame, (error) => {
                    if (!error) {
                        return;
                    }
                    const entry = session.pending.get(id);
                    if (entry) {
                        session.pending.delete(id);
                        entry.cleanup();
                        entry.reject(new application_1.ApplicationError(500, "无法向识别进程发送请求。"));
                    }
                    if (this.isActiveSession(session)) {
                        this.log(`worker: predict write error: ${error.message}`);
                        this.handleTransportFailure(session, new application_1.ApplicationError(500, "识别进程连接已中断。"));
                    }
                });
            }
            catch (error) {
                session.pending.delete(id);
                cleanup();
                reject(new application_1.ApplicationError(500, `无法向识别进程发送请求：${error.message}`));
            }
        });
    }
    /** Synchronous best-effort cleanup for process exit hooks. */
    terminate() {
        this.stopping = true;
        this.closed = true;
        this.phase = "closed";
        if (this.restartTimer) {
            clearTimeout(this.restartTimer);
            this.restartTimer = null;
        }
        if (!this.initialReadySettled) {
            this.initialReadySettled = true;
            this.rejectReady(new application_1.ApplicationError(500, STOPPED_ERROR_MESSAGE));
        }
        const session = this.session;
        if (!session) {
            return;
        }
        session.dead = true;
        session.recoveryStarted = true;
        this.clearSessionTimers(session);
        this.failSession(session, new application_1.ApplicationError(500, STOPPED_ERROR_MESSAGE));
        if (!session.closedHandled) {
            this.killChild(session);
        }
    }
    async close() {
        if (this.closePromise) {
            return this.closePromise;
        }
        this.closePromise = this.performClose();
        return this.closePromise;
    }
    async performClose() {
        this.stopping = true;
        this.closed = true;
        this.phase = "closed";
        if (this.restartTimer) {
            clearTimeout(this.restartTimer);
            this.restartTimer = null;
        }
        if (!this.initialReadySettled) {
            this.initialReadySettled = true;
            this.rejectReady(new application_1.ApplicationError(500, STOPPED_ERROR_MESSAGE));
        }
        const session = this.session;
        if (!session) {
            return;
        }
        session.dead = true;
        session.recoveryStarted = true;
        this.clearSessionTimers(session);
        this.failSession(session, new application_1.ApplicationError(500, STOPPED_ERROR_MESSAGE));
        if (!session.closedHandled) {
            this.killChild(session);
        }
        let stopTimer = null;
        const stopped = await Promise.race([
            session.exitPromise.then(() => true),
            new Promise((resolve) => {
                stopTimer = setTimeout(() => resolve(false), STOP_TIMEOUT_MS);
            }),
        ]);
        if (stopTimer) {
            clearTimeout(stopTimer);
            stopTimer = null;
        }
        if (!stopped) {
            try {
                session.child.kill("SIGKILL");
            }
            catch {
                // The process may have exited between the timeout and this call.
            }
            await session.exitPromise;
        }
    }
    spawnSession() {
        const generation = ++this.generationCounter;
        const child = (0, node_child_process_1.spawn)(this.options.command, this.options.args, {
            cwd: this.options.cwd,
            env: this.options.env,
            windowsHide: true,
            detached: process.platform !== "win32",
            stdio: ["pipe", "pipe", "pipe"],
        });
        let resolveExit;
        const exitPromise = new Promise((resolve) => {
            resolveExit = resolve;
        });
        const session = {
            generation,
            child,
            decoder: new protocol_1.FrameDecoder(),
            pending: new Map(),
            metadataPending: new Map(),
            handshakeTimer: null,
            stableResetTimer: null,
            exitPromise,
            resolveExit,
            closedHandled: false,
            dead: false,
            recoveryStarted: false,
            readyReceived: false,
            stderrRemainder: "",
        };
        this.session = session;
        child.stdout.on("data", (chunk) => {
            if (!this.isActiveSession(session)) {
                return;
            }
            this.handleStdout(session, chunk);
        });
        child.stdout.on("error", (error) => this.log(`worker: stdout error: ${error.message}`));
        child.stderr.on("data", (chunk) => {
            if (!this.isActiveSession(session)) {
                return;
            }
            this.handleStderr(session, chunk);
        });
        child.stderr.on("error", (error) => this.log(`worker: stderr error: ${error.message}`));
        child.stdin.on("error", (error) => {
            this.log(`worker: stdin error: ${error.message}`);
            if (!this.isActiveSession(session)) {
                return;
            }
            this.handleTransportFailure(session, new application_1.ApplicationError(500, "无法向识别进程发送请求。"));
        });
        child.on("error", (error) => {
            this.log(`worker: spawn error: ${error.message}`);
            this.handleSessionError(session);
        });
        child.on("close", (code, signal) => this.handleSessionClosed(session, code, signal));
        const handshakeTimeoutMs = this.options.handshakeTimeoutMs ?? DEFAULT_HANDSHAKE_TIMEOUT_MS;
        session.handshakeTimer = setTimeout(() => {
            session.handshakeTimer = null;
            if (this.session !== session || session.dead || session.closedHandled) {
                return;
            }
            const error = new application_1.ApplicationError(500, `识别进程未在${formatHandshakeDuration(handshakeTimeoutMs)}内就绪。`);
            this.log(`worker: ${error.message}`);
            if (!this.initialReadySettled) {
                this.failInitialStartup(session, error);
                return;
            }
            this.startRecovery(session, "handshake timeout", error);
        }, handshakeTimeoutMs);
    }
    isActiveSession(session) {
        return this.session === session
            && !session.dead
            && !session.closedHandled
            && !this.stopping;
    }
    handleStdout(session, chunk) {
        let frames;
        try {
            frames = session.decoder.push(chunk);
        }
        catch (error) {
            this.fatal(session, new application_1.ApplicationError(500, `识别进程返回了无效的数据：${error.message}`));
            return;
        }
        for (const frame of frames) {
            this.handleMessage(session, frame);
            if (!this.isActiveSession(session)) {
                return;
            }
        }
    }
    handleMessage(session, value) {
        if (!this.isActiveSession(session)) {
            return;
        }
        if (!value || typeof value !== "object") {
            this.fatal(session, new application_1.ApplicationError(500, "识别进程返回了无效的消息。"));
            return;
        }
        const message = value;
        if (message.type === "ready") {
            if (session.readyReceived || !(0, protocol_1.isModelsMetadata)(message.metadata)) {
                this.fatal(session, new application_1.ApplicationError(500, "识别进程的启动消息无效。"));
                return;
            }
            session.readyReceived = true;
            if (session.handshakeTimer) {
                clearTimeout(session.handshakeTimer);
                session.handshakeTimer = null;
            }
            this.metadataValue = message.metadata;
            if (!this.initialReadySettled) {
                this.initialReadySettled = true;
                this.phase = "ready";
                this.resolveReady(message.metadata);
                return;
            }
            this.phase = "ready";
            this.startStableTimer(session);
            this.log(`worker: restarted worker ready (generation ${session.generation})`);
            return;
        }
        if (message.type === "metadata_result") {
            if (typeof message.id !== "string" || message.status !== 200
                || !(0, protocol_1.isModelsMetadata)(message.metadata)) {
                this.fatal(session, new application_1.ApplicationError(500, "识别进程返回了无效的模型信息。"));
                return;
            }
            const metadata = message.metadata;
            this.metadataValue = metadata;
            const entry = session.metadataPending.get(message.id);
            if (!entry) {
                return;
            }
            session.metadataPending.delete(message.id);
            entry.resolve(metadata);
            return;
        }
        if (message.type === "result") {
            if (typeof message.id !== "string" || message.status !== 200
                || !(0, protocol_1.isPredictionResult)(message.body)) {
                this.fatal(session, new application_1.ApplicationError(500, "识别进程返回了无效的结果。"));
                return;
            }
            const prediction = message.body;
            this.settle(session, message.id, (entry) => entry.resolve(prediction));
            return;
        }
        if (message.type === "error") {
            if (typeof message.id !== "string" || typeof message.status !== "number"
                || typeof message.error !== "string"
                || (message.code !== undefined && typeof message.code !== "string")) {
                this.fatal(session, new application_1.ApplicationError(500, "识别进程返回了无效的错误。"));
                return;
            }
            const error = new application_1.ApplicationError(message.status, message.error, message.code);
            if (session.pending.has(message.id)) {
                this.settle(session, message.id, (entry) => entry.reject(error));
                return;
            }
            const metadataEntry = session.metadataPending.get(message.id);
            if (metadataEntry) {
                session.metadataPending.delete(message.id);
                metadataEntry.reject(error);
                return;
            }
            return;
        }
        this.fatal(session, new application_1.ApplicationError(500, "识别进程返回了未知的消息。"));
    }
    settle(session, id, action) {
        const entry = session.pending.get(id);
        if (!entry) {
            // A client may have aborted, timed out, or the response is stale from an
            // older generation; it is intentionally discarded.
            return;
        }
        session.pending.delete(id);
        entry.cleanup();
        action(entry);
    }
    startStableTimer(session) {
        if (session.stableResetTimer) {
            clearTimeout(session.stableResetTimer);
        }
        session.stableResetTimer = setTimeout(() => {
            session.stableResetTimer = null;
            if (this.session !== session || session.dead || session.closedHandled
                || this.stopping || this.phase !== "ready") {
                return;
            }
            if (this.restartAttempts !== 0) {
                this.log(`worker: stable for ${this.stableResetMs}ms; resetting restart counter (generation ${session.generation})`);
            }
            this.restartAttempts = 0;
        }, this.stableResetMs);
    }
    handleStderr(session, chunk) {
        session.stderrRemainder += chunk.toString("utf8");
        const lines = session.stderrRemainder.split(/\r?\n/);
        session.stderrRemainder = lines.pop() ?? "";
        for (const line of lines) {
            if (line) {
                this.log(`worker: ${line}`);
            }
        }
    }
    markSessionClosed(session) {
        if (session.closedHandled) {
            return;
        }
        session.closedHandled = true;
        this.clearSessionTimers(session);
        if (session.stderrRemainder) {
            if (this.session === session && !session.dead) {
                this.log(`worker: ${session.stderrRemainder}`);
            }
            session.stderrRemainder = "";
        }
        session.resolveExit();
    }
    handleSessionClosed(session, code, signal) {
        if (session.closedHandled) {
            return;
        }
        this.markSessionClosed(session);
        this.handleSessionExit(session, code, signal, false);
    }
    handleSessionError(session) {
        if (session.closedHandled) {
            return;
        }
        this.markSessionClosed(session);
        this.handleSessionExit(session, null, null, true);
    }
    handleSessionExit(session, code, signal, spawnFailed) {
        if (this.session !== session) {
            return;
        }
        if (session.dead) {
            return;
        }
        session.dead = true;
        if (this.stopping) {
            this.failSession(session, new application_1.ApplicationError(500, STOPPED_ERROR_MESSAGE));
            return;
        }
        if (!this.initialReadySettled) {
            const error = spawnFailed
                ? new application_1.ApplicationError(500, "识别进程未能启动。")
                : new application_1.ApplicationError(500, "识别服务已退出，请重新启动。");
            this.failInitialStartup(session, error);
            return;
        }
        const detail = spawnFailed
            ? "spawn error"
            : signal ? `signal ${signal}` : `exit code ${code ?? "unknown"}`;
        this.log(`worker: exited unexpectedly (${detail})`);
        this.options.onUnexpectedExit?.(detail);
        this.startRecovery(session, `unexpected exit (${detail})`, new application_1.ApplicationError(503, RECOVERY_PENDING_ERROR));
    }
    handleTransportFailure(session, error) {
        if (!this.isActiveSession(session)) {
            return;
        }
        if (!this.initialReadySettled) {
            this.failInitialStartup(session, error);
            return;
        }
        this.startRecovery(session, "worker connection error", error);
    }
    failInitialStartup(session, error) {
        this.phase = "failed";
        this.failureError = error instanceof application_1.ApplicationError
            ? error
            : new application_1.ApplicationError(500, error.message);
        if (!this.initialReadySettled) {
            this.initialReadySettled = true;
            if (session.handshakeTimer) {
                clearTimeout(session.handshakeTimer);
                session.handshakeTimer = null;
            }
            this.rejectReady(error);
        }
        session.dead = true;
        session.recoveryStarted = true;
        this.clearSessionTimers(session);
        this.failSession(session, error);
        if (!session.closedHandled) {
            this.killChild(session);
        }
    }
    startRecovery(session, reason, pendingError) {
        if (session.recoveryStarted) {
            return;
        }
        session.recoveryStarted = true;
        session.dead = true;
        this.clearSessionTimers(session);
        if (this.stopping || this.phase === "closed") {
            this.failSession(session, pendingError);
            if (!session.closedHandled) {
                this.killChild(session);
            }
            return;
        }
        if (!this.initialReadySettled) {
            this.failInitialStartup(session, pendingError);
            return;
        }
        this.phase = "recovering";
        this.failSession(session, pendingError);
        if (!session.closedHandled) {
            this.log(`worker: terminating generation ${session.generation} after ${reason}`);
            this.killChild(session);
        }
        if (this.restartAttempts >= this.maxRestarts) {
            this.failClosed();
            return;
        }
        const attempt = this.restartAttempts + 1;
        this.restartAttempts = attempt;
        const delay = this.restartBackoffDelay(attempt);
        this.log(`worker: restart scheduled in ${delay}ms (attempt ${attempt}/${this.maxRestarts})`);
        void session.exitPromise.then(() => {
            if (this.stopping || this.phase === "closed") {
                return;
            }
            if (this.session !== session) {
                return;
            }
            this.restartTimer = setTimeout(() => {
                this.restartTimer = null;
                if (this.stopping || this.phase === "closed") {
                    return;
                }
                this.spawnSession();
            }, delay);
        });
    }
    restartBackoffDelay(attempt) {
        const exponent = Math.max(0, attempt - 1);
        const cap = Math.max(this.restartBackoffMs, RESTART_BACKOFF_MAX_MS);
        return Math.min(this.restartBackoffMs * 2 ** exponent, cap);
    }
    failClosed() {
        this.phase = "failed";
        this.failureError = new application_1.ApplicationError(503, RECOVERY_FAILED_ERROR);
        if (this.restartTimer) {
            clearTimeout(this.restartTimer);
            this.restartTimer = null;
        }
        this.log(`worker: recovery failed after ${this.maxRestarts} restart attempts; entering fail-closed mode`);
    }
    fatal(session, error) {
        if (this.session !== session || session.dead || session.closedHandled || this.stopping) {
            return;
        }
        this.log(`worker: ${error.message}`);
        if (!this.initialReadySettled) {
            this.failInitialStartup(session, error);
            return;
        }
        this.startRecovery(session, `worker error: ${error.message}`, error);
    }
    clearSessionTimers(session) {
        if (session.handshakeTimer) {
            clearTimeout(session.handshakeTimer);
            session.handshakeTimer = null;
        }
        if (session.stableResetTimer) {
            clearTimeout(session.stableResetTimer);
            session.stableResetTimer = null;
        }
    }
    failSession(session, error) {
        for (const [id, entry] of session.pending) {
            session.pending.delete(id);
            entry.cleanup();
            entry.reject(error);
        }
        for (const [id, entry] of session.metadataPending) {
            session.metadataPending.delete(id);
            entry.reject(error);
        }
    }
    killChild(session) {
        const pid = session.child.pid;
        if (!pid) {
            return;
        }
        if (session.child.exitCode !== null || session.child.signalCode !== null) {
            return;
        }
        if (process.platform === "win32") {
            try {
                // The project venv python.exe is a launcher that starts the real
                // interpreter as a child; kill the whole tree, not only the launcher.
                (0, node_child_process_1.spawnSync)("taskkill", ["/pid", String(pid), "/T", "/F"], {
                    windowsHide: true,
                    stdio: "ignore",
                });
            }
            catch {
                // Fall back to the direct child below.
            }
        }
        else {
            try {
                process.kill(-pid, "SIGTERM");
            }
            catch {
                // Fall back to the direct child below.
            }
        }
        try {
            if (session.child.exitCode === null) {
                session.child.kill();
            }
        }
        catch {
            // The pipe may already be gone.
        }
    }
    log(message) {
        this.options.log?.(message);
    }
}
exports.InferenceWorker = InferenceWorker;
