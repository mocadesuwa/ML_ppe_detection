"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.createDemoServer = createDemoServer;
const node_http_1 = require("node:http");
const promises_1 = require("node:fs/promises");
const node_path_1 = require("node:path");
const application_1 = require("./application");
const STATIC_FILES = new Map([
    ["/", { filename: "index.html", contentType: "text/html; charset=utf-8" }],
    ["/favicon.svg", { filename: "favicon.svg", contentType: "image/svg+xml" }],
    ["/theme.js", { filename: "theme.js", contentType: "text/javascript; charset=utf-8" }],
    ["/model-status.js", { filename: "model-status.js", contentType: "text/javascript; charset=utf-8" }],
    ["/wenkai-ui.woff2", { filename: "wenkai-ui.woff2", contentType: "font/woff2" }],
    ["/app.js", { filename: "app.js", contentType: "text/javascript; charset=utf-8" }],
    ["/model.html", { filename: "model.html", contentType: "text/html; charset=utf-8" }],
    ["/model.js", { filename: "model.js", contentType: "text/javascript; charset=utf-8" }],
    ["/style.css", { filename: "style.css", contentType: "text/css; charset=utf-8" }],
    ["/training.js", { filename: "training.js", contentType: "text/javascript; charset=utf-8" }],
    ["/training-summary.json", { filename: "training-summary.json", contentType: "application/json; charset=utf-8" }],
]);
const SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; script-src 'self'; style-src 'self'; "
        + "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
};
const UPLOAD_TIMEOUT_MS = 15_000;
// Bound the bytes discarded after an early rejection; the request is still
// dropped without buffering once this cap or the timeout above is reached.
const MAX_REJECT_DRAIN_BYTES = 100 * 1024 * 1024 + 1024 * 1024;
// Allow a burst of about 100 simultaneous demo submissions (uploading + waiting
// + executing). Memory is bounded independently by the declared bytes reserved
// at admission time; excess requests are rejected before their body is buffered.
const MAX_ADMITTED_IMAGES = 100;
const MAX_BUFFERED_IMAGE_BYTES = 128 * 1024 * 1024;
const QUEUE_TIMEOUT_MS = 60_000;
const QUEUE_FULL_ERROR = "识别队列已满，请稍后重新识别。";
const IMAGE_BYTES_FULL_ERROR = "当前排队图片过多，请稍后重新识别。";
function queueTimeoutError(timeoutMs) {
    const duration = timeoutMs % 1000 === 0
        ? `${timeoutMs / 1000} 秒`
        : `${timeoutMs} 毫秒`;
    return `排队已超过 ${duration}，请稍后重新识别。`;
}
class PredictionQueue {
    limits;
    admitted = 0;
    bufferedBytes = 0;
    jobs = [];
    constructor(limits) {
        this.limits = limits;
    }
    /** Reserve one admitted slot and the declared image bytes before reading the body. */
    tryAdmit(bytes) {
        if (this.admitted >= this.limits.maxAdmitted) {
            return { ok: false, error: QUEUE_FULL_ERROR };
        }
        if (this.bufferedBytes + bytes > this.limits.maxBufferedBytes) {
            return { ok: false, error: IMAGE_BYTES_FULL_ERROR };
        }
        this.admitted += 1;
        this.bufferedBytes += bytes;
        return { ok: true, admission: { bytes, released: false } };
    }
    release(admission) {
        if (admission.released) {
            return;
        }
        admission.released = true;
        this.admitted -= 1;
        this.bufferedBytes -= admission.bytes;
    }
    position(id) {
        return this.jobs.findIndex((job) => job.id === id);
    }
    async run(id, response, predict) {
        if (id && this.position(id) !== -1) {
            sendJson(response, 409, { error: "重复的排队编号，请重新识别。" });
            return;
        }
        const job = { id, start: () => undefined };
        this.jobs.push(job);
        if (this.jobs.length > 1) {
            const ready = await new Promise((resolve) => {
                let settled = false;
                const finish = (start) => {
                    if (settled) {
                        return;
                    }
                    settled = true;
                    clearTimeout(timer);
                    response.off("close", cancel);
                    if (!start) {
                        const index = this.jobs.indexOf(job);
                        if (index !== -1) {
                            this.jobs.splice(index, 1);
                        }
                    }
                    resolve(start);
                };
                const cancel = () => finish(false);
                const timer = setTimeout(() => {
                    finish(false);
                    sendJson(response, 503, { error: queueTimeoutError(this.limits.queueTimeoutMs) });
                }, this.limits.queueTimeoutMs);
                response.once("close", cancel);
                job.start = () => finish(true);
            });
            if (!ready) {
                return;
            }
        }
        try {
            if (!response.destroyed) {
                await predict();
            }
        }
        finally {
            // Never promote a waiter until Python has finished the previous frame.
            const index = this.jobs.indexOf(job);
            if (index !== -1) {
                this.jobs.splice(index, 1);
            }
            this.jobs[0]?.start();
        }
    }
}
class ClientAbortError extends Error {
    constructor() {
        super("client aborted");
        this.name = "ClientAbortError";
    }
}
function createDemoServer(options) {
    const queue = new PredictionQueue({
        maxAdmitted: options.imageQueue?.maxAdmitted ?? MAX_ADMITTED_IMAGES,
        maxBufferedBytes: options.imageQueue?.maxBufferedBytes ?? MAX_BUFFERED_IMAGE_BYTES,
        queueTimeoutMs: options.imageQueue?.queueTimeoutMs ?? QUEUE_TIMEOUT_MS,
    });
    const server = (0, node_http_1.createServer)((request, response) => {
        void handleRequest(request, response, options, server, queue);
    });
    server.on("clientError", (_error, socket) => {
        socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
    });
    return server;
}
async function handleRequest(request, response, options, server, queue) {
    try {
        const port = serverPort(server);
        if (!allowedRequest(request, port)) {
            rejectJson(request, response, 403, { error: "仅允许本机同源访问。" });
            return;
        }
        if (request.method === "GET") {
            await handleGet(request, response, options, queue);
            return;
        }
        if (request.method === "POST") {
            await handlePost(request, response, options, queue);
            return;
        }
        if (request.method === "DELETE") {
            sendJson(response, 404, { error: "接口不存在。" });
            return;
        }
        rejectJson(request, response, 404, { error: "页面不存在。" });
    }
    catch (error) {
        if (error instanceof ClientAbortError) {
            return;
        }
        options.log?.(`http: ${error.message}`);
        if (!response.writableEnded && !response.destroyed) {
            rejectJson(request, response, 500, { error: "服务处理请求失败。" });
        }
    }
}
async function handleGet(request, response, options, queue) {
    const path = requestPath(request);
    if (path === "/api/queue") {
        const id = request.headers["x-queue-id"];
        const position = typeof id === "string" && id ? queue.position(id) : -1;
        sendJson(response, 200, { ahead: position < 0 ? null : position });
        return;
    }
    if (path === "/api/models") {
        let metadata;
        try {
            metadata = options.application.queryMetadata
                ? await options.application.queryMetadata()
                : options.application.metadata();
        }
        catch (error) {
            sendJson(response, 500, { error: error.message });
            return;
        }
        sendJson(response, 200, {
            ...metadata,
            server_preview: options.serverPreview,
        });
        return;
    }
    const file = STATIC_FILES.get(path);
    if (!file) {
        sendJson(response, 404, { error: "页面不存在。" });
        return;
    }
    try {
        const content = await (0, promises_1.readFile)((0, node_path_1.join)(options.staticRoot, file.filename));
        sendBytes(response, 200, content, file.contentType);
    }
    catch (error) {
        options.log?.(`http: cannot read static file ${file.filename}: ${error.message}`);
        sendJson(response, 500, { error: "页面读取失败。" });
    }
}
async function handlePost(request, response, options, queue) {
    const path = requestPath(request);
    if (path !== "/api/predict") {
        rejectJson(request, response, 404, { error: "接口不存在。" });
        return;
    }
    if (request.headers["transfer-encoding"]) {
        rejectJson(request, response, 400, { error: "请提交完整的图片文件。" });
        return;
    }
    let maxUploadBytes;
    try {
        maxUploadBytes = options.application.metadata().max_upload_bytes;
    }
    catch (error) {
        const status = error instanceof application_1.ApplicationError ? error.status : 500;
        rejectJson(request, response, status, { error: error.message });
        return;
    }
    const rawLength = request.headers["content-length"];
    const length = typeof rawLength === "string" && /^[0-9]+$/.test(rawLength)
        ? Number(rawLength) : Number.NaN;
    if (!Number.isSafeInteger(length) || length <= 0 || length > maxUploadBytes) {
        rejectJson(request, response, 413, { error: "请选择不超过8MB的图片。" });
        return;
    }
    const admitted = queue.tryAdmit(length);
    if (!admitted.ok) {
        rejectJson(request, response, 503, { error: admitted.error });
        return;
    }
    try {
        await predictUpload(request, response, options, queue, length, maxUploadBytes);
    }
    finally {
        queue.release(admitted.admission);
    }
}
async function predictUpload(request, response, options, queue, length, maxUploadBytes) {
    const uploadTimer = setTimeout(() => request.destroy(), UPLOAD_TIMEOUT_MS);
    let content;
    try {
        // The byte budget reserved at admission is the declared Content-Length.
        // Never buffer more than that declared length (also bounded by the global
        // upload cap) so a mismatched stream cannot overrun the queue budget.
        content = await readBody(request, length, Math.min(maxUploadBytes, length));
    }
    catch (error) {
        if (error instanceof ClientAbortError) {
            return;
        }
        if (error instanceof application_1.ApplicationError) {
            sendJson(response, error.status, { error: error.message });
            return;
        }
        options.log?.(`http: cannot read upload: ${error.message}`);
        sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" });
        return;
    }
    finally {
        clearTimeout(uploadTimer);
    }
    if (response.destroyed) {
        return;
    }
    const id = request.headers["x-queue-id"];
    const queueId = typeof id === "string" && id ? id : undefined;
    await queue.run(queueId, response, () => predictImage(request, response, options, content));
}
function requestPath(request) {
    const raw = request.url ?? "";
    const index = raw.indexOf("?");
    return index >= 0 ? raw.slice(0, index) : raw;
}
async function predictImage(request, response, options, content) {
    const modelHeader = request.headers["x-model-id"];
    const modelId = typeof modelHeader === "string" ? modelHeader : "yolo_two_stage";
    try {
        // A submitted frame keeps running in Python even if the HTTP client leaves.
        const result = await options.application.predict(modelId, content);
        if (!response.writableEnded && !response.destroyed) {
            sendJson(response, 200, result);
        }
    }
    catch (error) {
        if (response.destroyed || response.writableEnded) {
            return;
        }
        if (error instanceof application_1.ApplicationError) {
            sendJson(response, error.status, { error: error.message });
            return;
        }
        options.log?.(`http: prediction failed: ${error.message}`);
        sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" });
    }
}
function readBody(request, expected, limit) {
    return new Promise((resolve, reject) => {
        const chunks = [];
        let total = 0;
        const cleanup = () => {
            request.off("data", onData);
            request.off("end", onEnd);
            request.off("aborted", onAborted);
            request.off("error", onError);
        };
        const onData = (chunk) => {
            total += chunk.length;
            if (total > limit) {
                cleanup();
                reject(new application_1.ApplicationError(413, "请选择不超过8MB的图片。"));
                request.destroy();
                return;
            }
            chunks.push(chunk);
        };
        const onEnd = () => {
            cleanup();
            if (total !== expected) {
                reject(new application_1.ApplicationError(422, "图片上传不完整。"));
                return;
            }
            resolve(Buffer.concat(chunks));
        };
        const onAborted = () => {
            cleanup();
            reject(new ClientAbortError());
        };
        const onError = (error) => {
            cleanup();
            reject(error);
        };
        request.on("data", onData);
        request.on("end", onEnd);
        request.on("aborted", onAborted);
        request.on("error", onError);
    });
}
function allowedRequest(request, port) {
    const host = request.headers.host;
    if (!host) {
        return false;
    }
    const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
    const origin = request.headers.origin;
    return hosts.has(host) && (!origin || origin === `http://${host}`);
}
function serverPort(server) {
    const address = server.address();
    return typeof address === "object" && address ? address.port : 0;
}
function sendJson(response, status, value) {
    sendBytes(response, status, Buffer.from(JSON.stringify(value), "utf8"), "application/json; charset=utf-8");
}
function sendBytes(response, status, content, contentType) {
    if (response.writableEnded || response.destroyed) {
        return;
    }
    response.shouldKeepAlive = false;
    response.writeHead(status, {
        "Content-Type": contentType,
        "Content-Length": content.length,
        Connection: "close",
        ...SECURITY_HEADERS,
    });
    response.end(content);
}
/**
 * Reject a request whose body may still be arriving. The complete JSON response
 * (framed by Content-Length) is written immediately, but the connection is only
 * ended after the remaining request body has been discarded without buffering.
 * Node closes a "Connection: close" socket as soon as the response finishes;
 * doing that while a browser is still uploading causes a connection reset before
 * the browser can read this response. The timeout and discard cap bound how long
 * a stalled or oversized upload can occupy the server.
 */
function rejectJson(request, response, status, value) {
    if (response.writableEnded || response.destroyed) {
        request.resume();
        return;
    }
    const content = Buffer.from(JSON.stringify(value), "utf8");
    let requestEnded = request.readableEnded;
    let requestClosed = request.destroyed;
    let settled = false;
    let drainedBytes = 0;
    let timer = null;
    const cleanup = () => {
        if (timer) {
            clearTimeout(timer);
            timer = null;
        }
        request.off("data", onData);
        request.off("end", onRequestEnd);
        request.off("close", onRequestClose);
        request.off("aborted", onRequestAborted);
        request.off("error", onRequestError);
        response.off("close", onResponseClose);
        response.off("error", onResponseError);
    };
    const finishResponse = () => {
        if (settled) {
            return;
        }
        settled = true;
        cleanup();
        if (!response.writableEnded && !response.destroyed) {
            response.end();
        }
    };
    const abortConnection = () => {
        if (settled) {
            return;
        }
        settled = true;
        cleanup();
        if (!response.destroyed) {
            response.destroy();
        }
        if (!request.destroyed) {
            request.destroy();
        }
    };
    const onData = (chunk) => {
        drainedBytes += chunk.length;
        if (drainedBytes > MAX_REJECT_DRAIN_BYTES) {
            abortConnection();
        }
    };
    const onRequestEnd = () => {
        requestEnded = true;
        finishResponse();
    };
    const onRequestClose = () => {
        requestClosed = true;
        if (requestEnded) {
            finishResponse();
        }
        else {
            abortConnection();
        }
    };
    const onRequestAborted = () => {
        requestClosed = true;
        abortConnection();
    };
    const onRequestError = () => {
        abortConnection();
    };
    const onResponseClose = () => {
        if (!response.writableFinished) {
            abortConnection();
        }
    };
    const onResponseError = () => {
        abortConnection();
    };
    request.on("data", onData);
    request.on("end", onRequestEnd);
    request.on("close", onRequestClose);
    request.on("aborted", onRequestAborted);
    request.on("error", onRequestError);
    response.once("close", onResponseClose);
    response.once("error", onResponseError);
    timer = setTimeout(abortConnection, UPLOAD_TIMEOUT_MS);
    if (!requestEnded && !requestClosed) {
        request.resume();
    }
    response.shouldKeepAlive = false;
    response.writeHead(status, {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": content.length,
        Connection: "close",
        ...SECURITY_HEADERS,
    });
    // Send the complete body now, but keep the response open until the request
    // body is drained so Node does not tear down the socket mid-upload.
    response.write(content);
    if (requestEnded || requestClosed) {
        finishResponse();
    }
}
