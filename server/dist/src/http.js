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
    ["/app.js", { filename: "app.js", contentType: "text/javascript; charset=utf-8" }],
    ["/style.css", { filename: "style.css", contentType: "text/css; charset=utf-8" }],
    ["/training.js", { filename: "training.js", contentType: "text/javascript; charset=utf-8" }],
    ["/training-summary.json", { filename: "training-summary.json", contentType: "application/json; charset=utf-8" }],
]);
const SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; "
        + "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
};
class ClientAbortError extends Error {
    constructor() {
        super("client aborted");
        this.name = "ClientAbortError";
    }
}
function createDemoServer(options) {
    const previewSlot = { busy: false };
    const server = (0, node_http_1.createServer)((request, response) => {
        void handleRequest(request, response, options, server, previewSlot);
    });
    server.on("clientError", (_error, socket) => {
        socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
    });
    return server;
}
async function handleRequest(request, response, options, server, previewSlot) {
    try {
        const port = serverPort(server);
        if (!allowedRequest(request, port)) {
            sendJson(response, 403, { error: "仅允许本机同源访问。" }, true, request);
            return;
        }
        if (request.method === "GET") {
            await handleGet(request, response, options);
            return;
        }
        if (request.method === "POST") {
            await handlePost(request, response, options, previewSlot);
            return;
        }
        sendJson(response, 404, { error: "页面不存在。" }, true, request);
    }
    catch (error) {
        if (error instanceof ClientAbortError) {
            return;
        }
        options.log?.(`http: ${error.message}`);
        if (!response.writableEnded && !response.destroyed) {
            sendJson(response, 500, { error: "服务处理请求失败。" }, true, request);
        }
    }
}
async function handleGet(request, response, options) {
    const path = request.url ?? "";
    if (path === "/api/models") {
        let metadata;
        try {
            metadata = options.application.metadata();
        }
        catch (error) {
            sendJson(response, 500, { error: error.message }, false);
            return;
        }
        sendJson(response, 200, { ...metadata, server_preview: options.serverPreview }, false);
        return;
    }
    const file = STATIC_FILES.get(path);
    if (!file) {
        sendJson(response, 404, { error: "页面不存在。" }, false);
        return;
    }
    try {
        const content = await (0, promises_1.readFile)((0, node_path_1.join)(options.staticRoot, file.filename));
        sendBytes(response, 200, content, file.contentType, false);
    }
    catch (error) {
        options.log?.(`http: cannot read static file ${file.filename}: ${error.message}`);
        sendJson(response, 500, { error: "页面读取失败。" }, false);
    }
}
async function handlePost(request, response, options, previewSlot) {
    if (request.url !== "/api/predict") {
        sendJson(response, 404, { error: "接口不存在。" }, false);
        return;
    }
    if (request.headers["transfer-encoding"]) {
        sendJson(response, 400, { error: "请提交完整的图片文件。" }, true, request);
        return;
    }
    if (options.serverPreview && previewSlot.busy) {
        sendJson(response, 503, {
            error: "服务器正在识别另一张图片，请稍后再点“开始识别”。",
        }, true, request);
        return;
    }
    if (options.serverPreview) {
        previewSlot.busy = true;
        response.once("close", () => {
            previewSlot.busy = false;
        });
    }
    let maxUploadBytes;
    try {
        maxUploadBytes = options.application.metadata().max_upload_bytes;
    }
    catch (error) {
        sendJson(response, 500, { error: error.message }, true, request);
        return;
    }
    const rawLength = request.headers["content-length"];
    const length = typeof rawLength === "string" && /^[0-9]+$/.test(rawLength)
        ? Number(rawLength) : Number.NaN;
    if (!Number.isSafeInteger(length) || length <= 0 || length > maxUploadBytes) {
        sendJson(response, 413, { error: "请选择不超过8MB的图片。" }, true, request);
        return;
    }
    request.setTimeout(15_000, () => {
        request.destroy(new Error("上传超时"));
    });
    let content;
    try {
        content = await readBody(request, length, maxUploadBytes);
    }
    catch (error) {
        if (error instanceof ClientAbortError) {
            return;
        }
        if (error instanceof application_1.ApplicationError) {
            sendJson(response, error.status, { error: error.message }, error.status !== 200, request);
            return;
        }
        options.log?.(`http: cannot read upload: ${error.message}`);
        sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" }, true, request);
        return;
    }
    // The upload timeout must not abort a slow first model load.
    request.setTimeout(0);
    const controller = new AbortController();
    response.once("close", () => {
        if (!response.writableEnded) {
            controller.abort();
        }
    });
    const modelHeader = request.headers["x-model-id"];
    const modelId = typeof modelHeader === "string" ? modelHeader : "yolo_two_stage";
    try {
        const result = await options.application.predict(modelId, content, controller.signal);
        if (!response.writableEnded && !response.destroyed) {
            sendJson(response, 200, result, false);
        }
    }
    catch (error) {
        if (controller.signal.aborted || response.destroyed || response.writableEnded) {
            return;
        }
        if (error instanceof application_1.ApplicationError) {
            sendJson(response, error.status, { error: error.message }, false);
            return;
        }
        options.log?.(`http: prediction failed: ${error.message}`);
        sendJson(response, 500, { error: "识别失败，请检查服务窗口中的提示。" }, false);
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
function sendJson(response, status, value, closeBody = false, request) {
    sendBytes(response, status, Buffer.from(JSON.stringify(value), "utf8"), "application/json; charset=utf-8", closeBody, request);
}
function sendBytes(response, status, content, contentType, closeBody = false, request) {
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
    if (closeBody && request) {
        response.once("finish", () => {
            request.destroy();
        });
    }
}
