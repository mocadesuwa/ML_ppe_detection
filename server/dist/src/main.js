"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
const node_child_process_1 = require("node:child_process");
const node_fs_1 = require("node:fs");
const node_path_1 = require("node:path");
const http_1 = require("./http");
const inference_worker_1 = require("./inference-worker");
const ROOT = (0, node_path_1.resolve)((0, node_path_1.dirname)(__filename), "..", "..", "..");
const DEFAULT_WEIGHTS = "results/classification/goggles_v2_control/best.pt";
const DEFAULT_CANDIDATE = "results/classification/goggles_v4_tail4/best.pt";
function log(message) {
    process.stderr.write(`${message}\n`);
}
function absolute(value) {
    return (0, node_path_1.isAbsolute)(value) ? value : (0, node_path_1.resolve)(ROOT, value);
}
function usage() {
    return [
        "用法：node server/dist/src/main.js [选项]",
        "",
        "  --weights <path>       基线模型 best.pt（默认 results/classification/goggles_v2_control/best.pt）",
        "  --candidate <path>     可选的候选模型 best.pt",
        "  --no-candidate         不加载默认候选模型",
        "  --position             启用本机 ONNX 权重的位置判定实验选项",
        "  --yolo                 启用双阶段 YOLO 实验选项（使用本地权重）",
        "  --device <cpu|0>       推理设备；普通模式默认 0，预览模式默认 cpu",
        "  --port <0-65535>       监听端口（默认 8765；0 表示自动分配）",
        "  --python <path>        项目 Python 解释器（默认 .venv 中的解释器）",
        "  --server-preview       预览模式：CPU 默认、同一时间只处理一张上传",
        "  --open-browser         就绪后打开本机页面",
        "  --help                 显示本帮助",
    ].join("\n");
}
function parseArgs(argv) {
    let weights = DEFAULT_WEIGHTS;
    let candidate = null;
    let candidateExplicit = false;
    let noCandidate = false;
    let position = false;
    let yolo = false;
    let device = null;
    let port = 8765;
    let python = null;
    let serverPreview = false;
    let openBrowser = false;
    for (let index = 0; index < argv.length; index += 1) {
        const argument = argv[index];
        const value = () => {
            const next = argv[index + 1];
            if (next === undefined) {
                throw new Error(`${argument} 缺少参数。`);
            }
            index += 1;
            return next;
        };
        switch (argument) {
            case "--weights":
                weights = value();
                break;
            case "--candidate":
                candidate = value();
                candidateExplicit = true;
                break;
            case "--no-candidate":
                noCandidate = true;
                break;
            case "--position":
                position = true;
                break;
            case "--yolo":
                yolo = true;
                break;
            case "--device":
                device = value();
                break;
            case "--port": {
                const raw = value();
                if (!/^[0-9]+$/.test(raw)) {
                    throw new Error("端口需在0到65535之间。");
                }
                port = Number(raw);
                if (!Number.isSafeInteger(port) || port < 0 || port > 65535) {
                    throw new Error("端口需在0到65535之间。");
                }
                break;
            }
            case "--python":
                python = value();
                break;
            case "--server-preview":
                serverPreview = true;
                break;
            case "--open-browser":
                openBrowser = true;
                break;
            case "--help":
            case "-h":
                return null;
            default:
                throw new Error(`未知参数：${argument}`);
        }
    }
    const defaultPython = process.platform === "win32"
        ? (0, node_path_1.join)(ROOT, ".venv", "Scripts", "python.exe")
        : (0, node_path_1.join)(ROOT, ".venv", "bin", "python");
    const resolvedPython = python ? absolute(python) : defaultPython;
    if (!(0, node_fs_1.existsSync)(resolvedPython)) {
        throw new Error(`找不到项目 Python 环境：${resolvedPython}`);
    }
    const resolvedWeights = absolute(weights);
    if (!(0, node_fs_1.existsSync)(resolvedWeights)) {
        throw new Error(`找不到基线模型：${resolvedWeights}`);
    }
    if (!candidateExplicit && !noCandidate) {
        const fallback = absolute(DEFAULT_CANDIDATE);
        if ((0, node_fs_1.existsSync)(fallback)) {
            candidate = fallback;
        }
    }
    else if (candidate) {
        candidate = absolute(candidate);
        if (!(0, node_fs_1.existsSync)(candidate)) {
            throw new Error(`找不到候选模型：${candidate}`);
        }
    }
    return {
        weights: resolvedWeights,
        candidate,
        position,
        yolo,
        device: device ?? (serverPreview ? "cpu" : "0"),
        port,
        python: resolvedPython,
        serverPreview,
        openBrowser,
    };
}
function listen(server, port) {
    return new Promise((resolveListen, rejectListen) => {
        const onError = (error) => {
            server.off("error", onError);
            rejectListen(error);
        };
        server.once("error", onError);
        server.listen(port, "127.0.0.1", () => {
            server.off("error", onError);
            resolveListen();
        });
    });
}
function openBrowser(url) {
    const command = process.platform === "win32" ? "cmd" : "xdg-open";
    const args = process.platform === "win32" ? ["/c", "start", "", url] : [url];
    try {
        const child = (0, node_child_process_1.spawn)(command, args, { stdio: "ignore", windowsHide: true });
        child.on("error", (error) => log(`无法打开浏览器：${error.message}`));
        child.unref();
    }
    catch (error) {
        log(`无法打开浏览器：${error.message}`);
    }
}
async function main() {
    let options;
    try {
        options = parseArgs(process.argv.slice(2));
    }
    catch (error) {
        log(error.message);
        process.exitCode = 2;
        return;
    }
    if (!options) {
        process.stdout.write(`${usage()}\n`);
        return;
    }
    let server = null;
    let stopping = false;
    let worker;
    const stop = async (code) => {
        if (stopping) {
            return;
        }
        stopping = true;
        log("正在停止本机服务…");
        if (server?.listening) {
            const closed = new Promise((resolveClose) => {
                server?.close(() => resolveClose());
            });
            server.closeAllConnections();
            await closed;
        }
        await worker.close();
        process.exitCode = code;
    };
    worker = new inference_worker_1.InferenceWorker({
        command: options.python,
        args: [
            "-X", "utf8", "-u", "-m", "src.backend.inference_worker",
            "--weights", options.weights,
            "--device", options.device,
            ...(options.candidate ? ["--candidate", options.candidate] : []),
            ...(options.position ? ["--position"] : []),
            ...(options.yolo ? ["--yolo"] : []),
        ],
        cwd: ROOT,
        env: { ...process.env, PYTHONIOENCODING: "utf-8" },
        log,
        onUnexpectedExit: (detail) => {
            if (!stopping) {
                log(`推理进程意外退出（${detail}），本机服务将停止。`);
                void stop(1);
            }
        },
    });
    process.on("SIGINT", () => {
        void stop(0);
    });
    process.on("SIGTERM", () => {
        void stop(0);
    });
    // Last-resort cleanup if the Node process exits outside the normal stop path.
    process.on("exit", () => {
        worker.terminate();
    });
    try {
        const metadata = await worker.ready();
        log(`推理进程就绪：${metadata.models.map((model) => model.id).join(", ")}（device ${options.device}）`);
        server = (0, http_1.createDemoServer)({
            application: worker,
            staticRoot: (0, node_path_1.join)(ROOT, "web", "dist"),
            serverPreview: options.serverPreview,
            log,
        });
        await listen(server, options.port);
        const address = server.address();
        const actualPort = typeof address === "object" && address ? address.port : options.port;
        const url = `http://127.0.0.1:${actualPort}`;
        process.stdout.write(`Local goggles demo: ${url}\n`);
        process.stdout.write("Static head images only. Uploads stay in memory; Ctrl+C stops the server.\n");
        if (options.openBrowser) {
            openBrowser(url);
        }
    }
    catch (error) {
        log(`本机服务未能启动：${error.message}`);
        await stop(1);
    }
}
void main();
