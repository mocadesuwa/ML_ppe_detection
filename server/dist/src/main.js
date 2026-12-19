"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
const node_child_process_1 = require("node:child_process");
const node_fs_1 = require("node:fs");
const node_os_1 = require("node:os");
const node_path_1 = require("node:path");
const http_1 = require("./http");
const inference_worker_1 = require("./inference-worker");
const ROOT = (0, node_path_1.resolve)((0, node_path_1.dirname)(__filename), "..", "..", "..");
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
        "  --device <cpu|0>       推理设备；Round 7 演示配置固定为 CPU，默认 cpu",
        "  --port <0-65535>       监听端口（默认 8765；0 表示自动分配）",
        "  --python <path>        项目 Python 解释器（默认 .venv 中的解释器）",
        "  --server-preview       预览模式（默认即 CPU；保留该开关兼容旧命令）",
        "  --open-browser         就绪后打开本机页面",
        "  --local-config         让推理进程使用个人配置中的模型和实验",
        "  --predict-timeout-ms <ms> 单次推理等待上限（毫秒，正整数，默认 30000）",
        "  环境变量 GOGGLES_CV_THREADS 覆盖 OpenCV 推理线程（未设置或空串时默认 min(20, CPU 逻辑核数)）",
        "  --help                 显示本帮助",
    ].join("\n");
}
function parseArgs(argv) {
    let device = null;
    let port = 8765;
    let python = null;
    let serverPreview = false;
    let openBrowser = false;
    let localConfig = false;
    let predictTimeoutMs;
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
            // Older deployed launchers pass these switches for the same YOLO service.
            case "--no-candidate":
            case "--yolo":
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
            case "--local-config":
                localConfig = true;
                break;
            case "--predict-timeout-ms": {
                const raw = value();
                const parsed = /^[0-9]+$/.test(raw) ? Number(raw) : Number.NaN;
                if (!Number.isSafeInteger(parsed) || parsed <= 0 || parsed > 2_147_483_647) {
                    throw new Error("--predict-timeout-ms 需为正整数（毫秒），且不超过 2147483647。");
                }
                predictTimeoutMs = parsed;
                break;
            }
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
    return {
        // Round 7 fixes the demo configuration to CPU; direct Node launches must
        // not silently drift to CUDA when --device is omitted.
        device: device ?? "cpu",
        port,
        python: resolvedPython,
        serverPreview,
        openBrowser,
        localConfig,
        predictTimeoutMs,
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
    const workerEnv = {
        ...process.env,
        PYTHONIOENCODING: "utf-8",
    };
    const explicitCvThreads = process.env.GOGGLES_CV_THREADS;
    if (explicitCvThreads === undefined || explicitCvThreads === "") {
        const defaultCvThreads = String(Math.min(20, (0, node_os_1.availableParallelism)()));
        workerEnv.GOGGLES_CV_THREADS = defaultCvThreads;
        log(`OpenCV 推理线程：${defaultCvThreads}（默认 min(20, CPU 逻辑核数)）；可用 GOGGLES_CV_THREADS 覆盖。`);
    }
    else {
        log(`OpenCV 推理线程：${explicitCvThreads}（来自 GOGGLES_CV_THREADS）。`);
    }
    worker = new inference_worker_1.InferenceWorker({
        command: options.python,
        args: [
            "-X", "utf8", "-u", "-m", "src.backend.inference_worker",
            "--device", options.device,
            ...(options.localConfig ? ["--local-config"] : []),
        ],
        cwd: ROOT,
        env: workerEnv,
        predictTimeoutMs: options.predictTimeoutMs,
        log,
        onUnexpectedExit: (detail) => {
            if (!stopping) {
                log(`推理进程意外退出（${detail}），正在自动恢复；本机服务保持运行。`);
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
        process.stdout.write("Single-person photos only. Uploads stay in memory; Ctrl+C stops the server.\n");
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
