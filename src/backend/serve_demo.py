"""Loopback-only goggles image demo; uploaded bytes stay in memory and never enter training."""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.common import project_path
from src.inference.image_classifier import MAX_UPLOAD_BYTES, ImageClassifier

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/training.js": ("training.js", "text/javascript; charset=utf-8"),
    "/training-summary.json": ("training-summary.json", "application/json; charset=utf-8"),
}


class DemoApplication:
    def __init__(self, weights: Path, candidate: Path | None, device: str):
        self.models = {"baseline": ImageClassifier(weights, device)}
        if candidate:
            self.models["candidate"] = ImageClassifier(candidate, device)

    def metadata(self) -> dict:
        return {"models": [{"id": key, "name": "当前基线" if key == "baseline" else "微调实验模型",
                            "run_name": model.record["parameters"].get("name", model.weights.parent.name),
                            "note": "既往测试结果见项目报告" if key == "baseline" else "仅按验证集选择，尚无新的独立测试"}
                           for key, model in self.models.items()], "max_upload_bytes": MAX_UPLOAD_BYTES}

    def predict(self, model_id: str, content: bytes) -> dict:
        if model_id not in self.models:
            raise ValueError("请选择页面提供的模型。")
        return {"model_id": model_id, **self.models[model_id].predict(content)}


def make_server(application, port: int = 8765, *, server_preview: bool = False) -> ThreadingHTTPServer:
    static_root = project_path("web/dist")
    upload_slot = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def allowed_request(self) -> bool:
            hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (not origin or origin in {"http://" + host for host in hosts})

        def respond(self, status: int, content: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(content)

        def json(self, status: int, value: dict) -> None:
            self.respond(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if not self.allowed_request():
                self.json(403, {"error": "仅允许本机同源访问。"})
                return
            if self.path == "/api/models":
                self.json(200, {**application.metadata(), "server_preview": server_preview})
            elif self.path in STATIC:
                filename, content_type = STATIC[self.path]
                self.respond(200, (static_root / filename).read_bytes(), content_type)
            else:
                self.json(404, {"error": "页面不存在。"})

        def do_POST(self):
            if not self.allowed_request():
                self.json(403, {"error": "仅允许本机同源访问。"})
                return
            if self.path != "/api/predict":
                self.json(404, {"error": "接口不存在。"})
                return
            if self.headers.get("Transfer-Encoding"):
                self.json(400, {"error": "请提交完整的图片文件。"})
                return
            if server_preview and not upload_slot.acquire(blocking=False):
                self.json(503, {"error": "服务器正在识别另一张图片，请稍后再点“开始识别”。"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_UPLOAD_BYTES:
                    self.json(413, {"error": "请选择不超过8MB的图片。"})
                    return
                self.connection.settimeout(15)
                content = self.rfile.read(length)
                if len(content) != length:
                    raise ValueError("图片上传不完整。")
                result = application.predict(self.headers.get("X-Model-Id", "baseline"), content)
                self.json(200, result)
            except ValueError as error:
                self.json(422, {"error": str(error)})
            except (OSError, RuntimeError, KeyError) as error:
                print(f"Demo prediction failed: {error}", flush=True)
                self.json(500, {"error": "识别失败，请检查服务窗口中的提示。"})
            finally:
                if server_preview:
                    upload_slot.release()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--device", help="Inference device (default: GPU 0, or CPU for server preview)")
    parser.add_argument("--server-preview", action="store_true",
                        help="Preview through an SSH tunnel with one upload at a time")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true", help="Open the local page in the default browser")
    args = parser.parse_args()
    server = None
    try:
        if not 0 <= args.port <= 65535:
            raise ValueError("端口需在0到65535之间。")
        device = args.device if args.device is not None else ("cpu" if args.server_preview else "0")
        application = DemoApplication(project_path(args.weights), project_path(args.candidate) if args.candidate else None, device)
        server = make_server(application, args.port, server_preview=args.server_preview)
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Local goggles demo: {url}", flush=True)
        print("Static head images only. Uploads stay in memory; Ctrl+C stops the server.", flush=True)
        if args.open_browser:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    finally:
        if server:
            server.server_close()


if __name__ == "__main__":
    main()
