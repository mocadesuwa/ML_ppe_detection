"""Start the local web page, Node server and persistent Python inference worker."""
import argparse
import subprocess
import sys
from time import strftime

from scripts.local_config import LOCAL_CONFIG, device_name, load_local
from src.common import ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Local port, or 0 for automatic selection")
    parser.add_argument("--device", help="Override server.device and the shared device")
    parser.add_argument("--open-browser", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()

    try:
        local = load_local()
        server = local.get("server", {})
        device = args.device
        if device is None:
            device = server.get("device", local.get("device", "cpu"))
        port = args.port if args.port is not None else server.get("port", 8765)
        open_browser = args.open_browser
        if open_browser is None:
            open_browser = server.get("open_browser", True)

        device = device_name(device)
        config = ROOT / LOCAL_CONFIG
        print(f"[{strftime('%H:%M:%S')}] 配置：{config if config.exists() else '内置默认值'}", flush=True)
        print(
            f"[{strftime('%H:%M:%S')}] 正在启动网页服务 | 设备 {device} | "
            f"端口 {port or '自动分配'} | 自动打开浏览器：{'是' if open_browser else '否'}",
            flush=True,
        )
        command = [
            "node", "server/dist/src/main.js",
            "--local-config",
            "--python", sys.executable,
            "--device", device,
            "--port", str(port),
        ]
        if open_browser:
            command.append("--open-browser")
        with subprocess.Popen(command, cwd=ROOT) as process:
            try:
                return process.wait()
            except KeyboardInterrupt:
                # The foreground Node process receives Ctrl+C and closes its worker.
                return process.wait()
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
