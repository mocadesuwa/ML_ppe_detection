"""Compare the original Python HTTP service with the Node service on one image.

This is a local verification tool. It starts each service on a loopback dynamic
port, sends the same registered validation image to both, and writes JSON plus
a run log under .cache/language-phase2 (ignored by Git).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / ".cache" / "language-phase2"
PYTHON = Path(sys.executable)
WEIGHTS = ROOT / "results" / "classification" / "goggles_v2_control" / "best.pt"
CANDIDATE = ROOT / "results" / "classification" / "goggles_v4_tail4" / "best.pt"
MANIFEST = ROOT / "dataset" / "goggles" / "classification_v3_20261022" / "manifest.json"
DEFAULT_IMAGE_ID = "sh17_p15200454"
READY_PREFIX = "Local goggles demo: "


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def image_record(image_id: str) -> tuple[Path, dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    root = MANIFEST.parent
    for split, rows in manifest["splits"].items():
        for row in rows:
            if row["id"] == image_id:
                return root / row["file"], {**row, "split": split}
    raise SystemExit(f"找不到登记的验证头像：{image_id}")


def process_tree(pid: int) -> dict:
    import psutil

    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        return {"processes": [], "rss_bytes": 0, "private_bytes": 0}
    rows = []
    for process in processes:
        try:
            memory = process.memory_info()
            rows.append({
                "pid": process.pid,
                "name": process.name(),
                "rss_bytes": memory.rss,
                "private_bytes": getattr(memory, "private", None),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {
        "processes": rows,
        "rss_bytes": sum(row["rss_bytes"] for row in rows),
        "private_bytes": sum(row["private_bytes"] or 0 for row in rows),
    }


def stop_tree(pid: int) -> None:
    import psutil

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    processes = [parent, *parent.children(recursive=True)]
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(processes, timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)


class Service:
    def __init__(self, name: str, command: list[str], log_path: Path):
        self.name = name
        self.command = command
        self.log_path = log_path
        self.process: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self.memory: dict[str, dict] = {}

    def write_log(self, line: str) -> None:
        with self.lock, self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{self.name}] {line}")

    def read_stderr(self, process: subprocess.Popen[str]) -> None:
        assert process.stderr is not None
        for line in process.stderr:
            self.write_log(line)

    def start(self) -> str:
        self.process = subprocess.Popen(
            self.command, cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        threading.Thread(target=self.read_stderr, args=(self.process,), daemon=True).start()
        assert self.process.stdout is not None
        deadline = time.monotonic() + 60
        for line in self.process.stdout:
            self.write_log(line)
            if line.startswith(READY_PREFIX):
                return line.removeprefix(READY_PREFIX).strip()
            if time.monotonic() > deadline:
                break
        raise RuntimeError(f"{self.name} 未在60秒内输出就绪行")

    def remember(self, stage: str) -> None:
        assert self.process is not None
        self.memory[stage] = process_tree(self.process.pid)

    def stop(self) -> None:
        if self.process is not None:
            stop_tree(self.process.pid)
            self.process = None


def http_request(port: int, method: str, path: str, body: bytes | None = None,
                 headers: dict[str, str] | None = None) -> dict:
    started = time.perf_counter()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        content = response.read()
        return {
            "status": response.status,
            "wall_ms": round((time.perf_counter() - started) * 1000, 1),
            "body": json.loads(content.decode("utf-8")) if content else None,
        }
    finally:
        connection.close()


def port_closed(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def run_service(name: str, command: list[str], image: bytes, log_path: Path,
                candidate_available: bool) -> dict:
    service = Service(name, command, log_path)
    result: dict = {"command": command, "requests": [], "memory": {}, "port": None}
    try:
        started = time.perf_counter()
        url = service.start()
        result["startup_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["ready_url"] = url
        port = int(url.rsplit(":", 1)[1])
        result["port"] = port
        service.remember("ready")

        models = http_request(port, "GET", "/api/models")
        result["models"] = models
        service.remember("models")

        steps = [("baseline_first", "baseline"), ("baseline_second", "baseline")]
        if candidate_available:
            steps.append(("candidate_first", "candidate"))
        for stage, model_id in steps:
            response = http_request(
                port, "POST", "/api/predict", image,
                {"Content-Type": "image/png", "X-Model-Id": model_id},
            )
            result["requests"].append({"stage": stage, "model": model_id, **response})
            service.remember(stage)

        corrupt = http_request(
            port, "POST", "/api/predict", b"not a complete image",
            {"Content-Type": "image/png", "X-Model-Id": "baseline"},
        )
        result["requests"].append({"stage": "corrupt", "model": "baseline", **corrupt})
        service.remember("corrupt")

        extras = (
            ("unknown_model", "POST", "/api/predict", image,
             {"Content-Type": "image/png", "X-Model-Id": "../weights"}),
            ("empty_body", "POST", "/api/predict", b"",
             {"Content-Type": "image/png"}),
            ("cross_origin", "POST", "/api/predict", None,
             {"Content-Type": "image/png", "Origin": "https://example.org"}),
            ("traversal", "GET", "/../README.md", None, {}),
        )
        result["extras"] = [
            {"stage": stage, **http_request(port, method, path, body, headers)}
            for stage, method, path, body, headers in extras
        ]
        result["port_closed_after_stop"] = None
    finally:
        stopped = time.perf_counter()
        service.stop()
        result["stop_ms"] = round((time.perf_counter() - stopped) * 1000, 1)
        result["memory"] = service.memory
        if result.get("port"):
            result["port_closed_after_stop"] = port_closed(result["port"])
    return result


def prediction_fields(request: dict) -> dict:
    body = request.get("body") or {}
    return {
        key: value for key, value in body.items()
        if key != "elapsed_ms"
    }


def float_diff(left: object, right: object) -> float:
    if isinstance(left, dict) and isinstance(right, dict):
        differences = [float_diff(left[key], right[key]) for key in left if key in right]
        return max(differences, default=0.0)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)) \
            and not isinstance(left, bool) and not isinstance(right, bool):
        return abs(float(left) - float(right))
    return 0.0


def compare(old: dict, new: dict) -> dict:
    old_requests = {item["stage"]: item for item in old["requests"]}
    new_requests = {item["stage"]: item for item in new["requests"]}
    comparisons = []
    for stage in old_requests:
        if stage not in new_requests:
            continue
        left = prediction_fields(old_requests[stage])
        right = prediction_fields(new_requests[stage])
        comparisons.append({
            "stage": stage,
            "status_equal": old_requests[stage]["status"] == new_requests[stage]["status"],
            "fields_equal": left == right,
            "max_float_diff": float_diff(left, right),
            "old_elapsed_ms": (old_requests[stage].get("body") or {}).get("elapsed_ms"),
            "new_elapsed_ms": (new_requests[stage].get("body") or {}).get("elapsed_ms"),
            "old_wall_ms": old_requests[stage]["wall_ms"],
            "new_wall_ms": new_requests[stage]["wall_ms"],
        })
    old_extras = {item["stage"]: item for item in old.get("extras", [])}
    new_extras = {item["stage"]: item for item in new.get("extras", [])}
    extra_comparisons = [
        {
            "stage": stage,
            "status_equal": old_extras[stage]["status"] == new_extras[stage]["status"],
            "body_equal": old_extras[stage]["body"] == new_extras[stage]["body"],
        }
        for stage in old_extras if stage in new_extras
    ]
    return {
        "models_equal": old["models"].get("body") == new["models"].get("body"),
        "requests": comparisons,
        "extras": extra_comparisons,
        "all_status_equal": all(item["status_equal"] for item in comparisons),
        "all_fields_equal": all(item["fields_equal"] for item in comparisons),
        "extras_equal": all(item["status_equal"] and item["body_equal"]
                            for item in extra_comparisons),
        "max_float_diff": max((item["max_float_diff"] for item in comparisons), default=0.0),
        "ports_released": old.get("port_closed_after_stop") is True
            and new.get("port_closed_after_stop") is True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="python worker device (cpu or CUDA index)")
    parser.add_argument("--image-id", default=DEFAULT_IMAGE_ID)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    image_path, record = (args.image, None) if args.image else image_record(args.image_id)
    image = image_path.read_bytes()
    candidate_available = CANDIDATE.is_file()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.device}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    log_path = LOG_DIR / f"compare-{tag}.log"
    output_path = LOG_DIR / f"compare-{tag}.json"
    log_path.write_text("", encoding="utf-8")

    common = [
        "--weights", str(WEIGHTS), "--device", args.device, "--port", "0",
        "--candidate", str(CANDIDATE),
    ]
    old_command = [str(PYTHON), "-X", "utf8", "-u", "-m", "src.backend.serve_demo", *common]
    new_command = [
        "node", str(ROOT / "server" / "dist" / "src" / "main.js"), *common,
        "--python", str(PYTHON),
    ]
    result = {
        "created_at": utc_now(),
        "device": args.device,
        "image": {
            "path": str(image_path),
            "sha256": hashlib.sha256(image).hexdigest(),
            "bytes": len(image),
            "record": record,
        },
        "candidate_available": candidate_available,
    }
    try:
        result["old"] = run_service("old-python", old_command, image, log_path, candidate_available)
        result["new"] = run_service("new-node", new_command, image, log_path, candidate_available)
        result["comparison"] = compare(result["old"], result["new"])
    finally:
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = result.get("comparison")
    if summary is None:
        print(json.dumps({"json": str(output_path), "error": "comparison did not complete"},
                         ensure_ascii=False))
        return 1
    print(json.dumps({
        "json": str(output_path),
        "log": str(log_path),
        "models_equal": summary["models_equal"],
        "all_status_equal": summary["all_status_equal"],
        "all_fields_equal": summary["all_fields_equal"],
        "extras_equal": summary["extras_equal"],
        "max_float_diff": summary["max_float_diff"],
        "ports_released": summary["ports_released"],
        "old_memory": result["old"]["memory"].get("baseline_second"),
        "new_memory": result["new"]["memory"].get("baseline_second"),
        "old_requests": [(item["stage"], item["status"], item["wall_ms"]) for item in result["old"]["requests"]],
        "new_requests": [(item["stage"], item["status"], item["wall_ms"]) for item in result["new"]["requests"]],
    }, ensure_ascii=False, indent=2))
    return 0 if all((
        summary["models_equal"], summary["all_status_equal"],
        summary["all_fields_equal"], summary["extras_equal"], summary["ports_released"],
    )) else 1


if __name__ == "__main__":
    raise SystemExit(main())
