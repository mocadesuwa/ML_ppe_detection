"""Round 7 local single-model capacity harness.

Real model, real service entry, real local dataset files. Never used to mock
model throughput: every image/video request goes through
`node server/dist/src/main.js --server-preview --device cpu` and the real
persistent Python worker (create_inference_pipeline("cpu")).

Usage (from project root):
  .venv\\Scripts\\python.exe server\\tools\\r7_loadtest\\loadtest_r7.py --scenario all
  .venv\\Scripts\\python.exe server\\tools\\r7_loadtest\\loadtest_r7.py --scenario images --levels 1,10,25,50,75,100
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[3]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
NODE_MAIN = ROOT / "server" / "dist" / "src" / "main.js"
STATIC_PATHS = [
    "/favicon.svg", "/theme.js", "/model-status.js", "/wenkai-ui.woff2",
    "/video-logic.js", "/app.js", "/style.css", "/training.js", "/training-summary.json",
]
SAFE_TOTAL_RSS_MB = 3072.0
SAFE_AVAILABLE_MB = 1536.0
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BEIJING = timezone(timedelta(hours=8))


def now_bj() -> str:
    return datetime.now(BEIJING).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " +08:00"


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 2)


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}
    return {
        "n": len(values),
        "min": round(min(values), 2),
        "p50": pct(values, 0.50),
        "p95": pct(values, 0.95),
        "max": round(max(values), 2),
        "mean": round(statistics.fmean(values), 2),
    }


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_images(count: int) -> list[dict]:
    wearing = sorted(path for path in (ROOT / "dataset/goggles/val/wearing").rglob("*")
                     if path.suffix.lower() in IMAGE_SUFFIXES)
    not_wearing = sorted(path for path in (ROOT / "dataset/goggles/val/not_wearing").rglob("*")
                         if path.suffix.lower() in IMAGE_SUFFIXES)
    ordered: list[Path] = []
    # Deterministic interleave to keep a balanced mix in every prefix.
    wi = ni = 0
    while len(ordered) < len(wearing) + len(not_wearing):
        if wi < len(wearing) and (len(ordered) % 5) != 4:
            ordered.append(wearing[wi]); wi += 1
        elif ni < len(not_wearing):
            ordered.append(not_wearing[ni]); ni += 1
        elif wi < len(wearing):
            ordered.append(wearing[wi]); wi += 1
    selected = []
    for path in ordered[:count]:
        content = path.read_bytes()
        selected.append({
            "path": path.relative_to(ROOT).as_posix(),
            "folder": path.parent.name,
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "content": content,
        })
    return selected


@dataclass
class Instance:
    port: int
    run_dir: Path
    node: subprocess.Popen
    node_pid: int
    temp_dir: Path
    instance_log: Path
    sampler: "MemorySampler | None" = None
    started_at: float = 0.0
    child_pids_seen: set[int] = field(default_factory=set)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class MemorySampler(threading.Thread):
    def __init__(self, instance: Instance, interval: float = 0.15):
        super().__init__(daemon=True)
        self.instance = instance
        self.interval = interval
        self.stop_event = threading.Event()
        self.node_rss_mb = 0.0
        self.tree_rss_mb = 0.0
        self.total_peak_mb = 0.0
        self.avail_min_mb = float("inf")
        self.samples = 0
        self.child_pid_sets: set[tuple[int, ...]] = set()
        self.safety_triggered: list[str] = []
        self.error: str | None = None

    def run(self) -> None:
        node = None
        try:
            node = psutil.Process(self.instance.node_pid)
        except psutil.Error:
            pass
        while not self.stop_event.is_set():
            try:
                if node is not None and node.is_running():
                    rss = node.memory_info().rss / (1024 * 1024)
                    self.node_rss_mb = max(self.node_rss_mb, rss)
                    children = node.children(recursive=True)
                    tree = rss + sum(child.memory_info().rss / (1024 * 1024)
                                     for child in children if child.is_running())
                    if children:
                        pids = tuple(sorted(child.pid for child in children))
                        self.child_pid_sets.add(pids)
                        self.instance.child_pids_seen.update(pids)
                    self.tree_rss_mb = max(self.tree_rss_mb, tree)
                    self.total_peak_mb = max(self.total_peak_mb, tree)
                    available = psutil.virtual_memory().available / (1024 * 1024)
                    self.avail_min_mb = min(self.avail_min_mb, available)
                    if tree > SAFE_TOTAL_RSS_MB:
                        self.safety_triggered.append(f"tree_rss>{SAFE_TOTAL_RSS_MB:.0f}MB")
                    if available < SAFE_AVAILABLE_MB:
                        self.safety_triggered.append(f"available<{SAFE_AVAILABLE_MB:.0f}MB")
                    self.samples += 1
            except psutil.Error as error:
                self.error = str(error)
            self.stop_event.wait(self.interval)

    def summary(self) -> dict:
        return {
            "node_rss_peak_mb": round(self.node_rss_mb, 1),
            "node_plus_worker_rss_peak_mb": round(self.total_peak_mb, 1),
            "available_memory_min_mb": round(self.avail_min_mb, 1) if self.avail_min_mb != float("inf") else None,
            "samples": self.samples,
            "child_pid_sets": [list(item) for item in sorted(self.child_pid_sets)],
            "safety_triggered": sorted(set(self.safety_triggered)),
            "sampler_error": self.error,
        }


def start_instance(port: int, run_dir: Path) -> Instance:
    if port_open(port):
        raise RuntimeError(f"port {port} is already listening; refusing to reuse")
    run_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = run_dir / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["TEMP"] = str(temp_dir)
    env["TMP"] = str(temp_dir)
    stdout_path = run_dir / "server_stdout.log"
    stderr_path = run_dir / "server_stderr.log"
    stdout_file = stdout_path.open("wb")
    stderr_file = stderr_path.open("wb")
    command = [
        "node", str(NODE_MAIN), "--server-preview", "--device", "cpu",
        "--port", str(port), "--python", str(VENV_PYTHON),
    ]
    node = subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=stdout_file, stderr=stderr_file,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    instance = Instance(
        port=port, run_dir=run_dir, node=node, node_pid=node.pid,
        temp_dir=temp_dir, instance_log=stderr_path, started_at=time.perf_counter(),
    )
    sampler = MemorySampler(instance)
    instance.sampler = sampler
    sampler.start()
    deadline = time.time() + 60
    last_error = None
    while time.time() < deadline:
        if node.poll() is not None:
            raise RuntimeError(f"server exited early rc={node.returncode}: {stderr_path.read_text(errors='replace')[-2000:]}")
        try:
            response = requests.get(f"{instance.base_url}/api/models", timeout=2)
            if response.status_code == 200:
                return instance
        except requests.RequestException as error:
            last_error = str(error)
        time.sleep(0.15)
    stop_instance(instance)
    raise RuntimeError(f"server did not become ready on port {port}: {last_error}")


def stop_instance(instance: Instance) -> dict:
    if instance.sampler is not None:
        instance.sampler.stop_event.set()
        instance.sampler.join(timeout=2)
    children = []
    try:
        proc = psutil.Process(instance.node_pid)
        children = [child.pid for child in proc.children(recursive=True)]
    except psutil.Error:
        pass
    if instance.node.poll() is None:
        subprocess.run(
            ["taskkill", "/PID", str(instance.node_pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15, check=False,
        )
    try:
        instance.node.wait(timeout=10)
    except subprocess.TimeoutExpired:
        instance.node.kill()
    time.sleep(0.2)
    residual = []
    for pid in [instance.node_pid, *children]:
        try:
            proc = psutil.Process(pid)
            if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                residual.append(pid)
        except psutil.Error:
            pass
    remaining_temp = temp_contents(instance.temp_dir)
    return {
        "port_closed": not port_open(instance.port),
        "residual_pids": residual,
        "temp_entries_left": remaining_temp,
        "node_exit_code": instance.node.returncode,
    }


def get_models(base_url: str) -> dict:
    started = time.perf_counter()
    response = requests.get(f"{base_url}/api/models", timeout=10)
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    payload = response.json()
    model = (payload.get("models") or [{}])[0] if isinstance(payload.get("models"), list) else {}
    raw = json.dumps(payload, ensure_ascii=False)
    leaks = [token for token in (":\\", "/weights", "Users", ".pt", ".onnx", "manifest") if token in raw]
    return {
        "status_code": response.status_code,
        "elapsed_ms": elapsed,
        "models_count": len(payload.get("models") or []),
        "model": {key: model.get(key) for key in (
            "id", "version", "training_dataset", "device", "status", "name", "run_name")},
        "max_upload_bytes": payload.get("max_upload_bytes"),
        "video_capabilities": {
            key: (payload.get("video") or {}).get(key)
            for key in ("max_active_tasks", "max_queued_tasks", "max_upload_bytes", "supported_sample_fps")
        } if isinstance(payload.get("video"), dict) else None,
        "path_leaks": leaks,
    }


def post_image(base_url: str, image: dict, timeout: float = 120.0,
               queue_id: str | None = None) -> dict:
    headers = {
        "Content-Type": "image/jpeg",
        "X-Model-Id": "yolo_two_stage",
    }
    if queue_id:
        headers["X-Queue-Id"] = queue_id
    started = time.perf_counter()
    try:
        response = requests.post(f"{base_url}/api/predict", data=image["content"],
                                 headers=headers, timeout=(5, timeout))
        wall_ms = round((time.perf_counter() - started) * 1000, 2)
    except requests.exceptions.Timeout as error:
        return {"outcome": "timeout", "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": str(error), "sha": image["sha256"], "path": image["path"]}
    except requests.RequestException as error:
        return {"outcome": "connection_error", "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": str(error), "sha": image["sha256"], "path": image["path"]}
    result = {"status": response.status_code, "wall_ms": wall_ms, "sha": image["sha256"],
              "path": image["path"]}
    try:
        payload = response.json()
    except ValueError:
        result["outcome"] = "invalid_json"
        result["text"] = response.text[:200]
        return result
    if response.status_code == 200:
        result["outcome"] = "success" if payload.get("label") in (
            "wearing_goggles", "not_wearing_goggles", "unable_to_determine") else "invalid_result"
        result["label"] = payload.get("label")
        result["reason"] = payload.get("reason")
        result["elapsed_ms"] = payload.get("elapsed_ms")
        result["device"] = payload.get("device")
        result["source_sha256"] = payload.get("source_sha256")
        result["weights_sha256"] = payload.get("weights_sha256")
        result["face_weights_sha256"] = payload.get("face_weights_sha256")
        result["sha_match"] = payload.get("source_sha256") == image["sha256"]
        result["expected_folder"] = image.get("folder")
        return result
    error_text = str(payload.get("error", ""))
    result["error"] = error_text
    if response.status_code == 503:
        if "识别队列已满" in error_text:
            result["outcome"] = "queue_full_503"
        elif "排队图片过多" in error_text:
            result["outcome"] = "bytes_full_503"
        elif "排队已超过" in error_text:
            result["outcome"] = "queue_timeout_503"
        else:
            result["outcome"] = "other_503"
    elif response.status_code == 429:
        result["outcome"] = "rate_limited_429"
    elif 400 <= response.status_code < 500:
        result["outcome"] = "client_error_4xx"
    else:
        result["outcome"] = "server_error_5xx"
    return result


def submit_image_with_polling(base_url: str, image: dict, queue_id: str, timeout: float) -> dict:
    done = threading.Event()
    poll_state = {"count": 0, "non_null": 0, "errors": 0, "ahead_seen": []}

    def poller() -> None:
        while not done.wait(0.75):
            poll_state["count"] += 1
            try:
                response = requests.get(f"{base_url}/api/queue", headers={"X-Queue-Id": queue_id},
                                        timeout=3)
                if response.status_code == 200:
                    ahead = response.json().get("ahead")
                    if isinstance(ahead, int):
                        poll_state["non_null"] += 1
                        poll_state["ahead_seen"].append(ahead)
            except requests.RequestException:
                poll_state["errors"] += 1

    thread = threading.Thread(target=poller, daemon=True)
    thread.start()
    try:
        result = post_image(base_url, image, timeout=timeout, queue_id=queue_id)
    finally:
        done.set()
        thread.join(timeout=3)
    result["polls"] = poll_state["count"]
    result["poll_non_null"] = poll_state["non_null"]
    result["poll_errors"] = poll_state["errors"]
    result["max_ahead"] = max(poll_state["ahead_seen"]) if poll_state["ahead_seen"] else None
    return result


def summarize_image_results(results: list[dict], wall_s: float, submitted: int,
                            cold_first: dict | None = None) -> dict:
    outcomes: dict[str, int] = {}
    for item in results:
        outcomes[item["outcome"]] = outcomes.get(item["outcome"], 0) + 1
    successes = [item for item in results if item["outcome"] == "success"]
    all_walls = [item["wall_ms"] for item in successes]
    warm = [item for item in successes if not item.get("cold_first")]
    warm_walls = [item["wall_ms"] for item in warm]
    elapsed_all = [item["elapsed_ms"] for item in successes if isinstance(item.get("elapsed_ms"), (int, float))]
    elapsed_warm = [item["elapsed_ms"] for item in warm if isinstance(item.get("elapsed_ms"), (int, float))]
    mismatches = [item for item in results if item["outcome"] == "success" and item.get("sha_match") is not True]
    labels: dict[str, int] = {}
    reasons: dict[str, int] = {}
    devices: dict[str, int] = {}
    for item in successes:
        labels[item.get("label")] = labels.get(item.get("label"), 0) + 1
        reasons[item.get("reason")] = reasons.get(item.get("reason"), 0) + 1
        devices[item.get("device")] = devices.get(item.get("device"), 0) + 1
    total_polls = sum(item.get("polls", 0) for item in results)
    return {
        "submitted": submitted,
        "responses": len(results),
        "completed_success": len(successes),
        "outcomes": outcomes,
        "success_rate_pct": round(100.0 * len(successes) / submitted, 2) if submitted else None,
        "drain_wall_s": round(wall_s, 3),
        "throughput_success_per_s": round(len(successes) / wall_s, 3) if wall_s > 0 else None,
        "wall_ms_all_success": stats(all_walls),
        "wall_ms_warm_success": stats(warm_walls),
        "elapsed_ms_all_success": stats(elapsed_all),
        "elapsed_ms_warm_success": stats(elapsed_warm),
        "cold_warmup": cold_first,
        "poll_requests_total": total_polls,
        "poll_requests_per_s": round(total_polls / wall_s, 2) if wall_s > 0 else None,
        "result_isolation_mismatches": len(mismatches),
        "labels": labels,
        "reasons": reasons,
        "devices": devices,
        "errors_sample": [{"outcome": item["outcome"], "status": item.get("status"),
                           "error": item.get("error")}
                          for item in results if item["outcome"] != "success"][:12],
    }


def warmup_image(base_url: str, image: dict, timeout: float = 120.0) -> dict:
    before = get_models(base_url)
    result = post_image(base_url, image, timeout=timeout, queue_id=f"warmup-{os.getpid()}-{time.time_ns()}")
    after = get_models(base_url)
    return {"before_status": before["model"].get("status"),
            "after_status": after["model"].get("status"),
            "result": {key: result.get(key) for key in (
                "outcome", "status", "wall_ms", "elapsed_ms", "label", "reason", "device",
                "sha_match", "weights_sha256", "face_weights_sha256")}}


def run_images_level(port: int, run_dir: Path, images: list[dict], level: int,
                     poll: bool, warmup: bool, timeout: float) -> dict:
    instance = start_instance(port, run_dir)
    summary: dict = {"level": level, "port": port, "run_dir": str(run_dir.relative_to(ROOT)),
                     "started_at": now_bj(), "images": [
                         {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
                         for item in images[:level]]}
    try:
        models_before = get_models(instance.base_url)
        summary["models_before"] = {
            "models_count": models_before["models_count"],
            "model": models_before["model"],
            "path_leaks": models_before["path_leaks"],
        }
        if warmup:
            summary["cold_warmup"] = warmup_image(instance.base_url, images[0], timeout=timeout)
        barrier = threading.Barrier(level)
        results: list[dict | None] = [None] * level
        request_started = [0.0] * level

        def worker(index: int) -> None:
            queue_id = f"img-{level}-{index}-{int(time.time() * 1000)}"
            barrier.wait(timeout=30)
            request_started[index] = time.perf_counter()
            result = (submit_image_with_polling(instance.base_url, images[index], queue_id, timeout)
                      if poll else post_image(instance.base_url, images[index], timeout=timeout,
                                              queue_id=queue_id))
            result["client_index"] = index
            results[index] = result

        run_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
            futures = [pool.submit(worker, index) for index in range(level)]
            for future in futures:
                future.result()
        drain_wall = time.perf_counter() - run_start
        final_results = [item for item in results if item is not None]
        summary["images_metrics"] = summarize_image_results(
            final_results, drain_wall, level, summary.get("cold_warmup"))
        summary["models_after"] = {
            "models_count": (after := get_models(instance.base_url))["models_count"],
            "model": after["model"],
            "path_leaks": after["path_leaks"],
        }
        # Recovery probe after the burst: a fresh request must still succeed.
        recovery_image = images[(level + 1) % len(images)]
        summary["recovery_probe"] = post_image(instance.base_url, recovery_image, timeout=timeout,
                                               queue_id=f"recover-{level}-{time.time_ns()}")
        summary["recovery_probe"]["sha_match"] = summary["recovery_probe"].get("sha_match")
        time.sleep(0.2)
        summary["temp_entries_before_stop"] = temp_contents(instance.temp_dir)
    finally:
        summary["stop"] = stop_instance(instance)
        summary["sampler"] = instance.sampler.summary() if instance.sampler else None
        summary["finished_at"] = now_bj()
        summary["server_log_ready_lines"] = count_log_lines(run_dir, "推理进程就绪")
        summary["server_log_worker_exit"] = count_log_lines(run_dir, "推理进程意外退出")
    return summary


def temp_contents(temp_dir: Path) -> list[str]:
    """List any files/task dirs under the per-instance TEMP (empty video root ignored)."""
    if not temp_dir.exists():
        return []
    entries = []
    for path in sorted(temp_dir.rglob("*")):
        relative = path.relative_to(temp_dir).as_posix()
        parts = relative.split("/")
        if len(parts) == 1 and path.is_dir() and path.name.startswith("goggles-video-"):
            # The manager creates one empty root at startup; its task dirs are the
            # meaningful entries we check for cleanup.
            continue
        entries.append(relative)
    return entries


def count_log_lines(run_dir: Path, needle: str) -> int:
    count = 0
    for name in ("server_stdout.log", "server_stderr.log"):
        path = run_dir / name
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            count += text.count(needle)
    return count


def run_watch(port: int, run_dir: Path, image: dict, video_path: Path, timeout: float) -> dict:
    instance = start_instance(port, run_dir)
    summary: dict = {"scenario": "watch_100_equivalent_single_presenter", "port": port,
                     "run_dir": str(run_dir.relative_to(ROOT)), "started_at": now_bj()}
    requests_log: list[dict] = []
    try:
        before = get_models(instance.base_url)
        summary["models_before"] = {"models_count": before["models_count"],
                                    "model": before["model"], "path_leaks": before["path_leaks"]}
        started = time.perf_counter()
        page = requests.get(f"{instance.base_url}/", timeout=10)
        requests_log.append({"path": "/", "status": page.status_code,
                             "bytes": len(page.content),
                             "ms": round((time.perf_counter() - started) * 1000, 2)})
        for path in STATIC_PATHS:
            t0 = time.perf_counter()
            response = requests.get(f"{instance.base_url}{path}", timeout=10)
            requests_log.append({"path": path, "status": response.status_code,
                                 "bytes": len(response.content),
                                 "ms": round((time.perf_counter() - t0) * 1000, 2)})
        models_elapsed = get_models(instance.base_url)
        requests_log.append({"path": "/api/models", "status": models_elapsed["status_code"],
                             "ms": models_elapsed["elapsed_ms"]})
        summary["page_load"] = {"requests": requests_log,
                                "total_ms": round((time.perf_counter() - started) * 1000, 2)}
        image_result = post_image(instance.base_url, image, timeout=timeout,
                                  queue_id=f"watch-img-{time.time_ns()}")
        summary["image"] = {key: image_result.get(key) for key in (
            "outcome", "status", "wall_ms", "elapsed_ms", "label", "reason", "device",
            "sha_match", "weights_sha256", "face_weights_sha256")}
        summary["models_after_image"] = {"model": (after := get_models(instance.base_url))["model"],
                                         "path_leaks": after["path_leaks"]}
        video_bytes = video_path.read_bytes()
        video_info = post_and_poll_video(instance.base_url, video_bytes, video_path.name, timeout=timeout)
        summary["video"] = video_info
        summary["models_after_video"] = {"model": (after_v := get_models(instance.base_url))["model"],
                                         "path_leaks": after_v["path_leaks"]}
        summary["total_wall_s"] = round(time.perf_counter() - instance.started_at, 2)
        summary["temp_entries_before_stop"] = temp_contents(instance.temp_dir)
    finally:
        summary["stop"] = stop_instance(instance)
        summary["sampler"] = instance.sampler.summary() if instance.sampler else None
        summary["finished_at"] = now_bj()
        summary["server_log_ready_lines"] = count_log_lines(run_dir, "推理进程就绪")
        summary["server_log_worker_exit"] = count_log_lines(run_dir, "推理进程意外退出")
    return summary


def run_sessions(port: int, run_dir: Path, sessions: int, timeout: float) -> dict:
    instance = start_instance(port, run_dir)
    summary: dict = {"scenario": "sessions_100_page_access", "sessions": sessions, "port": port,
                     "run_dir": str(run_dir.relative_to(ROOT)), "started_at": now_bj()}
    records: list[dict] = []

    def one_session(index: int, barrier: threading.Barrier) -> list[dict]:
        local: list[dict] = []
        def fetch(path: str, method: str = "GET") -> None:
            t0 = time.perf_counter()
            try:
                response = requests.request(method, f"{instance.base_url}{path}", timeout=timeout)
                local.append({"session": index, "path": path, "status": response.status_code,
                              "bytes": len(response.content),
                              "ms": round((time.perf_counter() - t0) * 1000, 2)})
            except requests.RequestException as error:
                local.append({"session": index, "path": path, "status": 0,
                              "error": str(error)[:160],
                              "ms": round((time.perf_counter() - t0) * 1000, 2)})
        barrier.wait(timeout=60)
        fetch("/")
        for path in STATIC_PATHS:
            fetch(path)
        fetch("/api/models")
        return local

    try:
        before = get_models(instance.base_url)
        summary["models_before"] = {"models_count": before["models_count"],
                                    "model": before["model"], "path_leaks": before["path_leaks"]}
        barrier = threading.Barrier(sessions)
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=sessions) as pool:
            futures = [pool.submit(one_session, index, barrier) for index in range(sessions)]
            for future in futures:
                records.extend(future.result())
        wall = time.perf_counter() - started
        by_path: dict[str, list[dict]] = {}
        for record in records:
            by_path.setdefault(record["path"], []).append(record)
        summary["total_requests"] = len(records)
        summary["success_responses"] = sum(1 for item in records if item.get("status") == 200)
        summary["failed_responses"] = sum(1 for item in records if item.get("status") != 200)
        summary["wall_s"] = round(wall, 3)
        summary["requests_per_s"] = round(len(records) / wall, 1) if wall > 0 else None
        summary["by_path"] = {
            path: {
                "count": len(items),
                "success": sum(1 for item in items if item.get("status") == 200),
                "failed": sum(1 for item in items if item.get("status") != 200),
                "statuses": sorted({item.get("status") for item in items}),
                "ms": stats([item["ms"] for item in items]),
                "bytes_total": sum(item.get("bytes", 0) for item in items),
            }
            for path, items in sorted(by_path.items())
        }
        summary["all_request_ms"] = stats([item["ms"] for item in records])
        summary["failures_sample"] = [item for item in records if item.get("status") != 200][:10]
        after = get_models(instance.base_url)
        summary["models_after"] = {"model": after["model"], "path_leaks": after["path_leaks"]}
    finally:
        summary["stop"] = stop_instance(instance)
        summary["sampler"] = instance.sampler.summary() if instance.sampler else None
        summary["finished_at"] = now_bj()
        summary["server_log_ready_lines"] = count_log_lines(run_dir, "推理进程就绪")
        summary["server_log_worker_exit"] = count_log_lines(run_dir, "推理进程意外退出")
    return summary


def post_video_start(base_url: str, content: bytes, filename: str, timeout: float) -> dict:
    started = time.perf_counter()
    try:
        response = requests.post(
            f"{base_url}/api/video?sample_fps=5&method=hysteresis", data=content,
            headers={"Content-Type": "video/mp4", "Content-Length": str(len(content))},
            timeout=(5, timeout),
        )
        wall_ms = round((time.perf_counter() - started) * 1000, 2)
    except requests.exceptions.Timeout as error:
        return {"outcome": "timeout", "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": str(error), "file": filename}
    except requests.RequestException as error:
        return {"outcome": "connection_error", "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": str(error), "file": filename}
    result = {"status": response.status_code, "wall_ms": wall_ms, "file": filename}
    try:
        payload = response.json()
    except ValueError:
        result["outcome"] = "invalid_json"
        return result
    if response.status_code == 202:
        result["outcome"] = "accepted"
        result["task"] = payload
    elif response.status_code == 503:
        result["outcome"] = "queue_full_503"
        result["error"] = payload.get("error")
    else:
        result["outcome"] = f"http_{response.status_code}"
        result["error"] = payload.get("error")
    return result


def poll_video_task(base_url: str, task_id: str, timeout: float = 120.0,
                    poll_interval: float = 0.65) -> dict:
    started = time.perf_counter()
    polls = 0
    last: dict = {}
    statuses: list[str] = []
    while time.perf_counter() - started < timeout:
        time.sleep(poll_interval)
        polls += 1
        try:
            response = requests.get(f"{base_url}/api/video/{task_id}", timeout=5)
            if response.status_code != 200:
                last = {"status": "http_error", "http_status": response.status_code}
                break
            snapshot = response.json()
        except requests.RequestException as error:
            last = {"status": "poll_error", "error": str(error)[:160]}
            continue
        last = snapshot
        status = snapshot.get("status")
        if not statuses or statuses[-1] != status:
            statuses.append(status)
        if status in ("succeeded", "failed", "cancelled"):
            break
    return {
        "task_id": task_id,
        "final_status": last.get("status"),
        "statuses_seen": statuses,
        "polls": polls,
        "elapsed_wall_s": round(time.perf_counter() - started, 3),
        "queue_position": last.get("queue_position"),
        "overall": (last.get("result") or {}).get("overall") if isinstance(last.get("result"), dict) else None,
        "processing_elapsed_ms": ((last.get("result") or {}).get("resources") or {}).get("processing_elapsed_ms")
        if isinstance(last.get("result"), dict) else None,
        "error": last.get("error"),
        "progress": last.get("progress"),
    }


def post_and_poll_video(base_url: str, content: bytes, filename: str, timeout: float) -> dict:
    start = post_video_start(base_url, content, filename, timeout=timeout)
    if start.get("outcome") != "accepted":
        return {"start": start}
    task_id = (start.get("task") or {}).get("task_id")
    polled = poll_video_task(base_url, task_id, timeout=timeout)
    return {"start": {k: start[k] for k in ("outcome", "status", "wall_ms", "file")},
            "task_id": task_id, "poll": polled,
            "total_wall_s": round(start["wall_ms"] / 1000 + polled["elapsed_wall_s"], 3)}


def run_mixed(port: int, run_dir: Path, images: list[dict], image_count: int,
              video_path: Path, video_count: int, timeout: float) -> dict:
    instance = start_instance(port, run_dir)
    summary: dict = {
        "scenario": "mixed_video_and_images", "port": port, "video_file": video_path.relative_to(ROOT).as_posix(),
        "video_bytes": video_path.stat().st_size, "video_count": video_count,
        "image_count": image_count, "run_dir": str(run_dir.relative_to(ROOT)), "started_at": now_bj(),
    }
    video_bytes = video_path.read_bytes()
    image_results: list[dict | None] = [None] * image_count
    video_starts: list[dict | None] = [None] * video_count

    def video_start_worker(index: int, barrier: threading.Barrier, gate: threading.Event) -> None:
        barrier.wait(timeout=60)
        if index >= 3:
            # Keep rejected video clients slightly behind the first accepted
            # wave so admission order is deterministic (3 slots).
            gate.wait(timeout=2)
        video_starts[index] = post_video_start(
            instance.base_url, video_bytes, f"{video_path.name}#{index}", timeout=timeout)

    def image_worker(index: int, barrier: threading.Barrier, delay: float) -> None:
        barrier.wait(timeout=60)
        if delay:
            time.sleep(delay)
        queue_id = f"mixed-img-{index}-{int(time.time() * 1000)}"
        image_results[index] = submit_image_with_polling(
            instance.base_url, images[index], queue_id, timeout)

    try:
        models_before = get_models(instance.base_url)
        summary["models_before"] = {"model": models_before["model"], "path_leaks": models_before["path_leaks"]}
        summary["cold_warmup"] = warmup_image(instance.base_url, images[0], timeout=timeout)
        barrier = threading.Barrier(video_count + image_count)
        gate = threading.Event()
        video_pool = concurrent.futures.ThreadPoolExecutor(max_workers=video_count)
        image_pool = concurrent.futures.ThreadPoolExecutor(max_workers=image_count)
        started = time.perf_counter()
        video_futures = [video_pool.submit(video_start_worker, index, barrier, gate)
                         for index in range(video_count)]
        image_futures = [image_pool.submit(image_worker, index, barrier, 0.5)
                         for index in range(image_count)]
        # Wait for the three video uploads to be admitted/queued (or fail), then release rest.
        time.sleep(1.2)
        gate.set()
        for future in video_futures:
            future.result()
        for future in image_futures:
            future.result()
        image_done_wall = time.perf_counter() - started
        accepted = [item for item in video_starts if item and item.get("outcome") == "accepted"]
        rejected = [item for item in video_starts if item and item.get("outcome") != "accepted"]
        summary["video_submissions"] = {
            "submitted": video_count,
            "accepted": len(accepted),
            "outcomes": {outcome: sum(1 for item in video_starts if item and item.get("outcome") == outcome)
                         for outcome in sorted({item.get("outcome") for item in video_starts if item})},
            "rejected_sample": [{"outcome": item.get("outcome"), "status": item.get("status"),
                                 "error": item.get("error"), "wall_ms": item.get("wall_ms")}
                                for item in rejected[:6]],
            "accepted_wall_ms": stats([item["wall_ms"] for item in accepted]),
            "accepted_task_ids": [item["task"]["task_id"] for item in accepted],
        }
        summary["images_metrics_during_video"] = summarize_image_results(
            [item for item in image_results if item is not None], image_done_wall, image_count,
            summary.get("cold_warmup"))
        # Poll all accepted tasks to terminal.
        video_finals = []
        for item in accepted:
            task_id = item["task"]["task_id"]
            polled = poll_video_task(instance.base_url, task_id, timeout=timeout)
            video_finals.append({"submission": {k: item.get(k) for k in ("wall_ms", "task")},
                                 "poll": polled})
        summary["videos_accepted_final"] = video_finals
        summary["total_wall_to_all_terminal_s"] = round(time.perf_counter() - started, 3)
        summary["temp_entries_after_tasks_before_stop"] = temp_contents(instance.temp_dir)
        summary["models_after"] = {"model": (after := get_models(instance.base_url))["model"],
                                   "path_leaks": after["path_leaks"]}
        summary["recovery_probe"] = post_image(instance.base_url, images[0], timeout=timeout,
                                               queue_id=f"recover-mixed-{time.time_ns()}")
    finally:
        summary["stop"] = stop_instance(instance)
        summary["sampler"] = instance.sampler.summary() if instance.sampler else None
        summary["finished_at"] = now_bj()
        summary["server_log_ready_lines"] = count_log_lines(run_dir, "推理进程就绪")
        summary["server_log_worker_exit"] = count_log_lines(run_dir, "推理进程意外退出")
    return summary


def run_cancel(port: int, run_dir: Path, video_path: Path, timeout: float) -> dict:
    instance = start_instance(port, run_dir)
    content = video_path.read_bytes()
    summary: dict = {"scenario": "video_cancel_release_and_cleanup", "port": port,
                     "video_file": video_path.relative_to(ROOT).as_posix(),
                     "run_dir": str(run_dir.relative_to(ROOT)), "started_at": now_bj()}
    try:
        first = post_video_start(instance.base_url, content, video_path.name + "#active", timeout=timeout)
        time.sleep(0.5)
        second = post_video_start(instance.base_url, content, video_path.name + "#queued", timeout=timeout)
        summary["first_submission"] = {k: first.get(k) for k in ("outcome", "status", "wall_ms")}
        summary["second_submission"] = {k: second.get(k) for k in ("outcome", "status", "wall_ms")}
        second_id = (second.get("task") or {}).get("task_id")
        first_id = (first.get("task") or {}).get("task_id")
        summary["queued_delete"] = delete_video(instance.base_url, second_id) if second_id else None
        time.sleep(0.4)
        summary["active_delete"] = delete_video(instance.base_url, first_id) if first_id else None
        time.sleep(0.3)
        third = post_video_start(instance.base_url, content, video_path.name + "#after-cancel", timeout=timeout)
        summary["post_cancel_admission"] = {k: third.get(k) for k in ("outcome", "status", "wall_ms")}
        if third.get("outcome") == "accepted":
            summary["post_cancel_delete"] = delete_video(instance.base_url, third["task"]["task_id"])
        summary["temp_entries_after_cancel_before_stop"] = temp_contents(instance.temp_dir)
    finally:
        summary["stop"] = stop_instance(instance)
        summary["sampler"] = instance.sampler.summary() if instance.sampler else None
        summary["finished_at"] = now_bj()
        summary["server_log_ready_lines"] = count_log_lines(run_dir, "推理进程就绪")
        summary["server_log_worker_exit"] = count_log_lines(run_dir, "推理进程意外退出")
    return summary


def delete_video(base_url: str, task_id: str, timeout: float = 30.0) -> dict:
    started = time.perf_counter()
    try:
        response = requests.delete(f"{base_url}/api/video/{task_id}", timeout=(5, timeout))
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        payload = response.json()
        return {"status": response.status_code, "wall_ms": elapsed,
                "task_status": payload.get("status"), "error": payload.get("error"),
                "elapsed_ms": payload.get("elapsed_ms")}
    except requests.RequestException as error:
        return {"status": 0, "error": str(error)[:160],
                "wall_ms": round((time.perf_counter() - started) * 1000, 2)}


def git_info() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    hashes = {}
    for relative in ("server/src/http.ts", "server/src/main.ts", "server/src/video-tasks.ts",
                     "web/src/app.ts", "web/dist/app.js", "weights/manifest.json",
                     "weights/face.onnx", "weights/goggles.pt", "weights/reverse.pt",
                     "src/inference/goggles_yolo.py", "src/inference/weights_manifest.py",
                     "scripts/serve.py"):
        path = ROOT / relative
        if path.exists():
            hashes[relative] = sha256_file(path)
    return {"head": head, "status_short": status.splitlines(), "file_sha256": hashes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="all",
                        choices=["all", "watch", "sessions", "images", "mixed", "cancel"])
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--levels", default="1,10,25,50,75,100")
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--mixed-images", type=int, default=25)
    parser.add_argument("--mixed-videos", type=int, default=6)
    parser.add_argument("--video", default="dataset/videos/m5_realvideo/clips/clip05_full_wearing_closeup_ppe_goggles.mp4")
    parser.add_argument("--watch-video", default="dataset/videos/m5_realvideo/clips/clip05_full_wearing_closeup_ppe_goggles.mp4")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-poll", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    args = parser.parse_args()

    timestamp = datetime.now(BEIJING).strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out_dir) if args.out_dir else (
        ROOT / ".cache/dataset_work/temporary/r7_coord/engineering/E09" / f"runs_{timestamp}")
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    images = select_images(100)
    if len(images) < 100:
        raise RuntimeError(f"expected 100 val images, found {len(images)}")
    video_path = ROOT / args.video
    watch_video = ROOT / args.watch_video
    levels = [int(item) for item in args.levels.split(",") if item.strip()]
    run_report: dict = {
        "tool": "server/tools/r7_loadtest/loadtest_r7.py",
        "started_at": now_bj(),
        "python": sys.version.split()[0],
        "git": git_info(),
        "environment": {"psutil": psutil.__version__, "requests": requests.__version__},
        "scenarios": {},
        "image_fixture": [{"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
                          for item in images],
        "video_fixture": {"path": video_path.relative_to(ROOT).as_posix(),
                          "bytes": video_path.stat().st_size, "sha256": sha256_file(video_path)},
    }
    selected = args.scenario
    phase = lambda name: [name] if selected == "all" else [name] if selected == name else []

    for name in phase("watch"):
        run_dir = out_root / "watch"
        result = run_watch(args.port, run_dir, images[0], watch_video, args.request_timeout)
        run_report["scenarios"]["watch"] = result
        write_json(run_dir / "summary.json", result)
        print(f"[watch] image={result['image']} total_wall_s={result.get('total_wall_s')} "
              f"rss_peak={result['sampler']['node_plus_worker_rss_peak_mb']}MB")

    for name in phase("sessions"):
        run_dir = out_root / "sessions"
        result = run_sessions(args.port, run_dir, args.sessions, args.request_timeout)
        run_report["scenarios"]["sessions"] = result
        write_json(run_dir / "summary.json", result)
        print(f"[sessions] requests={result['total_requests']} success={result['success_responses']} "
              f"failed={result['failed_responses']} wall_s={result['wall_s']} "
              f"p50={result['all_request_ms']['p50']} p95={result['all_request_ms']['p95']} "
              f"rss_peak={result['sampler']['node_plus_worker_rss_peak_mb']}MB")

    images_reports = []
    for level in (levels if selected in ("all", "images") else []):
        run_dir = out_root / f"images_{level}"
        result = run_images_level(args.port, run_dir, images, level, poll=not args.no_poll,
                                  warmup=not args.no_warmup, timeout=args.request_timeout)
        images_reports.append(result)
        write_json(run_dir / "summary.json", result)
        metrics = result["images_metrics"]
        print(f"[images:{level}] success={metrics['completed_success']}/{level} "
              f"outcomes={metrics['outcomes']} drain_s={metrics['drain_wall_s']} "
              f"warm_p50={metrics['wall_ms_warm_success']['p50']} "
              f"warm_p95={metrics['wall_ms_warm_success']['p95']} "
              f"rss_peak={result['sampler']['node_plus_worker_rss_peak_mb']}MB "
              f"isolation_mismatch={metrics['result_isolation_mismatches']}")
        if result["sampler"]["safety_triggered"]:
            print(f"[images:{level}] SAFETY STOP: {result['sampler']['safety_triggered']}")
            break
    if images_reports:
        run_report["scenarios"]["images"] = images_reports

    for name in phase("mixed"):
        run_dir = out_root / "mixed"
        result = run_mixed(args.port, run_dir, images, args.mixed_images, video_path,
                           args.mixed_videos, args.request_timeout)
        run_report["scenarios"]["mixed"] = result
        write_json(run_dir / "summary.json", result)
        print(f"[mixed] videos={result['video_submissions']['outcomes']} "
              f"images={result['images_metrics_during_video']['completed_success']}/{args.mixed_images} "
              f"drain_s={result['total_wall_to_all_terminal_s']} "
              f"rss_peak={result['sampler']['node_plus_worker_rss_peak_mb']}MB")

    for name in phase("cancel"):
        run_dir = out_root / "cancel"
        result = run_cancel(args.port, run_dir, video_path, args.request_timeout)
        run_report["scenarios"]["cancel"] = result
        write_json(run_dir / "summary.json", result)
        print(f"[cancel] queued={result.get('queued_delete')} active={result.get('active_delete')} "
              f"post_admit={result.get('post_cancel_admission')}")

    run_report["finished_at"] = now_bj()
    run_report["git_after"] = git_info()
    write_json(out_root / "run.json", run_report)
    write_markdown(out_root / "summary.md", run_report)
    print(f"OUT {out_root}")
    return 0


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown(path: Path, report: dict) -> None:
    lines = ["# Round 7 local capacity run", "", f"- started: {report['started_at']}",
             f"- finished: {report['finished_at']}", f"- head: {report['git']['head']}", ""]
    watch = report["scenarios"].get("watch")
    if watch:
        lines += ["## watch (single presenter)", "",
                  f"- image: {watch['image']['outcome']} wall={watch['image']['wall_ms']}ms "
                  f"elapsed={watch['image'].get('elapsed_ms')}ms label={watch['image'].get('label')}",
                  f"- video: {json.dumps(watch['video'], ensure_ascii=False)[:400]}",
                  f"- rss peak: {watch['sampler']['node_plus_worker_rss_peak_mb']} MB", ""]
    sessions = report["scenarios"].get("sessions")
    if sessions:
        lines += ["## sessions", "",
                  f"- requests {sessions['total_requests']} success {sessions['success_responses']} "
                  f"failed {sessions['failed_responses']} wall {sessions['wall_s']}s "
                  f"P50 {sessions['all_request_ms']['p50']}ms P95 {sessions['all_request_ms']['p95']}ms",
                  f"- models status: {sessions['models_after']['model']}",
                  f"- rss peak: {sessions['sampler']['node_plus_worker_rss_peak_mb']} MB", ""]
    images = report["scenarios"].get("images") or []
    if images:
        lines += ["## images", "",
                  "| level | success | outcomes | drain s | warm P50 ms | warm P95 ms | throughput/s | RSS peak MB | isolation mismatches |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        for item in images:
            m = item["images_metrics"]
            lines.append(
                f"| {item['level']} | {m['completed_success']} | {json.dumps(m['outcomes'], ensure_ascii=False)} | "
                f"{m['drain_wall_s']} | {m['wall_ms_warm_success']['p50']} | {m['wall_ms_warm_success']['p95']} | "
                f"{m['throughput_success_per_s']} | {item['sampler']['node_plus_worker_rss_peak_mb']} | "
                f"{m['result_isolation_mismatches']} |")
        lines.append("")
    mixed = report["scenarios"].get("mixed")
    if mixed:
        lines += ["## mixed", "",
                  f"- video outcomes: {mixed['video_submissions']['outcomes']}",
                  f"- images: {mixed['images_metrics_during_video']['outcomes']} "
                  f"drain={mixed['images_metrics_during_video']['drain_wall_s']}s "
                  f"P50={mixed['images_metrics_during_video']['wall_ms_warm_success']['p50']}ms "
                  f"P95={mixed['images_metrics_during_video']['wall_ms_warm_success']['p95']}ms",
                  f"- total wall to terminal: {mixed['total_wall_to_all_terminal_s']}s",
                  f"- rss peak: {mixed['sampler']['node_plus_worker_rss_peak_mb']} MB", ""]
    cancel = report["scenarios"].get("cancel")
    if cancel:
        lines += ["## cancel", "", f"- {json.dumps(cancel, ensure_ascii=False)[:800]}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
