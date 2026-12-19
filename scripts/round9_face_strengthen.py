"""Round 9 route C: strengthen stage-1 face detection against non-human false faces.

Only approved local frozen assets are used:
- positives: dataset/faces reviewed face boxes (train210 / val45);
- negatives: challenge non_human split=dev (dev48), group-aware split into
  train32 / val16; split=holdout32 is NEVER read by prepare and remains evaluation-only.
Derived datasets and checkpoints stay under .cache/dataset_work/ or results/.
Subcommands: prepare, recover-initial, train (preflight unless --start), export.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NON_HUMAN_CATEGORIES = {
    "cartoon_game", "dolls_sculptures", "anthropomorphic_objects", "no_human_face_patterns",
}
# Group-aware split of challenge non_human dev48. Same group_key stays on one side.
VAL_NEGATIVE_UIDS = {
    "M2-CAR-001", "M2-CAR-002", "M2-CAR-003", "M2-CAR-004",
    "M2-DOL-001", "M2-DOL-002", "M2-DOL-003", "M2-DOL-004", "M2-DOL-005",
    "M2-ANT-001", "M2-ANT-002", "M2-ANT-007", "M2-ANT-008",
    "M2-NOF-008", "M2-NOF-009", "M2-NOF-010",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash64(path: Path) -> int:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    value = 0
    for bit in (small[:, 1:] > small[:, :-1]).ravel():
        value = (value << 1) | int(bool(bit))
    return value


def hamming(first: int, second: int) -> int:
    return (first ^ second).bit_count()


def validate_cache_output(path: Path) -> Path:
    resolved = path.resolve()
    allowed = (ROOT / ".cache/dataset_work").resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise ValueError(f"Refusing output outside .cache/dataset_work/: {resolved}")
    return resolved


def partition_dev_negatives(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Return (train_negatives, val_negatives, holdout_negatives) with group isolation."""
    dev = [r for r in rows if r.get("split") == "dev" and r.get("challenge_category") in NON_HUMAN_CATEGORIES]
    holdout = [r for r in rows if r.get("split") == "holdout" and r.get("challenge_category") in NON_HUMAN_CATEGORIES]
    if len(dev) != 48 or len(holdout) != 32:
        raise ValueError(f"Expected dev48/holdout32, got {len(dev)}/{len(holdout)}")
    train = [r for r in dev if r["uid"] not in VAL_NEGATIVE_UIDS]
    val = [r for r in dev if r["uid"] in VAL_NEGATIVE_UIDS]
    if len(train) != 32 or len(val) != 16:
        raise ValueError(f"Expected train32/val16 negatives, got {len(train)}/{len(val)}")
    if {r["group_key"] for r in train} & {r["group_key"] for r in val}:
        raise ValueError("Negative train/val group overlap")
    if {r["group_key"] for r in dev} & {r["group_key"] for r in holdout}:
        raise ValueError("Dev/holdout negative group overlap")
    return train, val, holdout


def prepare_dataset(output: Path, *, derived_copies: bool = False, hard_crops: bool = False) -> dict[str, object]:
    out = validate_cache_output(output)
    if out.exists():
        shutil.rmtree(out)
    faces = ROOT / "dataset/faces"
    manifest_rows = list(csv.DictReader((ROOT / "dataset/challenge/manifest.csv").open(encoding="utf-8-sig", newline="")))
    train_neg_rows, val_neg_rows, holdout_neg_rows = partition_dev_negatives(manifest_rows)

    records: list[dict[str, object]] = []
    for split in ("train", "val"):
        for image in sorted((faces / "images" / split).iterdir(), key=lambda p: p.name):
            label = faces / "labels" / split / (image.stem + ".txt")
            text = label.read_text(encoding="utf-8").strip()
            lines = [line for line in text.splitlines() if line.strip()]
            if len(lines) != 1 or not lines[0].startswith("0 "):
                raise ValueError(f"Unexpected face label: {label}")
            stem = f"pos_{split}_{image.stem}"
            dst_image = out / "images" / split / (stem + image.suffix.lower())
            dst_label = out / "labels" / split / (stem + ".txt")
            dst_image.parent.mkdir(parents=True, exist_ok=True)
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            os.link(image, dst_image)
            dst_label.write_text(text + "\n", encoding="utf-8")
            records.append({
                "split": split, "kind": "real_face_positive", "derived": "original",
                "source": image.relative_to(ROOT).as_posix(), "uid": None,
                "group_key": f"faces:{split}:{image.stem}", "label": text,
                "sha256": sha256_file(image), "dhash": dhash64(image), "bytes": image.stat().st_size,
                "dst_image": dst_image.relative_to(out).as_posix(), "dst_label": dst_label.relative_to(out).as_posix(),
            })

    def add_negative(row: dict[str, str], split: str, source: Path, derived: str = "original") -> None:
        base = f"neg_{split}_{row['uid']}" + ("" if derived == "original" else "__" + derived)
        dst_image = out / "images" / split / (base + source.suffix.lower())
        dst_label = out / "labels" / split / (base + ".txt")
        dst_image.parent.mkdir(parents=True, exist_ok=True)
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        if derived == "original":
            os.link(source, dst_image)
        else:
            shutil.copy2(source, dst_image)
        dst_label.write_text("", encoding="utf-8")
        records.append({
            "split": split, "kind": "pure_non_human_empty_negative", "derived": derived,
            "source": row["container_path"], "uid": row["uid"], "group_key": row["group_key"],
            "category": row["challenge_category"], "label": "",
            "sha256": sha256_file(source), "dhash": dhash64(source), "bytes": source.stat().st_size,
            "dst_image": dst_image.relative_to(out).as_posix(), "dst_label": dst_label.relative_to(out).as_posix(),
        })

    for row in train_neg_rows:
        add_negative(row, "train", ROOT / row["container_path"])
    for row in val_neg_rows:
        add_negative(row, "val", ROOT / row["container_path"])

    if derived_copies:
        import cv2
        import numpy as np

        tmp = out / "derived_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        for row in train_neg_rows:
            src = ROOT / row["container_path"]
            raw = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                raise ValueError(f"Cannot decode {src}")
            for name, transformed in (
                ("hflip", cv2.flip(raw, 1)),
                ("crop82", _center_crop_resize(raw)),
            ):
                dst = tmp / f"neg_train_{row['uid']}__{name}{src.suffix.lower()}"
                cv2.imencode(dst.suffix, transformed)[1].tofile(str(dst))
                add_negative(row, "train", dst, name)
        shutil.rmtree(tmp)

    if hard_crops:
        import cv2
        import numpy as np

        sys.path.insert(0, str(ROOT))
        from src.inference.goggles_geometry import scored_faces
        from src.inference.image_io import decode_image

        tmp = out / "derived_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        face_net = cv2.dnn.readNetFromONNX(str(ROOT / "weights/face.onnx"))
        for row in train_neg_rows:
            src = ROOT / row["container_path"]
            frame = cv2.cvtColor(np.asarray(decode_image(src.read_bytes())), cv2.COLOR_RGB2BGR)
            detections, _ = scored_faces(frame, face_net)
            boxes = [box for box, _ in detections]
            if not boxes:
                continue
            height, width = frame.shape[:2]
            dst_scale = tmp / f"neg_train_{row['uid']}__scale075{src.suffix.lower()}"
            small = cv2.resize(frame, (max(1, round(width * 0.75)), max(1, round(height * 0.75))), interpolation=cv2.INTER_AREA)
            cv2.imencode(dst_scale.suffix, small)[1].tofile(str(dst_scale))
            add_negative(row, "train", dst_scale, "scale075")
            for index, (left, top, right, bottom) in enumerate(boxes):
                side = 2.0 * max(right - left, bottom - top)
                cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
                x1, y1 = max(0, round(cx - side / 2)), max(0, round(cy - side / 2))
                x2, y2 = min(width, x1 + round(side)), min(height, y1 + round(side))
                if x2 - x1 < 16 or y2 - y1 < 16:
                    continue
                dst_crop = tmp / f"neg_train_{row['uid']}__crop20_{index}{src.suffix.lower()}"
                cv2.imencode(dst_crop.suffix, frame[y1:y2, x1:x2])[1].tofile(str(dst_crop))
                add_negative(row, "train", dst_crop, f"crop20_{index}")
        shutil.rmtree(tmp)

    by_sha: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in records:
        by_sha[str(rec["sha256"])].append(rec)
    exact_dups = [
        values for values in by_sha.values()
        if len(values) > 1 and any(v["derived"] == "original" for v in values)
    ]
    near: list[dict[str, object]] = []
    for index, first in enumerate(records):
        for second in records[index + 1:]:
            if first["sha256"] == second["sha256"]:
                continue
            if first["derived"] == "original" and second["derived"] == "original":
                distance = hamming(int(first["dhash"]), int(second["dhash"]))
                if distance <= 6:
                    near.append({"a": first["source"], "b": second["source"], "hamming": distance})
    holdout_overlap = [r["uid"] for r in holdout_neg_rows if r["sha256"] in {str(x["sha256"]) for x in records}]
    if exact_dups or holdout_overlap:
        raise RuntimeError(f"Leakage check failed: exact={len(exact_dups)} holdout_sha={holdout_overlap}")

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: face\n", encoding="utf-8"
    )
    counts = Counter((str(r["split"]), str(r["kind"])) for r in records)
    summary = {
        "schema": "round9_face_neg_dataset_v1",
        "spec_version": "docs/agent_development_standard.md v1.0",
        "output_root": str(out),
        "counts": {f"{key[0]}|{key[1]}": value for key, value in sorted(counts.items())},
        "train_total_images": sum(1 for r in records if r["split"] == "train"),
        "val_total_images": sum(1 for r in records if r["split"] == "val"),
        "train_negative_uids": [r["uid"] for r in train_neg_rows],
        "val_negative_uids": [r["uid"] for r in val_neg_rows],
        "holdout_negatives_used": False,
        "holdout_group_overlap": [],
        "holdout_sha_overlap": holdout_overlap,
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_original_pairs_hamming_le_6": near,
        "derived_copies": derived_copies,
        "hard_crops": hard_crops,
        "records": records,
        "disclaimer": "dev48 negatives are development/training data; holdout32 is untouched evaluation-only historical data, not a new blind test.",
    }
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _center_crop_resize(image: Any, fraction: float = 0.82) -> Any:
    import cv2

    height, width = image.shape[:2]
    crop_h, crop_w = max(1, round(height * fraction)), max(1, round(width * fraction))
    y0, x0 = (height - crop_h) // 2, (width - crop_w) // 2
    return cv2.resize(image[y0:y0 + crop_h, x0:x0 + crop_w], (width, height), interpolation=cv2.INTER_LINEAR)


# --- ONNX initializer recovery (no onnx Python package required) ---

def _read_varint(data: bytes, index: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = data[index]
        index += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, index
        shift += 7


def _fields(data: bytes) -> list[tuple[int, int, Any]]:
    index = 0
    out: list[tuple[int, int, Any]] = []
    while index < len(data):
        key, index = _read_varint(data, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, index = _read_varint(data, index)
        elif wire == 1:
            value, index = data[index:index + 8], index + 8
        elif wire == 2:
            length, index = _read_varint(data, index)
            value, index = data[index:index + length], index + length
        elif wire == 5:
            value, index = data[index:index + 4], index + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire}")
        out.append((field, wire, value))
    return out


def _parse_onnx_initializers(path: Path) -> list[dict[str, Any]]:
    graph = None
    for field, _, value in _fields(path.read_bytes()):
        if field == 7:
            graph = value
    if graph is None:
        raise ValueError("ONNX graph missing")
    tensors = []
    for field, _, value in _fields(graph):
        if field != 5:
            continue
        item: dict[str, Any] = {"dims": [], "name": "", "data_type": 0, "raw": b"", "float_data": []}
        for sub_field, _, sub_value in _fields(value):
            if sub_field == 1:
                item["dims"].append(sub_value)
            elif sub_field == 2:
                item["data_type"] = sub_value
            elif sub_field == 4:
                item["float_data"].append(struct.unpack("<f", sub_value)[0])
            elif sub_field == 8:
                item["name"] = sub_value.decode("utf-8", "replace")
            elif sub_field == 9:
                item["raw"] = sub_value
        tensors.append(item)
    return tensors


def _tensor_to_numpy(tensor: dict[str, Any]) -> Any:
    import numpy as np

    if tensor["data_type"] != 1:
        return None
    if tensor["raw"]:
        array = np.frombuffer(tensor["raw"], dtype="<f4")
    else:
        array = np.asarray(tensor["float_data"], dtype=np.float32)
    return array.reshape(tensor["dims"]).copy()


class _FirstOutput:
    def __new__(cls, model: Any) -> Any:
        import torch.nn as nn

        class Wrapper(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.model = inner

            def forward(self, x: Any) -> Any:
                out = self.model(x)
                return out[0] if isinstance(out, (tuple, list)) else out

        return Wrapper(model)


def recover_initial(onnx_path: Path, template_pt: Path, output_pt: Path) -> dict[str, object]:
    """Recover a PyTorch face checkpoint from the fused production ONNX."""
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT))
    from src.inference.goggles_geometry import _prepare_face_input

    template = torch.load(template_pt, map_location="cpu", weights_only=False)
    model = YOLO(str(template_pt)).model
    state = model.state_dict()
    fused_bias: dict[str, Any] = {}
    copied = 0
    for tensor in _parse_onnx_initializers(onnx_path):
        name = tensor["name"]
        array = _tensor_to_numpy(tensor)
        if array is None:
            continue
        if name.endswith(".conv.weight") and name in state:
            if tuple(state[name].shape) != array.shape:
                raise ValueError(f"Shape mismatch: {name}")
            state[name] = torch.from_numpy(array)
            copied += 1
        elif name.endswith(".conv.bias"):
            key = name[:-len(".conv.bias")] + ".bn.bias"
            if key not in state or tuple(state[key].shape) != array.shape:
                raise ValueError(f"Shape mismatch: {name}")
            fused_bias[key] = array
            copied += 1
        elif name in state and (name.endswith(".weight") or name.endswith(".bias")):
            if tuple(state[name].shape) != array.shape:
                raise ValueError(f"Shape mismatch: {name}")
            state[name] = torch.from_numpy(array)
            copied += 1
    for key in [k for k in list(state) if k.endswith(".bn.weight")]:
        prefix = key[:-len("weight")]
        state[prefix + "weight"] = torch.ones_like(state[prefix + "weight"])
        state[prefix + "bias"] = torch.from_numpy(fused_bias[prefix + "bias"]) if prefix + "bias" in fused_bias else torch.zeros_like(state[prefix + "bias"])
        state[prefix + "running_mean"] = torch.zeros_like(state[prefix + "running_mean"])
        state[prefix + "running_var"] = torch.ones_like(state[prefix + "running_var"])
    model.load_state_dict(state, strict=True)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eps = 1e-12
    model.eval().cpu()

    sample = ROOT / "dataset/faces/images/val/0179.jpg"
    frame = cv2.imdecode(np.fromfile(str(sample), dtype=np.uint8), cv2.IMREAD_COLOR)
    blob, _, _, _ = _prepare_face_input(frame)
    with torch.inference_mode():
        raw_torch = _FirstOutput(model)(torch.from_numpy(np.ascontiguousarray(blob, dtype=np.float32))).numpy()
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_ort = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
    max_diff = float(np.max(np.abs(raw_torch - raw_ort)))
    if max_diff > 5e-3:
        raise RuntimeError(f"Recovered checkpoint parity failed: {max_diff}")
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(template)
    checkpoint["model"] = model
    checkpoint["ema"] = model
    torch.save(checkpoint, output_pt)
    report = {
        "onnx_sha256": sha256_file(onnx_path), "template": str(template_pt),
        "output_pt": str(output_pt), "output_sha256": sha256_file(output_pt),
        "copied_initializers": copied, "max_abs_diff_torch_vs_ort": max_diff,
        "ort_max_score": float(raw_ort[:, 4, :].max()), "torch_max_score": float(raw_torch[:, 4, :].max()),
    }
    (output_pt.parent / (output_pt.stem + "_recover.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _cuda_keep_bn_eval_trainer() -> Any:
    import torch.nn as nn
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class R9DetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            built = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            for module in built.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eps = 1e-12
                    module.training = False
            return built

    # Do not make eval() a no-op in general: only keep BN's train() no-op after we
    # have already set its training flag directly to False in get_model.
    if not getattr(nn.BatchNorm2d, "_round9_keep_eval", False):
        nn.BatchNorm2d.train = lambda self, mode=True: self
        nn.BatchNorm2d._round9_keep_eval = True
    return R9DetectionTrainer


def run_train(args: argparse.Namespace) -> dict[str, object]:
    data = Path(args.data).resolve()
    initial = Path(args.initial).resolve()
    project = (ROOT / args.project).resolve()
    run = project / args.name
    if not data.is_file() or not initial.is_file():
        raise FileNotFoundError("Missing data.yaml or initial checkpoint")
    if run.exists():
        raise FileExistsError(f"Experiment output exists: {run}")
    if not 1 <= args.epochs <= 50:
        raise ValueError("Round9 cap: epochs must be 1..50")
    plan: dict[str, object] = {
        "route": "round9_route_c_stage1_face_only",
        "name": args.name, "initial": str(initial), "initial_sha256": sha256_file(initial),
        "data_yaml": str(data), "data_yaml_sha256": sha256_file(data),
        "project": str(project), "results": str(run), "epochs": args.epochs,
        "batch": args.batch, "seed": args.seed, "lr0": args.lr0, "lrf": args.lrf,
        "weight_decay": args.weight_decay, "freeze": args.freeze, "patience": args.patience,
        "mosaic": args.mosaic, "close_mosaic": args.close_mosaic, "cos_lr": args.cos_lr,
        "save_period": getattr(args, "save_period", -1),
        "workers": args.workers, "device": args.device, "imgsz": 640, "optimizer": "AdamW",
        "amp": True, "cache": True, "plots": False, "start": args.start,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.start:
        return plan
    import torch
    from ultralytics import YOLO

    os.environ["YOLO_OFFLINE"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for formal Round9 training")
    torch.cuda.set_device(0)
    trainer_cls = _cuda_keep_bn_eval_trainer()
    started = time.time()
    model = YOLO(str(initial))
    model.train(
        trainer=trainer_cls, data=str(data), epochs=args.epochs, imgsz=640,
        batch=args.batch, device=args.device, workers=args.workers, seed=args.seed,
        patience=args.patience, project=str(project), name=args.name, exist_ok=False,
        pretrained=True, optimizer="AdamW", lr0=args.lr0, lrf=args.lrf,
        weight_decay=args.weight_decay, warmup_epochs=1.0, cos_lr=args.cos_lr,
        freeze=args.freeze, mosaic=args.mosaic, close_mosaic=args.close_mosaic,
        amp=True, cache=True, plots=False, verbose=True, deterministic=True,
        save_period=getattr(args, "save_period", -1),
    )
    save_dir = Path(model.trainer.save_dir)
    rows = []
    if (save_dir / "results.csv").is_file():
        with (save_dir / "results.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    summary = {
        **plan, "status": "completed", "elapsed_seconds": round(time.time() - started, 2),
        "save_dir": str(save_dir), "epochs_ran": len(rows), "last_row": rows[-1] if rows else None,
        "best_sha256": sha256_file(save_dir / "weights/best.pt") if (save_dir / "weights/best.pt").is_file() else None,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "platform": platform.platform()},
    }
    (save_dir / "round9_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def export_onnx(pt: Path, onnx_path: Path) -> dict[str, object]:
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT))
    from src.inference.goggles_geometry import _prepare_face_input

    model = YOLO(str(pt)).model.eval().cpu()
    sample = ROOT / "dataset/faces/images/val/0179.jpg"
    frame = cv2.imdecode(np.fromfile(str(sample), dtype=np.uint8), cv2.IMREAD_COLOR)
    blob, _, _, _ = _prepare_face_input(frame)
    with torch.inference_mode():
        raw_pt = _FirstOutput(model)(torch.from_numpy(np.ascontiguousarray(blob, dtype=np.float32))).numpy()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    original = torch.onnx._internal.torchscript_exporter.onnx_proto_utils._add_onnxscript_fn
    torch.onnx._internal.torchscript_exporter.onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
    try:
        torch.onnx.export(
            _FirstOutput(model), torch.zeros(1, 3, 640, 640), str(onnx_path),
            opset_version=17, input_names=["images"], output_names=["output0"],
            dynamic_axes=None, dynamo=False,
        )
    finally:
        torch.onnx._internal.torchscript_exporter.onnx_proto_utils._add_onnxscript_fn = original
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_ort = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    net.setInput(blob)
    raw_cv2 = net.forward()
    report = {
        "pt": str(pt), "pt_sha256": sha256_file(pt), "onnx": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path), "onnx_bytes": onnx_path.stat().st_size,
        "shape_ort": list(raw_ort.shape), "shape_cv2": list(raw_cv2.shape),
        "max_abs_diff_ort_vs_pt": float(np.max(np.abs(raw_ort - raw_pt))),
        "max_abs_diff_cv2_vs_ort": float(np.max(np.abs(raw_cv2 - raw_ort))),
        "ort_max_score": float(raw_ort[:, 4, :].max()),
    }
    (onnx_path.parent / (onnx_path.stem + "_export.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--output", default=str(ROOT / ".cache/dataset_work/temporary/r9_face_neg_dataset"))
    prepare.add_argument("--derived-copies", action="store_true")
    prepare.add_argument("--hard-crops", action="store_true")

    recover = sub.add_parser("recover-initial")
    recover.add_argument("--onnx", default=str(ROOT / "weights/face.onnx"))
    recover.add_argument("--template", default=str(ROOT / "results/face_detection/face_002/formal/weights/best.pt"))
    recover.add_argument("--output", required=True)

    train = sub.add_parser("train")
    train.add_argument("--name", required=True)
    train.add_argument("--data", default=str(ROOT / ".cache/dataset_work/temporary/r9_face_neg_dataset/data.yaml"))
    train.add_argument("--initial", required=True)
    train.add_argument("--project", default="results/round9_face")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--seed", type=int, default=123)
    train.add_argument("--lr0", type=float, default=0.0005)
    train.add_argument("--lrf", type=float, default=0.05)
    train.add_argument("--weight-decay", type=float, default=0.0005)
    train.add_argument("--freeze", type=int, default=0)
    train.add_argument("--patience", type=int, default=12)
    train.add_argument("--mosaic", type=float, default=1.0)
    train.add_argument("--close-mosaic", type=int, default=10)
    train.add_argument("--cos-lr", action="store_true")
    train.add_argument("--save-period", type=int, default=-1)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--device", default="0")
    train.add_argument("--start", action="store_true")

    export = sub.add_parser("export")
    export.add_argument("--pt", required=True)
    export.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare_dataset(Path(args.output), derived_copies=args.derived_copies, hard_crops=args.hard_crops), ensure_ascii=False, indent=2))
    elif args.command == "recover-initial":
        print(json.dumps(recover_initial(Path(args.onnx), Path(args.template), Path(args.output)), ensure_ascii=False, indent=2))
    elif args.command == "train":
        print(json.dumps(run_train(args), ensure_ascii=False, indent=2))
    elif args.command == "export":
        print(json.dumps(export_onnx(Path(args.pt), Path(args.output)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
