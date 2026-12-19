"""Train the face detector (stage one) or goggles classifier (stage two)."""
import argparse
import csv
import json
from pathlib import Path
from typing import Any, cast

from scripts import ds_training_io as ds_io
from scripts.local_config import (
    DEFAULT_CONFIG, LOCAL_CONFIG, device_name, load_local, training_plan, validate_active_dataset_paths,
)
from src.common import (
    local_caches, project_path, run_directory, select_device, sha256, validate_run_name, write_json,
)
from src.common import dataset_config, load_yaml, require_review  # pyright: ignore[reportUnknownVariableType] (shared YAML helpers)

CROPS = ds_io.TEMP_CROPS_REL


def print_training_summary(run: Path, crops: Path, seed: int) -> None:
    formal = run / "formal"
    print(f"\n=== 正式训练完成 | {run.name} ===", flush=True)
    print(f"随机种子：{seed}")
    try:
        counts = json.loads((crops / "crop_counts.json").read_text(encoding="utf-8"))
        with (formal / "results.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        final = rows[-1]
        accuracy = "metrics/accuracy_top1"
        peak = max(rows, key=lambda row: float(row[accuracy]))
        print(f"正式训练：{len(rows)} 轮 | 耗时 {float(final['time']):.2f} 秒")
        train_count = sum(counts["train"].values())
        val_count = sum(counts["val"].values())
        print(f"分类裁片：训练 {train_count} 张 | 验证 {val_count} 张")
        print(
            f"验证裁片 Top-1：末轮 {float(final[accuracy]):.2%} | "
            f"最高 {float(peak[accuracy]):.2%}（第 {peak['epoch']} 轮首次达到）"
        )
        print(
            f"末轮损失：训练 {float(final['train/loss']):.5f} | "
            f"验证 {float(final['val/loss']):.5f}"
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error) as error:
        print(f"训练已完成，无法读取完整统计：{error}")
    print(f"最佳权重：{formal / 'weights' / 'best.pt'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("face", "goggles"), default="goggles",
                        help="face: stage one; goggles: stage two (default)")
    parser.add_argument("--config", help="Explicit stage training YAML, bypassing local.yaml")
    parser.add_argument("--name", help="Override the configured experiment name for this run")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke-epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seed", type=int, help="Override the YAML seed with a fixed integer")
    parser.add_argument("--start", action="store_true", help="Actually train after checking the plan")
    args = parser.parse_args()

    try:
        local = {} if args.config else load_local()
        validate_active_dataset_paths(local)
        overrides = {
            key: getattr(args, key)
            for key in ("name", "device", "epochs", "smoke_epochs", "batch", "seed")
        }
        if args.stage == "face":
            from scripts.face_stage import run_face_training

            run_face_training(project_path(args.config) if args.config else None, local, overrides, start=args.start)
            return
        config_path = project_path(args.config or DEFAULT_CONFIG)
        config = cast(dict[str, Any], load_yaml(config_path))
        plan = training_plan(config, local, overrides)
        result_root = project_path("results")
        crop_root = project_path(CROPS)
        name = plan.get("name")
        if name is None:
            raise ValueError("Specify --name or set a fixed train.name in configs/local.yaml")
        if name == "auto":
            raise ValueError(
                "Automatic debug numbering is disabled; pass --name <experiment> "
                "or set train.name to a fixed name (for example course1000_e01_cls_20261220)"
            )
        validate_run_name(name)
        data = project_path(plan["data"])
        holdout = project_path(plan["holdout"])
        face = project_path(plan["face_weights"])
        initial = project_path(plan["initial_weights"])
        new_layout = (data / "manifest.csv").is_file()
        if new_layout:
            from scripts.course1000_experiments import validate_course1000_identity

            identity = validate_course1000_identity(
                ds_io.load_course1000_identity(data.parent.parent)
            )
            expected = {
                key: sha256(path)
                for key, path in {
                    "config": config_path,
                    "goggles_manifest": data / "manifest.csv",
                    "goggles_groups": data / "groups.json",
                    "faces_data_yaml": data.parent / "faces" / "data.yaml",
                    "originals_sources": data.parent / "originals" / "sources.csv",
                    "metadata_versions": data.parent / "metadata" / "versions.json",
                    "face_weights": face,
                    "initial_weights": initial,
                }.items()
            }
            expected["goggles_groups"] = identity["goggles_groups_sha256"]
            expected["faces_data_yaml"] = identity["faces_data_yaml_sha256"]
            expected["originals_sources"] = identity["originals_sources_sha256"]
            expected["metadata_versions"] = identity["metadata_versions_sha256"]
        else:
            dataset = cast(dict[str, Any], dataset_config(data / "data.yaml"))
            require_review(dataset)
            expected = {
                key: sha256(path)
                for key, path in {
                    "config": config_path,
                    "manifest": data / "manifest.json",
                    "holdout_manifest": holdout / "manifest.json",
                    "face_weights": face,
                    "initial_weights": initial,
                }.items()
            }
        if local:
            expected["local_config"] = sha256(project_path(LOCAL_CONFIG))
        for key in ("smoke_epochs", "epochs", "batch", "seed"):
            value = plan[key]
            if type(value) is not int or value < (0 if key == "seed" else 1):
                raise ValueError(f"Invalid {key}: {value}")
        device = device_name(plan["device"])
        if device == "cpu":
            raise ValueError("This training recipe requires CUDA")

        run = result_root / name
        crops = crop_root / name
        run = ds_io.assert_writable_output(run, label="training results")
        crops = ds_io.assert_writable_output(crops, label="eye crop output")
        for directory in (run, crops):
            if directory.exists():
                raise FileExistsError(f"Choose a new experiment name: {directory}")
        record = {
            **plan,
            "sha256": expected,
            "results": str(run),
            "eye_crops": str(crops),
            "structure_layout": "ds_ref_01_v1" if new_layout else "legacy_explicit",
        }
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    if not args.start:
        return

    selected_device = select_device(device)
    local_caches()
    from scripts.goggles_training import Face, prepare, train

    run_directory(result_root, name)
    try:
        write_json(run / "run.json", {**record, "status": "preparing"})
        run_directory(crop_root, name)
        crop_data = prepare(Face(face), source_dir=data, holdout_dir=holdout, crop_root=crops)
        for stage, epochs in (("smoke", plan["smoke_epochs"]), ("formal", plan["epochs"])):
            write_json(run / "run.json", {**record, "status": stage})
            train(
                crop_data, epochs, stage, initial=initial, output=run,
                batch=plan["batch"], seed=plan["seed"], device=selected_device,
            )
        write_json(run / "run.json", {**record, "status": "completed"})
    except (Exception, KeyboardInterrupt) as error:
        write_json(run / "run.json", {**record, "status": "failed", "error": str(error)})
        raise

    print_training_summary(run, crops, plan["seed"])


if __name__ == "__main__":
    main()
