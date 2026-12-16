"""Reproduce second-stage YOLO training from the reviewed v5 split."""
import argparse
import json

from scripts.local_config import DEFAULT_CONFIG, LOCAL_CONFIG, device_name, load_local, training_plan
from src.common import (
    dataset_config, load_yaml, local_caches, project_path,
    require_review, run_directory, select_device, sha256, validate_run_name, write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Explicit training YAML, bypassing local.yaml")
    parser.add_argument("--name", help="New experiment directory name")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke-epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start", action="store_true", help="Actually train after checking the plan")
    args = parser.parse_args()

    try:
        config_path = project_path(args.config or DEFAULT_CONFIG)
        local = {} if args.config else load_local()
        overrides = {
            key: getattr(args, key)
            for key in ("name", "device", "epochs", "smoke_epochs", "batch", "seed")
        }
        plan = training_plan(load_yaml(config_path), local, overrides)
        name = plan.get("name")
        if name is None:
            raise ValueError("Specify --name or set train.name in configs/local.yaml")
        validate_run_name(name)
        data = project_path(plan["data"])
        holdout = project_path(plan["holdout"])
        face = project_path(plan["face_weights"])
        initial = project_path(plan["initial_weights"])
        dataset = dataset_config(data / "data.yaml")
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

        result_root = project_path("results")
        crop_root = project_path("dataset/interim/eye_crops")
        run = result_root / name
        crops = crop_root / name
        for directory in (run, crops):
            if directory.exists():
                raise FileExistsError(f"Choose a new experiment name: {directory}")
        record = {**plan, "sha256": expected, "results": str(run), "eye_crops": str(crops)}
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


if __name__ == "__main__":
    main()
