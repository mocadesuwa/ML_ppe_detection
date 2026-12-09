"""Validate two-stage goggles decisions on the reviewed development split."""
import argparse
import json
from collections import Counter

from src.common import dataset_config, load_yaml, local_caches, project_path, require_review, select_device
from src.inference.goggles_yolo import CLASSIFIER_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/goggles_yolo.yaml")
    parser.add_argument("--weights", default=CLASSIFIER_WEIGHTS, help="Goggles classifier checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    try:
        config = load_yaml(project_path(args.config))
        data = project_path(config["data"])
        require_review(dataset_config(data / "data.yaml"))
        weights = project_path(args.weights)
        if not weights.is_file():
            raise FileNotFoundError(weights)
        device = select_device(args.device)
        local_caches()
        from scripts.ppe_two_stage_yolo import CLASSES, Face, YOLO, face_in_head, image, infer, read, sha

        detector = Face(project_path(config["face_weights"]))
        model = YOLO(str(weights), task="classify")
        counts = {label: Counter(total=0, correct=0, abstained=0) for label in (*CLASSES, "unknown")}
        for row in read(data / "manifest.json")["splits"]["val"]:
            class_ids = row["class_ids"]
            if len(class_ids) > 1:
                raise ValueError(f"Expected a single label for {row['filename']}")
            expected = CLASSES[class_ids[0]] if class_ids else "unknown"
            path = data / "images/val" / row["filename"]
            if sha(path) != row["sha256"]:
                raise ValueError(f"Changed validation image: {path.name}")
            predicted, _, face_box, _ = infer(detector, model, image(path), device=device)
            head_box = row["box_xyxy"]
            located = face_box and head_box and face_in_head(face_box, head_box)
            counts[expected]["total"] += 1
            counts[expected]["abstained"] += predicted == "unknown"
            counts[expected]["correct"] += predicted == expected and (expected == "unknown" or bool(located))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({"split": "val", "weights_sha256": sha(weights), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
