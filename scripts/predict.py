"""Predict goggles use on one photo with the same pipeline as the web service."""
import argparse
import json
from pathlib import Path

from src.common import project_path
from src.inference.goggles_yolo import CLASSIFIER_WEIGHTS, FACE_WEIGHTS, GogglesYoloClassifier
from src.inference.image_io import MAX_UPLOAD_BYTES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", default=CLASSIFIER_WEIGHTS, help="Goggles classifier checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    try:
        pipeline = GogglesYoloClassifier(
            project_path(FACE_WEIGHTS), project_path(args.weights), args.device,
        )
        with args.image.open("rb") as image:
            result = pipeline.predict(image.read(MAX_UPLOAD_BYTES + 1))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
