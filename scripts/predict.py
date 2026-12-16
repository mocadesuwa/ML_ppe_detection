"""Predict goggles use on one photo with the same pipeline as the web service."""
import argparse
import json
from pathlib import Path

from src.common import project_path
from src.inference.goggles_yolo import create_inference_pipeline
from src.inference.image_io import MAX_UPLOAD_BYTES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", help="Candidate classifier checkpoint; default uses the published weights")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    try:
        pipeline = create_inference_pipeline(
            args.device, classifier_weights=project_path(args.weights) if args.weights else None,
        )
        with args.image.open("rb") as image:
            result = pipeline.predict(image.read(MAX_UPLOAD_BYTES + 1))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
