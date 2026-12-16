"""Predict goggles use on one photo with the same pipeline as the web service."""
import argparse
import json
from pathlib import Path

from scripts.local_config import inference_pipeline, load_local
from src.common import project_path
from src.inference.image_io import MAX_UPLOAD_BYTES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--image", dest="image_option", type=Path)
    parser.add_argument("--weights", help="Override the configured classifier checkpoint")
    parser.add_argument("--device")
    args = parser.parse_args()

    try:
        local = load_local()
        if args.image and args.image_option:
            raise ValueError("Specify the image either positionally or with --image")
        path = args.image or args.image_option
        if path is None:
            configured = local.get("predict", {}).get("image")
            if not configured:
                raise ValueError("Specify an image or set predict.image in configs/local.yaml")
            path = project_path(configured)
        pipeline = inference_pipeline(local, args.device, args.weights)
        with path.open("rb") as image:
            result = pipeline.predict(image.read(MAX_UPLOAD_BYTES + 1))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
