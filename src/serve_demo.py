"""Compatibility entry point for src.backend.serve_demo."""
from src.inference.image_classifier import CLASSES, MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, ImageClassifier, decode_image
from src.backend.serve_demo import (
    DemoApplication,
    STATIC,
    main,
    make_server,
)


if __name__ == "__main__":
    main()
