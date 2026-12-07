"""Check goggles and eye positions in a single static image, offline."""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

from src.common import local_caches, sha256
from src.inference.image_classifier import decode_image
from src.inference.predict import class_names
from src.json_io import canonical


Point = tuple[float, float]
Box = tuple[float, float, float, float]
INPUT_SIZE = 640
FACE_CONFIDENCE = 0.9
PPE_CONFIDENCE = 0.25
WEARING = "wearing_goggles"
NOT_WEARING = "not_wearing_goggles"
UNKNOWN = "unable_to_determine"


def contains(box: Box, point: Point) -> bool:
    left, top, right, bottom = box
    x, y = point
    return left <= x <= right and top <= y <= bottom


def decide_position(
    eyes: tuple[Point, Point], goggles: list[Box], unprotected: list[Box]
) -> tuple[str, str]:
    """Require eye-region evidence even when a detector reports a goggles box."""
    left_eye, right_eye = sorted(eyes)
    x1, y1 = left_eye
    x2, y2 = right_eye
    if x2 <= x1:
        return UNKNOWN, "unreliable_eye_positions"

    covered = any(all(contains(box, eye) for eye in eyes) for box in goggles)
    bare = any(all(contains(box, eye) for eye in eyes) for box in unprotected)
    if covered:
        if bare:
            return UNKNOWN, "conflicting_eye_evidence"
        return WEARING, "goggles_box_contains_both_eyes"
    if any(any(contains(box, eye) for eye in eyes) for box in goggles):
        return UNKNOWN, "goggles_box_contains_only_one_eye"

    # A box is above the tilted eye line only if all its corners are above it.
    slope = (y2 - y1) / (x2 - x1)
    above = any(
        left <= x1 <= x2 <= right
        and bottom < min(y1 + slope * (left - x1), y1 + slope * (right - x1))
        for left, _, right, bottom in goggles
    )
    if above:
        return NOT_WEARING, "goggles_box_above_eye_line"
    if bare:
        return NOT_WEARING, "no_goggles_box_contains_both_eyes"
    return UNKNOWN, "insufficient_eye_evidence"


def locate_face(image, detector):
    import cv2
    import numpy as np
    from PIL import Image

    scaled = image.copy()
    scaled.thumbnail((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    frame = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))
    frame.paste(scaled)
    _, faces = detector.detect(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) == 0:
        return None, "no_reliable_face"
    if len(faces) != 1:
        return None, "multiple_faces"

    coordinates = faces[0, :10].tolist()
    if not all(math.isfinite(value) for value in coordinates):
        return None, "unreliable_eye_positions"
    x, y, width, height, x1, y1, x2, y2, nose_x, nose_y = coordinates
    left_eye, right_eye = sorted(((x1, y1), (x2, y2)))
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    nose_below_line = dx * (nose_y - left_eye[1]) - dy * (nose_x - left_eye[0]) > 0
    frame_box = (0, 0, scaled.width - 1, scaled.height - 1)
    face_box = (x, y, x + width, y + height)
    if dx < 12 or not nose_below_line or not all(
        contains(frame_box, eye) and contains(face_box, eye) for eye in (left_eye, right_eye)
    ):
        return None, "unreliable_eye_positions"

    scale_x = image.width / scaled.width
    scale_y = image.height / scaled.height
    eyes = (
        (left_eye[0] * scale_x, left_eye[1] * scale_y),
        (right_eye[0] * scale_x, right_eye[1] * scale_y),
    )
    # Keep the forehead and allow room for wide goggles on the sides.
    crop = (
        max(0, math.floor((x - 0.2 * width) * scale_x)),
        max(0, math.floor((y - 0.5 * height) * scale_y)),
        min(image.width, math.ceil((x + 1.2 * width) * scale_x)),
        min(image.height, math.ceil((y + height) * scale_y)),
    )
    return (eyes, crop), None


def predict(image, face_detector, ppe_detector) -> dict:
    face, reason = locate_face(image, face_detector)
    if face is None:
        return {"label": UNKNOWN, "reason": reason}

    eyes, crop = face
    result = ppe_detector.predict(
        image.crop(crop), imgsz=INPUT_SIZE, rect=False, conf=PPE_CONFIDENCE,
        device="cpu", dnn=True, verbose=False,
    )[0]
    names = class_names(result.names)
    if not {"Goggles", "NO-Goggles"}.issubset(names.values()):
        raise ValueError("PPE weights must export Goggles and NO-Goggles detection classes")
    left, top = crop[:2]
    goggles = []
    unprotected = []
    detections = []
    for xyxy, category, score in zip(
        result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()
    ):
        name = names[int(category)]
        if name not in ("Goggles", "NO-Goggles"):
            continue
        x1, y1, x2, y2 = xyxy
        if not (x1 < x2 and y1 < y2):
            continue
        box = (x1 + left, y1 + top, x2 + left, y2 + top)
        detections.append({"name": name, "xyxy_pixels": box, "score": score})
        (goggles if name == "Goggles" else unprotected).append(box)

    label, reason = decide_position(eyes, goggles, unprotected)
    return {
        "label": label, "reason": reason, "eyes_xy_pixels": eyes,
        "crop_xyxy_pixels": crop, "detections": detections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="A single static image")
    parser.add_argument("--face-weights", type=Path, required=True, help="Local YuNet ONNX file")
    parser.add_argument("--ppe-weights", type=Path, required=True, help="Local 640px PPE ONNX file")
    args = parser.parse_args()
    try:
        for path in (args.face_weights, args.ppe_weights):
            if path.suffix.lower() != ".onnx" or not path.is_file():
                raise ValueError(f"Expected an existing local ONNX file: {path}")
        content = args.source.read_bytes()
        image = decode_image(content)
        local_caches()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    try:
        import cv2
        import numpy as np
    except ImportError as error:
        parser.error(str(error))

    try:
        face_bytes = args.face_weights.read_bytes()
        face_detector = cv2.FaceDetectorYN.create(
            "onnx", np.frombuffer(face_bytes, np.uint8), (), (INPUT_SIZE, INPUT_SIZE), FACE_CONFIDENCE,
        )
        with redirect_stdout(sys.stderr):
            from ultralytics import YOLO

            ppe_detector = YOLO(str(args.ppe_weights), task="detect")
            decision = predict(image, face_detector, ppe_detector)
        print(canonical({
            **decision,
            "source_sha256": hashlib.sha256(content).hexdigest(),
            "face_weights_sha256": hashlib.sha256(face_bytes).hexdigest(),
            "ppe_weights_sha256": sha256(args.ppe_weights),
        }))
    except (cv2.error, ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
