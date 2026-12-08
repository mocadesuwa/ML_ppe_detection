"""Check goggles and eye positions in a single static image, offline."""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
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
FACE_WEIGHTS = "weights/face_detection_yunet_2023mar.onnx"
PPE_WEIGHTS = "weights/safetyvision-v2-640.onnx"


def contains(box: Box, point: Point) -> bool:
    left, top, right, bottom = box
    x, y = point
    return left <= x <= right and top <= y <= bottom


def distance_to_box(box: Box, point: Point) -> float:
    """Return the shortest pixel distance, including zero inside the box."""
    left, top, right, bottom = box
    x, y = point
    dx = max(left - x, 0, x - right)
    dy = max(top - y, 0, y - bottom)
    return math.hypot(dx, dy)


def decide_position(
    eyes: tuple[Point, Point], goggles: list[Box], unprotected: list[Box],
    *, standalone: bool = True,
) -> tuple[str, str]:
    """Require eye-region evidence even when a detector reports a goggles box."""
    left_eye, right_eye = sorted(eyes)
    x1, y1 = left_eye
    x2, y2 = right_eye
    if x2 <= x1:
        return UNKNOWN, "unreliable_eye_positions"

    distances = [tuple(distance_to_box(box, eye) for eye in eyes) for box in goggles]
    covered = any(left == right == 0 for left, right in distances)
    bare = any(all(contains(box, eye) for eye in eyes) for box in unprotected)
    if covered:
        if bare:
            return UNKNOWN, "conflicting_eye_evidence"
        return WEARING, "goggles_box_contains_both_eyes"
    if any(left == 0 or right == 0 for left, right in distances):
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
    if standalone:
        reason = "goggles_box_outside_both_eyes" if goggles else "no_goggles_detected"
        return NOT_WEARING, reason
    return UNKNOWN, "insufficient_eye_evidence"


def locate_face(image, detector):
    import cv2
    import numpy as np
    from PIL import Image

    for side in (min(INPUT_SIZE, max(image.size)), INPUT_SIZE // 2):
        # A tightly cropped face can be too large in the first view, and a
        # low-resolution crop can be too small. Retry at one standardized scale.
        ratio = side / max(image.size)
        dimensions = tuple(max(1, round(length * ratio)) for length in image.size)
        scaled = image.resize(dimensions, Image.Resampling.BILINEAR)
        offset_x = (INPUT_SIZE - scaled.width) // 2
        offset_y = (INPUT_SIZE - scaled.height) // 2
        frame = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))
        frame.paste(scaled, (offset_x, offset_y))
        _, faces = detector.detect(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
        if faces is not None and len(faces):
            break
    else:
        return None, "no_reliable_face"
    if len(faces) != 1:
        return None, "multiple_faces"

    coordinates = faces[0, :10].tolist()
    if not all(math.isfinite(value) for value in coordinates):
        return None, "unreliable_eye_positions"
    x, y, width, height, x1, y1, x2, y2, nose_x, nose_y = coordinates
    x, x1, x2, nose_x = (value - offset_x for value in (x, x1, x2, nose_x))
    y, y1, y2, nose_y = (value - offset_y for value in (y, y1, y2, nose_y))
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


def predict(image, face_detector, ppe_detector, *, standalone: bool = True) -> dict:
    face, reason = locate_face(image, face_detector)
    if face is None:
        label = NOT_WEARING if standalone and reason == "no_reliable_face" else UNKNOWN
        return {"label": label, "reason": reason}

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
        detection = {"name": name, "xyxy_pixels": box, "score": score}
        if name == "Goggles":
            goggles.append(box)
            detection["eye_distances_pixels"] = [distance_to_box(box, eye) for eye in eyes]
        else:
            unprotected.append(box)
        detections.append(detection)

    label, reason = decide_position(eyes, goggles, unprotected, standalone=standalone)
    return {
        "label": label, "reason": reason, "eyes_xy_pixels": eyes,
        "crop_xyxy_pixels": crop, "detections": detections,
    }


class GogglesPositionClassifier:
    """Load the position models on demand and reuse them across requests."""

    def __init__(self, face_weights: Path, ppe_weights: Path):
        for path in (face_weights, ppe_weights):
            if path.suffix.lower() != ".onnx" or not path.is_file():
                raise ValueError(f"Expected an existing local ONNX file: {path}")
        self.face_weights = face_weights.resolve()
        self.ppe_weights = ppe_weights.resolve()
        self.face_digest = sha256(self.face_weights)
        self.ppe_digest = sha256(self.ppe_weights)
        self.detectors = None

    def load(self):
        local_caches()
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO

        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        face_detector = cv2.FaceDetectorYN.create(
            "onnx", np.frombuffer(self.face_weights.read_bytes(), np.uint8), (),
            (INPUT_SIZE, INPUT_SIZE), FACE_CONFIDENCE,
        )
        # OpenCV on Windows cannot open an absolute ONNX path with a CJK parent.
        cwd = Path.cwd()
        ppe_path = self.ppe_weights
        if ppe_path.is_relative_to(cwd):
            ppe_path = ppe_path.relative_to(cwd)
        return face_detector, YOLO(str(ppe_path), task="detect")

    def predict(self, content: bytes, *, standalone: bool = True) -> dict:
        image = decode_image(content)
        started = time.perf_counter()
        if sha256(self.face_weights) != self.face_digest or sha256(self.ppe_weights) != self.ppe_digest:
            raise RuntimeError("Position weights changed. Restart the service with the intended weights.")
        # Model diagnostics must stay out of the worker's framed stdout.
        with redirect_stdout(sys.stderr):
            import cv2

            try:
                if self.detectors is None:
                    self.detectors = self.load()
                decision = predict(image, *self.detectors, standalone=standalone)
            except cv2.error as error:
                raise RuntimeError(f"Position model inference failed: {error}") from error
        return {
            **decision,
            "image_size": {"width": image.width, "height": image.height},
            "source_sha256": hashlib.sha256(content).hexdigest(),
            "face_weights_sha256": self.face_digest,
            "ppe_weights_sha256": self.ppe_digest,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "device": "cpu",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="A single static image")
    parser.add_argument("--face-weights", type=Path, required=True, help="Local YuNet ONNX file")
    parser.add_argument("--ppe-weights", type=Path, required=True, help="Local 640px PPE ONNX file")
    args = parser.parse_args()
    try:
        classifier = GogglesPositionClassifier(args.face_weights, args.ppe_weights)
        print(canonical(classifier.predict(args.source.read_bytes())))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
