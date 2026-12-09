"""Two-stage inference with the locally evaluated YOLO face and goggles weights."""
from __future__ import annotations

import hashlib
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from src.common import local_caches, project_path, select_device, sha256
from src.inference.image_io import decode_image
from src.inference.yolo_labels import class_names

FACE_WEIGHTS = "weights/yolov8n-face.onnx"
CLASSIFIER_WEIGHTS = "weights/goggles-yolo11n-cls-reverse-v1.pt"
REVERSE_WEIGHTS = "weights/goggles-reverse-type.pt"
FACE_SHA = "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046"
CLASSIFIER_SHA = "2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645"
FACE_SIZE = 640
FACE_CONFIDENCE = 0.45
FACE_NMS_IOU = 0.45
MIN_FACE_SIDE = 24
CLASSIFIER_CONFIDENCE = 0.70
PATCH_SIZE = 224
LABELS = {"wearing": "wearing_goggles", "not_wearing": "not_wearing_goggles"}
UNKNOWN = "unable_to_determine"


def _prepare_face_input(frame):
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    scale = FACE_SIZE / max(height, width)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    offset_x = (FACE_SIZE - scaled_width) // 2
    offset_y = (FACE_SIZE - scaled_height) // 2
    canvas = np.full((FACE_SIZE, FACE_SIZE, 3), 114, np.uint8)
    canvas[offset_y:offset_y + scaled_height, offset_x:offset_x + scaled_width] = (
        cv2.resize(frame, (scaled_width, scaled_height))
    )
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
    return blob, scale, offset_x, offset_y


def locate_faces(frame, network):
    """Detect face boxes and map them from letterboxed input to source pixels."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    blob, scale, offset_x, offset_y = _prepare_face_input(frame)
    network.setInput(blob)
    prediction = network.forward()
    if prediction.shape != (1, 5, 8400):
        raise RuntimeError(f"Unexpected YOLO face output shape: {prediction.shape}")

    rectangles = []
    scores = []
    candidates = prediction[0].T[prediction[0, 4] >= FACE_CONFIDENCE]
    for center_x, center_y, box_width, box_height, score in candidates:
        if min(box_width, box_height) < MIN_FACE_SIDE:
            continue
        left = max(0, (center_x - box_width / 2 - offset_x) / scale)
        top = max(0, (center_y - box_height / 2 - offset_y) / scale)
        right = min(width, (center_x + box_width / 2 - offset_x) / scale)
        bottom = min(height, (center_y + box_height / 2 - offset_y) / scale)
        if right > left and bottom > top:
            rectangles.append([float(left), float(top), float(right - left), float(bottom - top)])
            scores.append(float(score))

    if not rectangles:
        return []
    keep = cv2.dnn.NMSBoxes(rectangles, scores, FACE_CONFIDENCE, FACE_NMS_IOU)
    boxes = []
    for index in np.asarray(keep).ravel():
        left, top, box_width, box_height = rectangles[index]
        box = tuple(round(value) for value in (left, top, left + box_width, top + box_height))
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append(box)
    return boxes


def eye_region_patch(frame, box):
    """Crop the face with forehead context before padding and resizing."""
    left, top, right, bottom = box
    width = right - left
    height = bottom - top
    margin = round(0.13 * width)
    left = max(0, left - margin)
    right = min(frame.shape[1], right + margin)
    # The evaluated classifier also needs forehead context for raised goggles.
    top -= round(0.38 * height)
    bottom = min(frame.shape[0], top + round(1.16 * height))
    return frame[max(0, top):bottom, left:right]


def square_pad_resize(patch):
    """Center a crop on a gray square and resize it for the classifier."""
    import cv2

    patch_height, patch_width = patch.shape[:2]
    side = max(patch_width, patch_height)
    pad_top = (side - patch_height) // 2
    pad_left = (side - patch_width) // 2
    square = cv2.copyMakeBorder(
        patch, pad_top, side - patch_height - pad_top,
        pad_left, side - patch_width - pad_left, cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    interpolation = cv2.INTER_AREA if side > PATCH_SIZE else cv2.INTER_LINEAR
    return cv2.resize(square, (PATCH_SIZE, PATCH_SIZE), interpolation=interpolation)


def crop_eye_region(frame, box):
    return square_pad_resize(eye_region_patch(frame, box))


class GogglesYoloClassifier:
    def __init__(self, face_weights: Path, classifier_weights: Path, requested_device: str,
                 *, reverse_weights: Path | None = None):
        for path in (face_weights, classifier_weights):
            if not path.is_file():
                raise ValueError(f"Expected an existing local YOLO weight file: {path}")
        self.face_weights = face_weights.resolve()
        self.classifier_weights = classifier_weights.resolve()
        self.face_digest = sha256(self.face_weights)
        self.classifier_digest = sha256(self.classifier_weights)
        self.requested_device = requested_device
        self.reverse_weights = reverse_weights
        self.reverse_model = None
        self.face = None
        self.classifier = None
        self.device = "cpu"

    def _load_classifier(self):
        if self.classifier is not None:
            return
        local_caches()
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(2)
        selected = select_device(self.requested_device)
        self.device = "cpu" if selected == "cpu" else f"cuda:{selected}"
        if sha256(self.classifier_weights) != self.classifier_digest:
            raise RuntimeError("YOLO classifier weights changed before loading")
        classifier = YOLO(str(self.classifier_weights), task="classify")
        if set(class_names(classifier.names).values()) != set(LABELS):
            raise RuntimeError("YOLO classifier has unexpected goggles classes")
        self.classifier = classifier

    def classify(self, patch):
        self._load_classifier()
        result = self.classifier.predict(patch, device=self.device, verbose=False)[0]
        names = class_names(result.names)
        probabilities = {LABELS[name]: float(result.probs.data[index]) for index, name in names.items()}
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values()):
            raise RuntimeError("YOLO classifier returned invalid scores")
        label = LABELS[names[result.probs.top1]]
        if probabilities[label] < CLASSIFIER_CONFIDENCE:
            return {"label": UNKNOWN, "reason": "yolo_low_confidence", "probabilities": probabilities}
        return {"label": label, "reason": "yolo_classified", "probabilities": probabilities}

    def _load_face(self):
        if self.face is not None:
            return
        import cv2
        import numpy as np

        cv2.setNumThreads(2)
        weights = self.face_weights.read_bytes()
        if hashlib.sha256(weights).hexdigest() != self.face_digest:
            raise RuntimeError("YOLO face weights changed before loading")
        self.face = cv2.dnn.readNetFromONNX(np.frombuffer(weights, np.uint8))

    def _predict_frame(self, frame, *, on_crop=None):
        if self.reverse_weights is not None:
            from src.inference.goggles_reverse import apply_reverse
            from src.inference.goggles_rotation import retry_frame

            primary = []

            def capture(image, box, patch):
                if not primary:
                    primary.append((image, box, patch))
                    if on_crop is not None:
                        on_crop(image, box, patch)

            result, device = retry_frame(frame, self.face, self.classify, lambda: self.device,
                                         on_crop=capture)
            if primary and result["label"] in (LABELS["wearing"], UNKNOWN):
                result = apply_reverse(self, result, primary[0])
            return result, device

        if os.environ.get("GOGGLES_ROTATION_ALIGNMENT") == "1":
            from src.inference.goggles_rotation import retry_frame

            return retry_frame(frame, self.face, self.classify, lambda: self.device, on_crop=on_crop)
        faces = locate_faces(frame, self.face)
        if len(faces) != 1:
            reason = "multiple_faces" if faces else "no_reliable_face"
            return {"label": UNKNOWN, "reason": reason}, "cpu"
        patch = crop_eye_region(frame, faces[0])
        if on_crop is not None:
            on_crop(frame, faces[0], patch)
        return self.classify(patch), self.device

    def predict(self, content: bytes, *, include_face_box: bool = False) -> dict:
        image = decode_image(content)
        started = perf_counter()
        face_boxes = []

        def capture(frame, box, patch):
            height, width = frame.shape[:2]
            sx, sy = image.width / width, image.height / height
            left, top, right, bottom = box
            face_boxes.append((round(left * sx), round(top * sy), round(right * sx), round(bottom * sy)))
        with redirect_stdout(sys.stderr):
            import cv2
            import numpy as np

            try:
                self._load_face()
                frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                decision, device = self._predict_frame(frame, on_crop=capture if include_face_box else None)
            except cv2.error as error:
                raise RuntimeError(f"YOLO inference failed: {error}") from error

        return {
            **decision,
            **({"face_box": face_boxes[0] if face_boxes else None} if include_face_box else {}),
            "image_size": {"width": image.width, "height": image.height},
            "source_sha256": hashlib.sha256(content).hexdigest(),
            "face_weights_sha256": self.face_digest,
            "weights_sha256": self.classifier_digest,
            "elapsed_ms": round((perf_counter() - started) * 1000, 1),
            "device": device,
        }


def create_inference_pipeline(requested_device: str, *, classifier_weights: Path | None = None,
                              face_weights: Path | None = None) -> GogglesYoloClassifier:
    """Load the shared release path; explicit candidate weights still use the veto."""
    from src.inference.goggles_reverse import REVERSE_SHA

    reverse = project_path(REVERSE_WEIGHTS)
    if not reverse.is_file() or sha256(reverse) != REVERSE_SHA:
        raise ValueError(f"Missing or invalid reverse eyewear weights: {reverse}")
    model = GogglesYoloClassifier(
        face_weights or project_path(FACE_WEIGHTS),
        classifier_weights or project_path(CLASSIFIER_WEIGHTS),
        requested_device,
        reverse_weights=reverse,
    )
    if face_weights is None and model.face_digest != FACE_SHA:
        raise ValueError("Default face weights do not match the release")
    if classifier_weights is None and model.classifier_digest != CLASSIFIER_SHA:
        raise ValueError("Default classifier weights do not match the release")
    return model
