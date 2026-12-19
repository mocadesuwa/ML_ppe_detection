"""Face detection geometry and shared eye-region preprocessing."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import cv2

    from src.inference.goggles_types import FaceBox, FaceTensor, Frame

FACE_SIZE = 640
FACE_CONFIDENCE = 0.45
FACE_NMS_IOU = 0.45
MIN_FACE_SIDE = 24
PATCH_SIZE = 224


def _prepare_face_input(
    frame: Frame, *, training: bool = False
) -> tuple[FaceTensor, float, int, int]:
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    scale = FACE_SIZE / max(height, width)
    # Inference accepts extreme aspect ratios. Training retains OpenCV's zero-size error.
    minimum = 0 if training else 1
    scaled_width = max(minimum, round(width * scale))
    scaled_height = max(minimum, round(height * scale))
    offset_x = (FACE_SIZE - scaled_width) // 2
    offset_y = (FACE_SIZE - scaled_height) // 2
    canvas = np.full((FACE_SIZE, FACE_SIZE, 3), 114, np.uint8)
    canvas[offset_y:offset_y + scaled_height, offset_x:offset_x + scaled_width] = (
        cv2.resize(frame, (scaled_width, scaled_height))
    )
    blob = cast("FaceTensor", cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
    return blob, scale, offset_x, offset_y


def locate_faces(frame: Frame, network: cv2.dnn.Net) -> list[FaceBox]:
    return detect_faces(frame, network)[0]


def detect_faces(
    frame: Frame, network: cv2.dnn.Net
) -> tuple[list[FaceBox], FaceTensor]:
    """Return source-pixel boxes and raw scores from the same forward pass."""
    detections, prediction = scored_faces(frame, network)
    boxes = [box for box, _ in detections if box[0] < box[2] and box[1] < box[3]]
    return boxes, prediction


def scored_faces(
    frame: Frame, network: cv2.dnn.Net, *, training: bool = False
) -> tuple[list[tuple[FaceBox, float]], FaceTensor]:
    """Keep scores aligned with NMS boxes, including boxes collapsed by rounding."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    blob, scale, offset_x, offset_y = _prepare_face_input(frame, training=training)
    network.setInput(blob)
    prediction = cast("FaceTensor", network.forward())
    if prediction.shape != (1, 5, 8400):
        if training:
            raise ValueError(f"Unexpected face model output: {prediction.shape}")
        raise RuntimeError(f"Unexpected YOLO face output shape: {prediction.shape}")

    rectangles: list[list[float]] = []
    scores: list[float] = []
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
        return [], prediction
    keep = cv2.dnn.NMSBoxes(rectangles, scores, FACE_CONFIDENCE, FACE_NMS_IOU)
    detections: list[tuple[FaceBox, float]] = []
    for index in np.asarray(keep).ravel():
        left, top, box_width, box_height = rectangles[index]
        box = tuple(round(value) for value in (left, top, left + box_width, top + box_height))
        detections.append((box, scores[index]))
    return detections, prediction


def expanded_crop(
    frame: Frame, box: FaceBox, horizontal: float, vertical: float
) -> tuple[Frame, tuple[int, int]]:
    """Return a clipped face crop and its origin in the source frame."""
    left, upper, right, lower = box
    dx = round(horizontal * (right - left))
    dy = round(vertical * (lower - upper))
    x = max(0, left - dx)
    y = max(0, upper - dy)
    return frame[y:lower + dy, x:right + dx], (x, y)


def eye_region_bounds(frame: Frame, box: FaceBox) -> tuple[int, int, int, int]:
    """Return the clipped eye-region crop bounds in source-frame pixels."""
    left, top, right, bottom = box
    width = right - left
    height = bottom - top
    margin = round(0.13 * width)
    left = max(0, left - margin)
    right = min(frame.shape[1], right + margin)
    # The evaluated classifier also needs forehead context for raised goggles.
    top -= round(0.38 * height)
    bottom = min(frame.shape[0], top + round(1.16 * height))
    return left, max(0, top), right, bottom


def eye_region_patch(frame: Frame, box: FaceBox) -> Frame:
    """Crop the face with forehead context before padding and resizing."""
    left, top, right, bottom = eye_region_bounds(frame, box)
    return frame[top:bottom, left:right]


def square_pad_resize(patch: Frame) -> Frame:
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


def crop_eye_region(frame: Frame, box: FaceBox) -> Frame:
    return square_pad_resize(eye_region_patch(frame, box))
