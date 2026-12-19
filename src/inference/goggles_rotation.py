"""Bounded face retries for the production two-stage goggles pipeline."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, TypedDict, cast

import cv2
import numpy as np

from src.inference.goggles_geometry import (
    FACE_SIZE,
    MIN_FACE_SIDE,
    crop_eye_region,
    detect_faces,
    expanded_crop,
    locate_faces,
    square_pad_resize as square,
)
from src.inference.goggles_types import FaceBox
from src.inference.goggles_validity import EYE_OCCLUDED, NON_REAL_PERSON, assess_face
from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING, WEARING_CONFIDENCE

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from src.inference.goggles_types import Capture, Classification, Decision, FaceTensor, Frame


class MappedFace(TypedDict):
    mapped: FaceBox
    center: list[float]


class ScoredFace(MappedFace):
    score: float


class AngledFace(MappedFace):
    angle: int


def iou(first: FaceBox, second: FaceBox) -> float:
    overlap_width = min(first[2], second[2]) - max(first[0], second[0])
    overlap_height = min(first[3], second[3]) - max(first[1], second[1])
    intersection = max(0, overlap_width) * max(0, overlap_height)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def proposals(frame: Frame, raw: FaceTensor) -> list[FaceBox]:
    h, w = frame.shape[:2]
    s = FACE_SIZE / max(h, w)
    ox = (FACE_SIZE - round(w * s)) // 2
    oy = (FACE_SIZE - round(h * s)) // 2
    out: list[FaceBox] = []
    for x, y, bw, bh, score in sorted(raw[0].T, key=lambda z: float(z[4]), reverse=True):
        if score < 0.1:
            break
        if min(bw, bh) < MIN_FACE_SIDE:
            continue
        b = (max(0, round((x - bw / 2 - ox) / s)), max(0, round((y - bh / 2 - oy) / s)), min(w, round((x + bw / 2 - ox) / s)), min(h, round((y + bh / 2 - oy) / s)))
        if b[2] - b[0] < 12 or b[3] - b[1] < 12 or any((iou(b, previous) > 0.35 for previous in out)):
            continue
        out.append(b)
        if len(out) == 3:
            break
    return out


def focus(roi: Frame, box: FaceBox) -> Frame:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    x = (xx - left) / width
    y = (yy - top) / height

    def mask(center_y: float, spread_x: float, spread_y: float) -> NDArray[np.float64]:
        return np.exp(-0.5 * ((x - 0.5) ** 2 / spread_x ** 2 + (y - center_y) ** 2 / spread_y ** 2))

    # Strengthen local contrast at the eyes and nose bridge.
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).astype(np.float32)
    alpha = 0.85 * np.maximum(mask(0.38, 0.32, 0.105), mask(0.53, 0.13, 0.105))
    strong = roi.astype(np.float32) + (enhanced - roi) * alpha[:, :, None]
    strong = np.uint8(np.clip(strong, 0, 255)).astype(np.float32)

    # Blur outside a wider region, retaining broader facial cues.
    keep = np.maximum(mask(0.38, 0.47, 0.13), mask(0.54, 0.17, 0.15))
    sigma = max(1, min(width, height) * 0.012)
    blurred = cv2.GaussianBlur(roi, (0, 0), sigma).astype(np.float32)
    weight = (0.55 * (1 - keep))[:, :, None]
    focused = np.uint8(np.clip(strong * (1 - weight) + blurred * weight, 0, 255))
    return cast("Frame", focused)


def soft_focus_result(
    frame: Frame, candidates: list[FaceBox], network: cv2.dnn.Net
) -> tuple[FaceBox | None, bool]:
    """A miss permits rotation, but conflicting detections forbid it."""
    chosen: FaceBox | None = None
    for box in candidates:
        left, top, right, bottom = box
        roi, (x, y) = expanded_crop(frame, box, 0.5, 0.5)
        local = (left - x, top - y, right - x, bottom - y)
        faces = locate_faces(focus(roi, local), network)
        if len(faces) > 1:
            return None, True
        if not faces:
            continue
        left, top, right, bottom = faces[0]
        mapped = (left + x, top + y, right + x, bottom + y)
        if iou(mapped, box) < 0.25:
            continue
        if chosen is None:
            chosen = mapped
        elif iou(chosen, mapped) < 0.45:
            return None, True
    return chosen, False


def _scaled_frame(frame: Frame) -> Frame:
    height, width = frame.shape[:2]
    scale = min(1, 1280 / max(width, height))
    if scale == 1:
        return frame
    size = (round(width * scale), round(height * scale))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _rotate(frame: Frame, angle: int) -> tuple[Frame, cv2.typing.MatLike]:
    height, width = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    out_width = math.ceil(width * cosine + height * sine)
    out_height = math.ceil(height * cosine + width * sine)
    matrix[:, 2] += ((out_width - width) / 2, (out_height - height) / 2)
    rotated = cv2.warpAffine(frame, matrix, (out_width, out_height), borderValue=(114, 114, 114))
    return rotated, cv2.invertAffineTransform(matrix)


def _map_face(
    face: FaceBox,
    inverse: cv2.typing.MatLike,
    scaled: Frame,
    original: Frame,
    *,
    single: bool,
) -> MappedFace | None:
    height, width = original.shape[:2]
    scale = np.array([scaled.shape[1] / width, scaled.shape[0] / height])
    left, top, right, bottom = face
    corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
    points = cv2.transform(np.array([corners], np.float32), inverse)[0]
    # Keep the evaluated precision before rounding pixel boundaries.
    if single:
        points = points / scale
    else:
        points /= scale
    center = points.mean(axis=0).tolist()
    if single and not (0 <= center[0] < width and 0 <= center[1] < height):
        return None
    left, top = np.floor(points.min(axis=0)).astype(int).tolist()
    right, bottom = np.ceil(points.max(axis=0)).astype(int).tolist()
    box = (max(0, left), max(0, top), min(width, right), min(height, bottom))
    if box[0] < box[2] and box[1] < box[3]:
        return {"mapped": box, "center": center}
    return None


def rotation(
    src: Frame, network: cv2.dnn.Net
) -> tuple[FaceBox | None, list[tuple[Frame, FaceBox]]]:
    scaled = _scaled_frame(src)
    candidates: list[ScoredFace] = []
    oriented: list[tuple[Frame, FaceBox]] = []
    for angle in (-40, 40):
        frame, inverse = _rotate(scaled, angle)
        faces, raw = detect_faces(frame, network)
        if len(faces) > 1:
            views = [view(src, scaled, a, network) for a in (-60, -40, -20, 20, 40, 60)]
            winner = corroborate(views, *src.shape[:2])
            return (winner["mapped"] if winner else None), []
        if faces:
            mapped = _map_face(faces[0], inverse, scaled, src, single=True)
            if mapped:
                candidates.append(ScoredFace(**mapped, score=float(raw[0, 4].max())))
                oriented.append((frame, faces[0]))

    if not candidates:
        return None, []
    if len(candidates) == 2:
        first, second = candidates
        distance = math.dist(first["center"], second["center"])
        if distance > 0.1 * min(src.shape[:2]) or iou(first["mapped"], second["mapped"]) < 0.3:
            return None, []
    best = max(candidates, key=lambda candidate: candidate["score"])
    return best["mapped"], oriented


def agrees(a: MappedFace, b: MappedFace, distance: float) -> bool:
    return iou(a['mapped'], b['mapped']) >= 0.5 and math.dist(a['center'], b['center']) <= distance


def corroborate(options: list[list[AngledFace]], h: int, w: int) -> AngledFace | None:
    distance = 0.15 * min(h, w)
    singles = [q for view in options if len(view) == 1 for q in view]
    supported = [q for q in singles if any((q is not t and agrees(q, t, distance) for t in singles))]
    if len(supported) < 2 or any((not agrees(a, b, distance) for a in supported for b in supported)):
        return None
    # Reject a second cluster even when it only appears in multi-face views.
    extra = [q for view in options for q in view if all((not agrees(q, t, distance) for t in supported))]
    if any((a['angle'] != b['angle'] and agrees(a, b, distance) for a in extra for b in extra)):
        return None
    return max(supported, key=lambda q: (sum((iou(q['mapped'], t['mapped']) for t in supported)), -abs(q['angle'])))


def view(im: Frame, scaled: Frame, angle: int, network: cv2.dnn.Net) -> list[AngledFace]:
    frame, inverse = _rotate(scaled, angle)
    candidates: list[AngledFace] = []
    for face in locate_faces(frame, network):
        mapped = _map_face(face, inverse, scaled, im, single=False)
        if mapped:
            candidates.append(AngledFace(angle=angle, **mapped))
    return candidates


def _narrow_patch(frame: Frame, box: FaceBox) -> Frame:
    left, top, right, bottom = box
    margin = round(0.13 * (right - left))
    end = top + round(0.60 * (bottom - top))
    return square(frame[top:end, max(0, left - margin):right + margin])


def retry_frame(
    frame: Frame, network: cv2.dnn.Net, classify: Callable[[Frame], Classification]
) -> tuple[Decision, Capture | None]:
    """Retry only if the original frame has no accepted face."""
    faces, raw = detect_faces(frame, network)
    if len(faces) > 1:
        return {"label": UNKNOWN, "reason": "multiple_faces"}, None

    oriented: list[tuple[Frame, FaceBox]] = []
    retried = False
    if faces:
        box = faces[0]
    else:
        # Limit intermediate arrays without accepting a face from the resized view.
        height, width = frame.shape[:2]
        if height * width > 4_000_000:
            scale = (4_000_000 / (height * width)) ** 0.5
            size = (max(1, int(width * scale)), max(1, int(height * scale)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            faces, raw = detect_faces(frame, network)
            if faces:
                return {"label": UNKNOWN, "reason": "no_reliable_face"}, None
        retried = True
        box, conflict = soft_focus_result(frame, proposals(frame, raw), network)
        if not box and not conflict:
            box, oriented = rotation(frame, network)
        if not box:
            return {"label": UNKNOWN, "reason": "no_reliable_face"}, None

    validity_reason = assess_face(frame, box, retried=retried)
    if validity_reason is not None:
        rejection: Decision = {"label": UNKNOWN, "reason": validity_reason}
        if validity_reason == NON_REAL_PERSON:
            return rejection, None
        capture = (frame, box, crop_eye_region(frame, box))
        if validity_reason == EYE_OCCLUDED:
            # An occluded-eye heuristic must not hide a clear protective-goggles
            # verdict; weaker or negative classifications keep the gate rejection.
            decision = classify(capture[2])
            if decision["label"] == WEARING:
                return decision, capture
        return rejection, capture

    patch = crop_eye_region(frame, box)
    decision: Classification = classify(patch)
    if decision["label"] == UNKNOWN and len(oriented) == 2:
        scores: list[float] = []
        for aligned, aligned_box in oriented:
            narrow = _narrow_patch(aligned, aligned_box)
            for trial in (crop_eye_region(aligned, aligned_box), narrow):
                scores.append(classify(trial)["probabilities"][WEARING])
        wear = min(scores)
        if wear >= WEARING_CONFIDENCE:
            decision = {
                "label": WEARING,
                "reason": "yolo_classified",
                "probabilities": {WEARING: wear, NOT_WEARING: 1 - wear},
            }
    return decision, (frame, box, patch)
