"""Deterministic face validity, quality and eye-visibility gates for static-image inference.

The gates run before the goggles classifier and only use image statistics derived from the
located face box. They never change the released weights or classifier probabilities; their
goal is to refuse faces that are not photograph-like humans, are too small, are motion
blurred, or have an unreliable/profile/occluded eye region. All thresholds were selected on
the M2 dev split and the course300/course1000 validation development sets only.

The retry-size, grayscale-profile and dark-eye rules deliberately require combined cues so
normal real faces, grayscale portraits and small retried faces keep their coverage.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    import cv2

    from src.inference.goggles_types import FaceBox, Frame

NON_REAL_PERSON = "non_real_person"
FACE_TOO_SMALL = "face_too_small"
LOW_QUALITY = "low_quality"
EYE_OCCLUDED = "eye_occluded"

FACE_MIN_SIDE = 32
RETRY_MIN_FACE_SIDE = 120


class FaceFeatures(TypedDict):
    box_w: float
    box_h: float
    box_min: float
    box_w_ratio: float
    box_h_ratio: float
    box_area_ratio: float
    box_aspect: float
    box_center_x: float
    box_center_y: float
    val_mean: float
    val_std: float
    sat_mean: float
    colorfulness: float
    ctx_sat: float
    skin_ratio: float
    gray_frac: float
    hist_entropy: float
    edge_density: float
    weak_grad_ratio: float
    strong_grad_ratio: float
    sym_corr: float
    lr_bright_ratio: float
    eye_dark_diff: float


def _clip_box(frame: Frame, box: FaceBox) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    height, width = frame.shape[:2]
    return max(0, int(left)), max(0, int(top)), min(width, int(right)), min(height, int(bottom))


def _entropy(gray: object) -> float:
    import cv2
    import numpy as np

    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    probabilities = hist[hist > 0] / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def extract_face_features(frame: Frame, box: FaceBox) -> FaceFeatures:
    """Compute cheap deterministic statistics around the located face box."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    left, top, right, bottom = (int(value) for value in box)
    box_w = max(1.0, float(right - left))
    box_h = max(1.0, float(bottom - top))
    clipped_left, clipped_top, clipped_right, clipped_bottom = _clip_box(frame, box)
    crop = frame[clipped_top:clipped_bottom, clipped_left:clipped_right]
    if crop.size == 0:
        raise ValueError("Face box does not intersect the image")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    skin = (
        (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 180)
        & (ycrcb[:, :, 2] >= 75)
        & (ycrcb[:, :, 2] <= 130)
        & (value > 0.15)
    )
    blue, green, red = [channel.astype(np.float32) for channel in cv2.split(crop)]
    red_green = red - green
    yellow_blue = 0.5 * (red + green) - blue
    colorfulness = float(
        math.sqrt(float(red_green.std()) ** 2 + float(yellow_blue.std()) ** 2)
        + 0.3 * math.sqrt(float(red_green.mean()) ** 2 + float(yellow_blue.mean()) ** 2)
    )
    edges = cv2.Canny(gray, 60, 140)

    # Expanded context (0.4 box expansion) captures illustration/artwork backgrounds.
    dx = round(0.4 * box_w)
    dy = round(0.4 * box_h)
    ctx_left = max(0, left - dx)
    ctx_top = max(0, top - dy)
    ctx = frame[ctx_top:min(height, bottom + dy), ctx_left:min(width, right + dx)]
    if ctx.size:
        ctx_hsv = cv2.cvtColor(ctx, cv2.COLOR_BGR2HSV)
        ctx_sat = float(ctx_hsv[:, :, 1].mean() / 255.0)
    else:
        ctx_sat = 0.0

    # Standardized 224 px gradient statistics for motion-blur / low-quality detection.
    g224 = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g224, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g224, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    weak_grad_ratio = float((magnitude < 10).mean())
    strong_grad_ratio = float((magnitude > 100).mean())

    # Standardized 160 px facial symmetry and eye-region visibility features.
    size = 160
    g160 = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    flipped = cv2.flip(g160, 1)
    yy, xx = np.ogrid[:size, :size]
    ellipse = ((xx - size / 2) / (size * 0.44)) ** 2 + ((yy - size / 2) / (size * 0.48)) ** 2 <= 1
    first = g160[ellipse].astype(np.float32)
    second = flipped[ellipse].astype(np.float32)
    if first.std() > 1e-3 and second.std() > 1e-3:
        sym_corr = float(np.corrcoef(first, second)[0, 1])
    else:
        sym_corr = 1.0
    half = size // 2
    left_value = float(g160[:, :half].mean())
    right_value = float(g160[:, half:].mean())
    lr_bright_ratio = float(
        min(left_value, right_value) / max(1.0, max(left_value, right_value))
    )
    crop_h, crop_w = gray.shape[:2]

    def eye_darkness(x0: float, x1: float) -> float:
        sub = hsv[int(crop_h * 0.28):int(crop_h * 0.55), int(crop_w * x0):int(crop_w * x1)]
        if sub.size == 0:
            return 0.0
        values = sub[:, :, 2].astype(np.float32) / 255.0
        return float((values < 0.35).mean())

    eye_dark_diff = abs(eye_darkness(0.12, 0.45) - eye_darkness(0.55, 0.88))

    return {
        "box_w": round(box_w, 1),
        "box_h": round(box_h, 1),
        "box_min": round(min(box_w, box_h), 1),
        "box_w_ratio": round(box_w / max(1, width), 4),
        "box_h_ratio": round(box_h / max(1, height), 4),
        "box_area_ratio": round((box_w * box_h) / max(1, width * height), 5),
        "box_aspect": round(box_w / box_h, 3),
        "box_center_x": round((left + right) / 2 / max(1, width), 3),
        "box_center_y": round((top + bottom) / 2 / max(1, height), 3),
        "val_mean": round(float(value.mean()), 3),
        "val_std": round(float(value.std()), 3),
        "sat_mean": round(float(saturation.mean()), 3),
        "colorfulness": round(colorfulness, 2),
        "ctx_sat": round(ctx_sat, 3),
        "skin_ratio": round(float(skin.mean()), 3),
        "gray_frac": round(float((saturation < 0.08).mean()), 3),
        "hist_entropy": round(_entropy(gray), 3),
        "edge_density": round(float((edges > 0).mean()), 4),
        "weak_grad_ratio": round(weak_grad_ratio, 3),
        "strong_grad_ratio": round(strong_grad_ratio, 3),
        "sym_corr": round(sym_corr, 3),
        "lr_bright_ratio": round(lr_bright_ratio, 3),
        "eye_dark_diff": round(eye_dark_diff, 3),
    }


def assess_features(features: FaceFeatures, *, retried: bool = False) -> str | None:
    """Return the first applicable rejection reason, or None for a valid face.

    The order is intentional and makes reasons mutually exclusive:
    face_too_small -> non_real_person -> low_quality -> eye_occluded.
    """
    if features["box_min"] < FACE_MIN_SIDE or (retried and features["box_min"] < RETRY_MIN_FACE_SIDE):
        return FACE_TOO_SMALL

    # Non-photographic / non-human face cues (illustrations, statues, dolls, objects).
    if features["val_mean"] > 0.90:
        return NON_REAL_PERSON
    if (
        0.15 <= features["skin_ratio"] < 0.45
        and features["sat_mean"] > 0.55
        and features["colorfulness"] > 70
    ):
        return NON_REAL_PERSON
    if features["ctx_sat"] > 0.68:
        return NON_REAL_PERSON
    if features["box_center_y"] < 0.18 and features["gray_frac"] > 0.8:
        return NON_REAL_PERSON
    if (
        features["box_center_y"] < 0.18
        and 0.05 <= features["skin_ratio"] < 0.25
        and features["sat_mean"] < 0.25
    ):
        return NON_REAL_PERSON
    if (
        features["box_center_y"] < 0.18
        and features["box_aspect"] > 0.92
        and features["skin_ratio"] > 0.5
    ):
        return NON_REAL_PERSON
    if (
        features["edge_density"] > 0.27
        and features["skin_ratio"] > 0.5
        and features["sat_mean"] < 0.4
        and features["box_aspect"] > 0.9
    ):
        return NON_REAL_PERSON
    if (
        features["eye_dark_diff"] > 0.55
        and features["gray_frac"] > 0.8
        and features["sym_corr"] < 0.2
        and features["lr_bright_ratio"] > 0.75
    ):
        return NON_REAL_PERSON
    if (
        features["box_center_y"] < 0.3
        and features["val_mean"] < 0.25
        and features["hist_entropy"] < 4.6
        and features["sat_mean"] < 0.45
    ):
        return NON_REAL_PERSON
    if (
        retried
        and features["box_min"] < 300
        and features["box_aspect"] > 1.05
    ):
        return NON_REAL_PERSON

    if features["weak_grad_ratio"] > 0.40 and features["strong_grad_ratio"] > 0.20:
        return LOW_QUALITY

    grayscale_profile = (
        features["gray_frac"] > 0.8
        and features["sym_corr"] < -0.15
        and features["lr_bright_ratio"] < 0.70
        and features["edge_density"] > 0.05
    )
    dark_eye_profile = (
        features["box_min"] >= 160
        and features["eye_dark_diff"] > 0.35
        and features["lr_bright_ratio"] < 0.55
        and (
            features["gray_frac"] > 0.8
            or features["skin_ratio"] < 0.35
            or features["sat_mean"] > 0.55
        )
    )
    if grayscale_profile or dark_eye_profile:
        return EYE_OCCLUDED
    return None


def assess_face(frame: Frame, box: FaceBox, *, retried: bool = False) -> str | None:
    import cv2

    try:
        features = extract_face_features(frame, box)
    except (ValueError, cv2.error):
        return FACE_TOO_SMALL
    return assess_features(features, retried=retried)
