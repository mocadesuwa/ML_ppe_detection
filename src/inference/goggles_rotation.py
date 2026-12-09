"""Bounded face retries for the production two-stage goggles pipeline."""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.inference.goggles_geometry import crop_eye_region, locate_faces, square_pad_resize as square
from src.inference.yolo_labels import CLASSIFIER_CONFIDENCE, NOT_WEARING, UNKNOWN, WEARING


class FaceOutputTap:
    """Keep the raw proposals from the latest pass only."""

    def __init__(self, network):
        self.network = network
        self.raw = None

    def setInput(self, blob):
        self.network.setInput(blob)

    def forward(self):
        self.raw = self.network.forward()
        return self.raw


def iou(first, second):
    overlap_width = min(first[2], second[2]) - max(first[0], second[0])
    overlap_height = min(first[3], second[3]) - max(first[1], second[1])
    intersection = max(0, overlap_width) * max(0, overlap_height)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def proposals(frame, raw):
    h, w = frame.shape[:2]
    s = 640 / max(h, w)
    ox = (640 - round(w * s)) // 2
    oy = (640 - round(h * s)) // 2
    out = []
    for x, y, bw, bh, score in sorted(raw[0].T, key=lambda z: float(z[4]), reverse=True):
        if score < 0.1:
            break
        if min(bw, bh) < 24:
            continue
        b = (max(0, round((x - bw / 2 - ox) / s)), max(0, round((y - bh / 2 - oy) / s)), min(w, round((x + bw / 2 - ox) / s)), min(h, round((y + bh / 2 - oy) / s)))
        if b[2] - b[0] < 12 or b[3] - b[1] < 12 or any((iou(b, k[0]) > 0.35 for k in out)):
            continue
        out.append((b, float(score)))
        if len(out) == 3:
            break
    return out


def enhancement(roi, b):
    x, y, r, z = b
    w = r - x
    h = z - y
    RH, RW = roi.shape[:2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0]
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    yy, xx = np.ogrid[:RH, :RW]
    nx = (xx - x) / max(w, 1)
    ny = (yy - y) / max(h, 1)
    eye = np.exp(-0.5 * ((nx - 0.5) ** 2 / 0.32 ** 2 + (ny - 0.38) ** 2 / 0.105 ** 2))
    bridge = np.exp(-0.5 * ((nx - 0.5) ** 2 / 0.13 ** 2 + (ny - 0.53) ** 2 / 0.105 ** 2))
    alpha = 0.85 * np.maximum(eye, bridge)
    enhanced = cv2.cvtColor(np.dstack((cl, lab[:, :, 1], lab[:, :, 2])), cv2.COLOR_LAB2BGR)
    return np.uint8(np.clip(roi.astype(np.float32) + (enhanced.astype(np.float32) - roi) * alpha[:, :, None], 0, 255))


def focus(roi, b):
    x, y, r, z = b
    w = r - x
    h = z - y
    H, W = roi.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    nx = (xx - x) / w
    ny = (yy - y) / h
    # Keep eye and nose-bridge details without masking broader facial cues.
    keep = np.maximum(np.exp(-0.5 * ((nx - 0.5) ** 2 / 0.47 ** 2 + (ny - 0.38) ** 2 / 0.13 ** 2)), np.exp(-0.5 * ((nx - 0.5) ** 2 / 0.17 ** 2 + (ny - 0.54) ** 2 / 0.15 ** 2)))
    strong = enhancement(roi, b).astype(np.float32)
    blurred = cv2.GaussianBlur(roi, (0, 0), max(1, min(w, h) * 0.012)).astype(np.float32)
    weight = (0.55 * (1 - keep))[:, :, None]
    return np.uint8(np.clip(strong * (1 - weight) + blurred * weight, 0, 255))


def soft_focus_trials(frame, candidates, tap):
    """Run one soft-focus retry per proposal and translate boxes to the frame."""
    rows = []
    height, width = frame.shape[:2]
    for box, _score in candidates:
        left, top, right, bottom = box
        pad_x = round(0.50 * (right - left))
        pad_y = round(0.50 * (bottom - top))
        x = max(0, left - pad_x)
        y = max(0, top - pad_y)
        roi = frame[y:min(height, bottom + pad_y), x:min(width, right + pad_x)]
        local = (left - x, top - y, right - x, bottom - y)
        faces = locate_faces(focus(roi, local), tap)
        mapped = [(l + x, t + y, r + x, b + y) for l, t, r, b in faces]
        rows.append({"proposal": box, "soft_focus": mapped})
    return rows


def choose(rows, mode):
    if any((len(r[mode]) > 1 for r in rows)):
        return None
    vals = [r[mode][0] for r in rows if len(r[mode]) == 1 and iou(r[mode][0], r['proposal']) >= 0.25]
    if not vals or any((iou(vals[0], x) < 0.45 for x in vals[1:])):
        return None
    return vals[0]


def consensus(options, h, w):
    if any((len(x['faces']) > 1 for x in options)):
        return (None, 'multiple_rotated_faces')
    accepted = [x for x in options if x.get('mapped')]
    if len(accepted) == 2:
        p, q = accepted
        dist = math.dist(p['center'], q['center'])
        if dist > 0.1 * min(h, w) or iou(p['mapped'], q['mapped']) < 0.3:
            return (None, 'rotated_centers_disagree')
    if not accepted:
        return (None, 'still_no_face')
    return (max(accepted, key=lambda x: x['score']), 'rotated_face')


def rotation(src, tap):
    h, w = src.shape[:2]
    s = min(1, 1280 / max(w, h))
    im = cv2.resize(src, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else src
    H, W = im.shape[:2]
    sc = np.array([W / w, H / h])
    options = []
    oriented = {}
    for ang in (-40, 40):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1)
        ow = math.ceil(W * abs(M[0, 0]) + H * abs(M[0, 1]))
        oh = math.ceil(H * abs(M[0, 0]) + W * abs(M[0, 1]))
        M[0, 2] += (ow - W) / 2
        M[1, 2] += (oh - H) / 2
        frame = cv2.warpAffine(im, M, (ow, oh), borderValue=(114, 114, 114))
        faces = locate_faces(frame, tap)
        row = dict(angle=ang, faces=faces, score=float(tap.raw[0, 4].max()))
        if len(faces) == 1:
            x, y, r, z = faces[0]
            pts = cv2.transform(np.array([[[x, y], [r, y], [r, z], [x, z]]], np.float32), cv2.invertAffineTransform(M))[0] / sc
            c = pts.mean(axis=0)
            l, t = np.floor(pts.min(axis=0)).astype(int)
            rr, bb = np.ceil(pts.max(axis=0)).astype(int)
            box = (int(max(0, l)), int(max(0, t)), int(min(w, rr)), int(min(h, bb)))
            if 0 <= c[0] < w and 0 <= c[1] < h and (box[2] > box[0]) and (box[3] > box[1]):
                row.update(mapped=box, center=[float(v) for v in c])
                oriented[ang] = (frame, faces[0])
        options.append(row)
    picked, reason = consensus(options, h, w)
    return (picked, reason, options, oriented)


def soft_conflict(row):
    trials = row['trials']
    if any((len(x['soft_focus']) > 1 for x in trials)):
        return True
    b = [x['soft_focus'][0] for x in trials if len(x['soft_focus']) == 1 and iou(x['soft_focus'][0], x['proposal']) >= 0.25]
    return any((iou(b[0], x) < 0.45 for x in b[1:]))


def crop(frame, b, sides, top, bottom):
    x, y, r, z = b
    w = r - x
    h = z - y
    l = max(0, x - round(sides * w))
    R = min(frame.shape[1], r + round(sides * w))
    t = max(0, y - round(top * h))
    B = min(frame.shape[0], y + round(bottom * h))
    im = frame[t:B, l:R]
    assert im.size
    return (im, (l, t))


def agrees(a, b, distance):
    return iou(a['mapped'], b['mapped']) >= 0.5 and math.dist(a['center'], b['center']) <= distance


def corroborate(options, h, w):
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


def view(im, angle, tap):
    h, w = im.shape[:2]
    s = min(1, 1280 / max(w, h))
    scaled = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
    H, W = scaled.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1)
    ow = math.ceil(W * abs(M[0, 0]) + H * abs(M[0, 1]))
    oh = math.ceil(H * abs(M[0, 0]) + W * abs(M[0, 1]))
    M[:, 2] += ((ow - W) / 2, (oh - H) / 2)
    frame = cv2.warpAffine(scaled, M, (ow, oh), borderValue=(114, 114, 114))
    out = []
    for face in locate_faces(frame, tap):
        x, y, r, z = face
        v = cv2.transform(np.array([[[x, y], [r, y], [r, z], [x, z]]], np.float32), cv2.invertAffineTransform(M))[0]
        v /= np.array([W / w, H / h])
        l, t = np.floor(v.min(axis=0)).astype(int)
        r, b = np.ceil(v.max(axis=0)).astype(int)
        mapped = (max(0, int(l)), max(0, int(t)), min(w, int(r)), min(h, int(b)))
        if mapped[0] < mapped[2] and mapped[1] < mapped[3]:
            out.append(dict(angle=angle, mapped=mapped, center=v.mean(axis=0).tolist(), face=face))
    return (frame, out)


def retry_frame(frame, network, classify, device, *, on_crop=None):
    """Keep the original single-face path and retry only when no face was accepted."""
    tap = FaceOutputTap(network)
    faces = locate_faces(frame, tap)
    if len(faces) == 1:
        patch = crop_eye_region(frame, faces[0])
        if on_crop is not None:
            on_crop(frame, faces[0], patch)
        decision = classify(patch)
        return decision, device()
    if faces:
        return {"label": UNKNOWN, "reason": "multiple_faces"}, "cpu"

    # Prevent pathological intermediate arrays in the local contrast/blur retry.
    h, w = frame.shape[:2]
    if h*w > 4_000_000:
        scale = (4_000_000/(h*w))**0.5
        frame = cv2.resize(frame, (max(1, int(w*scale)), max(1, int(h*scale))),
                           interpolation=cv2.INTER_AREA)
        if locate_faces(frame, tap):
            # The original inference found no reliable face. This downsized
            # image is a retry view, not authority to ignore multiple people.
            return {"label": UNKNOWN, "reason": "no_reliable_face"}, "cpu"
    h, w = frame.shape[:2]
    rows = soft_focus_trials(frame, proposals(frame, tap.raw), tap)
    box = choose(rows, "soft_focus")
    picked = None
    oriented = {}
    if not box and not soft_conflict({"trials": rows}):
        picked, route, _options, oriented = rotation(frame, tap)
        if picked:
            box = picked["mapped"]
        elif route == "multiple_rotated_faces":
            views = [view(frame, angle, tap) for angle in (-60,-40,-20,20,40,60)]
            winner = corroborate([options for _, options in views], h, w)
            if winner:
                box = winner["mapped"]
    if not box:
        return {"label": UNKNOWN, "reason": "no_reliable_face"}, "cpu"

    patch = crop_eye_region(frame, box)
    if on_crop is not None:
        on_crop(frame, box, patch)
    decision = classify(patch)
    if decision["label"] == UNKNOWN and picked and len(oriented) == 2:
        scores = []
        for _, (aligned, aligned_box) in sorted(oriented.items()):
            narrow = square(crop(aligned, aligned_box, .13, 0, .60)[0])
            for patch in (crop_eye_region(aligned, aligned_box), narrow):
                scores.append(classify(patch)["probabilities"][WEARING])
        if min(scores) >= CLASSIFIER_CONFIDENCE:
            wear = min(scores)
            decision = {"label": WEARING, "reason": "yolo_classified",
                        "probabilities": {WEARING: wear, NOT_WEARING: 1-wear}}
    return decision, device()
