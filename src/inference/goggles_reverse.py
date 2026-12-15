"""Ordinary-eyewear veto. Never promotes to a wearing verdict."""
import math

from src.common import local_caches, sha256
from src.inference.goggles_geometry import PATCH_SIZE, expanded_crop, square_pad_resize
from src.inference.yolo_labels import NOT_WEARING, class_names

REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"


def load_reverse(owner):
    if owner.reverse_model is None:
        from ultralytics import YOLO

        weight = owner.reverse_weights
        if sha256(weight) != REVERSE_SHA:
            raise RuntimeError("Unexpected reverse eyewear weights")
        local_caches()
        model = YOLO(str(weight), task="classify")
        indices = [i for i, name in class_names(model.names).items() if name == "other_eyewear"]
        if len(indices) != 1:
            raise RuntimeError("Reverse eyewear model has unexpected labels")
        index = indices[0]
        owner.reverse_model = model, index
    return owner.reverse_model


def has_reverse_evidence(scores):
    return len(scores) == 2 and all(math.isfinite(s) and 0.70 <= s <= 1 for s in scores)


def apply_reverse(owner, result, capture):
    frame, box, primary = capture
    extended, _ = expanded_crop(frame, box, 0.28, 0.10)
    model, index = load_reverse(owner)
    patches = [primary, square_pad_resize(extended)]
    outputs = model.predict(patches, imgsz=PATCH_SIZE, device="cpu", verbose=False)
    scores = [float(out.probs.data[index]) for out in outputs]
    if has_reverse_evidence(scores):
        return {"label": NOT_WEARING, "reason": "ordinary_eyewear_veto"}
    return result
