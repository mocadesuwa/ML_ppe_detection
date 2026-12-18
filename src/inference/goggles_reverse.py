"""Ordinary-eyewear veto. Never promotes to a wearing verdict."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from src.common import local_caches, sha256
from src.inference.goggles_geometry import PATCH_SIZE, expanded_crop, square_pad_resize
from src.inference.yolo_labels import NOT_WEARING, WEARING, class_names

if TYPE_CHECKING:
    from ultralytics import YOLO

    from src.inference.goggles_types import Capture, ClassifierOutput, Decision
    from src.inference.goggles_yolo import GogglesYoloClassifier

REVERSE_SHA = "18df0912d5d5037dec57cbb7f0d3f299c2b4741dc6f268f36928be3064e52626"


def load_reverse(owner: GogglesYoloClassifier) -> tuple[YOLO, int]:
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


def has_reverse_evidence(scores: Sequence[float]) -> bool:
    return len(scores) == 2 and all(math.isfinite(s) and 0.70 <= s <= 1 for s in scores)


def apply_reverse(
    owner: GogglesYoloClassifier, result: Decision, capture: Capture
) -> Decision:
    frame, box, primary = capture
    extended, _ = expanded_crop(frame, box, 0.28, 0.10)
    model, index = load_reverse(owner)
    patches = [primary, square_pad_resize(extended)]
    outputs = model.predict(patches, imgsz=PATCH_SIZE, device="cpu", verbose=False)
    results = cast("list[ClassifierOutput]", outputs)
    scores = [float(out.probs.data[index]) for out in results]
    if not has_reverse_evidence(scores):
        return result
    probabilities = result.get("probabilities")
    # A very strong protective-goggles verdict is not overridden by the auxiliary
    # ordinary-eyewear model; it protects hard true-wearing samples.
    if (
        result["label"] == WEARING
        and probabilities is not None
        and probabilities.get(WEARING, 0.0) >= 0.995
    ):
        return result
    return {"label": NOT_WEARING, "reason": "ordinary_eyewear_veto"}
