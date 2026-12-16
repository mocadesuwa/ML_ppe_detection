"""Shared image, detection and result types for goggles inference."""
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict

FaceBox = tuple[int, int, int, int]  # left, top, right, bottom in pixels

if TYPE_CHECKING:
    import numpy as np
    from cv2.typing import MatLike
    from numpy.typing import NDArray
    from ultralytics.engine.results import Probs

    Frame = MatLike
    FaceTensor = NDArray[np.float32]

    Capture = tuple[Frame, FaceBox, Frame]  # source image, face box, classifier crop

    class ClassifierOutput(Protocol):
        names: dict[int, str]
        probs: Probs


class Verdict(TypedDict):
    label: str
    reason: str


class Decision(Verdict):
    face_box: NotRequired[FaceBox | None]


class Classification(Decision):
    probabilities: dict[str, float]


class PredictionFields(Verdict):
    probabilities: NotRequired[dict[str, float]]
    image_size: dict[str, int]
    source_sha256: str
    face_weights_sha256: str
    weights_sha256: str
    elapsed_ms: float
    device: str


class Prediction(PredictionFields):
    face_box: NotRequired[FaceBox | None]


class PredictionWithBox(PredictionFields):
    face_box: FaceBox | None
