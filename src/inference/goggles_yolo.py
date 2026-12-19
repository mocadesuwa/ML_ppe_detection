"""Two-stage inference with the locally evaluated YOLO face and goggles weights."""
from __future__ import annotations

import base64
import hashlib
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, cast

from src.common import local_caches, select_device, sha256
from src.inference import weights_manifest
from src.inference.goggles_geometry import (
    crop_eye_region,
    eye_region_bounds,
    locate_faces,
    square_pad_resize,
)
from src.inference.image_io import decode_image
from src.inference.yolo_labels import CLASSIFIER_CONFIDENCE, LABELS, UNKNOWN, WEARING_CONFIDENCE, class_names

if TYPE_CHECKING:
    import cv2
    from ultralytics import YOLO

    from src.inference.goggles_types import (
        Capture,
        Classification,
        ClassifierOutput,
        Decision,
        Frame,
        Prediction,
    )

FACE_WEIGHTS = weights_manifest.PRODUCTION_PATHS["face"]
CLASSIFIER_WEIGHTS = weights_manifest.PRODUCTION_PATHS["classifier"]
REVERSE_WEIGHTS = weights_manifest.PRODUCTION_PATHS["reverse"]
FACE_SHA = weights_manifest.FACE_SHA
CLASSIFIER_SHA = weights_manifest.CLASSIFIER_SHA
DEFAULT_CV_THREADS = 8
DEFAULT_TORCH_THREADS = 2
_THREAD_COUNT_LIMITS = (1, 64)


def _configured_thread_count(env_name: str, default: int) -> int:
    """Read an optional integer thread override, clamped to 1..64 on invalid range."""
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    low, high = _THREAD_COUNT_LIMITS
    return max(low, min(high, value))


def _explain_fields(frame: Frame, primary: Capture | None) -> dict[str, object]:
    """Describe the real primary capture without changing the decision."""
    from src.inference.goggles_reverse import STRONG_WEARING_PROTECTION

    thresholds = {
        "wearing": WEARING_CONFIDENCE,
        "not_wearing": CLASSIFIER_CONFIDENCE,
        "reverse_wearing_protection": STRONG_WEARING_PROTECTION,
    }
    if primary is None:
        return {
            "face_box": None,
            "eye_region_box": None,
            "eye_patch": None,
            "thresholds": thresholds,
        }
    import cv2

    image, box, patch = primary
    height, width = frame.shape[:2]
    sx = width / image.shape[1]
    sy = height / image.shape[0]

    def scaled_box(bounds: tuple[int, int, int, int]) -> list[int]:
        left, top, right, bottom = bounds
        return [
            max(0, min(width, round(left * sx))),
            max(0, min(height, round(top * sy))),
            max(0, min(width, round(right * sx))),
            max(0, min(height, round(bottom * sy))),
        ]

    ok, encoded = cv2.imencode(".png", patch)
    if not ok:
        raise RuntimeError("Failed to encode the eye region patch as PNG")
    eye_patch = {
        "mime": "image/png",
        "width": int(patch.shape[1]),
        "height": int(patch.shape[0]),
        "base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
    }
    return {
        "face_box": scaled_box(box),
        "eye_region_box": scaled_box(eye_region_bounds(image, box)),
        "eye_patch": eye_patch,
        "thresholds": thresholds,
    }


class GogglesYoloClassifier:
    def __init__(self, face_weights: Path, classifier_weights: Path, requested_device: str,
                 *, reverse_weights: Path) -> None:
        for path in (face_weights, classifier_weights, reverse_weights):
            if not path.is_file():
                raise ValueError(f"Expected an existing local YOLO weight file: {path}")
        self.face_weights = face_weights.resolve()
        self.classifier_weights = classifier_weights.resolve()
        self.face_digest = sha256(self.face_weights)
        self.classifier_digest = sha256(self.classifier_weights)
        # Cache safe release metadata once per pipeline; runtime_info() is called
        # by /api/models and must not re-read the manifest on every request.
        self._release_metadata = weights_manifest.classifier_metadata(self.classifier_digest)
        self.requested_device = requested_device
        self.reverse_weights = reverse_weights
        self.reverse_model: tuple[YOLO, int] | None = None
        self.face: cv2.dnn.Net | None = None
        self.classifier: YOLO | None = None
        selected = select_device(requested_device)
        self.device = "cpu" if selected == "cpu" else f"cuda:{selected}"
        self._status = "standby"

    def runtime_info(self) -> dict[str, str]:
        """Return safe runtime metadata (never local paths)."""
        metadata = self._release_metadata
        return {
            "model_version": metadata["model_version"],
            "training_dataset": metadata["training_dataset"],
            "device": self.device,
            "status": getattr(self, "_status", "standby"),
        }

    def _load_classifier(self) -> None:
        if self.classifier is not None:
            return
        try:
            local_caches()
            import cv2
            import torch
            from ultralytics import YOLO

            # ultralytics resets OpenCV threading on import; re-apply the configured value.
            cv2.setNumThreads(_configured_thread_count("GOGGLES_CV_THREADS", DEFAULT_CV_THREADS))
            torch.set_num_threads(
                _configured_thread_count("GOGGLES_TORCH_THREADS", DEFAULT_TORCH_THREADS)
            )
            if sha256(self.classifier_weights) != self.classifier_digest:
                raise RuntimeError("YOLO classifier weights changed before loading")
            classifier = YOLO(str(self.classifier_weights), task="classify")
            if set(class_names(classifier.names).values()) != set(LABELS):
                raise RuntimeError("YOLO classifier has unexpected goggles classes")
            self.classifier = classifier
        except Exception:
            self._status = "error"
            raise
        self._status = "loaded"

    def classify(self, patch: Frame) -> Classification:
        self._load_classifier()
        classifier = cast("YOLO", self.classifier)
        outputs = classifier.predict(patch, device=self.device, verbose=False)
        result = cast("list[ClassifierOutput]", outputs)[0]
        names = class_names(result.names)
        probabilities = {LABELS[name]: float(result.probs.data[index]) for index, name in names.items()}
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values()):
            raise RuntimeError("YOLO classifier returned invalid scores")
        label = LABELS[names[result.probs.top1]]
        threshold = WEARING_CONFIDENCE if label == LABELS["wearing"] else CLASSIFIER_CONFIDENCE
        if probabilities[label] < threshold:
            return {"label": UNKNOWN, "reason": "yolo_low_confidence", "probabilities": probabilities}
        return {"label": label, "reason": "yolo_classified", "probabilities": probabilities}

    def _load_face(self) -> None:
        if self.face is not None:
            return
        try:
            import cv2
            import numpy as np

            cv2.setNumThreads(_configured_thread_count("GOGGLES_CV_THREADS", DEFAULT_CV_THREADS))
            weights = self.face_weights.read_bytes()
            if hashlib.sha256(weights).hexdigest() != self.face_digest:
                raise RuntimeError("YOLO face weights changed before loading")
            self.face = cv2.dnn.readNetFromONNX(np.frombuffer(weights, np.uint8))
        except Exception:
            self._status = "error"
            raise

    def _predict_frame(
        self,
        frame: Frame,
        *,
        include_face_box: bool = False,
        include_explain: bool = False,
    ) -> tuple[Decision, str]:
        from src.inference.goggles_reverse import apply_reverse
        from src.inference.goggles_rotation import retry_frame

        network = cast("cv2.dnn.Net", self.face)
        result, primary = retry_frame(frame, network, self.classify)
        device = self.device if primary else "cpu"
        if (
            primary
            and result["label"] in (LABELS["wearing"], UNKNOWN)
            and result.get("reason", "yolo_classified") in ("yolo_classified", "yolo_low_confidence")
        ):
            try:
                result = apply_reverse(self, result, primary)
            except Exception:
                self._status = "error"
                raise
        if include_explain:
            result.update(_explain_fields(frame, primary))
        elif include_face_box:
            result["face_box"] = None
            if primary:
                image, (left, top, right, bottom), _ = primary
                sx = frame.shape[1] / image.shape[1]
                sy = frame.shape[0] / image.shape[0]
                result["face_box"] = (round(left * sx), round(top * sy), round(right * sx), round(bottom * sy))
        return result, device

    def predict(
        self,
        content: bytes,
        *,
        include_face_box: bool = False,
        include_explain: bool = False,
    ) -> Prediction:
        image = decode_image(content)
        started = perf_counter()
        with redirect_stdout(sys.stderr):
            import cv2
            import numpy as np

            try:
                self._load_face()
                frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                decision, device = self._predict_frame(
                    frame,
                    include_face_box=include_face_box,
                    include_explain=include_explain,
                )
            except cv2.error as error:
                raise RuntimeError(f"YOLO inference failed: {error}") from error

        return {
            **decision,
            "image_size": {"width": image.width, "height": image.height},
            "source_sha256": hashlib.sha256(content).hexdigest(),
            "face_weights_sha256": self.face_digest,
            "weights_sha256": self.classifier_digest,
            "elapsed_ms": round((perf_counter() - started) * 1000, 1),
            "device": device,
        }


def create_inference_pipeline(
    requested_device: str,
    *,
    classifier_weights: Path | None = None,
    face_weights: Path | None = None,
    reverse_weights: Path | None = None,
) -> GogglesYoloClassifier:
    """Load the manifest-backed release paths; explicit candidates keep the veto."""
    from src.inference.goggles_reverse import REVERSE_SHA as reverse_sha

    root = weights_manifest.project_root()
    needs_manifest = any(
        value is None
        or weights_manifest.is_release_weight_path(value, component, root=root)
        for value, component in (
            (face_weights, "face"),
            (classifier_weights, "classifier"),
            (reverse_weights, "reverse"),
        )
    )
    manifest: dict[str, object] | None = None
    manifest_root = root
    if needs_manifest:
        manifest_file = weights_manifest.manifest_path()
        manifest = weights_manifest.load_manifest(manifest_file)
        manifest_root = manifest_file.resolve().parent.parent

    def resolve(
        value: Path | None, component: str
    ) -> tuple[Path, bool]:
        if value is None:
            assert manifest is not None
            entry = weights_manifest.production_entry(manifest, component)
            return manifest_root / str(entry["path"]), True
        canonical = weights_manifest.classify_weight_path(value, component, root=root)
        if canonical is None and manifest is not None:
            canonical = weights_manifest.classify_weight_path(value, component, root=manifest_root)
        if canonical is None:
            return Path(value).resolve(), False
        # Canonical and legacy release aliases always resolve to the manifest's
        # standard path, so archived legacy alias files are never required.
        return (manifest_root / canonical).resolve(), True

    reverse, reverse_release = resolve(reverse_weights, "reverse")
    if not reverse.is_file() or sha256(reverse) != reverse_sha:
        raise ValueError(f"Missing or invalid reverse eyewear weights: {reverse}")
    if reverse_release:
        if manifest is None:
            raise ValueError(f"Missing or invalid reverse eyewear weights: {reverse}")
        manifest_reverse = weights_manifest.production_sha256("reverse", manifest=manifest)
        if sha256(reverse) != manifest_reverse or reverse_sha != manifest_reverse:
            raise ValueError(f"Missing or invalid reverse eyewear weights: {reverse}")

    face, face_release = resolve(face_weights, "face")
    classifier, classifier_release = resolve(classifier_weights, "classifier")
    model = GogglesYoloClassifier(
        face,
        classifier,
        requested_device,
        reverse_weights=reverse,
    )
    if face_release:
        if (
            manifest is None
            or model.face_digest != FACE_SHA
            or model.face_digest != weights_manifest.production_sha256("face", manifest=manifest)
        ):
            raise ValueError("Default face weights do not match the release")
    if classifier_release:
        if (
            manifest is None
            or model.classifier_digest != CLASSIFIER_SHA
            or model.classifier_digest != weights_manifest.production_sha256("classifier", manifest=manifest)
        ):
            raise ValueError("Default classifier weights do not match the release")
    return model
