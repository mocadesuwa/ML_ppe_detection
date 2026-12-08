"""Image decoding, shared model selection and published training summary checks."""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from src.backend.application import DemoApplication
from src.inference.image_classifier import MAX_UPLOAD_BYTES, decode_image


def png_bytes(size=(40, 50)):
    output = io.BytesIO()
    Image.new("RGB", size, "#408c77").save(output, "PNG")
    return output.getvalue()


class ImageDecodeTests(unittest.TestCase):
    def test_valid_image_keeps_pixels_and_exif_is_applied(self):
        image = decode_image(png_bytes())
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (40, 50))
        output = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (24, 40), "white").save(output, "JPEG", exif=exif)
        self.assertEqual(decode_image(output.getvalue()).size, (40, 24))

    def test_corrupt_unsupported_and_animated_images_are_rejected(self):
        animated = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(animated, "PNG", save_all=True,
                                                  append_images=[Image.new("RGB", (40, 40), "black")], duration=100)
        gif = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(gif, "GIF")
        for content in (b"", b"not an image", png_bytes()[:30], animated.getvalue(), gif.getvalue()):
            with self.subTest(length=len(content)), self.assertRaises(ValueError):
                decode_image(content)

    def test_dimensions_and_upload_size_are_bounded(self):
        with self.assertRaises(ValueError):
            decode_image(png_bytes((15, 30)))
        with patch("src.inference.image_classifier.MAX_IMAGE_PIXELS", 1000), self.assertRaises(ValueError):
            decode_image(png_bytes())
        with patch("src.inference.image_classifier.MAX_UPLOAD_BYTES", 16), self.assertRaises(ValueError):
            decode_image(png_bytes())

    def test_decoder_isolated_from_optional_model_patching_pillow_open(self):
        content = png_bytes()
        with patch.object(Image, "open", side_effect=ImportError("optional decoder missing")):
            with self.assertRaisesRegex(ValueError, "图片无法读取"):
                decode_image(b"invalid image")
            self.assertEqual(decode_image(content).size, (40, 50))


class DemoApplicationTests(unittest.TestCase):
    @patch("src.backend.application.ImageClassifier")
    def test_selected_model_receives_original_image(self, classifier):
        baseline, candidate = Mock(), Mock()
        classifier.side_effect = [baseline, candidate]
        candidate.predict.return_value = {"label": "wearing_goggles"}
        app = DemoApplication(Path("control/best.pt"), Path("candidate/best.pt"), "cpu")
        content = png_bytes()
        result = app.predict("candidate", content)
        self.assertEqual(result, {"model_id": "candidate", "label": "wearing_goggles"})
        candidate.predict.assert_called_once_with(content)
        baseline.predict.assert_not_called()
        with self.assertRaises(ValueError):
            app.predict("unknown", content)

    @patch("src.backend.application.ImageClassifier")
    def test_baseline_model_metadata(self, classifier):
        engine = classifier.return_value
        engine.weights = Path("control/best.pt")
        engine.record = {"parameters": {}}
        app = DemoApplication(engine.weights, None, "cpu")
        metadata = app.metadata()
        self.assertEqual(metadata["max_upload_bytes"], MAX_UPLOAD_BYTES)
        self.assertEqual([model["id"] for model in metadata["models"]], ["baseline"])
        self.assertEqual(metadata["models"][0]["run_name"], "control")

    @patch("src.backend.application.ImageClassifier")
    def test_yolo_is_optional_and_receives_the_full_image(self, classifier):
        baseline = classifier.return_value
        baseline.weights = Path("control/best.pt")
        baseline.record = {"parameters": {}}
        yolo = Mock()
        yolo.predict.return_value = {"label": "unable_to_determine", "reason": "no_reliable_face"}
        app = DemoApplication(baseline.weights, None, "cpu", yolo=yolo)
        self.assertEqual([model["id"] for model in app.metadata()["models"]], ["yolo_two_stage", "baseline"])

        content = png_bytes()
        self.assertEqual(app.predict("yolo_two_stage", content), {
            "model_id": "yolo_two_stage", "label": "unable_to_determine", "reason": "no_reliable_face",
        })
        yolo.predict.assert_called_once_with(content)
        baseline.predict.assert_not_called()

    @patch("src.backend.application.ImageClassifier")
    def test_position_is_opt_in_and_uses_the_standalone_rule(self, classifier):
        baseline = classifier.return_value
        baseline.record = {"parameters": {"name": "control"}}
        baseline.weights = Path("control/best.pt")
        position = Mock()
        position.predict.return_value = {
            "label": "not_wearing_goggles", "reason": "no_reliable_face",
        }
        app = DemoApplication(baseline.weights, None, "cpu", position)
        models = app.metadata()["models"]
        self.assertEqual([row["id"] for row in models], ["baseline", "combined", "position"])
        self.assertEqual(models[1]["name"], "双阶段识别")
        content = png_bytes()
        result = app.predict("position", content)
        self.assertEqual(result, {
            "model_id": "position", "label": "not_wearing_goggles", "reason": "no_reliable_face",
        })
        position.predict.assert_called_once_with(content, standalone=True)
        baseline.predict.assert_not_called()

    @patch("src.backend.application.ImageClassifier")
    def test_combined_uses_baseline_only_on_the_localized_head(self, classifier):
        content = png_bytes()
        crop = (4, 5, 38, 46)
        position = Mock()
        position.predict.return_value = {
            "label": "unable_to_determine", "reason": "insufficient_eye_evidence",
            "crop_xyxy_pixels": crop,
        }
        classifier.return_value.predict.return_value = {
            "label": "not_wearing_goggles", "probabilities": {"not_wearing_goggles": 0.8},
        }
        app = DemoApplication(Path("control/best.pt"), None, "cpu", position)
        result = app.predict("combined", content)
        position.predict.assert_called_once_with(content, standalone=False)
        classifier.return_value.predict.assert_called_once_with(content, crop=crop)
        self.assertEqual(result["model_id"], "combined")
        self.assertEqual(result["label"], "not_wearing_goggles")
        self.assertEqual(result["decision_source"], "baseline")
        self.assertEqual(result["position_label"], "unable_to_determine")
        self.assertEqual(result["crop_xyxy_pixels"], crop)

    @patch("src.backend.application.ImageClassifier")
    def test_combined_preserves_position_judgments_and_unsafe_inputs(self, classifier):
        app_position = Mock()
        app = DemoApplication(Path("control/best.pt"), None, "cpu", app_position)
        for label, reason, expected_source in (
            ("wearing_goggles", "goggles_box_contains_both_eyes", "position"),
            ("not_wearing_goggles", "goggles_box_above_eye_line", "position"),
            ("unable_to_determine", "no_reliable_face", "undetermined"),
            ("unable_to_determine", "multiple_faces", "undetermined"),
            ("unable_to_determine", "unreliable_eye_positions", "undetermined"),
            ("unable_to_determine", "conflicting_eye_evidence", "undetermined"),
            ("unable_to_determine", "goggles_box_contains_only_one_eye", "undetermined"),
        ):
            with self.subTest(reason=reason):
                app_position.predict.return_value = {"label": label, "reason": reason}
                result = app.predict("combined", png_bytes())
                self.assertEqual((result["label"], result["decision_source"]), (label, expected_source))
                self.assertNotIn("probabilities", result)
        classifier.return_value.predict.assert_not_called()


class TrainingSummaryTests(unittest.TestCase):
    def test_yolo_summary_separates_crop_training_from_full_image_evaluations(self):
        path = Path(__file__).resolve().parents[1] / "web/dist/training-summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["format_version"], 2)
        self.assertEqual(sum(summary["crop_counts"]["val"].values()), 24)
        for run in summary["classifier_runs"]:
            self.assertEqual([row["epoch"] for row in run["history"]], list(range(1, 21)))
            self.assertTrue(all(0 <= row["val_top1"] <= 1 for row in run["history"]))

        development = summary["development"]
        self.assertEqual(development["wearing_goggles"] + development["not_wearing_goggles"], 27)
        self.assertEqual(development["excluded"], 12)
        variants = {row["id"]: row for row in development["variants"]}
        self.assertEqual(summary["published_variant"], "original")
        self.assertEqual(variants["original"]["wearing_correct"], 4)
        self.assertEqual(variants["direct_eye"]["located"], 27)
        self.assertEqual(summary["historical_test"], {
            "images": 10, "correct": 6, "wearing_images": 3, "wearing_correct": 0,
        })


if __name__ == "__main__":
    unittest.main()
