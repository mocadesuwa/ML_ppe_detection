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
    def test_position_is_opt_in_and_keeps_rejection_separate(self, classifier):
        baseline = classifier.return_value
        baseline.record = {"parameters": {"name": "control"}}
        baseline.weights = Path("control/best.pt")
        position = Mock()
        position.predict.return_value = {
            "label": "unable_to_determine", "reason": "no_reliable_face",
        }
        app = DemoApplication(baseline.weights, None, "cpu", position)
        self.assertEqual([row["id"] for row in app.metadata()["models"]], ["baseline", "position"])
        content = png_bytes()
        result = app.predict("position", content)
        self.assertEqual(result, {
            "model_id": "position", "label": "unable_to_determine", "reason": "no_reliable_face",
        })
        position.predict.assert_called_once_with(content)
        baseline.predict.assert_not_called()


class TrainingSummaryTests(unittest.TestCase):
    def test_training_summary_separates_validation_from_historical_test(self):
        path = Path(__file__).resolve().parents[1] / "web/dist/training-summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(summary["new_training_performed"])
        self.assertFalse(summary["new_test_evaluated"])
        self.assertEqual(summary["historical_test"]["model_id"], "control")
        self.assertEqual(summary["historical_test"]["images"], 24)
        self.assertEqual(sum(summary["counts"]["val"].values()), 47)
        self.assertEqual([run["id"] for run in summary["experiments"]],
                         ["control", "joint", "tail2", "tail4"])
        self.assertEqual([run["id"] for run in summary["experiments"] if run["selected"]],
                         ["control"])


if __name__ == "__main__":
    unittest.main()
