"""Image decoding, shared model selection and published training summary checks."""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from src.backend.application import DemoApplication
from src.inference.image_io import MAX_UPLOAD_BYTES, decode_image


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
        with patch("src.inference.image_io.MAX_IMAGE_PIXELS", 1000), self.assertRaises(ValueError):
            decode_image(png_bytes())
        with patch("src.inference.image_io.MAX_UPLOAD_BYTES", 16), self.assertRaises(ValueError):
            decode_image(png_bytes())

    def test_decoder_isolated_from_optional_model_patching_pillow_open(self):
        content = png_bytes()
        with patch.object(Image, "open", side_effect=ImportError("optional decoder missing")):
            with self.assertRaisesRegex(ValueError, "图片无法读取"):
                decode_image(b"invalid image")
            self.assertEqual(decode_image(content).size, (40, 50))


class DemoApplicationTests(unittest.TestCase):
    def test_only_yolo_receives_the_original_image(self):
        yolo = Mock()
        app = DemoApplication(yolo)
        self.assertEqual(app.metadata()["max_upload_bytes"], MAX_UPLOAD_BYTES)
        self.assertEqual([row["id"] for row in app.metadata()["models"]], ["yolo_two_stage"])
        content = png_bytes()
        yolo.predict.return_value = {"label": "unable_to_determine", "reason": "no_reliable_face"}
        self.assertEqual(app.predict("yolo_two_stage", content), {
            "model_id": "yolo_two_stage", **yolo.predict.return_value,
        })
        yolo.predict.assert_called_once_with(content)

    def test_retired_and_unknown_ids_are_rejected_before_inference(self):
        yolo = Mock()
        app = DemoApplication(yolo)
        for model_id in ("baseline", "candidate", "position", "combined", "unknown"):
            with self.subTest(model=model_id), self.assertRaisesRegex(ValueError, "yolo_two_stage"):
                app.predict(model_id, b"image")
        yolo.predict.assert_not_called()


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
        self.assertEqual(summary["baseline_variant"], "original")
        self.assertEqual(summary["release_review"], {
            "located": 27, "wearing_correct": 4, "not_wearing_correct": 19, "resized": 23,
            "wearing_abstained": 1, "not_wearing_abstained": 1,
        })
        self.assertEqual(variants["original"]["wearing_correct"], 4)
        self.assertEqual(variants["direct_eye"]["located"], 27)
        self.assertEqual(summary["historical_test"], {
            "images": 10, "correct": 6, "wearing_images": 3, "wearing_correct": 0,
        })


if __name__ == "__main__":
    unittest.main()
