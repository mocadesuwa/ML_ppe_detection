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
    def test_yolo_summary_uses_course300_paired_test_with_historical_training_curves(self):
        path = Path(__file__).resolve().parents[1] / "web/dist/training-summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["format_version"], 3)
        runs = {run["id"]: run for run in summary["classifier_runs"]}
        for run in runs.values():
            self.assertEqual([row["epoch"] for row in run["history"]], list(range(1, len(run["history"]) + 1)))
            self.assertTrue(all(0 <= row["val_top1"] <= 1 for row in run["history"]))
        expected_crops = {
            "course300": (200, 43),
            "original": (90, 24),
            "merged": (182, 24),
            "synthetic": (190, 24),
        }
        for run_id, (training_crops, validation_crops) in expected_crops.items():
            self.assertEqual(runs[run_id]["training_crops"], training_crops)
            self.assertEqual(runs[run_id]["validation_crops"], validation_crops)
        for run_id in ("original", "merged", "synthetic"):
            self.assertEqual(len(runs[run_id]["history"]), 20)
        self.assertEqual(len(runs["course300"]["history"]), 50)
        self.assertEqual(runs["course300"]["history"][22]["val_top1"], 0.97674)
        self.assertEqual(runs["course300"]["history"][-1]["val_top1"], 0.97674)

        course = summary["course300"]
        self.assertEqual(course["total_images"], 300)
        self.assertEqual(course["groups"], 272)
        self.assertEqual(course["splits"], {
            "train": {"wearing_goggles": 105, "not_wearing_goggles": 105, "groups": 183},
            "val": {"wearing_goggles": 22, "not_wearing_goggles": 23, "groups": 44},
            "test": {"wearing_goggles": 23, "not_wearing_goggles": 22, "groups": 45},
        })
        self.assertEqual(course["sources"], {
            "local_train": 92,
            "wikimedia_train": 118,
            "wikimedia_val": 45,
            "wikimedia_test": 45,
        })
        test = course["test"]
        self.assertEqual(test["images"], 45)
        self.assertEqual(test["wearing_goggles"], 23)
        self.assertEqual(test["not_wearing_goggles"], 22)
        self.assertEqual(test["baseline"], {
            "title": "基线",
            "located": 40,
            "matrix": [[12, 3, 8], [1, 18, 3]],
        })
        self.assertEqual(test["improved"], {
            "title": "原改进版",
            "located": 45,
            "matrix": [[13, 6, 4], [2, 19, 1]],
        })
        self.assertEqual(test["retrained"], {
            "title": "新训练版（debug_007，发布模型）",
            "located": 45,
            "matrix": [[20, 2, 1], [2, 19, 1]],
        })

    def test_web_page_uses_release_names_and_removes_stale_release_wording(self):
        root = Path(__file__).resolve().parents[1]
        page = (root / "web/dist/index.html").read_text(encoding="utf-8")
        for stale in ("尚未替换线上发布权重", "线上推理仍使用当前发布权重", "新训练模型", "基线方案"):
            self.assertNotIn(stale, page)
        for current in (
            "基线", "原改进版", "新训练版（debug_007，发布模型）",
            "低置信候选补检", "旋转对齐与补判", "主分类权重",
        ):
            self.assertIn(current, page)


if __name__ == "__main__":
    unittest.main()
