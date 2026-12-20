"""Image decoding, shared model selection and published training summary checks."""
import io
import json
import types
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
        model = app.metadata()["models"][0]
        self.assertEqual(
            (model["version"], model["training_dataset"], model["device"], model["status"]),
            ("unknown", "unknown", "unknown", "unknown"),
        )
        content = png_bytes()
        yolo.predict.return_value = {
            "label": "unable_to_determine",
            "reason": "no_reliable_face",
            "face_box": None,
            "eye_region_box": None,
            "eye_patch": None,
            "thresholds": {
                "wearing": 0.60, "not_wearing": 0.50, "reverse_wearing_protection": 0.75,
            },
        }
        metadata_before = app.metadata()
        self.assertEqual(app.predict("yolo_two_stage", content), {
            "model_id": "yolo_two_stage", **yolo.predict.return_value,
        })
        yolo.predict.assert_called_once_with(content, include_face_box=True, include_explain=True)
        self.assertEqual(app.metadata(), metadata_before)
        serialized = json.dumps(yolo.predict.return_value, ensure_ascii=False)
        for leaked in (":\\", "/secret", ".pt", ".onnx"):
            self.assertNotIn(leaked, serialized)

    def test_retired_and_unknown_ids_are_rejected_before_inference(self):
        yolo = Mock()
        app = DemoApplication(yolo)
        for model_id in ("baseline", "candidate", "position", "combined", "unknown"):
            with self.subTest(model=model_id), self.assertRaisesRegex(ValueError, "yolo_two_stage"):
                app.predict(model_id, b"image")
        yolo.predict.assert_not_called()

    def test_metadata_reports_runtime_info_fields(self):
        class RuntimeYolo:
            def runtime_info(self):
                return {
                    "model_version": "course1000-e06-seed123-demo",
                    "training_dataset": "course1000_v1_20261219",
                    "device": "cuda:0",
                    "status": "standby",
                }

        metadata = DemoApplication(RuntimeYolo()).metadata()
        self.assertEqual(metadata["max_upload_bytes"], MAX_UPLOAD_BYTES)
        self.assertEqual(metadata["models"], [{
            "id": "yolo_two_stage",
            "name": "双阶段 YOLO",
            "run_name": "YOLOv8n-face + YOLO11n-cls",
            "note": "使用眼部清晰的单人原图。没有唯一人脸或分类分数不足时，返回无法判断。",
            "version": "course1000-e06-seed123-demo",
            "training_dataset": "course1000_v1_20261219",
            "device": "cuda:0",
            "status": "standby",
        }])
        serialized = json.dumps(metadata, ensure_ascii=False)
        for leaked in ("weights", ":\\", "/secret", ".pt", ".onnx"):
            self.assertNotIn(leaked, serialized)

    def test_metadata_tracks_dynamic_runtime_state(self):
        class DynamicYolo:
            def __init__(self):
                self.states = [
                    {
                        "model_version": "unregistered",
                        "training_dataset": "unregistered",
                        "device": "cpu",
                        "status": "standby",
                    },
                    {
                        "model_version": "course1000-e06-seed123-demo",
                        "training_dataset": "course1000_v1_20261219",
                        "device": "cuda:1",
                        "status": "loaded",
                    },
                    {
                        "model_version": "course1000-e06-seed123-demo",
                        "training_dataset": "course1000_v1_20261219",
                        "device": "cuda:1",
                        "status": "error",
                    },
                ]

            def runtime_info(self):
                return self.states.pop(0)

        yolo = DynamicYolo()
        app = DemoApplication(yolo)
        expected = [
            ("unregistered", "unregistered", "cpu", "standby"),
            ("course1000-e06-seed123-demo", "course1000_v1_20261219", "cuda:1", "loaded"),
            ("course1000-e06-seed123-demo", "course1000_v1_20261219", "cuda:1", "error"),
        ]
        for values in expected:
            with self.subTest(values=values):
                model = app.metadata()["models"][0]
                self.assertEqual(
                    (model["version"], model["training_dataset"], model["device"], model["status"]),
                    values,
                )

    def test_metadata_falls_back_to_unknown_for_unsafe_runtime_doubles(self):
        def raising(error):
            def runtime_info():
                raise error
            return runtime_info

        runtime_cases = (
            ("missing method", types.SimpleNamespace()),
            ("not callable", types.SimpleNamespace(runtime_info=None)),
            ("returns none", types.SimpleNamespace(runtime_info=lambda: None)),
            ("returns list", types.SimpleNamespace(runtime_info=lambda: ["course300"])),
            ("missing field", types.SimpleNamespace(runtime_info=lambda: {
                "model_version": "v", "training_dataset": "d", "device": "cpu",
            })),
            ("empty field", types.SimpleNamespace(runtime_info=lambda: {
                "model_version": "v", "training_dataset": "d", "device": "cpu", "status": "",
            })),
            ("whitespace field", types.SimpleNamespace(runtime_info=lambda: {
                "model_version": "v", "training_dataset": "d", "device": "cpu", "status": "   ",
            })),
            ("non-string field", types.SimpleNamespace(runtime_info=lambda: {
                "model_version": "v", "training_dataset": "d", "device": 0, "status": "loaded",
            })),
            ("raises error", types.SimpleNamespace(runtime_info=raising(
                RuntimeError(r"C:\secret\weights\goggles.pt broken")
            ))),
        )
        for label, yolo in runtime_cases:
            yolo.classifier_weights = r"C:\secret\weights\goggles.pt"
            yolo.face_weights = "/secret/weights/face.onnx"
            with self.subTest(case=label):
                metadata = DemoApplication(yolo).metadata()
                model = metadata["models"][0]
                self.assertEqual(model["version"], "unknown")
                self.assertEqual(model["training_dataset"], "unknown")
                self.assertEqual(model["device"], "unknown")
                self.assertEqual(model["status"], "unknown")
                serialized = json.dumps(metadata, ensure_ascii=False)
                for leaked in ("secret", "weights", ":\\", ".pt", ".onnx"):
                    self.assertNotIn(leaked, serialized)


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
        index_page = (root / "web/dist/index.html").read_text(encoding="utf-8")
        model_page = (root / "web/dist/model.html").read_text(encoding="utf-8")
        for stale in ("尚未替换线上发布权重", "线上推理仍使用当前发布权重", "新训练模型", "基线方案"):
            self.assertNotIn(stale, model_page)
        for current in (
            "基线", "原改进版", "新训练版（debug_007，发布模型）",
            "低置信候选补检", "旋转对齐与补判", "主分类权重",
        ):
            self.assertIn(current, model_page)
        for historical in ("基线", "原改进版", "新训练版（debug_007，发布模型）"):
            self.assertNotIn(historical, index_page)


if __name__ == "__main__":
    unittest.main()
