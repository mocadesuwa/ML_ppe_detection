"""Check personal command settings without training or modifying project data."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from scripts import local_config, predict, serve, train
from src.common import project_path


class LocalConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.local = self.root / "local.yaml"
        self.enterContext(patch.object(local_config, "LOCAL_CONFIG", str(self.local)))

    def test_missing_local_preserves_release_defaults(self) -> None:
        self.assertEqual(local_config.load_local(), {})
        with patch.object(local_config, "create_inference_pipeline") as factory:
            local_config.inference_pipeline({}, None, None)
            factory.assert_called_once_with(
                "cpu", face_weights=None, classifier_weights=None, reverse_weights=None
            )

    def test_serve_passes_local_settings_and_cli_overrides_to_node(self) -> None:
        self.local.write_text(
            "device: cpu\nserver: {port: 8877, device: 'cuda:1', open_browser: true}\n",
            encoding="utf-8",
        )
        cases = [
            ([], "8877", "1", True),
            (["--port", "0", "--device", "cpu", "--no-open-browser"], "0", "cpu", False),
        ]
        for args, port, device, open_browser in cases:
            with (
                self.subTest(args=args),
                patch("sys.argv", ["serve", *args]),
                patch.object(serve.subprocess, "Popen") as launch,
            ):
                launch.return_value.__enter__.return_value.wait.return_value = 0
                self.assertEqual(serve.main(), 0)
                command = launch.call_args.args[0]
                self.assertIn("--local-config", command)
                self.assertEqual(command[command.index("--port") + 1], port)
                self.assertEqual(command[command.index("--device") + 1], device)
                self.assertEqual("--open-browser" in command, open_browser)

    def test_invalid_server_settings_are_rejected(self) -> None:
        for field in ("port: 65536", "port: true", "open_browser: 'false'"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.local.write_text(f"server:\n  {field}\n", encoding="utf-8")
                local_config.load_local()

    def test_experiment_links_training_and_inference_with_cli_overrides(self) -> None:
        self.local.write_text(
            "experiment: run_2\ndevice: cpu\ntrain: {device: '0', epochs: 6}\n"
            "model: {classifier: custom.pt}\n",
            encoding="utf-8",
        )
        local = local_config.load_local()
        plan = local_config.training_plan({"batch": 4, "epochs": 20}, local, {"epochs": 3})
        self.assertEqual(plan, {"batch": 4, "epochs": 3, "name": "run_2", "device": "0"})
        with patch.object(local_config, "create_inference_pipeline") as factory:
            local_config.inference_pipeline(local, None, None)
            self.assertEqual(
                factory.call_args.kwargs["classifier_weights"],
                project_path("results/run_2/formal/weights/best.pt"),
            )
            local_config.inference_pipeline(local, "cuda:1", "override.pt")
            self.assertEqual(factory.call_args.args, ("1",))
            self.assertEqual(factory.call_args.kwargs["classifier_weights"], project_path("override.pt"))

    def test_canonical_and_legacy_model_paths_are_treated_as_release_defaults(self) -> None:
        for legacy in (
            "weights/yolov8n-face.onnx",
            "weights/goggles-yolo11n-cls-course300.pt",
            "weights/goggles-reverse-type.pt",
        ):
            self.assertFalse(project_path(legacy).exists())
        for standard in ("weights/face.onnx", "weights/goggles.pt", "weights/reverse.pt"):
            self.assertTrue(project_path(standard).is_file())
        path_sets = (
            {
                "face": "weights/face.onnx",
                "classifier": "weights/goggles.pt",
                "reverse": "weights/reverse.pt",
            },
            {
                "face": "weights/yolov8n-face.onnx",
                "classifier": "weights/goggles.pt",
                "reverse": "weights/goggles-reverse-type.pt",
            },
        )
        for model in path_sets:
            with self.subTest(model=model), patch.object(local_config, "create_inference_pipeline") as factory:
                local_config.inference_pipeline({"model": model}, None, None)
                factory.assert_called_once_with(
                    "cpu", face_weights=None, classifier_weights=None, reverse_weights=None
                )
        # The old course300 classifier alias is no longer silently treated as the E06 demo default.
        with patch.object(local_config, "create_inference_pipeline") as factory:
            local_config.inference_pipeline(
                {"model": {"classifier": "weights/goggles-yolo11n-cls-course300.pt"}}, None, None
            )
            self.assertEqual(
                factory.call_args.kwargs["classifier_weights"],
                project_path("weights/goggles-yolo11n-cls-course300.pt"),
            )
        with patch.object(local_config, "create_inference_pipeline") as factory:
            local_config.inference_pipeline({}, None, "weights/goggles.pt")
            factory.assert_called_once_with(
                "cpu", face_weights=None, classifier_weights=None, reverse_weights=None
            )

    def test_custom_model_override_stays_explicit_and_runtime_info_unregistered(self) -> None:
        custom_dir = self.root / "custom"
        custom_dir.mkdir()
        face = custom_dir / "face.onnx"
        classifier = custom_dir / "classifier.pt"
        face.write_bytes(b"local-face")
        classifier.write_bytes(b"local-classifier")
        local = {
            "device": "cpu",
            "model": {"face": str(face), "classifier": str(classifier)},
        }
        pipeline = local_config.inference_pipeline(local, None, None)
        info = pipeline.runtime_info()
        self.assertEqual(info["model_version"], "unregistered")
        self.assertEqual(info["training_dataset"], "unregistered")
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["status"], "standby")
        serialized = json.dumps(info)
        self.assertNotIn(str(custom_dir), serialized)
        self.assertNotIn(".pt", serialized)
        # Legacy face/reverse aliases still load through manifest validation and resolve to the
        # active E06 demo classifier at the standard classifier path.
        legacy = local_config.inference_pipeline(
            {
                "device": "cpu",
                "model": {
                    "face": "weights/yolov8n-face.onnx",
                    "classifier": "weights/goggles.pt",
                    "reverse": "weights/goggles-reverse-type.pt",
                },
            },
            None,
            None,
        )
        self.assertEqual(legacy.runtime_info()["model_version"], "course1000-e06-seed123-demo")
        self.assertEqual(legacy.runtime_info()["training_dataset"], "course1000_v1_20261219")

    def test_server_require_release_rejects_experiment_and_custom_weights(self) -> None:
        for local in (
            {"experiment": "run_2"},
            {"device": "cpu", "model": {"classifier": "custom.pt"}},
            {"device": "cpu", "model": {"classifier": "weights/goggles-yolo11n-cls-course300.pt"}},
            {"device": "cpu", "model": {"face": "results/x/formal/weights/best.pt"}},
            {"device": "cpu", "model": {"reverse": "results/x/reverse.pt"}},
        ):
            with self.subTest(local=local), self.assertRaisesRegex(ValueError, "Round 7 demo server"):
                local_config.inference_pipeline(local, None, None, require_release=True)
        with patch.object(local_config, "create_inference_pipeline") as factory:
            local_config.inference_pipeline(
                {
                    "device": "cpu",
                    "model": {
                        "face": "weights/face.onnx",
                        "classifier": "weights/goggles.pt",
                        "reverse": "weights/reverse.pt",
                    },
                },
                None,
                None,
                require_release=True,
            )
            factory.assert_called_once_with(
                "cpu", face_weights=None, classifier_weights=None, reverse_weights=None
            )

    def test_bad_settings_cannot_start_training_or_select_an_invalid_run(self) -> None:
        for text in ("train: {start: true}", "experiment: ../bad", "val: {resize_oversize: 'false'}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.local.write_text(text, encoding="utf-8")
                local_config.load_local()

    def test_predict_accepts_config_positional_and_named_image(self) -> None:
        configured = self.root / "configured.jpg"
        other = self.root / "other.jpg"
        configured.write_bytes(b"configured")
        other.write_bytes(b"other")
        self.local.write_text(f"predict:\n  image: {configured.as_posix()}\n", encoding="utf-8")
        for args in ([], [str(other)], ["--image", str(other)]):
            with (
                self.subTest(args=args),
                patch("sys.argv", ["predict", *args]),
                patch.object(predict, "inference_pipeline") as factory,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                factory.return_value.predict.return_value = {}
                predict.main()
                factory.return_value.predict.assert_called_once_with(b"other" if args else b"configured")

    def test_predict_directory_reuses_pipeline_and_continues_after_bad_image(self) -> None:
        self.local.write_text(f"predict:\n  image: {self.root.as_posix()}\n", encoding="utf-8")
        for filename in ("d.webp", "c.png", "b.jpeg", "a.JPG", "skip.txt"):
            (self.root / filename).write_bytes(filename.encode())
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "skip.jpg").write_bytes(b"nested")
        output = io.StringIO()
        with (
            patch("sys.argv", ["predict"]),
            patch.object(predict, "inference_pipeline") as factory,
            contextlib.redirect_stdout(output),
        ):
            pipeline = factory.return_value
            pipeline.predict.side_effect = [
                {
                    "label": "wearing_goggles",
                    "reason": "yolo_classified",
                    "probabilities": {"wearing_goggles": 0.96},
                    "elapsed_ms": 12,
                },
                ValueError("bad image"),
                {"label": "unable_to_determine", "reason": "no_reliable_face", "elapsed_ms": 9},
                {"label": "not_wearing_goggles", "reason": "ordinary_eyewear_veto", "elapsed_ms": 15},
            ]
            self.assertEqual(predict.main(), 1)
        factory.assert_called_once()
        self.assertEqual(
            pipeline.predict.call_args_list,
            [call(b"a.JPG"), call(b"b.jpeg"), call(b"c.png"), call(b"d.webp")],
        )
        report = output.getvalue()
        self.assertIn("[1/4] a.JPG | 已佩戴 | 96.00%", report)
        self.assertIn("[4/4] d.webp | 未佩戴 | --", report)
        self.assertIn("共 4 张 | 处理失败 1 张", report)
        self.assertIn("已佩戴 1 张 | 未佩戴 1 张 | 无法判断 1 张", report)

    def test_predict_empty_directory_reports_input_error(self) -> None:
        errors = io.StringIO()
        with (
            patch("sys.argv", ["predict", "--image", str(self.root)]),
            patch.object(predict, "inference_pipeline"),
            contextlib.redirect_stderr(errors),
            self.assertRaises(SystemExit) as error,
        ):
            predict.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("目录中没有可用图片", errors.getvalue())

    def test_random_seed_is_resolved_once_per_plan_after_overrides(self) -> None:
        base = {"seed": "random"}
        with patch.object(local_config.secrets, "randbits", side_effect=[123, 456]) as draw:
            first = local_config.training_plan(base, {}, {})
            second = local_config.training_plan({"seed": 42}, {"seed": "random"}, {})
            fixed = local_config.training_plan(base, {"seed": 42}, {})
            explicit = local_config.training_plan(base, {}, {"seed": 0})
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(first["seed"], 123)
        self.assertEqual(second["seed"], 456)
        self.assertEqual(fixed["seed"], 42)
        self.assertEqual(explicit["seed"], 0)
        self.assertEqual(base["seed"], "random")

    def test_training_summary_distinguishes_peak_and_final_accuracy(self) -> None:
        run = self.root / "trial"
        (run / "formal").mkdir(parents=True)
        (run / "formal" / "results.csv").write_text(
            "epoch,time,train/loss,metrics/accuracy_top1,val/loss\n"
            "1,1.2,0.5,0.9,0.3\n"
            "2,2.4,0.4,0.9,0.4\n"
            "3,3.6,0.2,0.8,0.5\n",
            encoding="utf-8",
        )
        (self.root / "crop_counts.json").write_text(
            '{"train": {"wearing": 12, "not_wearing": 18}, "val": {"wearing": 10}}',
            encoding="utf-8",
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            train.print_training_summary(run, self.root, seed=123)
        summary = output.getvalue()
        self.assertIn("随机种子：123", summary)
        self.assertIn("3 轮 | 耗时 3.60 秒", summary)
        self.assertIn("训练 30 张 | 验证 10 张", summary)
        self.assertIn("末轮 80.00% | 最高 90.00%（第 1 轮首次达到）", summary)
        self.assertIn(str(run / "formal" / "weights" / "best.pt"), summary)

    def test_explicit_run_name_preflight_does_not_create_directories(self) -> None:
        self.local.write_text("train: {name: course1000_e01_cls_20261220}\n", encoding="utf-8")
        record = self._training_preflight()
        self.assertEqual(record["name"], "course1000_e01_cls_20261220")
        for key in ("results", "eye_crops"):
            self.assertFalse(Path(record[key]).exists())

    def _training_preflight(self, *args: str) -> dict:
        output = io.StringIO()
        with (
            patch("sys.argv", ["train", *args]),
            patch.object(train, "dataset_config", return_value={}),
            patch.object(train, "require_review"),
            patch.object(train, "sha256", return_value="digest"),
            patch.object(train, "run_directory") as create_run,
            patch.object(train, "project_path", side_effect=self._path),
            contextlib.redirect_stdout(output),
        ):
            train.main()
        create_run.assert_not_called()
        return json.loads(output.getvalue())

    def _training_preflight_error(self, *args: str) -> str:
        errors = io.StringIO()
        with (
            patch("sys.argv", ["train", *args]),
            patch.object(train, "dataset_config", return_value={}),
            patch.object(train, "require_review"),
            patch.object(train, "sha256", return_value="digest"),
            patch.object(train, "run_directory") as create_run,
            patch.object(train, "project_path", side_effect=self._path),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(errors),
        ):
            with self.assertRaises(SystemExit) as error:
                train.main()
        create_run.assert_not_called()
        self.assertEqual(error.exception.code, 2)
        return errors.getvalue()

    def test_training_preflight_merges_values_without_creating_run(self) -> None:
        self.local.write_text("train: {name: debug, epochs: 5}\n", encoding="utf-8")
        record = self._training_preflight("--epochs", "2")
        self.assertEqual(record["name"], "debug")
        self.assertEqual(record["epochs"], 2)

    def test_auto_name_is_rejected_and_cli_name_overrides(self) -> None:
        self.local.write_text("train: {name: auto}\n", encoding="utf-8")
        self.assertIn("Automatic debug numbering is disabled", self._training_preflight_error())
        self.assertEqual(self._training_preflight("--name", "manual")["name"], "manual")
        for key in ("results", "dataset/interim/eye_crops"):
            self.assertFalse((self.root / key).exists())

    def test_missing_name_is_rejected(self) -> None:
        self.assertIn("Specify --name or set a fixed train.name", self._training_preflight_error())
        for key in ("results", "dataset/interim/eye_crops"):
            self.assertFalse((self.root / key).exists())

    def test_invalid_run_names_are_rejected(self) -> None:
        for name, message in (
            ("../escape", "letters, digits, underscores and hyphens"),
            ("bad name", "letters, digits, underscores and hyphens"),
            ("", "letters, digits, underscores and hyphens"),
            ("CON", "Windows reserved device name"),
        ):
            with self.subTest(name=name):
                self.assertIn(message, self._training_preflight_error("--name", name))

    def test_existing_historical_debug_directory_is_not_overwritten(self) -> None:
        self.local.write_text("train: {name: debug_001}\n", encoding="utf-8")
        self.assertEqual(self._training_preflight()["name"], "debug_001")
        (self.root / "results" / "debug_001").mkdir(parents=True)
        self.assertIn("Choose a new experiment name", self._training_preflight_error())

    def _path(self, value: str) -> Path:
        if value == local_config.DEFAULT_CONFIG:
            return project_path(value)
        return self.root / value
