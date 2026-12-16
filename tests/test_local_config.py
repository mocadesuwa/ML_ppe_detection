"""Check personal command settings without training or modifying project data."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import local_config, predict, train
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

    def test_training_preflight_merges_values_without_creating_run(self) -> None:
        self.local.write_text("train: {name: debug, epochs: 5}\n", encoding="utf-8")
        output = io.StringIO()
        with (
            patch("sys.argv", ["train", "--epochs", "2"]),
            patch.object(train, "dataset_config", return_value={}),
            patch.object(train, "require_review"),
            patch.object(train, "sha256", return_value="digest"),
            patch.object(train, "run_directory") as create_run,
            patch.object(train, "project_path", side_effect=self._path),
            contextlib.redirect_stdout(output),
        ):
            train.main()
        record = json.loads(output.getvalue())
        self.assertEqual(record["name"], "debug")
        self.assertEqual(record["epochs"], 2)
        create_run.assert_not_called()

    def _path(self, value: str) -> Path:
        if value == local_config.DEFAULT_CONFIG:
            return project_path(value)
        return self.root / value
