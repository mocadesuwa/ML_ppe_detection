from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import face_validation, val


class FaceValidationTests(unittest.TestCase):
    def test_unified_entry_previews_and_runs_validation_only(self) -> None:
        import yaml

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data.yaml"
            recipe = {"path": root.as_posix(), "train": "images/train", "val": "images/val", "names": {0: "face"}}
            data.write_text(yaml.safe_dump(recipe), encoding="utf-8")
            folder = root / "images" / "val"
            folder.mkdir(parents=True)
            (folder / "sample.jpg").touch()
            weights = root / "best.pt"
            weights.write_bytes(b"fake checkpoint")
            outputs = root / "reports"
            local = {"face_train": {"data": str(data), "device": "cpu", "batch": 4},
                     "face_val": {"weights": str(weights), "project": str(outputs), "name": "face_val_v1"}}
            args = ["val", "--stage", "face", "--batch", "2"]
            values = {"precision": 0.9, "recall": 0.8, "map50": 0.85, "map50_95": 0.7}
            with (
                patch.object(val, "load_local", return_value=local),
                patch.object(face_validation, "write_recipe") as review,
                patch.object(face_validation, "local_caches"),
                patch.object(face_validation, "evaluate", return_value=values) as evaluate,
                patch("scripts.face_stage.fit_face_model") as train,
            ):
                with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()) as stdout:
                    val.main()
                plan = json.loads(stdout.getvalue())
                self.assertEqual((plan["split"], plan["batch"], plan["device"], plan["images"]), ("val", 2, "cpu", 1))
                self.assertFalse(outputs.exists())
                self.assertEqual(review.call_args.kwargs, {"save": False})
                evaluate.assert_not_called()

                with patch("sys.argv", [*args, "--start"]), contextlib.redirect_stdout(io.StringIO()):
                    val.main()
                evaluate.assert_called_once()
                self.assertEqual(evaluate.call_args.args[1], data)
                self.assertEqual(evaluate.call_args.kwargs["batch"], 2)
                self.assertEqual(json.loads((outputs / "face_val_v1" / "metrics.json").read_text())["metrics"], values)
                train.assert_not_called()

                data.write_text(yaml.safe_dump({**recipe, "val": "images/test"}), encoding="utf-8")
                with patch("sys.argv", [*args, "--start"]), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    val.main()
                self.assertEqual([path.name for path in outputs.iterdir()], ["face_val_v1"])
                evaluate.assert_called_once()

    def test_face_validation_requires_explicit_fixed_name(self) -> None:
        import yaml

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data.yaml"
            recipe = {"path": root.as_posix(), "train": "images/train", "val": "images/val", "names": {0: "face"}}
            data.write_text(yaml.safe_dump(recipe), encoding="utf-8")
            folder = root / "images" / "val"
            folder.mkdir(parents=True)
            (folder / "sample.jpg").touch()
            weights = root / "best.pt"
            weights.write_bytes(b"fake checkpoint")
            outputs = root / "reports"
            base = {"face_train": {"data": str(data), "device": "cpu", "batch": 4},
                    "face_val": {"weights": str(weights), "project": str(outputs)}}
            args = ["val", "--stage", "face"]
            with (
                patch.object(face_validation, "write_recipe"),
                patch.object(face_validation, "local_caches"),
                patch.object(face_validation, "evaluate") as evaluate,
                patch("scripts.face_stage.fit_face_model"),
            ):
                for local, needle in (
                    (base, "Specify --name or set a fixed face_val.name"),
                    ({**base, "face_val": {**base["face_val"], "name": "auto"}},
                     "Automatic face numbering is disabled"),
                ):
                    errors = io.StringIO()
                    with (
                        patch.object(val, "load_local", return_value=local),
                        patch("sys.argv", args),
                        contextlib.redirect_stderr(errors),
                        self.assertRaises(SystemExit),
                    ):
                        val.main()
                    self.assertIn(needle, errors.getvalue())
                    self.assertFalse(outputs.exists())
                with (
                    patch.object(val, "load_local", return_value=base),
                    patch("sys.argv", [*args, "--name", "face_val_fixed"]),
                    contextlib.redirect_stdout(io.StringIO()) as stdout,
                ):
                    val.main()
                self.assertEqual(
                    json.loads(stdout.getvalue())["results"], str(outputs / "face_val_fixed")
                )
                self.assertFalse(outputs.exists())
                errors = io.StringIO()
                for bad_name, needle in (
                    ("../bad", "letters, digits, underscores and hyphens"),
                    ("CON", "Windows reserved device name"),
                ):
                    with (
                        patch.object(val, "load_local", return_value=base),
                        patch("sys.argv", [*args, "--name", bad_name]),
                        contextlib.redirect_stderr(errors),
                        self.assertRaises(SystemExit),
                    ):
                        val.main()
                    self.assertIn(needle, errors.getvalue())
                self.assertFalse(outputs.exists())
                evaluate.assert_not_called()

    def test_new_layout_inherits_face_train_data_source_and_only_val_split(self) -> None:
        from scripts import face_stage
        from test_face_stage import build_new_layout_fixture

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = build_new_layout_fixture(root)
            data_yaml = fixture["data_yaml"]
            source = fixture["source"]
            assert isinstance(data_yaml, Path) and isinstance(source, Path)
            before = data_yaml.read_bytes()
            weights = root / "best.pt"
            weights.write_bytes(b"fake checkpoint")
            outputs = root / "reports"
            local = {
                "face_train": {"data": str(data_yaml), "source": str(source), "device": "cpu", "batch": 4},
                "face_val": {"weights": str(weights), "project": str(outputs), "name": "face_val_new"},
            }
            args = ["val", "--stage", "face", "--batch", "2"]
            values = {"precision": 0.9, "recall": 0.8, "map50": 0.85, "map50_95": 0.7}
            self.assertEqual(face_validation.SOURCE, "dataset/originals")
            with (
                patch.object(val, "load_local", return_value=local),
                patch.object(face_validation, "local_caches"),
                patch.object(face_validation, "evaluate", return_value=values) as evaluate,
                patch("scripts.face_stage.fit_face_model") as train,
            ):
                with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()) as stdout:
                    val.main()
                plan = json.loads(stdout.getvalue())
                self.assertEqual(
                    (plan["split"], plan["batch"], plan["device"], plan["images"], plan["name"]),
                    ("val", 2, "cpu", 45, "face_val_new"),
                )
                self.assertEqual(plan["data"], str(data_yaml.resolve()))
                self.assertEqual(plan["source"], str(source.resolve()))
                self.assertFalse(outputs.exists())
                evaluate.assert_not_called()
                self.assertEqual(data_yaml.read_bytes(), before)

                with patch("sys.argv", [*args, "--start"]), contextlib.redirect_stdout(io.StringIO()):
                    val.main()
                evaluate.assert_called_once()
                self.assertEqual(evaluate.call_args.args[1], data_yaml.resolve())
                self.assertEqual(evaluate.call_args.kwargs["batch"], 2)
                self.assertEqual(
                    json.loads((outputs / "face_val_new" / "metrics.json").read_text())["metrics"], values
                )
                train.assert_not_called()
                self.assertEqual(data_yaml.read_bytes(), before)
                self.assertFalse((data_yaml.parent / "review.csv").exists())
                self.assertFalse((data_yaml.parent / "images" / "test").exists())

    def test_new_layout_validation_rejects_unapproved_review_evidence(self) -> None:
        from test_face_stage import build_new_layout_fixture, rewrite_metadata

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = build_new_layout_fixture(root)
            data_yaml = fixture["data_yaml"]
            source = fixture["source"]
            dataset = fixture["dataset"]
            assert isinstance(data_yaml, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            manifest_path = "metadata/faces_labels_manifest.json"
            manifest = json.loads((dataset / manifest_path).read_text(encoding="utf-8"))
            manifest["records"][0]["review_status"] = "pending"
            rewrite_metadata(fixture, manifest_path, json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
            weights = root / "best.pt"
            weights.write_bytes(b"fake checkpoint")
            outputs = root / "reports"
            local = {
                "face_train": {"data": str(data_yaml), "source": str(source), "device": "cpu", "batch": 4},
                "face_val": {"weights": str(weights), "project": str(outputs), "name": "face_val_bad"},
            }
            with (
                patch.object(val, "load_local", return_value=local),
                patch.object(face_validation, "local_caches"),
                patch.object(face_validation, "evaluate") as evaluate,
                patch("scripts.face_stage.fit_face_model"),
            ):
                errors = io.StringIO()
                with (
                    patch("sys.argv", ["val", "--stage", "face"]),
                    contextlib.redirect_stderr(errors),
                    self.assertRaises(SystemExit),
                ):
                    val.main()
                self.assertIn("not approved", errors.getvalue())
                self.assertFalse(outputs.exists())
                evaluate.assert_not_called()
