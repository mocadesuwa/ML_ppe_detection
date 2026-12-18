from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.face_stage import check_review, label_count, split_images, yolo_label


class FaceStageTests(unittest.TestCase):
    def test_normalized_face_box_and_invalid_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            label = yolo_label((300, 200, 500, 440), 1000, 800)
            self.assertEqual(label, "0 0.40000000 0.40000000 0.20000000 0.30000000")
            path.write_text(label, encoding="utf-8")
            self.assertEqual(label_count(path), 1)
            path.write_text("", encoding="utf-8")
            self.assertEqual(label_count(path), 0)
            for bad in ("1 0.5 0.5 1 1", "0 0.1 0.5 1 1", "0 nan 0.5 1 1"):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    label_count(path)

    def test_review_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for status in ("pending", "approved"):
                (root / "review.csv").write_text(
                    f"split,image,suggested_faces,review\ntrain,1.jpg,1,{status}\n",
                    encoding="utf-8",
                )
                if status == "pending":
                    with self.assertRaisesRegex(ValueError, "Manual review incomplete"):
                        check_review(root, {("train", "1.jpg")})
                else:
                    check_review(root, {("train", "1.jpg")})

    def test_heldout_hash_overlap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, data in (("train", b"a"), ("val", b"b"), ("test", b"a")):
                folder = root / "images" / split
                folder.mkdir(parents=True)
                (folder / f"{split}.jpg").write_bytes(data)
            with self.assertRaisesRegex(ValueError, "overlap"):
                split_images(root)


    def test_face_training_requires_explicit_fixed_name(self) -> None:
        import contextlib
        import io
        import json
        from unittest.mock import patch

        from scripts import face_stage, train

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "face_runs"
            with (
                patch.object(face_stage, "write_recipe"),
                patch.object(face_stage, "local_caches"),
                patch.object(face_stage, "fit_face_model") as fit,
            ):
                cases = (
                    ({"face_train": {"project": str(project)}}, "Specify --name or set a fixed face_train.name"),
                    (
                        {"face_train": {"project": str(project), "name": "auto"}},
                        "Automatic face numbering is disabled",
                    ),
                )
                for local, needle in cases:
                    errors = io.StringIO()
                    with (
                        patch.object(train, "load_local", return_value=local),
                        patch("sys.argv", ["train", "--stage", "face"]),
                        contextlib.redirect_stderr(errors),
                        self.assertRaises(SystemExit),
                    ):
                        train.main()
                    self.assertIn(needle, errors.getvalue())
                    self.assertFalse(project.exists())
                fixed = {"face_train": {"project": str(project), "name": "face_formal_v1"}}
                with (
                    patch.object(train, "load_local", return_value=fixed),
                    patch("sys.argv", ["train", "--stage", "face"]),
                    contextlib.redirect_stdout(io.StringIO()) as stdout,
                ):
                    train.main()
                self.assertEqual(json.loads(stdout.getvalue())["name"], "face_formal_v1")
                self.assertFalse(project.exists())
                errors = io.StringIO()
                with (
                    patch.object(train, "load_local", return_value=fixed),
                    patch("sys.argv", ["train", "--stage", "face", "--name", "../bad"]),
                    contextlib.redirect_stderr(errors),
                    self.assertRaises(SystemExit),
                ):
                    train.main()
                self.assertIn("letters, digits, underscores and hyphens", errors.getvalue())
                self.assertFalse(project.exists())
                fit.assert_not_called()

    def test_unified_face_entry_requires_start_and_only_uses_face_overrides(self) -> None:
        import contextlib
        import io
        import json
        from unittest.mock import patch

        from scripts import face_stage, local_config, train

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            local = {
                "train": {"epochs": 55}, "experiment": "not_face", "device": "cpu", "seed": "random",
                "face_train": {"project": str(output), "epochs": 7},
            }
            with (
                patch.object(train, "load_local", return_value=local),
                patch.object(local_config.secrets, "randbits", side_effect=[123, 456, 789]) as draw,
                patch.object(face_stage, "write_recipe") as recipe,
                patch.object(face_stage, "select_device", return_value=0) as device,
                patch.object(face_stage, "local_caches"),
                patch.object(face_stage, "fit_face_model") as fit,
            ):
                argv = ["train", "--stage", "face", "--name", "face_unit", "--epochs", "3"]
                with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()) as stdout:
                    train.main()
                plan = json.loads(stdout.getvalue())
                self.assertEqual((plan["stage"], plan["name"], plan["epochs"], plan["device"]),
                                 ("face", "face_unit", 3, "0"))
                self.assertEqual((plan["model"], plan["batch"], plan["imgsz"], plan["seed"]), ("yolov8n.pt", 4, 640, 123))
                draw.assert_called_once_with(31)
                with patch("sys.argv", [*argv, "--seed", "42"]), contextlib.redirect_stdout(io.StringIO()) as fixed:
                    train.main()
                self.assertEqual(json.loads(fixed.getvalue())["seed"], 42)
                draw.assert_called_once_with(31)
                self.assertEqual(recipe.call_args.kwargs, {"save": False})
                fit.assert_not_called()
                device.assert_not_called()
                self.assertFalse((output / "face_unit").exists())

                with patch("sys.argv", [*argv, "--start"]), contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                self.assertEqual(recipe.call_args.kwargs, {})
                model, options = fit.call_args.args
                self.assertEqual((model, options["epochs"], options["device"]), ("yolov8n.pt", 3, 0))
                self.assertEqual(fit.call_count, 2)
                smoke, formal = [call.args for call in fit.call_args_list]
                self.assertEqual((smoke[0], formal[0]), ("yolov8n.pt", "yolov8n.pt"))
                self.assertEqual((smoke[1]["name"], smoke[1]["epochs"]), ("smoke", 2))
                self.assertEqual((formal[1]["name"], formal[1]["epochs"]), ("formal", 3))
                self.assertEqual(smoke[1]["project"], formal[1]["project"])
                self.assertEqual((smoke[1]["seed"], formal[1]["seed"]), (456, 456))
                self.assertEqual(draw.call_count, 2)
                self.assertNotIn("smoke_epochs", smoke[1])

                fit.reset_mock()
                fit.side_effect = RuntimeError("smoke failed")
                with (
                    patch("sys.argv", [*argv, "--name", "face_failure", "--start"]),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    train.main()
                fit.assert_called_once()
                self.assertEqual(fit.call_args.args[1]["name"], "smoke")
