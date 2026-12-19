from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.face_stage import check_review, label_count, split_images, yolo_label


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rewrite_metadata(fixture: dict[str, object], relative: str, data: bytes) -> None:
    dataset = fixture["dataset"]
    metadata = fixture["metadata"]
    assert isinstance(dataset, Path) and isinstance(metadata, Path)
    path = dataset / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    checksums_path = metadata / "checksums.json"
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    checksums["files"][relative] = {"sha256": _sha256_bytes(data), "bytes": len(data)}
    checksums_path.write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")


def build_new_layout_fixture(root: Path) -> dict[str, object]:
    dataset = root / "dataset"
    faces = dataset / "faces"
    source = dataset / "originals"
    metadata = dataset / "metadata"
    for split in ("train", "val"):
        (faces / "images" / split).mkdir(parents=True)
        (faces / "labels" / split).mkdir(parents=True)
    (source / "images").mkdir(parents=True)
    metadata.mkdir(parents=True)
    (source / "sources.csv").write_text("uid,sha256\n", encoding="utf-8")
    (source / "licenses.json").write_text("{}", encoding="utf-8")
    data_yaml_text = "path: .\r\ntrain: images/train\r\nval: images/val\r\nnames:\r\n  0: face\r\n"
    data_bytes = data_yaml_text.encode("utf-8")
    (faces / "data.yaml").write_bytes(data_bytes)
    data_sha = _sha256_bytes(data_bytes)
    box_strings = ["0.50000000", "0.40000000", "0.20000000", "0.30000000"]
    box = [0.5, 0.4, 0.2, 0.3]
    label_text = "0 " + " ".join(box_strings) + "\r\n"
    label_bytes = label_text.encode("utf-8")
    label_sha = _sha256_bytes(label_bytes)
    review_path = "dataset/processed/face_detect_v1/review.csv"
    review_sha = "a" * 64
    source_data_sha = "b" * 64
    records: list[dict[str, object]] = []
    mapping: list[dict[str, object]] = []
    for index in range(255):
        split = "train" if index < 210 else "val"
        image_name = f"{index:04d}.jpg"
        label_name = f"{index:04d}.txt"
        image_bytes = f"face-image-{index}".encode("utf-8")
        image_sha = _sha256_bytes(image_bytes)
        original_name = f"{image_sha}.jpg"
        original_path = source / "images" / original_name
        original_path.write_bytes(image_bytes)
        image_path = faces / "images" / split / image_name
        os.link(original_path, image_path)
        (faces / "labels" / split / label_name).write_bytes(label_bytes)
        uid = f"HY4-F-{index}"
        key = f"base:frozen_course300:{index}"
        canonical = f"dataset/originals/images/{original_name}"
        records.append({
            "uid": uid,
            "key": key,
            "split": split,
            "image_filename": image_name,
            "label_filename": label_name,
            "source_label_path": f"dataset/processed/face_detect_v1/labels/{split}/{label_name}",
            "target_label_path": f"dataset/faces/labels/{split}/{label_name}",
            "source_label_bytes": len(label_bytes),
            "source_sha256": label_sha,
            "target_sha256_expected": label_sha,
            "class_id": 0,
            "class_name": "face",
            "box_normalized_xywh": box,
            "box_normalized_xywh_strings": box_strings,
            "label_content": label_text,
            "line_ending": "\\r\\n",
            "is_frozen_course300": True,
            "original": {
                "uid": uid,
                "sha256": image_sha,
                "canonical_path": canonical,
                "current_stable_path": f"dataset/processed/course300_20261216/{split}/0000.jpg",
            },
            "action": "copy_bytes_verify_sha256",
            "review_status": "approved",
        })
        mapping.append({
            "schema": "faces_mapping_v2",
            "uid": uid,
            "key": key,
            "split": split,
            "filename": image_name,
            "label_filename": label_name,
            "stem": Path(image_name).stem,
            "original": {
                "canonical_path": canonical,
                "sha256": image_sha,
                "bytes": len(image_bytes),
                "ext": ".jpg",
            },
            "face_detect_source": {
                "dataset": "dataset/processed/face_detect_v1",
                "image_path": f"dataset/processed/face_detect_v1/images/{split}/{image_name}",
                "image_sha256": image_sha,
                "image_bytes": len(image_bytes),
                "label_path": f"dataset/processed/face_detect_v1/labels/{split}/{label_name}",
                "label_sha256": label_sha,
                "label_bytes": len(label_bytes),
                "label_content": label_text,
                "data_yaml_path": "dataset/processed/face_detect_v1/data.yaml",
                "data_yaml_sha256": source_data_sha,
                "review_csv_path": review_path,
                "review_status": "approved",
                "suggested_faces": "1",
            },
            "faces": {
                "target_image_path": f"dataset/faces/images/{split}/{image_name}",
                "target_image_sha256_expected": image_sha,
                "target_image_bytes_expected": len(image_bytes),
                "image_action": "hardlink_canonical_original",
                "image_link_source_target_path": canonical,
                "image_samefile_with_original_expected": True,
                "target_label_path": f"dataset/faces/labels/{split}/{label_name}",
                "target_label_sha256_expected": label_sha,
                "label_action": "copy_bytes_verify_sha256",
                "label_class_id": 0,
                "label_class_name": "face",
                "label_kind": "real_face_box_class0",
            },
            "face_label": {
                "class_id": 0,
                "class_name": "face",
                "box_normalized_xywh": box,
                "box_normalized_xywh_strings": box_strings,
                "is_whole_image_marker": False,
                "is_real_face_box": True,
            },
        })
    manifest = {
        "schema": "dataset_faces_labels_manifest_v2",
        "target_dataset": "dataset/faces",
        "source_dataset": "dataset/processed/face_detect_v1",
        "source_manifest_and_evidence": {
            "data_yaml": {
                "path": "dataset/processed/face_detect_v1/data.yaml",
                "exists": True,
                "bytes": 119,
                "sha256": source_data_sha,
            },
            "review_csv": {
                "path": review_path,
                "exists": True,
                "bytes": 6894,
                "sha256": review_sha,
            },
        },
        "data_yaml": {
            "source_path": "dataset/processed/face_detect_v1/data.yaml",
            "source_sha256": source_data_sha,
            "source_has_absolute_path": True,
            "source_absolute_path_not_copied": True,
            "target_path": "dataset/faces/data.yaml",
            "target_sha256_expected": data_sha,
            "target_bytes": len(data_bytes),
            "target_content": data_yaml_text,
            "action": "write_relative_path_yaml_verify_sha256",
            "relative_path_only": True,
            "test_partition": None,
            "no_empty_test_directory": True,
        },
        "class_order": [{"id": 0, "name": "face"}],
        "labels_are_real_face_boxes": True,
        "labels_are_not_goggles_markers": True,
        "summary": {
            "total_labels": 255,
            "by_split": {"train": 210, "val": 45},
            "by_class_id": {"0": 255},
            "by_class_name": {"face": 255},
            "nonempty_labels": 255,
            "boxes_per_file": {"1": 255},
            "boxes_total": 255,
            "review_status": {"approved": 255},
            "no_test_split": True,
            "source_images_sha_recomputed_matches_course300": 255,
        },
        "integrity": {
            "source_label_files_exist": 255,
            "source_label_sha_recomputed_matched": 255,
            "source_labels_one_line_class0_face": 255,
            "source_label_boxes_valid_normalized_xywh": 255,
            "full_image_marker_labels": 0,
            "targets_planned_not_yet_created": True,
        },
        "records": records,
    }
    derived = {
        "evidence_files_sha256": {
            review_path: {"path": review_path, "exists": True, "bytes": 6894, "sha256": review_sha},
        },
        "faces_view_relation": {
            "images": 255,
            "labels": 255,
            "splits": {"train": 210, "val": 45, "test": 0},
            "no_test_partition": True,
            "no_empty_test_directory": True,
            "class_order": [{"id": 0, "name": "face"}],
            "data_yaml_target_sha256": data_sha,
        },
    }
    versions = {
        "active_versions": {
            "face_detect_v1": {
                "version_id": "face_detect_v1",
                "kind": "face_detection_dataset",
                "status": "frozen_source_online_in_faces",
                "logical_counts": {
                    "images": 255,
                    "labels": 255,
                    "train": 210,
                    "val": 45,
                    "test": None,
                    "class_order": {"0": "face"},
                },
                "targets": {
                    "images": "dataset/faces/images/{train,val}/",
                    "labels": "dataset/faces/labels/{train,val}/",
                    "data_yaml": "dataset/faces/data.yaml",
                },
            },
        },
    }
    metadata_blobs = {
        "metadata/versions.json": json.dumps(versions, ensure_ascii=False, indent=2).encode("utf-8"),
        "metadata/faces_labels_manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        "metadata/faces_mapping.jsonl": (
            "\n".join(json.dumps(item, ensure_ascii=False) for item in mapping) + "\n"
        ).encode("utf-8"),
        "metadata/derived_relations.json": json.dumps(derived, ensure_ascii=False, indent=2).encode("utf-8"),
    }
    for relative, data in metadata_blobs.items():
        path = dataset / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    files: dict[str, dict[str, object]] = {}
    for path in sorted(faces.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            files[path.relative_to(dataset).as_posix()] = {
                "sha256": _sha256_bytes(data),
                "bytes": len(data),
            }
    for relative, data in metadata_blobs.items():
        files[relative] = {"sha256": _sha256_bytes(data), "bytes": len(data)}
    checksums = {"schema": "dataset_checksums_v1", "files": files}
    (metadata / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "dataset": dataset,
        "faces": faces,
        "source": source,
        "metadata": metadata,
        "data_yaml": faces / "data.yaml",
        "records": records,
        "mapping": mapping,
        "manifest": manifest,
        "derived": derived,
        "versions": versions,
        "checksums": checksums,
    }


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

    def test_new_layout_defaults_and_preflight_do_not_modify_frozen_dataset(self) -> None:
        import contextlib
        import io
        from unittest.mock import patch

        from scripts import face_stage, train

        self.assertEqual(face_stage.SOURCE, "dataset/originals")
        self.assertEqual(face_stage.DATASET, "dataset/faces")
        self.assertEqual(face_stage.FACE_TRAIN_DEFAULTS["data"], "dataset/faces/data.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = build_new_layout_fixture(root)
            faces = fixture["faces"]
            source = fixture["source"]
            data_yaml = fixture["data_yaml"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(data_yaml, Path)
            before = data_yaml.read_bytes()
            local = {
                "face_train": {
                    "data": str(data_yaml),
                    "source": str(source),
                    "project": str(root / "runs"),
                    "name": "face_probe",
                },
            }
            with (
                patch.object(train, "load_local", return_value=local),
                patch.object(face_stage, "fit_face_model") as fit,
                patch("sys.argv", ["train", "--stage", "face"]),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                train.main()
            plan = json.loads(stdout.getvalue())
            self.assertEqual(plan["data"], str(data_yaml.resolve()))
            self.assertEqual(plan["source"], str(source.resolve()))
            self.assertEqual(plan["name"], "face_probe")
            self.assertEqual(data_yaml.read_bytes(), before)
            self.assertEqual(face_stage.write_recipe(faces, source, save=True), data_yaml)
            self.assertEqual(data_yaml.read_bytes(), before)
            self.assertFalse((faces / "review.csv").exists())
            self.assertFalse((faces / "images" / "test").exists())
            self.assertFalse((faces / "labels" / "test").exists())
            self.assertFalse((root / "runs").exists())
            fit.assert_not_called()

    def test_new_layout_rejects_missing_or_unapproved_review_evidence(self) -> None:
        from scripts.face_stage import validate_new_layout

        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces = fixture["faces"]
            source = fixture["source"]
            dataset = fixture["dataset"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            manifest_path = "metadata/faces_labels_manifest.json"
            manifest = json.loads((dataset / manifest_path).read_text(encoding="utf-8"))
            manifest["records"][0]["review_status"] = "pending"
            rewrite_metadata(fixture, manifest_path, json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "not approved"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, dataset = fixture["faces"], fixture["source"], fixture["dataset"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            manifest_path = "metadata/faces_labels_manifest.json"
            manifest = json.loads((dataset / manifest_path).read_text(encoding="utf-8"))
            manifest["source_manifest_and_evidence"]["review_csv"]["sha256"] = ""
            rewrite_metadata(fixture, manifest_path, json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "review.csv evidence"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, dataset = fixture["faces"], fixture["source"], fixture["dataset"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            mapping_path = "metadata/faces_mapping.jsonl"
            items = [
                json.loads(line) for line in
                (dataset / mapping_path).read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            items[0]["face_detect_source"]["review_status"] = "pending"
            rewrite_metadata(
                fixture, mapping_path,
                ("\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n").encode("utf-8"),
            )
            with self.assertRaisesRegex(ValueError, "review/source hash binding mismatch"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, dataset = fixture["faces"], fixture["source"], fixture["dataset"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            derived_path = "metadata/derived_relations.json"
            derived = json.loads((dataset / derived_path).read_text(encoding="utf-8"))
            derived["evidence_files_sha256"]["dataset/processed/face_detect_v1/review.csv"]["sha256"] = "c" * 64
            rewrite_metadata(fixture, derived_path, json.dumps(derived, ensure_ascii=False).encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "review.csv binding mismatch"):
                validate_new_layout(faces, source)

    def test_new_layout_rejects_test_split_val_as_test_and_missing_metadata(self) -> None:
        from scripts.face_stage import validate_new_layout

        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source = fixture["faces"], fixture["source"]
            assert isinstance(faces, Path) and isinstance(source, Path)
            (faces / "images" / "test").mkdir()
            with self.assertRaisesRegex(ValueError, "no test split"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source = fixture["faces"], fixture["source"]
            assert isinstance(faces, Path) and isinstance(source, Path)
            (faces / "labels" / "test").mkdir()
            with self.assertRaisesRegex(ValueError, "no test split"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, data_yaml = fixture["faces"], fixture["source"], fixture["data_yaml"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(data_yaml, Path)
            data_yaml.write_text(
                "path: .\r\ntrain: images/train\r\nval: images/test\r\nnames:\r\n  0: face\r\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "val must be"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, data_yaml = fixture["faces"], fixture["source"], fixture["data_yaml"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(data_yaml, Path)
            data_yaml.write_text(
                "path: .\r\ntrain: images/train\r\nval: images/val\r\ntest: images/test\r\nnames:\r\n  0: face\r\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must contain only"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, metadata = fixture["faces"], fixture["source"], fixture["metadata"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(metadata, Path)
            (metadata / "checksums.json").unlink()
            with self.assertRaisesRegex(ValueError, "Missing DS-REF-01 metadata file"):
                validate_new_layout(faces, source)

    def test_new_layout_rejects_invalid_data_yaml_hash_and_box(self) -> None:
        from scripts.face_stage import validate_new_layout

        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, data_yaml = fixture["faces"], fixture["source"], fixture["data_yaml"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(data_yaml, Path)
            data_yaml.write_text(
                f"path: {faces.resolve().as_posix()}\r\ntrain: images/train\r\n"
                "val: images/val\r\nnames:\r\n  0: face\r\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "path must stay relative"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, data_yaml = fixture["faces"], fixture["source"], fixture["data_yaml"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(data_yaml, Path)
            data_yaml.write_text(
                "path: .\r\ntrain: images/train\r\nval: images/val\r\nnames:\r\n  0: goggles\r\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "only class 0: face"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, dataset = fixture["faces"], fixture["source"], fixture["dataset"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            image_path = faces / "images" / "train" / "0000.jpg"
            image_path.unlink()
            image_path.write_bytes(b"tampered-image")
            with self.assertRaisesRegex(ValueError, "checksum"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source, dataset = fixture["faces"], fixture["source"], fixture["dataset"]
            assert isinstance(faces, Path) and isinstance(source, Path) and isinstance(dataset, Path)
            manifest_path = "metadata/faces_labels_manifest.json"
            manifest = json.loads((dataset / manifest_path).read_text(encoding="utf-8"))
            manifest["records"][0]["box_normalized_xywh"] = [0.4, 0.4, 0.2, 0.3]
            rewrite_metadata(fixture, manifest_path, json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "box differs"):
                validate_new_layout(faces, source)

    def test_new_layout_rejects_duplicate_cross_split_and_bad_source_binding(self) -> None:
        from scripts.face_stage import validate_new_layout

        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source = fixture["faces"], fixture["source"]
            assert isinstance(faces, Path) and isinstance(source, Path)
            train_image = faces / "images" / "train" / "0000.jpg"
            val_image = faces / "images" / "val" / "0210.jpg"
            val_image.unlink()
            val_image.write_bytes(train_image.read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate/cross-split image content"):
                validate_new_layout(faces, source)
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source = fixture["faces"], fixture["source"]
            assert isinstance(faces, Path) and isinstance(source, Path)
            with self.assertRaisesRegex(ValueError, "requires face_train.source"):
                validate_new_layout(faces, faces.parent / "other")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_new_layout_fixture(Path(tmp))
            faces, source = fixture["faces"], fixture["source"]
            assert isinstance(faces, Path) and isinstance(source, Path)
            image_path = faces / "images" / "train" / "0000.jpg"
            original_path = source / "images" / f"{_sha256_bytes(image_path.read_bytes())}.jpg"
            self.assertTrue(image_path.samefile(original_path))
            image_path.unlink()
            image_path.write_bytes(original_path.read_bytes())
            with self.assertRaisesRegex(ValueError, "not linked to canonical original"):
                validate_new_layout(faces, source)

    def test_legacy_explicit_layout_keeps_review_and_recipe_behavior(self) -> None:
        from scripts.face_stage import write_recipe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "face_detect_v1"
            source = Path(tmp) / "course300_yolo"
            for split, content in (("train", b"train"), ("val", b"val"), ("test", b"test")):
                source_images = source / "images" / split
                source_images.mkdir(parents=True)
                (source_images / f"{split}.jpg").write_bytes(content)
            for split, content in (("train", b"train"), ("val", b"val")):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
                (root / "images" / split / f"{split}.jpg").write_bytes(content)
                (root / "labels" / split / f"{split}.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
            (root / "review.csv").write_text(
                "split,image,suggested_faces,review\n"
                "train,train.jpg,1,approved\n"
                "val,val.jpg,1,approved\n",
                encoding="utf-8",
            )
            recipe = write_recipe(root, source, save=False)
            self.assertEqual(recipe, root / "data.yaml")
            self.assertFalse((root / "data.yaml").exists())
            write_recipe(root, source, save=True)
            self.assertIn(f"path: {root.as_posix()}", (root / "data.yaml").read_text(encoding="utf-8"))
            self.assertFalse((root / "review.csv").is_symlink())
            (root / "review.csv").write_text(
                "split,image,suggested_faces,review\n"
                "train,train.jpg,1,approved\n"
                "val,val.jpg,1,pending\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Manual review incomplete"):
                write_recipe(root, source, save=False)

    def test_legacy_check_refuses_protected_dataset_writes_and_help_documents_legacy(self) -> None:
        import contextlib
        import io
        from unittest.mock import patch

        from scripts import face_stage
        from src.common import project_path

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "protected directory 'dataset'"):
                face_stage.write_recipe(
                    project_path("dataset/goggles"), Path(tmp) / "missing_source", save=True
                )
        help_parts: list[str] = []
        for command in ("check", "prepare"):
            stdout = io.StringIO()
            with (
                patch("sys.argv", ["face_stage", command, "--help"]),
                contextlib.redirect_stdout(stdout),
                self.assertRaises(SystemExit) as raised,
            ):
                face_stage.main()
            self.assertEqual(raised.exception.code, 0)
            help_parts.append(stdout.getvalue())
        help_text = "\n".join(help_parts)
        self.assertIn("dataset/originals", help_text)
        self.assertIn("dataset/faces", help_text)
        self.assertIn("Legacy", help_text)
        self.assertIn("review.csv", help_text)
        self.assertIn("weights/yolov8n-face.onnx", help_text)
