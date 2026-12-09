"""Configuration preflight tests; no model, real dataset or GPU is used."""
from __future__ import annotations

import builtins
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.common import dataset_config, load_yaml, run_directory, select_device


class EntryConfigTests(unittest.TestCase):
    def setUp(self):
        import yaml

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "配置与路径 tests"
        self.root.mkdir()
        self.data_path = self.root / "dataset.yaml"
        self.data_config = {"path": "../prepared", "train": "images/train", "val": "images/val", "test": "images/test", "names": ["class_a"]}
        self.data_path.write_text(yaml.safe_dump(self.data_config), encoding="utf-8")
        self.plan_path = self.root / "baseline.yaml"

    def test_config_duplicate_keys_are_not_silently_overwritten(self):
        for content in ("epochs: 50\nepochs: 1\n", "names:\n  0: class_a\n  0: other\n", "names:\n  0: class_a\n  false: other\n", "[a, b]: value\n"):
            self.plan_path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, "baseline.yaml"):
                load_yaml(self.plan_path)

    def test_config_invalid_yaml_has_file_context(self):
        for content in ("epochs: [broken", "[]", "null", "", "epochs: 1\n---\nepochs: 2\n"):
            self.plan_path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, "baseline.yaml"):
                load_yaml(self.plan_path)

    def test_config_unreadable_files_have_file_context(self):
        for path in (self.plan_path, self.root):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, str(path.name)):
                load_yaml(path)
        self.plan_path.write_bytes(b"\xff\xfeinvalid")
        with self.assertRaisesRegex(ValueError, "baseline.yaml"):
            load_yaml(self.plan_path)

    def test_config_yaml_aliases_and_merge_overrides_remain_supported(self):
        self.plan_path.write_text("\ufeffdefaults: &defaults\n  epochs: 50\n  batch: 8\nrun:\n  <<: *defaults\n  epochs: 3\ncopy: *defaults\nequals:\n  =: value\n", encoding="utf-8")
        loaded = load_yaml(self.plan_path)
        self.assertEqual(loaded["run"], {"epochs": 3, "batch": 8})
        self.assertEqual(loaded["copy"], {"epochs": 50, "batch": 8})
        self.assertEqual(loaded["equals"], {"=": "value"})

    def test_config_dataset_paths_reject_empty_or_non_string_values(self):
        import yaml

        for field in ("path", "train", "val", "test"):
            for value in ("", " \t", None, True, 0, [], {}):
                self.data_path.write_text(yaml.safe_dump(dict(self.data_config, **{field: value})), encoding="utf-8")
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    dataset_config(self.data_path)

    def test_config_dataset_relative_paths_are_independent_of_working_directory(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            config = dataset_config(self.data_path)
        finally:
            os.chdir(previous)
        expected = (self.root / "../prepared").resolve()
        self.assertEqual(config["path"], str(expected))
        self.assertEqual(config["train"], str(expected / "images/train"))
        self.assertEqual(config["names"], {0: "class_a"})

    def test_shared_run_name_and_device_errors_precede_side_effects(self):
        project = self.root / "runs"
        for name in ("CON", "nul", "../escape", None):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "name"):
                run_directory(project, name)
        original_import = builtins.__import__

        def without_torch(name, *args, **kwargs):
            if name == "torch":
                raise AssertionError("Invalid device imported torch")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_torch):
            with self.assertRaisesRegex(ValueError, "device"):
                select_device("cuda:0")
            self.assertEqual(select_device("cpu"), "cpu")
        self.assertFalse(project.exists())
