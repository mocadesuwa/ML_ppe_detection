"""Guard Round5 preregistration schema, split boundaries and one-shot test ledger."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts import r5_preregistration as prereg


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PreregistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root / "config.yaml"
        self.config.write_text("name: course1000_r5_e07_augment_v1_s42\nepochs: 50\n", encoding="utf-8")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"schema_version": "test", "records": []}), encoding="utf-8")
        self.initial = self.root / "initial.pt"
        self.initial.write_bytes(b"initial-weights")
        self.candidate = self.root / "candidate-best.pt"
        self.candidate.write_bytes(b"candidate-weights")
        self.criteria = [
            {
                "metric": "end_to_end_correct",
                "operator": ">=",
                "value": 135,
                "split": "course1000_val",
                "denominator": 150,
                "description": "val end-to-end >= 135/150",
            },
            {
                "metric": "not_wearing_false_positive",
                "operator": "<=",
                "value": 4,
                "split": "course1000_val",
                "denominator": 89,
            },
        ]
        self.ledger = self.root / "test_eval_ledger.jsonl"
        self.results_root = self.root / "results"
        self.eval_dir = self.root / "evals" / "eval_test"

    def build(self, name: str = "course1000_r5_e07_augment_v1_s42", seed: int | None = 42, **overrides):
        kwargs = {
            "experiment_name": name,
            "seed": seed,
            "config_path": self.config,
            "data_version": "course1000_v1_20261219",
            "data_manifest_path": self.manifest,
            "selected_criteria": self.criteria,
            "initial_weights_path": self.initial,
            "candidate_weights_path": self.candidate,
            "created_at_beijing": "2026-12-19T12:00:00+08:00",
            "notes": "unit-test preregistration",
        }
        kwargs.update(overrides)
        return prereg.build_preregistration(**kwargs)

    def write_record(self, record, filename: str = "prereg.json") -> Path:
        path = self.root / filename
        prereg.write_preregistration(path, record)
        return path

    def claim(self, prereg_path: Path, *, eval_dir: Path | None = None, split: str = "test", **overrides):
        kwargs = {
            "eval_dir": eval_dir or self.eval_dir,
            "split": split,
            "config_snapshot_path": self.config,
            "data_manifest_path": self.manifest,
            "weights_path": self.candidate,
            "ledger_path": self.ledger,
            "results_root": self.results_root,
            "base": self.root,
        }
        kwargs.update(overrides)
        return prereg.claim_test_evaluation(prereg_path, **kwargs)

    # ----------------------------- naming -----------------------------

    def test_explicit_names_and_seed_suffix_validation(self) -> None:
        accepted = (
            "course1000_r5_e07_augment_v1_s42",
            "course1000_r5_e08_crop_s0",
            "course1000_r5_e09_hard_oof_v1_s123",
            "course1000_r5_e10_reverse_policy_v1_s777",
            "course1000_r5_e11_gate_rules_v2_s42",
            "course1000_r5_e12_combo_v1_s123",
            "course1000_r5_e07_s42",
        )
        for name in accepted:
            with self.subTest(name=name):
                allow_e08 = "_e08_" in name
                self.assertEqual(prereg.validate_experiment_name(name, allow_e08=allow_e08), name)
                parsed = prereg.parse_experiment_name(name, allow_e08=allow_e08)
                self.assertTrue(parsed["experiment_name"].endswith(f"_s{parsed['seed_suffix']}"))
        rejected = (
            "auto",
            "debug",
            "course1000_r5_e07_debug_s42",
            "",
            " course1000_r5_e07_augment_v1_s42",
            "course1000_r5_e07_augment_v1_s42 ",
            "course1000_r5_e07_augment_v1",
            "course1000_r5_e07_augment_v1_S42",
            "course1000_r5_e07_augment_v1_s-1",
            "course1000_r5_e07_augment_v1_s042",
            "course1000_r5_e07_augment_v1_s",
            "course1000_r5_e01_baseline",
            "course1000_r5_e13_x_s42",
            "course1000_r5_e07_bad name_s42",
            "../course1000_r5_e07_augment_v1_s42",
            "course1000_r5_e07__s42\n",
        )
        for name in rejected:
            with self.subTest(name=name), self.assertRaises(ValueError):
                prereg.validate_experiment_name(name)
        with self.assertRaisesRegex(ValueError, "E08"):
            prereg.validate_experiment_name("course1000_r5_e08_crop_s42")
        self.assertEqual(
            prereg.validate_seed_suffix("course1000_r5_e07_augment_v1_s42", 42)["stage"], "E07"
        )
        with self.assertRaisesRegex(ValueError, "seed suffix"):
            prereg.validate_seed_suffix("course1000_r5_e07_augment_v1_s42", 123)
        for bad_seed in (-1, True, "42", 42.0):
            with self.subTest(bad_seed=bad_seed), self.assertRaises(ValueError):
                prereg.validate_seed_suffix("course1000_r5_e07_augment_v1_s42", bad_seed)

    # ----------------------------- build / validate -----------------------------

    def test_build_create_and_immutability(self) -> None:
        record = self.build()
        validated = prereg.validate_preregistration(record, require_candidate_weights=True, require_final=True)
        self.assertEqual(validated["schema_version"], prereg.SCHEMA_VERSION)
        self.assertEqual(record["experiment_id"], "E07")
        self.assertEqual(record["seed"], 42)
        self.assertEqual(record["config_snapshot_sha256"], sha(self.config))
        self.assertEqual(record["data_manifest_sha256"], sha(self.manifest))
        self.assertEqual(record["thresholds"], {"wearing_confidence": 0.70, "not_wearing_confidence": 0.50})
        self.assertEqual(record["weights"]["initial_weights"], {"path": str(self.initial), "sha256": sha(self.initial)})
        self.assertEqual(record["weights"]["candidate_weights"]["sha256"], sha(self.candidate))
        self.assertEqual(record["created_at_beijing"], "2026-12-19T12:00:00+08:00")
        self.assertIs(record["test_split_policy"]["one_shot"], True)
        self.assertIs(record["test_split_policy"]["allow_test_tuning"], False)
        self.assertEqual(record["test_split_policy"]["evaluation_split"], "test")
        self.assertEqual(record["selected_criteria"][0]["metric"], "end_to_end_correct")

        out = self.root / "immutable.json"
        created = prereg.create_preregistration(
            out,
            experiment_name="course1000_r5_e07_augment_v1_s42",
            seed=42,
            config_path=self.config,
            data_version="course1000_v1_20261219",
            data_manifest_path=self.manifest,
            derived_training_manifest_path=self.manifest,
            source_frozen_manifest_sha256=sha(self.manifest),
            selected_criteria=self.criteria,
            initial_weights_path=self.initial,
            candidate_weights_path=self.candidate,
            created_at_beijing="2026-12-19T12:00:00+08:00",
            notes="immutable test",
        )
        self.assertTrue(out.is_file())
        self.assertEqual(json.loads(out.read_text(encoding="utf-8")), created)
        with self.assertRaises(FileExistsError):
            prereg.write_preregistration(out, record)
        with self.assertRaises(FileExistsError):
            prereg.create_preregistration(
                out,
                experiment_name="course1000_r5_e07_augment_v1_s42",
                config_path=self.config,
                data_version="course1000_v1_20261219",
                data_manifest_path=self.manifest,
                selected_criteria=self.criteria,
                initial_weights_path=self.initial,
            )

    def test_build_requires_matching_bound_artifacts(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.build(config_snapshot_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.build(data_manifest_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.build(initial_weights={"path": str(self.initial), "sha256": "0" * 64})
        with self.assertRaises(ValueError):
            self.build(selected_criteria=[])
        with self.assertRaises(ValueError):
            self.build(extra_fields={"seed": 999})
        with self.assertRaises(ValueError):
            self.build(name="course1000_r5_e07_augment_v1_s42", seed=123)
        with self.assertRaises(ValueError):
            self.build(name="course1000_r5_e08_crop_s42", seed=42)
        with self.assertRaises(FileNotFoundError):
            self.build(config_path=self.root / "missing.yaml")

    def test_invalid_schema_fields_are_rejected(self) -> None:
        base = self.build()
        cases: list[tuple[str, dict]] = [
            ("schema", {"schema_version": "wrong"}),
            ("experiment_name", {"experiment_name": "auto"}),
            ("experiment_id", {"experiment_id": "E08"}),
            ("seed_mismatch", {"seed": 123}),
            ("seed_bool", {"seed": True}),
            ("config_sha", {"config_snapshot_sha256": "ABC"}),
            ("data_version", {"data_version": ""}),
            ("manifest_sha", {"data_manifest_sha256": "0" * 63}),
            ("derived_sha", {"derived_training_manifest_sha256": "zz"}),
            ("thresholds_missing", {"thresholds": {"wearing_confidence": 0.7}}),
            ("thresholds_tuned", {"thresholds": {"wearing_confidence": 0.71, "not_wearing_confidence": 0.5}}),
            ("thresholds_extra", {"thresholds": {"wearing_confidence": 0.7, "not_wearing_confidence": 0.5, "x": 1}}),
            ("thresholds_bool", {"thresholds": {"wearing_confidence": True, "not_wearing_confidence": 0.5}}),
            ("criteria_empty", {"selected_criteria": []}),
            ("criteria_not_list", {"selected_criteria": {"metric": "x"}}),
            ("criteria_operator", {"selected_criteria": [{"metric": "x", "operator": "~=", "value": 1}]}),
            ("criteria_value", {"selected_criteria": [{"metric": "x", "operator": ">=", "value": True}]}),
            ("weights_missing", {"weights": {"candidate_weights": None}}),
            ("weights_bad_sha", {"weights": {"initial_weights": {"path": "a", "sha256": "bad"}, "candidate_weights": None}}),
            ("weights_bad_candidate", {"weights": {"initial_weights": {"path": "a", "sha256": "0" * 64}, "candidate_weights": {"path": "", "sha256": "0" * 64}}}),
            ("created_naive", {"created_at_beijing": "2026-12-19T12:00:00"}),
            ("created_utc", {"created_at_beijing": "2026-12-19T04:00:00+00:00"}),
            ("created_bad", {"created_at_beijing": "not-a-date"}),
            ("policy_missing", {"test_split_policy": {}}),
            ("policy_one_shot_false", {"test_split_policy": {**base["test_split_policy"], "one_shot": False}}),
            ("policy_one_shot_int", {"test_split_policy": {**base["test_split_policy"], "one_shot": 1}}),
            ("policy_tuning", {"test_split_policy": {**base["test_split_policy"], "allow_test_tuning": True}}),
            ("policy_seed_select", {"test_split_policy": {**base["test_split_policy"], "allow_test_seed_selection": True}}),
            ("policy_split_dev", {"test_split_policy": {**base["test_split_policy"], "evaluation_split": "val"}}),
            ("notes_type", {"notes": 123}),
        ]
        for label, change in cases:
            with self.subTest(label=label):
                record = copy.deepcopy(base)
                record.update(change)
                with self.assertRaises(ValueError):
                    prereg.validate_preregistration(record)

    # ----------------------------- split boundary -----------------------------

    def test_split_boundary_guards_separate_dev_and_test_holdout(self) -> None:
        self.assertEqual(prereg.split_group("train"), "train_val_dev")
        self.assertEqual(prereg.split_group("dev"), "train_val_dev")
        self.assertEqual(prereg.split_group("test"), "test_holdout")
        self.assertEqual(prereg.split_group("holdout"), "test_holdout")
        with self.assertRaises(ValueError):
            prereg.split_group("unknown")
        for usage, allowed in (
            ("train_only", {"train"}),
            ("val_only", {"val"}),
            ("dev_only", {"dev"}),
            ("val_or_dev", {"val", "dev"}),
            ("train_val_dev", {"train", "val", "dev"}),
            ("test_only", {"test"}),
            ("holdout_only", {"holdout"}),
            ("test_acceptance", {"test", "holdout"}),
        ):
            for split in ("train", "val", "dev", "test", "holdout"):
                with self.subTest(usage=usage, split=split):
                    if split in allowed:
                        self.assertEqual(prereg.validate_split_boundary(split, usage=usage), split)
                    else:
                        with self.assertRaisesRegex(ValueError, "Split boundary"):
                            prereg.validate_split_boundary(split, usage=usage)
        with self.assertRaises(ValueError):
            prereg.validate_split_boundary("train", usage="nope")
        with self.assertRaises(ValueError):
            prereg.validate_split_boundary("mystery", usage="train_only")

        rows = [{"split": "train"}, {"split": "val"}, {"split": "train"}]
        self.assertEqual(
            prereg.assert_manifest_split_boundary(rows, usage="train_val_dev"),
            {"train": 2, "val": 1},
        )
        with self.assertRaisesRegex(ValueError, "Split boundary"):
            prereg.assert_manifest_split_boundary([{"split": "train"}, {"split": "test"}], usage="train_val_dev")
        with self.assertRaisesRegex(ValueError, "Split boundary"):
            prereg.assert_manifest_split_boundary([{"split": "holdout"}], usage="train_only")
        self.assertEqual(
            prereg.assert_manifest_split_boundary(
                [{"split": "test"}, {"split": "holdout"}], usage="test_acceptance"
            ),
            {"test": 1, "holdout": 1},
        )
        with self.assertRaises(ValueError):
            prereg.assert_manifest_split_boundary([], usage="train_only")
        self.assertEqual(
            prereg.assert_manifest_split_boundary([], usage="train_only", require_nonempty=False), {}
        )
        with self.assertRaises(ValueError):
            prereg.assert_manifest_split_boundary([{"other": "train"}], usage="train_only")

    # ----------------------------- one-shot claim / ledger -----------------------------

    def test_claim_test_evaluation_is_once_only_and_ledger_append_only(self) -> None:
        first_path = self.write_record(self.build(), "first.json")
        entry = self.claim(first_path)
        self.assertEqual(entry["event"], "test_evaluation_claimed")
        self.assertEqual(entry["experiment_name"], "course1000_r5_e07_augment_v1_s42")
        self.assertEqual(entry["seed"], 42)
        self.assertEqual(entry["split"], "test")
        self.assertIs(entry["one_shot"], True)
        self.assertIs(entry["test_used_for_selection"], False)
        self.assertEqual(entry["candidate_weights_sha256"], sha(self.candidate))
        self.assertEqual(entry["preregistration_sha256"], sha(first_path))
        self.assertFalse(self.eval_dir.exists())
        lines = self.ledger.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        first_line = lines[0]

        with self.assertRaisesRegex(prereg.PreregistrationError, "already recorded once"):
            self.claim(first_path, eval_dir=self.root / "evals" / "eval_test_second")
        with self.assertRaisesRegex(prereg.PreregistrationError, "already recorded once"):
            self.claim(first_path)
        self.assertEqual(self.ledger.read_text(encoding="utf-8").splitlines(), [first_line])

        second_record = self.build(name="course1000_r5_e07_augment_v1_s123", seed=123)
        second_path = self.write_record(second_record, "second.json")
        before_bytes = self.ledger.read_bytes()
        second_entry = self.claim(second_path, eval_dir=self.root / "evals" / "eval_test_123")
        self.assertEqual(second_entry["seed"], 123)
        after_bytes = self.ledger.read_bytes()
        self.assertTrue(after_bytes.startswith(before_bytes))
        self.assertEqual(len(after_bytes.splitlines()), 2)
        loaded = prereg.load_ledger(self.ledger)
        self.assertEqual([item["seed"] for item in loaded], [42, 123])
        duplicate_ledger = self.root / "duplicate.jsonl"
        duplicate_ledger.write_text("\n".join(lines * 2) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prereg.load_ledger(duplicate_ledger)

    def test_claim_refuses_existing_directories_missing_or_mismatched_records(self) -> None:
        record = self.build(name="course1000_r5_e07_augment_v1_s777", seed=777)
        prereg_path = self.write_record(record, "s777.json")

        with self.assertRaises(FileNotFoundError):
            self.claim(self.root / "missing-prereg.json")

        # Existing explicit eval directory.
        self.eval_dir.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.claim(prereg_path)
        self.assertFalse(self.ledger.exists())
        self.eval_dir.rmdir()

        # Existing same-experiment test eval directory under results/<experiment>/.
        existing_dir = self.results_root / record["experiment_name"] / "eval_test"
        existing_dir.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.claim(prereg_path)
        self.assertFalse(self.ledger.exists())
        existing_dir.rmdir()
        existing_dir.parent.rmdir()

        # Config / manifest / weights / expected SHA mismatches.
        alt_config = self.root / "other.yaml"
        alt_config.write_text("name: other\n", encoding="utf-8")
        alt_manifest = self.root / "other_manifest.json"
        alt_manifest.write_text("{}", encoding="utf-8")
        alt_weights = self.root / "other.pt"
        alt_weights.write_bytes(b"other-weights")
        mismatch_cases = [
            {"config_snapshot_path": alt_config},
            {"data_manifest_path": alt_manifest},
            {"weights_path": alt_weights},
            {"expected_weights_sha256": "0" * 64},
        ]
        for change in mismatch_cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.claim(prereg_path, **change)
            self.assertFalse(self.ledger.exists())

        # Missing candidate binding / draft / split boundary / protected output path.
        no_candidate_path = self.write_record(
            self.build(name="course1000_r5_e09_hard_oof_v1_s42", seed=42, candidate_weights_path=None),
            "no_candidate.json",
        )
        with self.assertRaisesRegex(ValueError, "candidate_weights"):
            self.claim(no_candidate_path, eval_dir=self.root / "evals" / "no_candidate_eval")

        draft_path = self.write_record(
            self.build(name="course1000_r5_e10_reverse_model_v1_s42", seed=42, extra_fields={"draft_only": True}),
            "draft.json",
        )
        with self.assertRaisesRegex(ValueError, "Draft"):
            self.claim(draft_path, eval_dir=self.root / "evals" / "draft_eval")

        for bad_split in ("val", "train", "dev", "holdout"):
            with self.subTest(bad_split=bad_split), self.assertRaises(ValueError):
                self.claim(prereg_path, split=bad_split, eval_dir=self.root / "evals" / f"eval_{bad_split}")

        protected = self.root / "dataset" / "eval_test"
        with self.assertRaisesRegex(ValueError, "protected"):
            self.claim(prereg_path, eval_dir=protected)
        self.assertFalse(self.ledger.exists())

    def test_ledger_integrity_and_cli_validate(self) -> None:
        record = self.build()
        prereg_path = self.write_record(record, "valid.json")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            prereg.main(["validate", "--prereg", str(prereg_path), "--require-final"])
        output = json.loads(buffer.getvalue())
        self.assertTrue(output["valid"])
        self.assertEqual(output["experiment_name"], record["experiment_name"])

        malformed = self.root / "bad_ledger.jsonl"
        malformed.write_text("not-json\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            prereg.load_ledger(malformed)
        no_newline = self.root / "no_newline.jsonl"
        no_newline.write_text('{"x":1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "trailing newline"):
            prereg.append_ledger_record(no_newline, {
                "schema_version": prereg.LEDGER_SCHEMA_VERSION,
                "event": "test_evaluation_claimed",
                "experiment_name": record["experiment_name"],
                "eval_dir": "eval_test",
                "preregistration_sha256": sha(prereg_path),
                "recorded_at_beijing": "2026-12-19T12:00:00+08:00",
            })
        blank = self.root / "blank.jsonl"
        blank.write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "blank line"):
            prereg.load_ledger(blank)


if __name__ == "__main__":
    unittest.main()
