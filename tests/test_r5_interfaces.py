"""Test Round5 E09/E10/E11/E12 CPU-only interface helpers."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts import r5_interfaces as interfaces


def valid_features(**overrides):
    features = {
        "box_w": 120.0,
        "box_h": 150.0,
        "box_min": 120.0,
        "box_w_ratio": 0.2,
        "box_h_ratio": 0.2,
        "box_area_ratio": 0.04,
        "box_aspect": 0.8,
        "box_center_x": 0.5,
        "box_center_y": 0.4,
        "val_mean": 0.55,
        "val_std": 0.2,
        "sat_mean": 0.3,
        "colorfulness": 40.0,
        "ctx_sat": 0.4,
        "skin_ratio": 0.7,
        "gray_frac": 0.05,
        "hist_entropy": 5.3,
        "edge_density": 0.12,
        "weak_grad_ratio": 0.15,
        "strong_grad_ratio": 0.1,
        "sym_corr": 0.3,
        "lr_bright_ratio": 0.9,
        "eye_dark_diff": 0.05,
    }
    features.update(overrides)
    return features


class E09GroupOofTests(unittest.TestCase):
    def make_rows(self, group_count: int = 8, rows_per_group: int = 5):
        rows = []
        for group_index in range(1, group_count + 1):
            label = "wearing" if group_index <= group_count // 2 else "not_wearing"
            subtype = "hard_positive" if label == "wearing" else "hard_negative"
            for item in range(rows_per_group):
                key = f"g{group_index}-r{item}"
                rows.append({
                    "split": "train",
                    "key": key,
                    "label": label,
                    "subtype": subtype,
                    "group": f"group_{group_index}",
                    "crop": f"crops/train/{label}/{key}.png",
                })
        return rows

    def make_predictions(self, rows, folds, *, mode: str = "hard"):
        predictions = []
        for row in rows:
            group = str(row["group"])
            fold = folds["group_to_fold"][group]
            if mode == "hard":
                predicted = "wearing" if row["label"] == "not_wearing" else "not_wearing"
                p_wearing = 0.90 if row["label"] == "not_wearing" else 0.10
            else:
                predicted = row["label"]
                p_wearing = 0.55 if row["label"] == "wearing" else 0.45
            predictions.append({
                "key": row["key"],
                "split": "train",
                "fold": fold,
                "predicted_label": predicted,
                "p_wearing": p_wearing,
            })
        return predictions

    def test_group_folds_are_disjoint_deterministic_and_train_only(self) -> None:
        rows = self.make_rows()
        first = interfaces.assign_group_oof_folds(rows)
        second = interfaces.assign_group_oof_folds(rows)
        self.assertEqual(first, second)
        self.assertEqual(first["n_folds"], 5)
        self.assertEqual(first["split"], "train_only")
        self.assertTrue(first["invariants"]["groups_never_split"])
        all_groups = {str(row["group"]) for row in rows}
        self.assertEqual(set(first["group_to_fold"]), all_groups)
        held_out_union = []
        for fold in first["folds"]:
            self.assertEqual(set(fold["held_out_groups"]) & set(fold["train_groups"]), set())
            self.assertEqual(set(fold["held_out_groups"]) | set(fold["train_groups"]), all_groups)
            held_out_union.extend(fold["held_out_groups"])
        self.assertEqual(sorted(held_out_union), sorted(all_groups))
        with self.assertRaisesRegex(ValueError, "Split boundary"):
            interfaces.assign_group_oof_folds([{**rows[0], "split": "val"}])
        with self.assertRaisesRegex(ValueError, "at least 10"):
            interfaces.assign_group_oof_folds(rows, n_folds=10)
        two = interfaces.assign_group_oof_folds(rows, n_folds=2)
        self.assertEqual(two["n_folds"], 2)

    def test_subtype_group_support_requires_independent_groups(self) -> None:
        rows = self.make_rows()
        support = interfaces.validate_subtype_group_support(rows)
        self.assertEqual(set(support["subtypes"]), {"hard_positive", "hard_negative"})
        self.assertEqual(support["subtypes"]["hard_positive"]["group_count"], 4)
        weak = [row for row in rows if row["group"] in {"group_1", "group_2", "group_5", "group_6"}]
        with self.assertRaisesRegex(ValueError, "too small"):
            interfaces.validate_subtype_group_support(weak, min_independent_groups=3)
        missing_subtype = [{**row} for row in rows]
        for row in missing_subtype:
            row.pop("subtype")
        with self.assertRaisesRegex(ValueError, "subtype"):
            interfaces.validate_subtype_group_support(missing_subtype)
        relaxed = interfaces.validate_subtype_group_support(
            missing_subtype, require_explicit_subtype=False
        )
        self.assertIn("unspecified", relaxed["subtypes"])
        with self.assertRaisesRegex(ValueError, "Split boundary"):
            interfaces.validate_subtype_group_support([{**rows[0], "split": "test"}])

    def test_oof_sample_rule_and_config_validation(self) -> None:
        config = interfaces.validate_e09_config()
        self.assertEqual(
            interfaces.classify_oof_sample("not_wearing", "wearing", 0.9, config),
            ("false_positive_hard_negative", 3),
        )
        self.assertEqual(
            interfaces.classify_oof_sample("wearing", "not_wearing", 0.1, config),
            ("false_negative_hard_positive", 2),
        )
        self.assertEqual(
            interfaces.classify_oof_sample("wearing", "wearing", 0.31, config),
            ("low_margin_train_sample", 2),
        )
        self.assertEqual(
            interfaces.classify_oof_sample("not_wearing", "not_wearing", 0.95, config),
            (None, 1),
        )
        with self.assertRaises(ValueError):
            interfaces.classify_oof_sample("wearing", "unknown", 0.5, config)
        with self.assertRaises(ValueError):
            interfaces.classify_oof_sample("wearing", "wearing", 1.5, config)
        for bad in (
            {"unknown": 1},
            {"n_folds": 1},
            {"false_positive_copies": 0},
            {"false_positive_copies": True},
            {"low_margin_threshold": 1.5},
            {"max_extra_copies_fraction_of_train": 2},
            {"max_extra_copies_per_source_group": -1},
            {"require_explicit_subtype": "yes"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                interfaces.validate_e09_config(bad)

    def test_selector_applies_caps_and_requires_held_out_fold_predictions(self) -> None:
        rows = self.make_rows()
        folds = interfaces.assign_group_oof_folds(rows)
        predictions = self.make_predictions(rows, folds)
        result = interfaces.select_group_oof_oversample(rows, predictions)
        self.assertEqual(result["schema_version"], "r5_e09_oversample_selection_v1")
        self.assertEqual(result["mode"], "r5_group_oof_subtype_oversample_v1")
        self.assertEqual(result["split"], "train_only")
        self.assertFalse(result["in_sample_mining_used"])
        self.assertTrue(result["invariants"]["train_only"])
        self.assertTrue(result["invariants"]["group_oof_fold_required"])
        self.assertEqual(result["base_train_count"], 40)
        total_cap = result["caps"]["total_extra_copies_max"]
        self.assertEqual(total_cap, 6)
        self.assertEqual(result["total_extra_copies"], 6)
        self.assertLessEqual(result["total_extra_copies"], total_cap)
        self.assertEqual(sum(item["extra_copies"] for item in result["selection"]), 6)
        self.assertTrue(all(item["split"] == "train" for item in result["selection"]))
        self.assertTrue(all(item["extra_copies"] <= 2 for item in result["selection"]))
        per_group: dict[str, int] = {}
        for item in result["selection"]:
            per_group[item["group"]] = per_group.get(item["group"], 0) + item["extra_copies"]
        self.assertTrue(all(count <= 2 for count in per_group.values()))
        self.assertEqual(result["summary"]["extras_by_kind"], {"false_positive_hard_negative": 6})
        self.assertEqual(result["summary"]["kind_hits"]["false_positive_hard_negative"], 20)
        self.assertEqual(result["summary"]["kind_hits"]["false_negative_hard_positive"], 20)
        self.assertEqual(result["summary"]["capped_rows"], 37)
        self.assertEqual(result["summary"]["subtype_distribution"]["hard_positive"]["selected_rows"], 0)
        self.assertEqual(result["summary"]["subtype_distribution"]["hard_negative"]["extra_copies"], 6)
        # Deterministic output for identical inputs.
        self.assertEqual(result, interfaces.select_group_oof_oversample(rows, predictions))

        # Low-margin-only predictions yield one extra per hit but caps still apply.
        low_margin = self.make_predictions(rows, folds, mode="low_margin")
        low_result = interfaces.select_group_oof_oversample(rows, low_margin)
        self.assertEqual(low_result["summary"]["kind_hits"]["low_margin_train_sample"], 40)
        self.assertLessEqual(low_result["total_extra_copies"], low_result["caps"]["total_extra_copies_max"])
        self.assertTrue(all(item["extra_copies"] == 1 for item in low_result["selection"]))

        # In-sample / wrong-fold / leaked-group / non-train predictions are refused.
        bad_cases = [
            ("missing_fold", lambda p: p.pop("fold")),
            ("wrong_fold", lambda p: p.__setitem__("fold", (p["fold"] + 1) % 5)),
            ("in_sample", lambda p: p.__setitem__("in_sample", True)),
            ("trained_on_sample_group", lambda p: p.__setitem__("trained_on_sample_group", True)),
            ("not_oof", lambda p: p.__setitem__("oof", False)),
            ("leaked_trained_groups", lambda p: p.__setitem__(
                "trained_groups", [str(rows[0]["group"])]
            )),
            ("held_out_missing_group", lambda p: p.__setitem__("held_out_groups", ["other"])),
            ("val_prediction", lambda p: p.__setitem__("split", "val")),
            ("bad_label", lambda p: p.__setitem__("predicted_label", "unknown")),
            ("bad_probability", lambda p: p.__setitem__("p_wearing", 1.5)),
        ]
        for label, mutate in bad_cases:
            with self.subTest(label=label):
                broken = copy.deepcopy(predictions)
                mutate(broken[0])
                with self.assertRaises(ValueError):
                    interfaces.select_group_oof_oversample(rows, broken)
        with self.assertRaisesRegex(ValueError, "Missing OOF predictions"):
            interfaces.select_group_oof_oversample(rows, predictions[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate OOF prediction"):
            interfaces.select_group_oof_oversample(rows, predictions + [predictions[0]])
        with self.assertRaisesRegex(ValueError, "unknown/non-train"):
            extra = copy.deepcopy(predictions)
            extra[0]["key"] = "missing-row"
            interfaces.select_group_oof_oversample(rows, extra)
        with self.assertRaisesRegex(ValueError, "Split boundary"):
            interfaces.select_group_oof_oversample([{**rows[0], "split": "test"}], predictions)


class E10ReverseSandboxTests(unittest.TestCase):
    def rows(self):
        return [
            {
                "key": "r1", "split": "dev", "expected_label": "wearing", "primary_label": "wearing",
                "primary_p_wearing": 0.990, "reverse_scores": [0.80, 0.85], "subtype": "historical_round",
            },
            {
                "key": "r2", "split": "dev", "expected_label": "wearing", "primary_label": "wearing",
                "primary_p_wearing": 0.874, "reverse_scores": [0.75, 0.92], "subtype": "hood",
            },
            {
                "key": "r3", "split": "dev", "expected_label": "not_wearing", "primary_label": "wearing",
                "primary_p_wearing": 0.900, "reverse_scores": [0.80, 0.85], "subtype": "ordinary",
            },
            {
                "key": "r4", "split": "dev", "expected_label": "not_wearing", "primary_label": "not_wearing",
                "primary_p_wearing": 0.050, "reverse_scores": [0.95, 0.95], "subtype": "ordinary",
            },
            {
                "key": "r5", "split": "val", "expected_label": "wearing", "primary_label": "unknown",
                "primary_p_wearing": 0.500, "reverse_scores": [0.80, 0.85], "subtype": "low_conf",
            },
        ]

    def test_production_sandbox_record_and_policy_validation(self) -> None:
        from src.inference import goggles_reverse

        self.assertEqual(interfaces.PRODUCTION_REVERSE_SHA, goggles_reverse.REVERSE_SHA)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        weights_dir = root / "weights"
        weights_dir.mkdir()
        candidate_file = root / "results" / "cand.pt"
        candidate_file.parent.mkdir(parents=True)
        candidate_file.write_bytes(b"candidate-reverse")
        digest = hashlib.sha256(candidate_file.read_bytes()).hexdigest()
        record = interfaces.reverse_sandbox_record(candidate_file, role="candidate", sha256_value=digest, root=root)
        self.assertFalse(record["production_release"])
        self.assertEqual(record["sha256"], digest)
        self.assertTrue(record["production_default_untouched"])
        computed = interfaces.reverse_sandbox_record(candidate_file, role="candidate", root=root)
        self.assertEqual(computed["sha256"], digest)
        with self.assertRaisesRegex(ValueError, "weights/"):
            interfaces.reverse_sandbox_record(weights_dir / "evil.pt", role="candidate", sha256_value=digest, root=root)
        with self.assertRaisesRegex(ValueError, "does not match"):
            interfaces.reverse_sandbox_record(candidate_file, role="candidate", sha256_value="0" * 64, root=root)
        with self.assertRaisesRegex(ValueError, "production reverse weights path"):
            interfaces.reverse_sandbox_record(candidate_file, role="legacy", root=root)
        with self.assertRaisesRegex(ValueError, "Legacy reverse SHA"):
            interfaces.reverse_sandbox_record(
                interfaces.PRODUCTION_REVERSE_WEIGHTS, role="legacy", sha256_value="0" * 64, root=root
            )
        legacy = interfaces.production_reverse_record(root=root)
        self.assertEqual(legacy["sha256"], interfaces.PRODUCTION_REVERSE_SHA)
        self.assertTrue(legacy["production_release"])

        self.assertEqual(interfaces.validate_reverse_policy()["score_range"], [0.70, 1.00])
        self.assertEqual(
            interfaces.validate_reverse_policy({
                "score_mode": "single", "score_range": [0.80, 1.0], "protective_wearing_guard": 0.95, "name": "x",
            })["score_mode"],
            "single",
        )
        for bad in (
            {"score_mode": "triple", "score_range": [0.7, 1.0], "protective_wearing_guard": 0.995},
            {"score_mode": "dual", "score_range": [1.0, 0.7], "protective_wearing_guard": 0.995},
            {"score_mode": "dual", "score_range": [-0.1, 1.0], "protective_wearing_guard": 0.995},
            {"score_mode": "dual", "score_range": [0.7, 1.0], "protective_wearing_guard": 1.5},
            {"score_mode": "dual", "score_range": [0.7, 1.0], "protective_wearing_guard": 0.995, "allow_promote": True},
            {"score_mode": "dual", "score_range": [0.7, 1.0], "protective_wearing_guard": 0.995, "name": ""},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                interfaces.validate_reverse_policy(bad)

    def test_single_arm_never_promotes_and_requires_dev_rows(self) -> None:
        rows = self.rows()
        off = interfaces.evaluate_reverse_rows(rows, "reverse_off")
        self.assertEqual(off["correct"], 3)
        self.assertEqual(off["not_wearing_fp"], 1)
        self.assertEqual(off["wearing_tp_loss"], 0)
        legacy = interfaces.evaluate_reverse_rows(rows, "reverse_on_legacy")
        self.assertEqual(legacy["correct"], 2)
        self.assertEqual(legacy["not_wearing_fp"], 0)
        self.assertEqual(legacy["wearing_tp_loss"], 2)
        self.assertEqual(legacy["not_wearing_fp_fixed"], 1)
        self.assertEqual(legacy["unknown_veto_rows"], 1)
        self.assertEqual(legacy["veto_applied_rows"], 4)
        self.assertEqual(legacy["reasons"], {"ordinary_eyewear_veto": 4, "primary": 1})
        self.assertTrue(legacy["never_promotes"])
        # Row r4 has primary not_wearing and high scores: must never become wearing.
        r4 = [row for row in legacy["changed_or_evidenced_rows"] if row["key"] == "r4"]
        self.assertEqual(r4, [])
        self.assertEqual(legacy["confusion_matrix"]["matrix"][1][1], 2)
        self.assertEqual(interfaces.evaluate_reverse_rows(rows, "reverse_on_legacy", policy=None), legacy)
        with self.assertRaises(ValueError):
            interfaces.evaluate_reverse_rows(rows, "reverse_off", policy=interfaces.LEGACY_REVERSE_POLICY)
        with self.assertRaisesRegex(ValueError, "fixed legacy policy"):
            interfaces.evaluate_reverse_rows(
                rows,
                "reverse_on_legacy",
                policy={"score_mode": "dual", "score_range": [0.7, 1.0], "protective_wearing_guard": 0.95},
            )
        with self.assertRaisesRegex(ValueError, "explicit candidate policy"):
            interfaces.evaluate_reverse_rows(rows, "reverse_on_candidate")
        single = interfaces.evaluate_reverse_rows(
            [
                {
                    "key": "s1", "expected_label": "not_wearing", "primary_label": "wearing",
                    "primary_p_wearing": 0.9, "reverse_scores": [0.85, 0.10],
                },
                {
                    "key": "s2", "expected_label": "wearing", "primary_label": "wearing",
                    "primary_p_wearing": 0.999, "reverse_scores": [0.85, 0.10],
                },
            ],
            "reverse_on_candidate",
            policy={"score_mode": "single", "score_range": [0.80, 1.0], "protective_wearing_guard": 0.995},
        )
        self.assertEqual(single["not_wearing_fp_fixed"], 1)
        self.assertEqual(single["protected_wearing_rows"], 1)
        self.assertEqual(single["wearing_tp_loss"], 0)
        for change in (
            {"split": "test"},
            {"split": "holdout"},
            {"split": "train"},
            {"expected_label": "unknown"},
            {"primary_label": "wearing_goggles"},
            {"primary_p_wearing": 1.5},
            {"reverse_scores": [0.8, 0.9, 0.95]},
            {"reverse_scores": [-0.1, 0.9]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                interfaces.evaluate_reverse_rows([{**rows[0], **change}], "reverse_off")
        with self.assertRaises(ValueError):
            interfaces.evaluate_reverse_rows([], "reverse_off")

    def test_three_arm_gate_requires_net_benefit_and_no_legacy_regression(self) -> None:
        rows = self.rows()
        policy = {
            "score_mode": "dual",
            "score_range": [0.70, 1.00],
            "protective_wearing_guard": 0.95,
            "name": "candidate_guard_095",
        }
        report = interfaces.evaluate_three_arms(rows, candidate_policy=policy)
        self.assertEqual(set(report["arms"]), set(interfaces.E10_ARMS))
        candidate = report["arms"]["reverse_on_candidate"]
        self.assertEqual(candidate["correct"], 3)
        self.assertEqual(candidate["not_wearing_fp"], 0)
        self.assertEqual(candidate["wearing_tp_loss"], 1)
        self.assertEqual(candidate["protected_wearing_rows"], 1)
        self.assertEqual(candidate["veto_applied_rows"], 3)
        self.assertEqual(candidate["unknown_veto_rows"], 1)
        self.assertTrue(candidate["never_promotes"])
        self.assertEqual(report["arms"]["reverse_off"]["not_wearing_fp"], 1)
        gate = report["development_gate"]
        self.assertTrue(gate["passes_dev_gate"], gate)
        self.assertTrue(all(gate["checks"].values()))
        interfaces.assert_reverse_dev_gate(report)

        failing_policy = {
            "score_mode": "dual",
            "score_range": [0.70, 1.00],
            "protective_wearing_guard": 0.995,
        }
        failing = interfaces.evaluate_three_arms(rows, candidate_policy=failing_policy)
        self.assertFalse(failing["development_gate"]["passes_dev_gate"])
        self.assertFalse(failing["development_gate"]["checks"]["candidate_correct_ge_off"])
        with self.assertRaisesRegex(ValueError, "failed dev gate"):
            interfaces.assert_reverse_dev_gate(failing)
        with self.assertRaisesRegex(ValueError, "explicit candidate_policy"):
            interfaces.evaluate_three_arms(rows)


class E11PassThroughTests(unittest.TestCase):
    def test_pass_through_audit_guards_and_feature_integration(self) -> None:
        rows = []
        for index in range(50):
            rows.append({
                "split": "train",
                "is_real": True,
                "domain": "color" if index < 25 else "bw",
                "reason": "non_real_person" if index == 49 else None,
            })
        report = interfaces.audit_train_pass_through(rows)
        self.assertEqual(report["schema_version"], "r5_e11_pass_through_audit_v1")
        self.assertEqual(report["split"], "train_only")
        self.assertEqual(report["total"], 50)
        self.assertEqual(report["rejected"], 1)
        self.assertEqual(report["rejection_rate"], 0.02)
        self.assertTrue(report["passes_rejection_guard"])
        self.assertTrue(report["passes_domain_guard"])
        self.assertTrue(report["passes_guard"])
        self.assertEqual(report["reasons"], {"non_real_person": 1})
        self.assertEqual(report["non_real_verdicts"], 0)
        self.assertEqual(report["per_domain"]["bw"]["coverage_rate"], 0.96)
        interfaces.assert_pass_through_guard(report)

        failing_overall = copy.deepcopy(rows)
        failing_overall[0]["reason"] = "eye_occluded"
        bad = interfaces.audit_train_pass_through(failing_overall)
        self.assertEqual(bad["rejected"], 2)
        self.assertFalse(bad["passes_rejection_guard"])
        self.assertFalse(bad["passes_guard"])
        with self.assertRaisesRegex(ValueError, "failed"):
            interfaces.assert_pass_through_guard(bad)

        # Overall guard passes (2/100) but a domain floor fails (8/10 coverage).
        domain_rows = []
        for index in range(100):
            if index < 10:
                domain_rows.append({
                    "split": "train", "is_real": True, "domain": "tiny",
                    "reason": "non_real_person" if index < 2 else None,
                })
            else:
                domain_rows.append({"split": "train", "is_real": True, "domain": "main", "reason": None})
        domain_report = interfaces.audit_train_pass_through(domain_rows)
        self.assertTrue(domain_report["passes_rejection_guard"])
        self.assertFalse(domain_report["passes_domain_guard"])
        self.assertFalse(domain_report["passes_guard"])
        self.assertEqual(domain_report["per_domain"]["tiny"]["coverage_rate"], 0.8)

        feature_rows = [
            {"split": "train", "is_real": True, "domain": "color", "features": valid_features()},
            {
                "split": "train",
                "is_real": True,
                "domain": "color",
                "features": valid_features(val_mean=0.95),
            },
        ]
        feature_report = interfaces.audit_train_pass_through(feature_rows, max_rejected_rate=0.5)
        self.assertEqual(feature_report["rejected"], 1)
        self.assertEqual(feature_report["reasons"], {"non_real_person": 1})

        invalid_cases = [
            ("val_split", [{**rows[0], "split": "val"}]),
            ("test_split", [{**rows[0], "split": "test"}]),
            ("holdout_split", [{**rows[0], "split": "holdout"}]),
            ("not_real", [{**rows[0], "is_real": False}]),
            ("missing_is_real", [{k: v for k, v in rows[0].items() if k != "is_real"}]),
            ("verdict_reason", [{**rows[0], "reason": "wearing"}]),
            ("missing_reason_and_features", [{k: v for k, v in rows[0].items() if k != "reason"}]),
            ("bad_limits", rows),
        ]
        for label, case_rows in invalid_cases:
            with self.subTest(label=label):
                kwargs = {"min_domain_coverage": 2.0} if label == "bad_limits" else {}
                with self.assertRaises(ValueError):
                    interfaces.audit_train_pass_through(case_rows, **kwargs)
        with self.assertRaises(ValueError):
            interfaces.audit_train_pass_through([])

    def test_non_real_outputs_must_be_unable_without_face_box(self) -> None:
        rows = [
            {"is_real": False, "predicted_label": "unable_to_determine", "face_box": None},
            {"is_real": False, "label": "unknown", "face_box": None},
        ]
        report = interfaces.validate_non_real_rejection_outputs(rows)
        self.assertEqual(report["total"], 2)
        self.assertEqual(report["verdicts"], 0)
        self.assertEqual(report["rejection_rate"], 1.0)
        self.assertTrue(report["passes"])
        for change in (
            {"predicted_label": "wearing"},
            {"predicted_label": "not_wearing"},
            {"predicted_label": "wearing_goggles"},
            {"face_box": [1, 2, 3, 4]},
            {"is_real": True},
            {"predicted_label": "something_else"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                interfaces.validate_non_real_rejection_outputs([{**rows[0], **change}])
        with self.assertRaises(ValueError):
            interfaces.validate_non_real_rejection_outputs([
                {"is_real": False, "label": "not_wearing", "face_box": None}
            ])
        with self.assertRaises(ValueError):
            interfaces.validate_non_real_rejection_outputs([])


class E12CandidateSummaryTests(unittest.TestCase):
    def make_run(
        self,
        model_id: str,
        seed: int,
        *,
        correct: int,
        tp: int,
        fn: int,
        fp: int,
        decided: int,
        not_total: int = 89,
        nonreal_rejected: int | None = 39,
        nonreal_total: int | None = 40,
        nonreal_verdicts: int | None = 0,
        split: str = "dev",
    ):
        metrics = {
            "correct": correct,
            "total": 150,
            "wearing_tp": tp,
            "wearing_fn": fn,
            "not_wearing_fp": fp,
            "not_wearing_total": not_total,
            "decided": decided,
        }
        if nonreal_total is not None:
            metrics.update({
                "non_real_rejected": nonreal_rejected,
                "non_real_total": nonreal_total,
                "non_real_verdicts": nonreal_verdicts,
            })
        return {
            "model_id": model_id,
            "experiment_name": f"course1000_r5_e12_{model_id}_s{seed}",
            "seed": seed,
            "split": split,
            "metrics": metrics,
        }

    def runs(self):
        return [
            self.make_run("combo_a", 42, correct=136, tp=56, fn=5, fp=4, decided=148, nonreal_rejected=39),
            self.make_run("combo_a", 123, correct=138, tp=58, fn=3, fp=3, decided=149, nonreal_rejected=40),
            self.make_run("combo_a", 777, correct=137, tp=57, fn=4, fp=4, decided=148, nonreal_rejected=39),
            self.make_run("combo_b", 42, correct=135, tp=55, fn=6, fp=4, decided=148, nonreal_rejected=38),
            self.make_run("combo_b", 123, correct=136, tp=56, fn=5, fp=4, decided=149, nonreal_rejected=38),
            self.make_run("combo_b", 777, correct=135, tp=55, fn=6, fp=4, decided=148, nonreal_rejected=38),
            self.make_run("combo_c", 42, correct=140, tp=56, fn=5, fp=7, decided=149, nonreal_rejected=39),
            self.make_run("combo_c", 123, correct=140, tp=56, fn=5, fp=7, decided=149, nonreal_rejected=39),
            self.make_run("combo_c", 777, correct=140, tp=56, fn=5, fp=7, decided=149, nonreal_rejected=39),
        ]

    def test_multiseed_summary_and_selection_rule(self) -> None:
        summary = interfaces.summarize_candidate_runs(self.runs())
        self.assertEqual(summary["schema_version"], "r5_e12_candidate_summary_v1")
        self.assertEqual(summary["preregistered_seeds"], [42, 123, 777])
        self.assertIn("sealed acceptance set untouched", summary["split_policy"])
        candidates = {candidate["model_id"]: candidate for candidate in summary["candidates"]}
        self.assertEqual(set(candidates), {"combo_a", "combo_b", "combo_c"})
        a = candidates["combo_a"]
        self.assertTrue(a["eligible"])
        self.assertTrue(a["passes_mean_targets"])
        self.assertTrue(a["passes_worst_seed_guard"])
        self.assertTrue(all(a["mean_target_checks"].values()))
        self.assertEqual(set(a["per_seed"]), {"42", "123", "777"})
        self.assertAlmostEqual(a["mean"]["correct"], 137.0, places=6)
        self.assertEqual(a["min"]["correct"], 136.0)
        self.assertEqual(a["max"]["correct"], 138.0)
        self.assertGreater(a["sample_std"]["correct"], 0)
        self.assertEqual(a["worst_seed"]["min_end_to_end_seed"], 42)
        self.assertEqual(a["worst_seed"]["max_not_wearing_fp"], 4)
        b = candidates["combo_b"]
        self.assertTrue(b["eligible"])
        self.assertTrue(all(b["mean_target_checks"].values()))
        c = candidates["combo_c"]
        self.assertFalse(c["passes_mean_targets"])
        self.assertFalse(c["mean_target_checks"]["not_wearing_fp_max"])
        self.assertFalse(c["eligible"])

        selection = interfaces.select_final_candidate(summary)
        self.assertEqual(selection["selected_model_id"], "combo_a")
        self.assertEqual(selection["eligible_model_ids"], ["combo_a", "combo_b"])
        self.assertTrue(selection["sealed_set_untouched"])
        self.assertEqual(selection["selected"]["model_id"], "combo_a")

    def test_missing_seeds_nonreal_metrics_and_worst_guard(self) -> None:
        base = self.runs()
        with self.assertRaisesRegex(ValueError, "seed set mismatch"):
            interfaces.summarize_candidate_runs(base[:-3] + base[-3:-1])
        extra = copy.deepcopy(base)
        extra[0]["experiment_name"] = "course1000_r5_e12_combo_v1_s999"
        extra[0]["seed"] = 999
        with self.assertRaisesRegex(ValueError, "not in preregistered seeds"):
            interfaces.summarize_candidate_runs(extra)
        duplicate = copy.deepcopy(base)
        duplicate[3]["experiment_name"] = duplicate[0]["experiment_name"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            interfaces.summarize_candidate_runs(duplicate)
        suffix_mismatch = copy.deepcopy(base)
        suffix_mismatch[0]["seed"] = 123
        with self.assertRaisesRegex(ValueError, "seed suffix"):
            interfaces.summarize_candidate_runs(suffix_mismatch)
        for bad_split in ("test", "holdout", "train"):
            changed = copy.deepcopy(base)
            changed[0]["split"] = bad_split
            with self.subTest(bad_split=bad_split), self.assertRaises(ValueError):
                interfaces.summarize_candidate_runs(changed)

        without_nonreal = copy.deepcopy(base[:3])
        for run in without_nonreal:
            for key in ("non_real_rejected", "non_real_total", "non_real_verdicts"):
                run["metrics"].pop(key)
        summary = interfaces.summarize_candidate_runs(without_nonreal)
        candidate = summary["candidates"][0]
        self.assertFalse(candidate["non_real_metrics_present"])
        self.assertIsNone(candidate["mean_target_checks"]["non_real_rejection_min"])
        self.assertIn("non_real_rejection_min", candidate["missing_target_metrics"])
        self.assertFalse(candidate["passes_mean_targets"])
        self.assertFalse(candidate["eligible"])
        none_selected = interfaces.select_final_candidate(summary)
        self.assertIsNone(none_selected["selected_model_id"])
        self.assertIn("do not consume sealed set", none_selected["reason"])

        # Mean passes but worst seed fails E2E guard (131/150 = 87.33% < 88%).
        worst_rows = [
            self.make_run("worst_e2e", 42, correct=142, tp=58, fn=3, fp=3, decided=149),
            self.make_run("worst_e2e", 123, correct=140, tp=58, fn=3, fp=3, decided=149),
            self.make_run("worst_e2e", 777, correct=131, tp=55, fn=6, fp=4, decided=148),
        ]
        worst = interfaces.summarize_candidate_runs(worst_rows)["candidates"][0]
        self.assertTrue(worst["passes_mean_targets"])
        self.assertFalse(worst["passes_worst_seed_guard"])
        self.assertFalse(worst["worst_seed_guard_checks"]["end_to_end_min"])
        self.assertFalse(worst["eligible"])

        # Mean FP passes (3/89) but worst seed FP 9/89 exceeds 8/89 guard.
        fp_rows = [
            self.make_run("worst_fp", 42, correct=136, tp=56, fn=5, fp=0, decided=148),
            self.make_run("worst_fp", 123, correct=136, tp=56, fn=5, fp=0, decided=148),
            self.make_run("worst_fp", 777, correct=136, tp=56, fn=5, fp=9, decided=148, not_total=89),
        ]
        fp_summary = interfaces.summarize_candidate_runs(fp_rows)["candidates"][0]
        self.assertTrue(fp_summary["passes_mean_targets"])
        self.assertFalse(fp_summary["passes_worst_seed_guard"])
        self.assertFalse(fp_summary["worst_seed_guard_checks"]["not_wearing_fp_max"])

    def test_metric_validation_tie_break_and_cli(self) -> None:
        bad_metrics = [
            {"correct": 151, "total": 150, "wearing_tp": 55, "wearing_fn": 6, "not_wearing_fp": 4, "not_wearing_total": 89, "decided": 150},
            {"correct": 140, "total": 150, "wearing_tp": 55, "wearing_fn": 6, "not_wearing_fp": 90, "not_wearing_total": 89, "decided": 150},
            {"correct": 140, "total": 150, "wearing_tp": 55, "wearing_fn": 6, "not_wearing_fp": 4, "not_wearing_total": 89, "decided": 130},
            {"correct": True, "total": 150, "wearing_tp": 55, "wearing_fn": 6, "not_wearing_fp": 4, "not_wearing_total": 89, "decided": 150},
            {"correct": 140, "total": 0, "wearing_tp": 55, "wearing_fn": 6, "not_wearing_fp": 4, "not_wearing_total": 89, "decided": 150},
        ]
        for metrics in bad_metrics:
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                interfaces.summarize_candidate_runs([{
                    "model_id": "bad",
                    "experiment_name": "course1000_r5_e12_combo_v1_s42",
                    "seed": 42,
                    "metrics": metrics,
                }], preregistered_seeds=(42,))
        # Missing partial non-real metrics is rejected.
        partial = self.make_run("partial", 42, correct=140, tp=55, fn=6, fp=4, decided=150)
        partial["metrics"].pop("non_real_verdicts")
        with self.assertRaises(ValueError):
            interfaces.summarize_candidate_runs([partial], preregistered_seeds=(42,))

        # Tie-break by model_id after identical mean/worst/FP/F1/std.
        fake_candidate = {
            "model_id": "model_b",
            "eligible": True,
            "mean": {"correct": 140.0, "end_to_end_rate": 0.933333, "not_wearing_fp_rate": 0.044944, "wearing_f1": 0.9},
            "worst_seed": {"min_end_to_end_rate": 0.92},
            "sample_std": {"end_to_end_rate": 0.01},
        }
        fake_a = copy.deepcopy(fake_candidate)
        fake_a["model_id"] = "model_a"
        tie = interfaces.select_final_candidate({"candidates": [fake_candidate, fake_a]})
        self.assertEqual(tie["selected_model_id"], "model_a")
        self.assertEqual(tie["eligible_model_ids"], ["model_a", "model_b"])

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        rows_path = root / "runs.json"
        rows_path.write_text(json.dumps(self.runs()), encoding="utf-8")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            interfaces.main(["e12-summarize", "--runs", str(rows_path)])
        output = json.loads(buffer.getvalue())
        self.assertEqual(output["schema_version"], "r5_e12_candidate_summary_v1")
        self.assertEqual({item["model_id"] for item in output["candidates"]}, {"combo_a", "combo_b", "combo_c"})


if __name__ == "__main__":
    unittest.main()
