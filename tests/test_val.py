"""Check the terminal summary against the existing JSON validation report."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import val
from src.inference.image_io import ImageInputError
from src.inference.yolo_labels import UNKNOWN, WEARING


class ValidationSummaryTests(unittest.TestCase):
    def test_summary_preserves_json_and_counts_rejected_inputs(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        images = root / "images" / "val"
        images.mkdir(parents=True)
        rows = []
        for index, category in enumerate((0, 1, 1)):
            path = images / f"{index}.jpg"
            path.write_bytes(b"fixture")
            rows.append({
                "filename": path.name,
                "class_ids": [category],
                "box_xyxy": [0, 0, 100, 100],
                "sha256": hashlib.sha256(b"fixture").hexdigest(),
            })
        (root / "manifest.json").write_text(json.dumps({"splits": {"val": rows}}), encoding="utf-8")
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["val", "--no-resize-oversize"]),
            patch.object(val, "load_local", return_value={}),
            patch.object(val, "load_yaml", return_value={"data": str(root), "face_weights": "face"}),
            patch.object(val, "dataset_config", return_value={}),
            patch.object(val, "require_review"),
            patch.object(val, "inference_pipeline") as factory,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            pipeline = factory.return_value
            pipeline.classifier_digest = "fixture"
            pipeline.classifier_weights = root / "best.pt"
            pipeline.predict.side_effect = [
                {"label": WEARING, "face_box": (20, 20, 80, 80), "reason": "yolo_classified"},
                {"label": UNKNOWN, "face_box": None, "reason": "no_reliable_face"},
                ImageInputError("bad image"),
            ]
            val.main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["counts"]["not_wearing"]["rejected"], 1)
        denominator = report["localization_denominator"]
        self.assertEqual(denominator["total_rows"], 3)
        self.assertEqual(denominator["effective_with_manual_head"], 3)
        self.assertEqual(denominator["uncounted_missing_manual_head"], 0)
        self.assertEqual(denominator["uncounted_unknown_label"], 0)
        self.assertEqual(denominator["uncounted_total"], 0)
        summary = stderr.getvalue()
        self.assertIn("人脸定位：1/3（33.33%）", summary)
        self.assertIn("定位分母：有效 3/3 | 未统计分母 0/3", summary)
        self.assertIn("定位后判定：1/1（100.00%）", summary)
        self.assertIn("端到端准确率：1/3（33.33%）", summary)
        self.assertIn("标注为未佩戴：0/2（0.00%）", summary)
        self.assertIn("模型无法判断 1 张 | 输入拒收 1 张", summary)

    def test_empty_denominator_has_no_percentage(self) -> None:
        self.assertEqual(val.format_accuracy(0, 0), "0/0（无样本）")
