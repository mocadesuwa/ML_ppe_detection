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
