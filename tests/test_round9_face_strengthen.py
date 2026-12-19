from __future__ import annotations

import unittest
from pathlib import Path

from scripts.round9_face_strengthen import (
    NON_HUMAN_CATEGORIES,
    ROOT,
    VAL_NEGATIVE_UIDS,
    partition_dev_negatives,
    validate_cache_output,
)


def _rows() -> list[dict[str, str]]:
    # Build 48 dev rows (32 matching train + 16 matching VAL_NEGATIVE_UIDS) and 32 holdout rows.
    dev_uids = [f"M2-CAR-{index:03d}" for index in range(1, 16)]
    dev_uids += [f"M2-DOL-{index:03d}" for index in range(1, 17)]
    dev_uids += [f"M2-ANT-{index:03d}" for index in range(1, 11)]
    dev_uids += [f"M2-NOF-{index:03d}" for index in range(1, 7)]
    dev_uids = dev_uids[:32] + [uid for uid in sorted(VAL_NEGATIVE_UIDS) if uid not in dev_uids[:32]]
    if len(dev_uids) != 48:
        # Ensure exact 48 with unique IDs; include all required VAL ids.
        base = [f"DEV-{index:03d}" for index in range(1, 49)]
        dev_uids = base[:32] + sorted(VAL_NEGATIVE_UIDS)
    rows: list[dict[str, str]] = []
    for index, uid in enumerate(dev_uids):
        rows.append({
            "uid": uid, "split": "dev", "challenge_category": sorted(NON_HUMAN_CATEGORIES)[index % 4],
            "group_key": f"dev_group_{index}",
        })
    for index in range(32):
        rows.append({
            "uid": f"HOLD-{index:03d}", "split": "holdout",
            "challenge_category": sorted(NON_HUMAN_CATEGORIES)[index % 4],
            "group_key": f"holdout_group_{index}",
        })
    return rows


class Round9FaceStrengthenTests(unittest.TestCase):
    def test_partition_counts_and_isolation(self) -> None:
        train, val, holdout = partition_dev_negatives(_rows())
        self.assertEqual((len(train), len(val), len(holdout)), (32, 16, 32))
        self.assertEqual({row["uid"] for row in val}, VAL_NEGATIVE_UIDS)
        self.assertFalse({row["group_key"] for row in train} & {row["group_key"] for row in val})
        self.assertFalse({row["uid"] for row in train + val} & {row["uid"] for row in holdout})

    def test_partition_rejects_group_overlap(self) -> None:
        rows = _rows()
        overlap = next(row for row in rows if row["uid"] in VAL_NEGATIVE_UIDS)
        j = next(row for row in rows if row["split"] == "dev" and row["uid"] not in VAL_NEGATIVE_UIDS)
        j["group_key"] = overlap["group_key"]
        with self.assertRaises(ValueError):
            partition_dev_negatives(rows)

    def test_partition_rejects_wrong_counts(self) -> None:
        with self.assertRaises(ValueError):
            partition_dev_negatives(_rows()[:-1])

    def test_cache_output_guard(self) -> None:
        self.assertEqual(
            validate_cache_output(ROOT / ".cache/dataset_work/temporary/example"),
            (ROOT / ".cache/dataset_work/temporary/example").resolve(),
        )
        for bad in (
            ROOT / "dataset/faces",
            ROOT / "results/example",
            ROOT / "weights/example",
            ROOT / ".cache/dataset_work_other/example",
            ROOT / ".cache/dataset_work",
        ):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                validate_cache_output(bad)

    def test_val_uids_count(self) -> None:
        self.assertEqual(len(VAL_NEGATIVE_UIDS), 16)


if __name__ == "__main__":
    unittest.main()
