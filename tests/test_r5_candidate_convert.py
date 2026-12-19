"""Synthetic CPU-only tests for Round5 R5-05/06 candidate conversion preparation.

All fixtures live in disposable temporary directories; no real candidate,
frozen/derived dataset, weight, reference original image, model, GPU or training
asset is touched.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import r5_candidate_convert as converter


def _sha_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class CandidateConvertTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.candidates = self.base / "candidates"
        self.candidates.mkdir()
        self._page_counter = 1000

    # ------------------------------------------------------------------
    # Synthetic fixture helpers
    # ------------------------------------------------------------------
    def _next_pageid(self) -> int:
        self._page_counter += 1
        return self._page_counter

    def _dhash(self, label: str) -> str:
        # Deterministic far-apart synthetic dHash64 values for non-duplicate fixtures.
        return hashlib.sha256(f"dhash:{label}".encode("utf-8")).hexdigest()[:16]

    def _write_evidence(
        self,
        shard: str,
        uid: str,
        *,
        license_name: str = "CC BY 4.0",
        pageid: int | None = None,
        write_json: bool = True,
        write_wiki: bool = True,
        evidence_override: str | None = None,
        wiki_override: str | None = None,
    ) -> tuple[str | None, str | None]:
        shard_dir = self.candidates / shard
        evidence_dir = shard_dir / "license_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        evidence_path = evidence_dir / f"{uid}.json"
        wiki_path = evidence_dir / f"{uid}.wiki"
        if write_json:
            payload = {
                "schema": "synthetic_license_evidence_v1",
                "uid": uid,
                "pageid": pageid,
                "license": {"short_name": license_name, "open_license_allowed": True},
                "license_gate": {"passed": True},
                "compliance_checks": {"all_required_checks_passed": True},
                "ai_generated_screen": {"pass": True},
            }
            evidence_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        if write_wiki:
            wiki_path.write_text("{{synthetic-license}}\n", encoding="utf-8")
        evidence_rel = evidence_override or (
            evidence_path.relative_to(self.base).as_posix() if write_json else "license_evidence/does_not_exist.json"
        )
        wiki_rel = wiki_override or (
            wiki_path.relative_to(self.base).as_posix() if write_wiki else "license_evidence/does_not_exist.wiki"
        )
        return evidence_rel, wiki_rel

    def _build_record(
        self,
        shard: str,
        uid: str,
        *,
        label: str = "wearing",
        label_code: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        subtype: str | None = None,
        group: str | None = None,
        license_name: str = "CC BY 4.0",
        attribution_required: bool = True,
        realness: str | None = "real_human",
        dhash_hex: str = "0123456789abcdef",
        sha256_override: str | None = None,
        pageid: int | None = None,
        url: str | None = None,
        title: str | None = None,
        write_evidence: bool = True,
        write_wiki: bool = True,
        variant: str = "standard",
        extra: dict[str, object] | None = None,
        remove: list[str] | None = None,
        evidence_path_override: str | None = None,
        image_path_override: str | None = None,
    ) -> dict[str, object]:
        if pageid is None:
            pageid = self._next_pageid()
        if category is None:
            category = "non_real_person" if realness == "non_real" else "transparent_goggles"
        if subcategory is None:
            subcategory = "cartoon_game" if realness == "non_real" else None
        if subtype is None:
            subtype = "game_character_art" if realness == "non_real" else "transparent_goggles"
        if group is None:
            group = f"group_{shard}_{uid}"
        source_url = url or f"https://commons.wikimedia.org/wiki/File:{uid}.jpg"
        source_title = title or f"File:{uid}.jpg"
        content = f"synthetic-image-{shard}-{uid}".encode("utf-8")
        image_path = self.candidates / shard / "images" / f"{uid}.jpg"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(content)
        sha256 = sha256_override or _sha_bytes(content)
        evidence_rel, wiki_rel = self._write_evidence(
            shard,
            uid,
            license_name=license_name,
            pageid=pageid,
            write_json=write_evidence,
            write_wiki=write_wiki,
            evidence_override=evidence_path_override,
            wiki_override=None,
        )
        if image_path_override is not None:
            image_ref = image_path_override
        elif variant == "shardB":
            image_ref = image_path.relative_to(self.base).as_posix()
        else:
            image_ref = image_path.relative_to(self.base).as_posix()
        dhash_int = int(dhash_hex, 16)
        self_check = {
            "review_confidence": "high",
            "ambiguity": "低：合成测试样本",
        }
        if variant == "shardA":
            record: dict[str, object] = {
                "uid": uid,
                "shard": shard,
                "path": image_ref,
                "candidate_category": subtype,
                "proposed_label": label,
                "self_check": self_check,
                "source_group_key": group,
                "source_id": f"commons_{pageid}",
                "source_pageid": pageid,
                "source_title": source_title,
                "source_url": source_url,
                "source_repository": "Wikimedia Commons",
                "author": f"Author {uid}",
                "credit": f"Credit {uid}",
                "license": license_name,
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_evidence": evidence_rel,
                "license_evidence_wikitext": wiki_rel,
                "attribution_required": attribution_required,
                "sha256": sha256,
                "bytes": len(content),
                "format": "JPEG",
                "width": 1280,
                "height": 720,
                "dhash": dhash_int,
                "dhash_hex": dhash_hex,
                "dhash64": dhash_hex,
                "is_non_real_person": realness == "non_real",
                "review_status": "single_reviewer_synthetic",
                "reviewer": "synthetic-test",
            }
        elif variant == "shardB":
            record = {
                "candidate_id": uid,
                "shard": shard,
                "category": category,
                "subtype": subtype,
                "proposed_label": label,
                "proposed_label_code": label_code if label_code is not None else label,
                "self_check": self_check,
                "source_id": f"commons:{pageid}",
                "source_group_key": group,
                "source_repository": "Wikimedia Commons",
                "title": source_title,
                "source_page_url": source_url,
                "artist": f"Artist {uid}",
                "credit": f"Credit {uid}",
                "license": license_name,
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "attribution_required": "true" if attribution_required else "false",
                "license_evidence": evidence_rel,
                "local_image_path": image_ref,
                "sha256": sha256,
                "bytes": len(content),
                "format": "JPEG",
                "width": 1232,
                "height": 934,
                "dhash64": dhash_hex,
                "dhash64_int": str(dhash_int),
            }
        else:
            record = {
                "uid": uid,
                "candidate_id": uid,
                "shard": shard,
                "proposed_label": label,
                "category": category,
                "subcategory": subcategory,
                "subsubcategory": subtype if subcategory else None,
                "subtype": subtype,
                "realness": realness,
                "source_group_key": group,
                "source_id": f"wikimedia_commons_pageid_{pageid}",
                "source_pageid": pageid,
                "source_title": source_title,
                "source_url": source_url,
                "source_repository": "Wikimedia Commons",
                "author": f"Author {uid}",
                "credit": f"Credit {uid}",
                "license": license_name,
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_evidence_path": evidence_rel,
                "license_wikitext_path": wiki_rel,
                "path": image_ref,
                "attribution_required": attribution_required,
                "attribution_text": f"Author {uid}, {license_name}, {source_url}",
                "sha256": sha256,
                "bytes": len(content),
                "format": "JPEG",
                "width": 640,
                "height": 480,
                "dhash64": str(dhash_int),
                "dhash_hex": dhash_hex,
                "self_check": self_check,
                "review_status": "single_reviewer_synthetic",
                "risk_notes": "synthetic test record",
            }
        if variant == "shardA" and label_code is not None:
            record["proposed_label"] = label_code
        if extra:
            record.update(extra)
        for key in remove or []:
            record.pop(key, None)
        return record

    def _write_manifest(self, shard: str, records: list[dict[str, object]], *, fmt: str = "json") -> Path:
        shard_dir = self.candidates / shard
        shard_dir.mkdir(parents=True, exist_ok=True)
        if fmt == "jsonl":
            path = shard_dir / "candidates_manifest.jsonl"
            path.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
        else:
            path = shard_dir / "candidates_manifest.json"
            path.write_text(
                json.dumps({"schema": "synthetic_manifest_v1", "records": records}, ensure_ascii=False),
                encoding="utf-8",
            )
        return path

    def _write_refs(
        self,
        *,
        course_records: list[dict[str, object]] | None = None,
        challenge_records: list[dict[str, object]] | None = None,
    ) -> list[dict[str, object]]:
        course_path = self.base / "dataset" / "processed" / "course1000_v1_20261219" / "manifest.json"
        challenge_path = self.base / "dataset" / "processed" / "challenge200_m2_20261219" / "manifest.json"
        course_path.parent.mkdir(parents=True, exist_ok=True)
        challenge_path.parent.mkdir(parents=True, exist_ok=True)
        if course_records is None:
            course_records = [{
                "uid": "REF-OLD-1",
                "sha256": "a" * 64,
                "dhash_hex": "ffffffffffffffff",
                "path": "dataset/raw/originals/does_not_exist_course.jpg",
            }]
        if challenge_records is None:
            challenge_records = [{
                "uid": "REF-OLD-2",
                "sha256": "c" * 64,
                "dhash_hex": "2222222222222222",
                "path": "dataset/raw/originals/does_not_exist_challenge.jpg",
            }]
        course_path.write_text(json.dumps({"records": course_records}, ensure_ascii=False), encoding="utf-8")
        challenge_path.write_text(json.dumps({"records": challenge_records}, ensure_ascii=False), encoding="utf-8")
        return [
            {"name": "course1000_v1_20261219", "path": course_path.relative_to(self.base).as_posix()},
            {"name": "challenge200_m2_20261219", "path": challenge_path.relative_to(self.base).as_posix()},
        ]

    def _run(
        self,
        refs: list[dict[str, object]],
        *,
        write: bool = False,
        output_dir: Path | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        return converter.run_conversion(
            candidates_root=self.candidates,
            output_dir=output_dir or (self.base / "out"),
            reference_manifests=refs,
            write=write,
            base=self.base,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------
    def test_normalization_schema_variants_and_jsonl(self) -> None:
        refs = self._write_refs()
        shard_a_record = self._build_record(
            "shardA",
            "R5A-TEST-001",
            label="佩戴",
            label_code="wearing",
            category="transparent_goggles",
            subtype="transparent_goggles",
            group="group_a1",
            license_name="Public domain",
            attribution_required=False,
            dhash_hex="00000000000000ff",
            variant="shardA",
        )
        self._write_manifest("shardA", [shard_a_record], fmt="json")

        # shardB style: Chinese proposed_label + proposed_label_code, no realness
        # field (normalized to real_human with warning), local_image_path,
        # source_page_url, artist, string attribution_required, dhash64_int.
        shard_b_record = self._build_record(
            "shardB",
            "R5B-TEST-001",
            label="未佩戴",
            label_code="not_wearing",
            category="masks",
            subtype="masks_not_wearing__mask_only",
            group="group_b1",
            license_name="CC BY 2.0",
            attribution_required=True,
            dhash_hex="0000000000000f00",
            variant="shardB",
        )
        self._write_manifest("shardB", [shard_b_record], fmt="jsonl")

        # shardC style JSONL: non-real track, decimal 15-digit dhash64 plus
        # dhash_hex (regression for 15-digit decimal parsing), attribution true.
        shard_c_record = self._build_record(
            "shardC",
            "R5C-TEST-001",
            label="unable_to_determine",
            category="non_real_person",
            subcategory="cartoon_game",
            subtype="game_character_art",
            group="group_c1",
            license_name="CC BY-SA 4.0",
            attribution_required=True,
            realness="non_real",
            dhash_hex="0003070707060200",
            variant="standard",
        )
        shard_c_record["dhash64"] = "852151694131712"  # 15-digit decimal, equals 0x0003070707060200
        self._write_manifest("shardC", [shard_c_record], fmt="jsonl")

        result = self._run(refs, write=False)
        self.assertFalse(result["written"])
        self.assertFalse((self.base / "out").exists())
        summary = result["summary"]
        self.assertEqual(summary["records_loaded_raw"], 3)
        self.assertEqual(summary["normalized_total"], 3)
        self.assertEqual(summary["schema_blocked_total"], 0)
        self.assertEqual(summary["usable_total"], 3)
        self.assertEqual(summary["usable_by_track"], {"non_real": 1, "real_human": 2})

        records = {record["record_id"]: record for record in result["artifacts"]["normalized_records"]}
        a = records["shardA::R5A-TEST-001"]
        self.assertEqual(a["candidate_id"], "R5A-TEST-001")
        self.assertEqual(a["uid_source"], "uid")
        self.assertEqual(a["candidate_id_source"], "uid_fallback")
        self.assertEqual(a["proposed_label"], "wearing")
        self.assertEqual(a["subtype"], "transparent_goggles")
        self.assertEqual(a["source_shard"], "shardA")
        self.assertEqual(a["source_group_key"], "group_a1")
        self.assertEqual(a["source_id"], "commons_1001")
        self.assertEqual(a["author"], "Author R5A-TEST-001")
        self.assertEqual(a["credit"], "Credit R5A-TEST-001")
        self.assertEqual(a["license"], "Public domain")
        self.assertEqual(a["license_url"], "https://creativecommons.org/licenses/by/4.0/")
        self.assertTrue(a["license_evidence_exists"])
        self.assertEqual(a["license_evidence_path"], f"candidates/shardA/license_evidence/R5A-TEST-001.json")
        self.assertTrue(a["license_wikitext_exists"])
        self.assertEqual(a["sha256"], a["sha256"].lower())
        self.assertEqual(len(a["sha256"]), 64)
        self.assertEqual(a["bytes"], len(f"synthetic-image-shardA-R5A-TEST-001".encode("utf-8")))
        self.assertEqual(a["format"], "JPEG")
        self.assertEqual((a["width"], a["height"]), (1280, 720))
        self.assertEqual(a["dhash64"], "00000000000000ff")
        self.assertEqual(a["dhash64_int"], int("00000000000000ff", 16))
        self.assertIsInstance(a["self_check"], dict)
        self.assertEqual(a["review_status"], "single_reviewer_synthetic")
        self.assertEqual(a["realness"], "real_human")
        self.assertFalse(a["is_non_real"])
        self.assertTrue(a["schema_valid"])
        self.assertTrue(a["eligible_for_split"])
        self.assertIsNotNone(a["split"])
        self.assertEqual(a["split_track"], "real_human")

        b = records["shardB::R5B-TEST-001"]
        self.assertEqual(b["proposed_label"], "not_wearing")
        self.assertEqual(b["proposed_label_source"], "proposed_label_code")
        self.assertEqual(b["category"], "masks")
        self.assertEqual(b["subtype"], "masks_not_wearing__mask_only")
        self.assertEqual(b["source_url"], "https://commons.wikimedia.org/wiki/File:R5B-TEST-001.jpg")
        self.assertEqual(b["author"], "Artist R5B-TEST-001")  # artist alias normalized as author
        self.assertEqual(b["author_field_key"], "artist")
        self.assertIs(b["attribution_required"], True)
        self.assertEqual(b["dhash64"], "0000000000000f00")
        self.assertEqual(b["dhash64_int"], int("0000000000000f00", 16))
        self.assertEqual(b["path"], "candidates/shardB/images/R5B-TEST-001.jpg")
        self.assertTrue(b["path_exists"])
        self.assertEqual(b["realness"], "real_human")
        self.assertEqual(b["realness_source"], "inferred_absent_non_real_signal")
        self.assertIn("realness_inferred_as_real_human", b["warnings"])
        self.assertIn("license_wikitext_not_declared", b["warnings"])
        self.assertTrue(b["schema_valid"])
        self.assertTrue(b["eligible_for_split"])

        c = records["shardC::R5C-TEST-001"]
        self.assertEqual(c["proposed_label"], "unable_to_determine")
        self.assertEqual(c["realness"], "non_real")
        self.assertEqual(c["track"], "non_real")
        self.assertIs(c["is_non_real"], True)
        self.assertEqual(c["dhash64"], "0003070707060200")
        self.assertEqual(c["dhash64_int"], 852151694131712)
        self.assertTrue(c["schema_valid"])
        self.assertTrue(c["eligible_for_split"])
        self.assertEqual(c["split_track"], "non_real")

        # Usable stats are reported by subtype x label x license x shard and keep non-real separate.
        stats = result["artifacts"]["merge_summary"]["usable_stats"]
        combos = {
            (row["subtype"], row["proposed_label"], row["license"], row["source_shard"], row["track"]): row["count"]
            for row in stats["by_subtype_label_license_shard"]
        }
        self.assertEqual(combos, {
            ("transparent_goggles", "wearing", "Public domain", "shardA", "real_human"): 1,
            ("masks_not_wearing__mask_only", "not_wearing", "CC BY 2.0", "shardB", "real_human"): 1,
            ("game_character_art", "unable_to_determine", "CC BY-SA 4.0", "shardC", "non_real"): 1,
        })
        self.assertEqual(stats["by_track"], {"non_real": 1, "real_human": 2})
        self.assertEqual(stats["by_label"], {"not_wearing": 1, "unable_to_determine": 1, "wearing": 1})
        # No old reference image path was opened.
        self.assertFalse(result["artifacts"]["dry_run_report"]["old_reference_image_paths_opened"])
        self.assertEqual(result["artifacts"]["references"][0]["old_image_paths_opened"], False)

    def test_missing_fields_license_evidence_and_nonreal_label_blocking(self) -> None:
        refs = self._write_refs()
        missing_fields = self._build_record(
            "shardA",
            "BAD-MISSING",
            label="wearing",
            subtype="transparent_goggles",
            realness="real_human",
            dhash_hex=self._dhash("BAD-MISSING"),
            remove=["proposed_label", "source_group_key", "category", "candidate_category", "subtype", "realness", "is_non_real_person"],
            variant="shardA",
        )
        missing_evidence = self._build_record(
            "shardA",
            "BAD-EVIDENCE",
            label="wearing",
            subtype="transparent_goggles",
            dhash_hex=self._dhash("BAD-EVIDENCE"),
            write_evidence=False,
            variant="shardA",
        )
        missing_meta = self._build_record(
            "shardA",
            "BAD-META",
            label="wearing",
            subtype="transparent_goggles",
            dhash_hex=self._dhash("BAD-META"),
            remove=["width", "dhash64", "dhash_hex", "dhash"],
            variant="shardA",
        )
        nonreal_wearing = self._build_record(
            "shardC",
            "BAD-NONREAL-WEARING",
            label="wearing",
            category="non_real_person",
            subcategory="cartoon_game",
            subtype="game_character_art",
            group="group_bad_nonreal",
            license_name="CC BY-SA 4.0",
            attribution_required=True,
            realness="non_real",
            dhash_hex=self._dhash("BAD-NONREAL-WEARING"),
            extra={
                "expected_label": "wearing",
                "expected_behavior": "decide_wearing",
            },
            variant="standard",
        )
        # shardA manifest JSON; non-real record in a separate shardC JSONL file.
        self._write_manifest("shardA", [missing_fields, missing_evidence, missing_meta], fmt="json")
        self._write_manifest("shardC", [nonreal_wearing], fmt="jsonl")

        out_dir = self.base / "evidence_missing_fields"
        result = self._run(refs, write=True, output_dir=out_dir)
        errors = result["artifacts"]["errors"]
        blocking_by_record: dict[str, set[str]] = {}
        for entry in errors["errors"]:
            if entry.get("severity") == "blocking":
                blocking_by_record.setdefault(str(entry.get("record_id")), set()).add(str(entry.get("code")))
        self.assertGreater(errors["summary"]["blocking_error_entries"], 0)
        self.assertIn("missing_proposed_label", blocking_by_record["shardA::BAD-MISSING"])
        self.assertIn("missing_source_group_key", blocking_by_record["shardA::BAD-MISSING"])
        self.assertIn("missing_category_or_subtype", blocking_by_record["shardA::BAD-MISSING"])
        self.assertIn("missing_realness", blocking_by_record["shardA::BAD-MISSING"])
        self.assertIn("license_evidence_missing_file", blocking_by_record["shardA::BAD-EVIDENCE"])
        self.assertIn("missing_width", blocking_by_record["shardA::BAD-META"])
        self.assertIn("missing_dhash64", blocking_by_record["shardA::BAD-META"])
        self.assertIn("non_real_label_must_be_unable", blocking_by_record["shardC::BAD-NONREAL-WEARING"])
        self.assertIn("non_real_expected_label_must_be_unable", blocking_by_record["shardC::BAD-NONREAL-WEARING"])
        self.assertIn("non_real_expected_behavior_must_not_verdict", blocking_by_record["shardC::BAD-NONREAL-WEARING"])

        # Every input record is retained in normalized JSONL with blocking status,
        # no missing field is fabricated, and nothing enters the split draft.
        normalized_lines = (out_dir / "normalized_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(normalized_lines), 4)
        records = {row["record_id"]: row for row in (json.loads(line) for line in normalized_lines)}
        self.assertFalse(records["shardA::BAD-MISSING"]["schema_valid"])
        self.assertIsNone(records["shardA::BAD-MISSING"]["proposed_label"])
        self.assertIsNone(records["shardA::BAD-MISSING"]["source_group_key"])
        self.assertFalse(records["shardA::BAD-MISSING"]["eligible_for_split"])
        self.assertIsNone(records["shardA::BAD-MISSING"]["split"])
        self.assertEqual(records["shardC::BAD-NONREAL-WEARING"]["realness"], "non_real")
        self.assertIs(records["shardC::BAD-NONREAL-WEARING"]["is_non_real"], True)
        # Non-real label violation is retained as a blocking error, never counted as usable wearing.
        self.assertEqual(records["shardC::BAD-NONREAL-WEARING"]["proposed_label"], "wearing")
        self.assertFalse(records["shardC::BAD-NONREAL-WEARING"]["eligible_for_split"])
        self.assertNotIn("_errors", records["shardA::BAD-EVIDENCE"])
        summary = result["artifacts"]["merge_summary"]
        self.assertEqual(summary["counts"]["usable_total"], 0)
        self.assertEqual(summary["counts"]["usable_by_track"], {})
        self.assertEqual(summary["counts"]["schema_blocked_total"], 4)
        split = result["artifacts"]["split_proposal_draft"]
        self.assertEqual(split["tracks"]["real_human"]["total_candidates"], 0)
        self.assertEqual(split["tracks"]["non_real"]["total_candidates"], 0)
        # Both error report files exist and are equivalent.
        self.assertEqual(
            json.loads((out_dir / "schema_errors.json").read_text(encoding="utf-8")),
            json.loads((out_dir / "errors.json").read_text(encoding="utf-8")),
        )

    def test_cross_shard_near_duplicate_and_reference_metadata_only(self) -> None:
        refs = self._write_refs(
            course_records=[{
                "uid": "REF-COURSE-1",
                "sha256": "a" * 64,
                "dhash_hex": "ffffffffffffffff",
                "source_title": "File:Old Course.jpg",
                "source_pageid": 900001,
                "source_url": "https://commons.wikimedia.org/wiki/File:Old_Course.jpg",
                "path": "dataset/raw/originals/never_opened_course.jpg",
            }],
            challenge_records=[{
                "uid": "REF-M2-1",
                "sha256": "c" * 64,
                "dhash_hex": "2222222222222222",
                "path": "dataset/raw/originals/never_opened_m2.jpg",
            }],
        )
        shared_sha = "1" * 64
        a1 = self._build_record(
            "shardA", "DUP-A1", label="wearing", subtype="transparent_goggles",
            group="g_a1", realness="real_human", dhash_hex="0000000000000000",
            sha256_override=shared_sha, variant="shardA",
        )
        b1_exact = self._build_record(
            "shardB", "DUP-B1", label="wearing", subtype="transparent_goggles",
            group="g_b1", realness="real_human", dhash_hex="0000000000000000",
            sha256_override=shared_sha, variant="shardA",
        )
        b2_near = self._build_record(
            "shardB", "DUP-B2", label="wearing", subtype="transparent_goggles",
            group="g_b2", realness="real_human", dhash_hex="0000000000000001",
            variant="shardA",
        )
        c1_unique = self._build_record(
            "shardC", "UNIQ-C1", label="unable_to_determine", category="non_real_person",
            subcategory="cartoon_game", subtype="game_character_art", group="g_c1",
            realness="non_real", dhash_hex="00000000000001ff", variant="standard",
        )
        c2_ref_dhash = self._build_record(
            "shardC", "REFNEAR-C2", label="unable_to_determine", category="non_real_person",
            subcategory="dolls_sculptures", subtype="dolls_figurines", group="g_c2",
            realness="non_real", dhash_hex="fffffffffffffffe", variant="standard",
        )
        c3_ref_sha = self._build_record(
            "shardC", "REFEXACT-C3", label="unable_to_determine", category="non_real_person",
            subcategory="dolls_sculptures", subtype="dolls_figurines", group="g_c3",
            realness="non_real", dhash_hex="1111111111111111",
            sha256_override="c" * 64, variant="standard",
        )
        self._write_manifest("shardA", [a1], fmt="json")
        self._write_manifest("shardB", [b1_exact, b2_near], fmt="json")
        self._write_manifest("shardC", [c1_unique, c2_ref_dhash, c3_ref_sha], fmt="jsonl")
        before_files = {
            path.relative_to(self.base).as_posix(): path.read_bytes()
            for path in self.candidates.rglob("*") if path.is_file()
        }
        before_refs = {
            path.relative_to(self.base).as_posix(): path.read_bytes()
            for path in (self.base / "dataset").rglob("*") if path.is_file()
        }
        out_dir = self.base / "evidence_duplicates"
        result = self._run(refs, write=True, output_dir=out_dir)
        # Old reference image paths were never opened (they do not exist).
        self.assertFalse((self.base / "dataset/raw/originals/never_opened_course.jpg").exists())
        self.assertEqual(before_refs, {
            path.relative_to(self.base).as_posix(): path.read_bytes()
            for path in (self.base / "dataset").rglob("*") if path.is_file()
        })
        samples = result["summary"]
        self.assertEqual(samples["normalized_total"], 6)
        self.assertEqual(samples["schema_blocked_total"], 0)
        self.assertEqual(samples["usable_total"], 2)
        self.assertEqual(samples["duplicate_excluded_schema_valid"], 4)

        duplicate_report = result["artifacts"]["duplicate_report"]
        self.assertEqual(duplicate_report["counts"]["exact_duplicate_groups_within_candidates"], 1)
        exact_group = duplicate_report["within_candidate"]["exact_sha256_groups"][0]
        self.assertEqual({item["uid"] for item in exact_group["records"]}, {"DUP-A1", "DUP-B1"})
        near_pairs = duplicate_report["within_candidate"]["near_pairs_le_threshold"]
        self.assertTrue(any(
            {pair["uid_a"], pair["uid_b"]} == {"DUP-A1", "DUP-B2"} and pair["hamming"] == 1
            for pair in near_pairs
        ))
        sections = {section["metadata"]["name"]: section for section in duplicate_report["reference_comparisons"]}
        self.assertEqual(sections["course1000_v1_20261219"]["dhash_match_candidate_count"], 1)
        self.assertEqual(sections["challenge200_m2_20261219"]["exact_match_candidate_count"], 1)
        self.assertFalse(sections["course1000_v1_20261219"]["metadata"]["old_image_paths_opened"])
        reasons = set(duplicate_report["counts"]["excluded_by_reason"])
        self.assertTrue({
            "exact_sha256_candidate_duplicate",
            "dhash_candidate_duplicate",
            "dhash_le_threshold_reference_match",
            "exact_sha256_reference_match",
        }.issubset(reasons))
        excluded_by_uid = {item["uid"]: item for item in duplicate_report["exclusion_records"]}
        self.assertEqual(set(excluded_by_uid), {"DUP-B1", "DUP-B2", "REFNEAR-C2", "REFEXACT-C3"})
        self.assertIn("exact_sha256_candidate_duplicate", excluded_by_uid["DUP-B1"]["reasons"])
        self.assertIn("dhash_candidate_duplicate", excluded_by_uid["DUP-B2"]["reasons"])
        self.assertIn("dhash_le_threshold_reference_match", excluded_by_uid["REFNEAR-C2"]["reasons"])
        self.assertIn("exact_sha256_reference_match", excluded_by_uid["REFEXACT-C3"]["reasons"])
        self.assertEqual(set(duplicate_report["counts"]["accepted_unique_record_ids"]), {
            "shardA::DUP-A1", "shardC::UNIQ-C1",
        })
        normalized = {row["record_id"]: row for row in result["artifacts"]["normalized_records"]}
        self.assertEqual(normalized["shardA::DUP-A1"]["duplicate_status"], "unique")
        self.assertEqual(normalized["shardB::DUP-B1"]["duplicate_status"], "excluded_duplicate")
        self.assertTrue(normalized["shardB::DUP-B1"]["duplicate_excluded"])
        self.assertEqual(normalized["shardC::UNIQ-C1"]["duplicate_status"], "unique")
        self.assertTrue(normalized["shardC::UNIQ-C1"]["eligible_for_split"])
        # Candidate and reference files remain untouched; only normalized/evidence outputs were written.
        after_files = {
            path.relative_to(self.base).as_posix(): path.read_bytes()
            for path in self.candidates.rglob("*") if path.is_file()
        }
        self.assertEqual(before_files, after_files)
        self.assertTrue((out_dir / "duplicate_report.json").is_file())

    def test_non_real_track_invariant_and_group_isolated_split(self) -> None:
        refs = self._write_refs()
        real_records: list[dict[str, object]] = []
        # g_real_multi has two records in the same group; all group members must stay in one split.
        real_records.append(self._build_record(
            "shardA", "REAL-1", label="wearing", subtype="transparent_goggles",
            group="g_real_multi", realness="real_human", dhash_hex=self._dhash("REAL-1"), variant="shardA",
        ))
        real_records.append(self._build_record(
            "shardB", "REAL-2", label="wearing", subtype="transparent_goggles",
            group="g_real_multi", realness="real_human", dhash_hex=self._dhash("REAL-2"), variant="shardA",
        ))
        real_specs = [
            ("REAL-3", "not_wearing", "ordinary_glasses", "g_real_3", "shardB"),
            ("REAL-4", "wearing", "side_shield", "g_real_4", "shardA"),
            ("REAL-5", "not_wearing", "masks_not_wearing__mask_only", "g_real_5", "shardB"),
            ("REAL-6", "wearing", "transparent_goggles", "g_real_6", "shardA"),
            ("REAL-7", "not_wearing", "ordinary_glasses", "g_real_7", "shardB"),
            ("REAL-8", "wearing", "side_shield", "g_real_8", "shardA"),
        ]
        for uid, label, subtype, group, shard in real_specs:
            real_records.append(self._build_record(
                shard, uid, label=label, subtype=subtype, group=group,
                realness="real_human", dhash_hex=self._dhash(uid), variant="shardA",
            ))
        nonreal_records: list[dict[str, object]] = []
        for index in range(1, 9):
            subtype = "game_character_art" if index % 2 else "dolls_figurines"
            nonreal_records.append(self._build_record(
                "shardC", f"NONREAL-{index}", label="unable_to_determine",
                category="non_real_person", subcategory="cartoon_game",
                subtype=subtype, group=f"g_nonreal_{index}", realness="non_real",
                dhash_hex=self._dhash(f"NONREAL-{index}"), variant="standard",
            ))
        # Deliberately mixed group: non-real must not mix with real in one group/track.
        mixed_real = self._build_record(
            "shardA", "MIXED-REAL", label="wearing", subtype="transparent_goggles",
            group="g_mixed_track", realness="real_human",
            dhash_hex=self._dhash("MIXED-REAL"), variant="shardA",
        )
        mixed_nonreal = self._build_record(
            "shardC", "MIXED-NONREAL", label="unable_to_determine",
            category="non_real_person", subcategory="cartoon_game", subtype="game_character_art",
            group="g_mixed_track", realness="non_real",
            dhash_hex=self._dhash("MIXED-NONREAL"), variant="standard",
        )
        self._write_manifest("shardA", [r for r in real_records if r.get("shard") == "shardA"] + [mixed_real], fmt="json")
        self._write_manifest("shardB", [r for r in real_records if r.get("shard") == "shardB"], fmt="json")
        self._write_manifest("shardC", nonreal_records + [mixed_nonreal], fmt="jsonl")

        ratios = {"train": 0.4, "dev": 0.2, "val": 0.2, "sealed_test": 0.2}
        out_dir = self.base / "evidence_split"
        result = self._run(refs, write=True, output_dir=out_dir, ratios=ratios, seed=123)
        summary = result["artifacts"]["merge_summary"]
        self.assertEqual(summary["counts"]["usable_by_track"], {"non_real": 8, "real_human": 8})
        self.assertEqual(summary["counts"]["usable_total"], 16)
        # Mixed group records are blocked by the non-real/real track invariant.
        normalized = {row["record_id"]: row for row in result["artifacts"]["normalized_records"]}
        for record_id in ("shardA::MIXED-REAL", "shardC::MIXED-NONREAL"):
            self.assertFalse(normalized[record_id]["schema_valid"])
            self.assertIn("group_mixed_realness_tracks", normalized[record_id]["blocking_errors"])
            self.assertFalse(normalized[record_id]["eligible_for_split"])
            self.assertIsNone(normalized[record_id]["split"])

        split = result["artifacts"]["split_proposal_draft"]
        self.assertTrue(split["draft_only"])
        self.assertFalse(split["formal_freeze_performed"])
        self.assertEqual(split["parameters"]["ratios"], ratios)
        self.assertEqual(split["parameters"]["seed"], 123)
        self.assertIn("sealed_test", split["splits"])
        self.assertEqual(split["invariants"]["cross_split_groups"], [])
        self.assertEqual(split["invariants"]["non_real_mixed_into_real_track_count"], 0)
        usable_ids_by_track = {
            track: {
                row["record_id"]
                for row in result["artifacts"]["normalized_records"]
                if row["eligible_for_split"] and row["realness"] == track
            }
            for track in ("real_human", "non_real")
        }
        seen_ids: list[str] = []
        for track in ("real_human", "non_real"):
            track_data = split["tracks"][track]
            group_splits: dict[str, set[str]] = {}
            track_ids: list[str] = []
            for split_name in converter.SPLITS:
                section = track_data["splits"][split_name]
                for row in section["records"]:
                    self.assertEqual(row["realness"], track)
                    track_ids.append(row["record_id"])
                    group_splits.setdefault(row["source_group_key"], set()).add(split_name)
                self.assertEqual(section["count"], len(section["records"]))
            self.assertEqual(len(track_ids), len(set(track_ids)))
            self.assertEqual(set(track_ids), usable_ids_by_track[track])
            self.assertTrue(all(len(splits) == 1 for splits in group_splits.values()))
            seen_ids.extend(track_ids)
            if track == "real_human":
                self.assertNotIn("shardC::NONREAL-1", track_ids)
            else:
                self.assertTrue(all(record_id.startswith("shardC::NONREAL-") for record_id in track_ids))
                self.assertTrue(all(
                    row["proposed_label"] == "unable_to_determine"
                    for split_name in converter.SPLITS
                    for row in track_data["splits"][split_name]["records"]
                ))
        self.assertEqual(len(seen_ids), len(set(seen_ids)))
        self.assertEqual(set(seen_ids), usable_ids_by_track["real_human"] | usable_ids_by_track["non_real"])
        # Same group's two records are in the same split, not merely same group key aggregate.
        real_group_splits: dict[str, set[str]] = {}
        for split_name in converter.SPLITS:
            for row in split["tracks"]["real_human"]["splits"][split_name]["records"]:
                if row["source_group_key"] == "g_real_multi":
                    real_group_splits.setdefault(split_name, set()).add(row["record_id"])
        self.assertEqual(len(real_group_splits), 1)
        self.assertEqual(next(iter(real_group_splits.values())), {"shardA::REAL-1", "shardB::REAL-2"})

        # Deterministic with same seed/ratios.
        result_again = self._run(refs, write=False, ratios=ratios, seed=123)
        split_again = result_again["artifacts"]["split_proposal_draft"]
        for track in ("real_human", "non_real"):
            for split_name in converter.SPLITS:
                self.assertEqual(
                    sorted(row["record_id"] for row in split["tracks"][track]["splits"][split_name]["records"]),
                    sorted(row["record_id"] for row in split_again["tracks"][track]["splits"][split_name]["records"]),
                )
        # Configurable ratios: all usable records go to train when train=1.0 and others=0.
        train_only = self._run(
            refs, write=False,
            ratios={"train": 1.0, "dev": 0.0, "val": 0.0, "sealed_test": 0.0},
            seed=123,
        )["artifacts"]["split_proposal_draft"]
        self.assertEqual(train_only["tracks"]["real_human"]["splits"]["train"]["count"], 8)
        self.assertEqual(train_only["tracks"]["non_real"]["splits"]["train"]["count"], 8)
        for split_name in ("dev", "val", "sealed_test"):
            self.assertEqual(train_only["tracks"]["real_human"]["splits"][split_name]["count"], 0)
            self.assertEqual(train_only["tracks"]["non_real"]["splits"][split_name]["count"], 0)
        with self.assertRaises(ValueError):
            converter.validate_ratios({"train": 0.5, "dev": 0.2, "val": 0.2, "sealed_test": 0.2})
        with self.assertRaises(ValueError):
            converter.validate_ratios({"train": 1.0, "dev": 0.0, "val": 0.0, "extra": 0.0})
        self.assertTrue((out_dir / "split_proposal_draft.json").is_file())

    def test_no_writes_to_protected_or_frozen_dirs_and_export_files(self) -> None:
        refs = self._write_refs()
        record_a = self._build_record(
            "shardA", "EXPORT-A", label="wearing", subtype="transparent_goggles",
            group="g_export_a", realness="real_human", dhash_hex=self._dhash("EXPORT-A"), variant="shardA",
        )
        record_b = self._build_record(
            "shardC", "EXPORT-C", label="unable_to_determine", category="non_real_person",
            subcategory="cartoon_game", subtype="game_character_art", group="g_export_c",
            realness="non_real", dhash_hex=self._dhash("EXPORT-C"), variant="standard",
        )
        self._write_manifest("shardA", [record_a], fmt="json")
        self._write_manifest("shardC", [record_b], fmt="jsonl")
        sentinel_processed = self.base / "dataset" / "processed" / "sentinel_frozen.txt"
        sentinel_processed.write_text("frozen sentinel", encoding="utf-8")
        sentinel_weights = self.base / "weights" / "sentinel.txt"
        sentinel_weights.parent.mkdir(parents=True, exist_ok=True)
        sentinel_weights.write_text("weights sentinel", encoding="utf-8")
        sentinel_candidate = self.candidates / "shardA" / "original_sentinel.bin"
        sentinel_candidate.write_bytes(b"candidate original sentinel")
        snapshot_before = {
            path.relative_to(self.base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.base.rglob("*") if path.is_file()
        }
        # write=False must not create output_dir or write any file.
        no_write_out = self.base / "dry_run_should_not_exist"
        result = self._run(refs, write=False, output_dir=no_write_out)
        self.assertFalse(no_write_out.exists())
        self.assertFalse(result["written"])

        forbidden_outputs = [
            self.base / "dataset" / "processed" / "new_draft",
            self.base / "dataset" / "raw" / "new_draft",
            self.base / "dataset" / "interim" / "codebuddy1" / "new_draft",
            self.base / "dataset" / "goggles" / "new_draft",
            self.base / "weights" / "new_draft",
            self.candidates / "shardA" / "out_draft",
            self.base / ".archive" / "new_draft",
        ]
        for forbidden in forbidden_outputs:
            with self.assertRaises(ValueError):
                self._run(refs, write=True, output_dir=forbidden)
            self.assertFalse(forbidden.exists())
        snapshot_after_forbidden = {
            path.relative_to(self.base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.base.rglob("*") if path.is_file()
        }
        self.assertEqual(snapshot_before, snapshot_after_forbidden)

        out_dir = self.base / ".cache" / "dataset_work" / "temporary" / "R5_05_06_data_prep"
        written = self._run(refs, write=True, output_dir=out_dir)
        self.assertTrue(written["written"])
        self.assertEqual(set(written["written_files"]), set(converter.OUTPUT_FILENAMES))
        for filename in converter.OUTPUT_FILENAMES:
            self.assertTrue((out_dir / filename).is_file(), filename)
        for filename in (
            "merge_summary.json", "duplicate_report.json", "schema_errors.json",
            "errors.json", "split_proposal_draft.json", "dry_run_report.json", "progress.json",
        ):
            json.loads((out_dir / filename).read_text(encoding="utf-8"))
        normalized_rows = [
            json.loads(line)
            for line in (out_dir / "normalized_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(normalized_rows), 2)
        self.assertTrue(all("_errors" not in row for row in normalized_rows))
        dry_run = json.loads((out_dir / "dry_run_report.json").read_text(encoding="utf-8"))
        self.assertFalse(dry_run["formal_freeze_performed"])
        self.assertFalse(dry_run["training_performed"])
        self.assertFalse(dry_run["gpu_used"])
        self.assertFalse(dry_run["inference_performed"])
        self.assertFalse(dry_run["frozen_or_derived_data_modified"])
        self.assertFalse(dry_run["old_reference_image_paths_opened"])
        self.assertEqual(dry_run["coverage"]["records_loaded_raw"], 2)
        split = json.loads((out_dir / "split_proposal_draft.json").read_text(encoding="utf-8"))
        self.assertTrue(split["draft_only"])
        self.assertFalse(split["formal_freeze_performed"])
        self.assertEqual(split["historical_boundary"]["old_reference_image_paths_opened"], False)
        progress = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
        self.assertFalse(progress["boundaries"]["training_run"])
        self.assertFalse(progress["boundaries"]["gpu_used"])
        self.assertFalse(progress["boundaries"]["formal_freeze_written"])
        self.assertTrue(progress["cpu_only"])
        self.assertIn("cpu_only_reason", progress)
        self.assertIn("formal_freeze_performed", dry_run)
        report = (out_dir / "candidate_readiness_report.md").read_text(encoding="utf-8")
        self.assertIn("Round5 R5-05/06", report)
        self.assertIn("未冻结", report)
        self.assertIn("E09", report)
        self.assertIn("E11", report)
        self.assertIn("E12", report)
        # Inputs (candidates, reference manifests, frozen sentinels, weights sentinel) unchanged.
        snapshot_after_export = {
            path.relative_to(self.base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.base.rglob("*") if path.is_file() and out_dir not in path.parents and path != out_dir
        }
        # Everything that existed before the export remains byte-identical.
        self.assertEqual(snapshot_before, snapshot_after_export)
        # Explicit sentinel checks.
        self.assertEqual(sentinel_processed.read_text(encoding="utf-8"), "frozen sentinel")
        self.assertEqual(sentinel_weights.read_text(encoding="utf-8"), "weights sentinel")
        self.assertEqual(sentinel_candidate.read_bytes(), b"candidate original sentinel")


if __name__ == "__main__":
    unittest.main()
