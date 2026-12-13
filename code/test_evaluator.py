"""Adversarial tests verifying evaluator.py catches substantive decision, evidence, and constraint failures."""
from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import process_request
from config import SAMPLE_INPUT_CSV
from evaluator import evaluate_case
from tools import EvidenceStore


class TestEvaluatorAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = EvidenceStore()
        with SAMPLE_INPUT_CSV.open("r", encoding="utf-8") as f:
            cls.sample_reqs = {r["case_id"]: r for r in csv.DictReader(f)}
        cls.req_01 = cls.sample_reqs["case_01"]
        cls.valid_row_01 = process_request(cls.store, cls.req_01, llm=None, save_trace=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.store.close()

    def test_valid_case_passes(self) -> None:
        res = evaluate_case(self.store, self.req_01, dict(self.valid_row_01))
        self.assertEqual(res["verdict"], "PASS")

    def test_catches_incorrect_or_future_evidence_ref(self) -> None:
        bad = dict(self.valid_row_01)
        refs = json.loads(bad["evidence_refs_json"])
        refs.append({"source_id": "secondary-report_9999", "detail": "Fabricated or post-cutoff report"})
        bad["evidence_refs_json"] = json.dumps(refs)
        res = evaluate_case(self.store, self.req_01, bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("Unknown source_ids", res["reason"])

    def test_catches_empty_evidence_refs(self) -> None:
        bad = dict(self.valid_row_01)
        bad["evidence_refs_json"] = "[]"
        res = evaluate_case(self.store, self.req_01, bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("No evidence_refs_json", res["reason"])

    def test_catches_secondary_metric_violation(self) -> None:
        """Funding ad_13 in Boston (scope_110) has 12% uninstalls > 10% limit -> FAIL."""
        bad = dict(self.valid_row_01)
        bad["allocations_json"] = json.dumps([
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ])
        res = evaluate_case(self.store, self.req_01, bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("failing/pending secondary limit", res["reason"])

    def test_catches_budget_and_cap_exceedance(self) -> None:
        """Exceeding ad_limit ($55) and total budget ($180) -> FAIL."""
        bad = dict(self.valid_row_01)
        bad["allocations_json"] = json.dumps([
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 100},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ])
        bad["unallocated_budget_usd"] = "0"
        res = evaluate_case(self.store, self.req_01, bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("exceeds effective cap", res["reason"])
        self.assertIn("Budget mismatch", res["reason"])

    def test_catches_unsupported_ab_test_and_creative_claims(self) -> None:
        """Hallucinated comparison_id and unknown ad_variant_id in creative_recommendations -> FAIL."""
        bad = dict(self.valid_row_01)
        comps = json.loads(bad["comparisons_json"])
        comps.append({
            "status": "analyzed",
            "comparison_id": "ab-test_999",
            "arms": ["arm_01", "arm_02"],
            "varied": ["fake"],
            "held_fixed": ["fake"],
            "finding": "Unsupported claim",
        })
        bad["comparisons_json"] = json.dumps(comps)
        bad["creative_recommendations_json"] = json.dumps([
            {"ad_variant_id": "ad_999", "element": "copy", "proposed_change": "x", "source_id": "video-segment_999"}
        ])
        res = evaluate_case(self.store, self.req_01, bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("Unsupported/unknown comparison_id", res["reason"])
        self.assertIn("Unknown ad_variant_id", res["reason"])
        self.assertIn("Unknown source_id", res["reason"])

    def test_catches_metric_hallucination(self) -> None:
        """Tampering with decision_metrics_json primary value -> FAIL."""
        bad = dict(self.valid_row_01)
        metrics = json.loads(bad["decision_metrics_json"])
        metrics[0]["primary"]["value"] = 1.23
        bad["decision_metrics_json"] = json.dumps(metrics)
        res = evaluate_case(self.store, self.req_01, bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("Primary metric mismatch", res["reason"])


if __name__ == "__main__":
    unittest.main()
