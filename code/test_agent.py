"""Behavioral and edge-case tests for the Marketing Budget Allocation Agent."""
from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import process_request
from config import DEFAULT_INPUT_CSV
from metrics import compute_placement_metrics, solve_baseline_allocations
from tools import EvidenceStore


def _load_requests() -> dict[str, dict[str, str]]:
    with DEFAULT_INPUT_CSV.open("r", encoding="utf-8") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


class TestAgentBehavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = EvidenceStore()
        cls.requests = _load_requests()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.store.close()

    def test_software_vs_ecommerce_objectives_and_constraints(self) -> None:
        """Verify agent adapts to different client objectives and secondary operators (>= vs <=)."""
        # Software company (NVIDIA, campaign_10): cost_per_outcome with <= secondary operator
        sw_req = self.requests["case_55"]
        self.assertEqual(sw_req["objective"], "cost_per_outcome")
        self.assertEqual(sw_req["secondary_operator"], "<=")
        sw_row = process_request(self.store, sw_req, llm=None, save_trace=False)
        sw_allocs = json.loads(sw_row["allocations_json"])
        self.assertTrue(len(sw_allocs) >= 1)
        self.assertEqual(sw_allocs[0]["ad_variant_id"], "ad_47")

        # Software company (Postman, campaign_05): cost_per_outcome with >= secondary operator
        ge_req = self.requests["case_349"]
        self.assertEqual(ge_req["objective"], "cost_per_outcome")
        self.assertEqual(ge_req["secondary_operator"], ">=")
        ge_row = process_request(self.store, ge_req, llm=None, save_trace=False)
        ge_allocs = json.loads(ge_row["allocations_json"])
        self.assertTrue(len(ge_allocs) >= 1)

        # E-commerce retailer (Barnes & Noble, campaign_11): net_value with <= secondary operator
        ec_req = self.requests["case_44"]
        self.assertEqual(ec_req["objective"], "net_value")
        self.assertEqual(ec_req["secondary_operator"], "<=")
        ec_row = process_request(self.store, ec_req, llm=None, save_trace=False)
        ec_allocs = json.loads(ec_row["allocations_json"])
        self.assertEqual(len(ec_allocs), 1)
        self.assertEqual(ec_allocs[0]["ad_variant_id"], "ad_50")

        # E-commerce max_confirmed_outcomes (Samsung Fold8, campaign_09)
        mx_req = self.requests["case_54"]
        self.assertEqual(mx_req["objective"], "max_confirmed_outcomes")
        mx_row = process_request(self.store, mx_req, llm=None, save_trace=False)
        mx_allocs = json.loads(mx_row["allocations_json"])
        self.assertEqual(len(mx_allocs), 1)
        self.assertEqual(mx_allocs[0]["ad_variant_id"], "ad_41")
        self.assertEqual(float(mx_row["unallocated_budget_usd"]), 10.0)

    def test_high_clicks_low_conversions_trap_real_case(self) -> None:
        """case_55: ad_46 has 1,558 clicks but 0 qualifying downloads; agent must fund ad_47 (1,058 clicks, 60 downloads)."""
        req = self.requests["case_55"]
        row = process_request(self.store, req, llm=None, save_trace=False)
        allocs = json.loads(row["allocations_json"])
        funded_ads = {a["ad_variant_id"] for a in allocs}
        self.assertNotIn("ad_46", funded_ads)
        self.assertIn("ad_47", funded_ads)

    def test_high_clicks_low_conversions_synthetic(self) -> None:
        """Synthetic: Ad A has 5,000 clicks & 1 conversion; Ad B has 200 clicks & 20 conversions."""
        evidence = {
            "request": {
                "case_id": "syn_1",
                "as_of": "2026-06-10",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "qualified_download",
                "secondary_metric": "failure_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10",
                "question": "Allocate $100.",
            },
            "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
            "active_ad_limits": {},
            "deliveries": [
                {"delivery_id": "dA", "scope_id": "s1", "ad_id": "ad_A", "impressions": 50000, "clicks": 5000, "spend_usd": 50.0},
                {"delivery_id": "dB", "scope_id": "s1", "ad_id": "ad_B", "impressions": 10000, "clicks": 200, "spend_usd": 50.0},
            ],
            "outcome_reports": [
                {"report_id": "oA", "delivery_id": "dA", "event": "qualified_download", "count": 1, "settles_on": None},
                {"report_id": "oB", "delivery_id": "dB", "event": "qualified_download", "count": 20, "settles_on": None},
            ],
            "secondary_reports": [
                {"report_id": "secA", "delivery_id": "dA", "metric": "failure_rate", "numerator": 0, "denominator": 20, "settles_on": None},
                {"report_id": "secB", "delivery_id": "dB", "metric": "failure_rate", "numerator": 1, "denominator": 20, "settles_on": None},
            ],
        }
        placements = compute_placement_metrics(evidence)
        allocs, unalloc = solve_baseline_allocations(evidence, placements)
        self.assertEqual(len(allocs), 1)
        self.assertEqual(allocs[0]["ad_variant_id"], "ad_B")
        self.assertEqual(allocs[0]["allocation_usd"], 100)
        self.assertEqual(unalloc, 0)

    def test_better_primary_but_pending_secondary_real_case(self) -> None:
        """case_189: ad_140 has lower CPO ($5.18) than ad_139 ($6.66), but pending secondary -> fund ad_139 only."""
        req = self.requests["case_189"]
        row = process_request(self.store, req, llm=None, save_trace=False)
        allocs = json.loads(row["allocations_json"])
        funded_ads = {a["ad_variant_id"] for a in allocs}
        self.assertNotIn("ad_140", funded_ads)
        self.assertIn("ad_139", funded_ads)

    def test_insufficient_data_leaves_budget_unallocated_synthetic(self) -> None:
        """Synthetic: Ad A has pending secondary, Ad B has 0 denominator -> $0 allocated, $100 unallocated."""
        evidence = {
            "request": {
                "case_id": "syn_2",
                "as_of": "2026-06-10",
                "budget_usd": "100",
                "objective": "cost_per_outcome",
                "success_event": "qualified_download",
                "secondary_metric": "failure_rate",
                "secondary_operator": "<=",
                "secondary_limit_pct": "10",
                "question": "Allocate $100.",
            },
            "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
            "active_ad_limits": {},
            "deliveries": [
                {"delivery_id": "dA", "scope_id": "s1", "ad_id": "ad_A", "impressions": 1000, "clicks": 100, "spend_usd": 40.0},
                {"delivery_id": "dB", "scope_id": "s1", "ad_id": "ad_B", "impressions": 1000, "clicks": 100, "spend_usd": 40.0},
            ],
            "outcome_reports": [
                {"report_id": "oA", "delivery_id": "dA", "event": "qualified_download", "count": 20, "settles_on": None},
                {"report_id": "oB", "delivery_id": "dB", "event": "qualified_download", "count": 10, "settles_on": None},
            ],
            "secondary_reports": [
                {"report_id": "secA", "delivery_id": "dA", "metric": "failure_rate", "numerator": None, "denominator": None, "settles_on": "2026-06-12"},
                {"report_id": "secB", "delivery_id": "dB", "metric": "failure_rate", "numerator": 0, "denominator": 0, "settles_on": None},
            ],
        }
        placements = compute_placement_metrics(evidence)
        allocs, unalloc = solve_baseline_allocations(evidence, placements)
        self.assertEqual(allocs, [])
        self.assertEqual(unalloc, 100)

    def test_negative_net_value_leaves_budget_unallocated(self) -> None:
        """case_470: both reservation alternatives have negative projected net value -> $0 allocated."""
        req = self.requests["case_470"]
        row = process_request(self.store, req, llm=None, save_trace=False)
        self.assertEqual(json.loads(row["allocations_json"]), [])
        self.assertEqual(float(row["unallocated_budget_usd"]), 135.0)

    def test_delayed_market_data_keeps_budget_unallocated_and_explains_needed_info(self) -> None:
        """case_01: Seattle text ad_12 has pending secondary settling 2026-06-08; $15 left unallocated with explanation."""
        from config import SAMPLE_INPUT_CSV

        with SAMPLE_INPUT_CSV.open("r", encoding="utf-8") as f:
            sample_reqs = {r["case_id"]: r for r in csv.DictReader(f)}
        row = process_request(self.store, sample_reqs["case_01"], llm=None, save_trace=False)
        self.assertEqual(float(row["unallocated_budget_usd"]), 15.0)
        self.assertIn("pending", row["rationale"].lower())
        self.assertIn("2026-06-08", row["rationale"])

    def test_creative_versions_differentiated_and_ab_test_proposed(self) -> None:
        """case_01 & case_32: distinct creative versions are compared via ab_tests, video timestamps, and proposed A/B tests."""
        from config import SAMPLE_INPUT_CSV

        with SAMPLE_INPUT_CSV.open("r", encoding="utf-8") as f:
            sample_reqs = {r["case_id"]: r for r in csv.DictReader(f)}

        # case_01: video (ad_13) vs text (ad_12) in Boston (ab-test_01) + video-segment_02 + proposed test
        row1 = process_request(self.store, sample_reqs["case_01"], llm=None, save_trace=False)
        comps1 = json.loads(row1["comparisons_json"])
        creatives1 = json.loads(row1["creative_recommendations_json"])
        self.assertTrue(any(c.get("status") == "analyzed" and c.get("comparison_id") == "ab-test_01" for c in comps1))
        self.assertTrue(any(c.get("status") == "proposed" and c.get("decision_rule") for c in comps1))
        self.assertTrue(any(cr.get("ad_variant_id") == "ad_13" and cr.get("reference") == "00:03-00:04" for cr in creatives1))

        # case_32: CHAGEE oolong (ad_102) vs matcha (ad_101) via ab-test_32 + proposed cup-count test
        row32 = process_request(self.store, sample_reqs["case_32"], llm=None, save_trace=False)
        comps32 = json.loads(row32["comparisons_json"])
        self.assertTrue(any(c.get("status") == "analyzed" and c.get("comparison_id") == "ab-test_32" for c in comps32))
        self.assertTrue(any(c.get("status") == "proposed" and c.get("held_fixed") for c in comps32))


if __name__ == "__main__":
    unittest.main()
