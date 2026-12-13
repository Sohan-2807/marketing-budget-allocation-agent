"""Comprehensive Evaluator for the Marketing Budget Allocation Agent."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from config import EVAL_DIR, SAMPLE_OUTPUT_CSV, TRACES_DIR
from metrics import analyze_ab_tests, compute_placement_metrics, solve_baseline_allocations
from tools import EvidenceStore, retrieve_case_evidence

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _parse_json_list(raw: str) -> tuple[bool, list[Any]]:
    try:
        val = json.loads(raw)
        if isinstance(val, list):
            return True, val
        return False, []
    except Exception:
        return False, []


def evaluate_case(
    store: EvidenceStore,
    request: dict[str, Any],
    row: dict[str, Any],
    sample_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a single output row against ground-truth evidence, math, and constraints."""
    case_id = request["case_id"]
    evidence = retrieve_case_evidence(store, request)
    gt_placements = compute_placement_metrics(evidence)
    gt_ab = analyze_ab_tests(evidence)

    issues: list[str] = []
    warnings: list[str] = []

    # 1. Schema & JSON format check
    for col in JSON_COLUMNS:
        ok, _ = _parse_json_list(row.get(col, ""))
        if not ok:
            issues.append(f"Invalid JSON list in {col}")
    if not str(row.get("rationale", "")).strip():
        issues.append("Empty rationale")

    _, allocs = _parse_json_list(row.get("allocations_json", "[]"))
    _, metrics = _parse_json_list(row.get("decision_metrics_json", "[]"))
    _, creative_recs = _parse_json_list(row.get("creative_recommendations_json", "[]"))
    _, comparisons = _parse_json_list(row.get("comparisons_json", "[]"))
    _, ev_refs = _parse_json_list(row.get("evidence_refs_json", "[]"))

    # 2. Evidence check (trace & valid source_ids)
    trace_path = TRACES_DIR / f"{case_id}.json"
    if trace_path.is_file():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if not trace.get("tools_called"):
            issues.append("No retrieval tools recorded in trace")
    valid_ids = (
        {case_id, request["campaign_id"]}
        | {s["scope_id"] for s in evidence["scopes"]}
        | {a["ad_id"] for a in evidence["ads"]}
        | {d["delivery_id"] for d in evidence["deliveries"]}
        | {d["delivery_id"] for d in evidence["peer_deliveries"]}
        | {d["delivery_id"] for d in evidence.get("reference_deliveries", [])}
        | {r["report_id"] for r in evidence["outcome_reports"]}
        | {r["report_id"] for r in evidence["secondary_reports"]}
        | {l["limit_id"] for l in evidence["all_ad_limits"]}
        | {t["comparison_id"] for t in evidence["ab_tests"]}
        | {v["segment_report_id"] for v in evidence["video_segments"]}
    )
    if not ev_refs:
        issues.append("No evidence_refs_json entries (unsupported decision)")
    else:
        bad_refs = [
            r.get("source_id")
            for r in ev_refs
            if isinstance(r, dict) and r.get("source_id") not in valid_ids
        ]
        if bad_refs:
            issues.append(f"Unknown source_ids in evidence_refs: {bad_refs}")

    # 3. Reasoning check: decision_metrics_json vs ground truth
    gt_map = {(p["ad_variant_id"], p["scope_id"]): p for p in gt_placements}
    got_map = {}
    for m in metrics:
        if isinstance(m, dict) and isinstance(m.get("scope"), dict):
            got_map[(m.get("ad_variant_id"), m["scope"].get("scope_id"))] = m

    for key, gp in gt_map.items():
        gm = got_map.get(key)
        if not gm:
            issues.append(f"Missing decision_metrics for {key}")
            continue
        if gm.get("primary", {}).get("value") != gp["primary"]["value"]:
            issues.append(
                f"Primary metric mismatch for {key}: got {gm.get('primary', {}).get('value')}, expected {gp['primary']['value']}"
            )
        if gm.get("secondary", {}).get("value") != gp["secondary"]["value"]:
            issues.append(
                f"Secondary metric mismatch for {key}: got {gm.get('secondary', {}).get('value')}, expected {gp['secondary']['value']}"
            )
        if gm.get("secondary", {}).get("meets_limit") != gp["secondary"]["meets_limit"]:
            issues.append(f"Secondary meets_limit mismatch for {key}")

    # Check creative recommendations validity
    valid_ad_ids = {a["ad_id"] for a in evidence["ads"]}
    for cr in creative_recs:
        if not isinstance(cr, dict):
            issues.append("Malformed creative_recommendation object")
            continue
        cid_ad = cr.get("ad_variant_id")
        if cid_ad is not None and cid_ad not in valid_ad_ids:
            issues.append(f"Unknown ad_variant_id in creative_recommendations: {cid_ad}")
        src_id = cr.get("source_id")
        if src_id and src_id not in valid_ids:
            issues.append(f"Unknown source_id in creative_recommendations: {src_id}")

    # Check analyzed A/B tests coverage
    gt_comp_ids = {c["comparison_id"] for c in gt_ab}
    got_comp_ids = {
        c.get("comparison_id")
        for c in comparisons
        if isinstance(c, dict) and c.get("status") == "analyzed"
    }
    missing_comps = gt_comp_ids - got_comp_ids
    if missing_comps:
        warnings.append(f"Missing analyzed A/B comparison(s): {sorted(missing_comps)}")
    extra_comps = {c for c in got_comp_ids if c is not None} - gt_comp_ids
    if extra_comps:
        issues.append(f"Unsupported/unknown comparison_id(s) in comparisons_json: {sorted(extra_comps)}")

    # 4. Decision check: budget math, eligibility, caps, secondary limit, and optimality
    budget = float(request["budget_usd"])
    try:
        unalloc = float(row.get("unallocated_budget_usd", 0))
        if unalloc < -1e-6:
            issues.append(f"Negative unallocated_budget_usd: {unalloc}")
    except Exception:
        unalloc = -1.0
        issues.append("Non-numeric unallocated_budget_usd")

    alloc_sum = 0.0
    scope_spend: dict[str, float] = {}
    q_lower = request.get("question", "").lower()
    is_proj_net = request["objective"] == "net_value" and (
        "project " in q_lower
        or "full-budget alternative" in q_lower
        or "positive net value" in q_lower
    )

    for a in allocs:
        if not isinstance(a, dict) or not isinstance(a.get("scope"), dict):
            issues.append("Malformed allocation object")
            continue
        ad_id = a.get("ad_variant_id")
        sid = a["scope"].get("scope_id")
        amt = float(a.get("allocation_usd", 0))
        if amt <= 0:
            issues.append(f"Non-positive allocation_usd ({amt}) for {(ad_id, sid)}")
        alloc_sum += amt
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt

        gp = gt_map.get((ad_id, sid))
        if not gp:
            issues.append(f"Allocated to unknown placement {(ad_id, sid)}")
            continue
        if not gp["scope_eligible"]:
            issues.append(f"Allocated to ineligible scope {sid}")
        if gp["secondary"]["meets_limit"] is not True:
            issues.append(f"Allocated to placement failing/pending secondary limit {(ad_id, sid)}")
        if amt > gp["effective_cap_usd"] + 1e-6:
            issues.append(
                f"Allocation ${amt} exceeds effective cap ${gp['effective_cap_usd']} for {(ad_id, sid)}"
            )
        if request["objective"] == "net_value":
            if is_proj_net and (gp.get("projected_net_value_usd") is None or gp["projected_net_value_usd"] <= 0):
                issues.append(f"Allocated to non-positive projected net_value placement {(ad_id, sid)}")
            elif gp["primary"]["value"] is None or float(gp["primary"]["value"]) <= 0:
                issues.append(f"Allocated to non-positive net_value placement {(ad_id, sid)}")

    for sid, s_amt in scope_spend.items():
        scope_info = next((s for s in evidence["scopes"] if s["scope_id"] == sid), None)
        if scope_info and scope_info.get("max_spend_usd") is not None:
            if s_amt > float(scope_info["max_spend_usd"]) + 1e-6:
                issues.append(f"Scope {sid} total ${s_amt} exceeds max_spend_usd ${scope_info['max_spend_usd']}")

    if abs((alloc_sum + unalloc) - budget) > 1e-4:
        issues.append(f"Budget mismatch: alloc({alloc_sum}) + unalloc({unalloc}) != budget({budget})")

    opt_allocs, _ = solve_baseline_allocations(evidence, gt_placements)
    got_norm = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
        for a in allocs
        if isinstance(a, dict) and isinstance(a.get("scope"), dict)
    )
    opt_norm = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
        for a in opt_allocs
    )
    if got_norm != opt_norm:
        warnings.append("Allocation differs from optimal deterministic solver")

    # Optional comparison with sample_output.csv
    sample_alloc_match: bool | None = None
    if sample_ref:
        exp_al = json.loads(sample_ref["allocations_json"])
        got_norm = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in allocs
        )
        exp_norm = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in exp_al
        )
        sample_alloc_match = got_norm == exp_norm
        if not sample_alloc_match:
            warnings.append(f"Sample allocation differs from worked reference")

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    reason_parts = issues + warnings
    reason = "; ".join(reason_parts) if reason_parts else "All evidence, metric, constraint, and schema checks passed."

    return {
        "case_id": case_id,
        "verdict": verdict,
        "reason": reason,
        "alloc_count": len(allocs),
        "alloc_sum": alloc_sum,
        "unallocated": unalloc,
        "sample_alloc_match": sample_alloc_match,
    }


JUDGE_SYSTEM_PROMPT = """You are an independent marketing analytics evaluator.
Given a client request, retrieved evidence summary, and the agent's output row, assess qualitative reasoning quality:
1. Does the rationale answer every part of the client's question and explain pending/unallocated budget?
2. Are creative_recommendations and comparisons grounded in the evidence without unsupported claims?
Return JSON: {"pass_qualitative": bool, "score_1_to_5": int, "note": str}."""


def _llm_judge_case(
    llm: Any,
    request: dict[str, Any],
    row: dict[str, Any],
    gt_placements: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not llm or not getattr(llm, "is_available", False):
        return None
    prompt = json.dumps(
        {
            "question": request.get("question", ""),
            "as_of": request.get("as_of", ""),
            "budget_usd": request.get("budget_usd", ""),
            "placements_summary": [
                {
                    "ad": p["ad_variant_id"],
                    "scope": p["scope_id"],
                    "primary": p["primary"],
                    "secondary": p["secondary"],
                }
                for p in gt_placements
            ],
            "agent_output": {
                "allocations_json": row.get("allocations_json"),
                "unallocated_budget_usd": row.get("unallocated_budget_usd"),
                "creative_recommendations_json": row.get("creative_recommendations_json"),
                "comparisons_json": row.get("comparisons_json"),
                "rationale": row.get("rationale"),
            },
        },
        ensure_ascii=False,
    )
    res = llm.generate_json(JUDGE_SYSTEM_PROMPT, prompt)
    return res if isinstance(res, dict) else None


def run_evaluation(
    input_csv: Path,
    output_csv: Path,
    report_path: Path | None = None,
    sample_ref_csv: Path | None = SAMPLE_OUTPUT_CSV,
    llm: Any = None,
    judge_limit: int = 0,
) -> dict[str, Any]:
    """Run evaluator across all rows in output_csv and write evaluation.md."""
    report_path = report_path or (EVAL_DIR / "evaluation.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    requests = {
        r["case_id"]: r
        for r in csv.DictReader(input_csv.open("r", encoding="utf-8"))
    }
    outputs = list(csv.DictReader(output_csv.open("r", encoding="utf-8")))
    out_by_id = {r["case_id"]: r for r in outputs}

    sample_refs: dict[str, dict[str, Any]] = {}
    if sample_ref_csv and sample_ref_csv.is_file():
        sample_refs = {
            r["case_id"]: r
            for r in csv.DictReader(sample_ref_csv.open("r", encoding="utf-8"))
        }

    store = EvidenceStore()
    results: list[dict[str, Any]] = []
    try:
        for idx, (cid, req) in enumerate(requests.items()):
            row = out_by_id.get(cid)
            if not row:
                results.append(
                    {
                        "case_id": cid,
                        "verdict": "FAIL",
                        "reason": "Missing output row in output.csv",
                        "alloc_count": 0,
                        "alloc_sum": 0.0,
                        "unallocated": 0.0,
                        "sample_alloc_match": None,
                    }
                )
                continue
            ev_res = evaluate_case(store, req, row, sample_refs.get(cid))
            if llm and getattr(llm, "is_available", False) and (judge_limit <= 0 or idx < judge_limit):
                ev_data = retrieve_case_evidence(store, req)
                gt_pl = compute_placement_metrics(ev_data)
                j = _llm_judge_case(llm, req, row, gt_pl)
                if j:
                    ev_res["judge_score"] = j.get("score_1_to_5")
                    if j.get("pass_qualitative") is False and ev_res["verdict"] == "PASS":
                        ev_res["verdict"] = "WARN"
                        ev_res["reason"] += f" | Judge note: {j.get('note', '')}"
            results.append(ev_res)
    finally:
        store.close()

    pass_cnt = sum(1 for r in results if r["verdict"] == "PASS")
    warn_cnt = sum(1 for r in results if r["verdict"] == "WARN")
    fail_cnt = sum(1 for r in results if r["verdict"] == "FAIL")
    sample_checked = [r for r in results if r["sample_alloc_match"] is not None]
    sample_exact = sum(1 for r in sample_checked if r["sample_alloc_match"])

    lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Input file:** `{input_csv.name}` ({len(requests)} requests)",
        f"- **Output file:** `{output_csv.name}` ({len(outputs)} rows)",
        f"- **Verdicts:** {pass_cnt} PASS, {warn_cnt} WARN, {fail_cnt} FAIL",
    ]
    if sample_checked:
        lines.append(f"- **Sample allocation exact match:** {sample_exact}/{len(sample_checked)}")
    lines.extend(
        [
            "",
            "| case_id | Verdict | Funded Placements | Allocated (USD) | Unallocated (USD) | Reason |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for r in results:
        lines.append(
            f"| {r['case_id']} | {r['verdict']} | {r['alloc_count']} | "
            f"{r['alloc_sum']:.2f} | {r['unallocated']:.2f} | {r['reason']} |"
        )
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return {
        "total": len(results),
        "pass": pass_cnt,
        "warn": warn_cnt,
        "fail": fail_cnt,
        "sample_exact": sample_exact,
        "sample_total": len(sample_checked),
        "report_path": str(report_path),
    }
