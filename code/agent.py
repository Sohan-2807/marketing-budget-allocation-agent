"""Marketing Budget Allocation Agent: retrieval, reasoning, verification, and trace logging."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import TRACES_DIR
from llm_client import LLMClient
from metrics import (
    _clean_num,
    analyze_ab_tests,
    compute_placement_metrics,
    solve_baseline_allocations,
)
from tools import EvidenceStore, retrieve_case_evidence

SYSTEM_PROMPT = """You are a senior marketing agency decision agent with multimodal vision/video capabilities.
Given a client's marketing request, campaign brief, scope eligibility, delivery performance, outcome/secondary reports (strictly filtered as of `as_of`), ad limits, completed A/B tests, video segment metrics, ad creative details (including attached .jpg images and .mp4 videos), and tool-computed placement metrics + solver baseline, produce a JSON object with:
- "allocations": array of {"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}. Must respect scope eligibility, scope max_spend_usd, active ad_limits, secondary metric limit (meets_limit == true), positive net_value, and total budget_usd. Leave unsupported spend unallocated.
- "creative_recommendations": array of {"ad_variant_id": str|null, "element": str, "reference": str|null, "proposed_change": str, "reason": str, "source_id": str}. When inspecting attached images or videos, cite exact visual details, on-screen text, or timestamps (e.g. "00:03-00:04").
- "comparisons": array of completed ("status": "analyzed", "comparison_id": str, "arms": [str], "varied": [str], "held_fixed": [str], "finding": str) and/or proposed ("status": "proposed", "comparison_id": null, "arms": [str], "varied": [str], "held_fixed": [str], "decision_rule": str, plus "estimated_cost_usd", "available_for_test_usd", "fits_budget", and "fits_deadline" if test pricing/dates are in the request or ad_limits).
- "evidence_refs": array of {"source_id": str, "detail": str} citing the exact record IDs used (case_id, scope_id, ad-limit_id, delivery_id, outcome-report_id, secondary-report_id, ab-test_id, video-segment_id, ad_id).
- "rationale": concise 1-3 sentence explanation covering the allocation, secondary limit check, any pending/cutoff evidence (with settlement dates), and what would change the plan.

Rules:
- Never invent numbers, IDs, or timestamps. Only cite source_ids present in the provided evidence.
- If a secondary or outcome report is pending/unavailable at `as_of`, do not fund it and explain why it cannot support today's allocation.
- Keep all outputs factual, concise, and grounded in the evidence and attached media."""


def _ms_to_timestamp(ms: int) -> str:
    sec = ms // 1000
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def _format_decision_metrics(placements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted = []
    for p in placements:
        entry: dict[str, Any] = {
            "ad_variant_id": p["ad_variant_id"],
            "scope": {"scope_id": p["scope_id"]},
            "spend_usd": p["spend_usd"],
            "qualifying_outcomes": p["qualifying_outcomes"],
            "primary": p["primary"],
            "secondary": p["secondary"],
        }
        formatted.append(entry)
    return formatted


def _question_requests_creative_edit(question: str) -> bool:
    q = question.lower()
    pattern = (
        r"\b("
        r"opening[- ]shot|opening edit|timestamp|creative edit|creative brief|creative change|"
        r"creative test|creative revision|revise the next creative|new creative|new ad|"
        r"testable sentence|second sentence|delivery-message|delivery line|framing claim|"
        r"what to test next|propose a .*test|recommend a .*test|sketch the .*test|draft a controlled test|"
        r"single opening"
        r")\b"
    )
    return bool(re.search(pattern, q))


def _question_requests_proposed_test(
    question: str, placements: list[dict[str, Any]]
) -> bool:
    q = question.lower()
    if "only if the current cohort has a settled count of zero" in q:
        has_zero = any(
            p["primary"]["status"] == "confirmed" and p["qualifying_outcomes"] == 0
            for p in placements
        )
        if not has_zero:
            return False
    triggers = (
        "propose",
        "follow-up",
        "future test",
        "controlled test",
        "sketch the",
        "experiment",
        "test of the",
        "test with a timestamp",
        "design a",
    )
    return any(t in q for t in triggers)


def _extract_test_cost(
    question: str, active_limits: list[dict[str, Any]], unallocated: float | int
) -> dict[str, Any]:
    """Extract per-arm test media cost and setup fee if stated in question or ad_limits."""
    texts = [question, *(lim.get("reason", "") for lim in active_limits)]
    arm_cost: float | None = None
    setup_fee = 0.0
    for txt in texts:
        if arm_cost is None:
            m = re.search(
                r"\$(\d+(?:\.\d+)?)\s+(?:of\s+media\s+)?(?:for\s+each\s+arm|per[- ]arm)",
                txt,
                re.IGNORECASE,
            )
            if m:
                arm_cost = float(m.group(1))
        m_fee = re.search(
            r"setup\s+is\s+\$(\d+(?:\.\d+)?)\s+once", txt, re.IGNORECASE
        )
        if m_fee:
            setup_fee = float(m_fee.group(1))
    if arm_cost is None:
        return {}
    total_cost = round(2 * arm_cost + setup_fee, 2)
    avail = float(unallocated)
    return {
        "estimated_cost_usd": _clean_num(total_cost),
        "available_for_test_usd": _clean_num(avail),
        "fits_budget": avail + 1e-9 >= total_cost,
    }


def _build_deterministic_fallback(
    evidence: dict[str, Any],
    placements: list[dict[str, Any]],
    ab_analyses: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: float | int,
) -> dict[str, Any]:
    """Produce grounded creative_recommendations, comparisons, evidence_refs, and rationale deterministically."""
    req = evidence["request"]
    case_id = req["case_id"]
    question = req.get("question", "")
    budget = float(req["budget_usd"])
    sec_name = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_lim = req["secondary_limit_pct"]

    # 1. Evidence refs
    refs: list[dict[str, str]] = [
        {
            "source_id": case_id,
            "detail": f"Budget ${_clean_num(budget)} USD, objective {req['objective']}, {sec_name} {sec_op} {sec_lim}% as of {req['as_of']}.",
        }
    ]
    seen_ids = {case_id}
    for s in evidence["scopes"]:
        sid = s["scope_id"]
        if sid not in seen_ids:
            seen_ids.add(sid)
            cap_txt = (
                f", max_spend_usd=${_clean_num(s['max_spend_usd'])}"
                if s.get("max_spend_usd") is not None
                else ""
            )
            refs.append(
                {
                    "source_id": sid,
                    "detail": f"{s.get('region') or s['country']} ({s['platform']} {s['channel']}), eligible={bool(s['eligible'])}{cap_txt}.",
                }
            )
    for lim in evidence["active_ad_limits"].values():
        lid = lim["limit_id"]
        if lid not in seen_ids:
            seen_ids.add(lid)
            refs.append({"source_id": lid, "detail": lim["reason"]})
    for d in evidence.get("reference_deliveries", []):
        did = d["delivery_id"]
        if did not in seen_ids:
            seen_ids.add(did)
            refs.append(
                {
                    "source_id": did,
                    "detail": f"Reference delivery for {d['ad_id']} on {d['delivery_date']} ($ {d['spend_usd']} spent).",
                }
            )
    for p in placements:
        for rid in p["outcome_report_ids"][:2]:
            if rid not in seen_ids:
                seen_ids.add(rid)
                refs.append(
                    {
                        "source_id": rid,
                        "detail": f"{p['ad_variant_id']} in {p['scope_id']}: primary {p['primary']['status']} ({p['primary']['value']}).",
                    }
                )
        for rid in p["secondary_report_ids"][:2]:
            if rid not in seen_ids:
                seen_ids.add(rid)
                refs.append(
                    {
                        "source_id": rid,
                        "detail": f"{p['ad_variant_id']} in {p['scope_id']}: {sec_name} {p['secondary']['status']} ({p['secondary']['value']}%).",
                    }
                )

    # 2. Comparisons (completed A/B tests + proposed test if requested)
    comparisons: list[dict[str, Any]] = []
    for ab in ab_analyses:
        cid = ab["comparison_id"]
        if cid not in seen_ids:
            seen_ids.add(cid)
            refs.append({"source_id": cid, "detail": ab["changed_element"]})
        arm_summaries = []
        for a in ab["arms"]:
            p_txt = (
                f"{a['primary_value']}"
                if a["primary_value"] is not None
                else a["outcome_status"]
            )
            s_txt = (
                f"{a['secondary_value_pct']}%"
                if a["secondary_value_pct"] is not None
                else a["secondary_status"]
            )
            arm_summaries.append(
                f"{a['arm_id']} ({','.join(a['ad_ids'])}): primary={p_txt}, secondary={s_txt} (meets_limit={a['meets_limit']})"
            )
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": cid,
                "arms": [a["arm_id"] for a in ab["arms"]],
                "varied": [ab["changed_element"]],
                "held_fixed": [ab["held_fixed"]],
                "finding": "; ".join(arm_summaries),
            }
        )

    if _question_requests_proposed_test(question, placements):
        test_entry: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current creative", "updated creative variant"],
            "varied": ["tested creative element"],
            "held_fixed": ["audience", "placement", "offer", "arm spend"],
            "decision_rule": f"Switch if the variant improves {req['objective']} while keeping {sec_name} {sec_op} {sec_lim}% after both arms settle.",
        }
        test_entry.update(
            _extract_test_cost(
                question, list(evidence["active_ad_limits"].values()), unallocated
            )
        )
        comparisons.append(test_entry)

    # 3. Creative recommendations only when requested by the prompt
    creative_recs: list[dict[str, Any]] = []
    deliv_to_ad = {d["delivery_id"]: d["ad_id"] for d in evidence["deliveries"]}
    if _question_requests_creative_edit(question):
        if evidence["video_segments"]:
            best_seg = max(
                evidence["video_segments"],
                key=lambda v: (v.get("cta_clicks") or 0, v.get("playbacks_at_end") or 0),
            )
            seg_id = best_seg["segment_report_id"]
            ad_id = deliv_to_ad.get(best_seg["delivery_id"])
            ts = f"{_ms_to_timestamp(best_seg['segment_start_ms'])}-{_ms_to_timestamp(best_seg['segment_end_ms'])}"
            if seg_id not in seen_ids:
                seen_ids.add(seg_id)
                refs.append(
                    {
                        "source_id": seg_id,
                        "detail": f"Segment {ts} had {best_seg['playbacks_at_start']}->{best_seg['playbacks_at_end']} playbacks and {best_seg.get('cta_clicks')} CTA clicks.",
                    }
                )
            creative_recs.append(
                {
                    "ad_variant_id": ad_id,
                    "element": "video opening",
                    "reference": ts,
                    "proposed_change": f"Test leading with the high-engagement {ts} segment.",
                    "reason": f"Segment {ts} recorded {best_seg.get('cta_clicks') or 0} CTA clicks.",
                    "source_id": seg_id,
                }
            )
        elif evidence["campaign_ads"]:
            target_ad = (
                allocations[0]["ad_variant_id"]
                if allocations
                else evidence["campaign_ads"][0]["ad_id"]
            )
            creative_recs.append(
                {
                    "ad_variant_id": target_ad,
                    "element": "primary copy",
                    "reference": None,
                    "proposed_change": f"Test a focused creative variation on {target_ad} addressing the request while keeping placement and offer fixed.",
                    "reason": "Isolate the creative change in a controlled follow-up test.",
                    "source_id": target_ad,
                }
            )

    # 4. Rationale (explicitly naming pending/unavailable reports & settlement dates)
    out_by_id = {r["report_id"]: r for r in evidence["outcome_reports"]}
    sec_by_id = {r["report_id"]: r for r in evidence["secondary_reports"]}
    pending_notes: list[str] = []
    for p in placements:
        p_stat = p["primary"]["status"]
        s_stat = p["secondary"]["status"]
        if p_stat in ("pending", "unavailable"):
            settles = next(
                (out_by_id[rid].get("settles_on") for rid in p["outcome_report_ids"] if rid in out_by_id and out_by_id[rid].get("settles_on")),
                None,
            )
            when = f" (settles {settles})" if settles else ""
            pending_notes.append(f"{p['ad_variant_id']} in {p['scope_id']} {p_stat} {req['objective']}{when}")
        if s_stat in ("pending", "unavailable"):
            settles = next(
                (sec_by_id[rid].get("settles_on") for rid in p["secondary_report_ids"] if rid in sec_by_id and sec_by_id[rid].get("settles_on")),
                None,
            )
            when = f" (settles {settles})" if settles else ""
            pending_notes.append(f"{p['ad_variant_id']} in {p['scope_id']} {s_stat} {sec_name}{when}")

    if allocations:
        funded_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in allocations
        )
        rationale = f"Funded {funded_desc} based on confirmed {req['objective']} meeting {sec_name} {sec_op} {sec_lim}%."
    else:
        rationale = f"No placements met eligibility, confirmed metric, positive net value, and {sec_name} {sec_op} {sec_lim}% requirements as of {req['as_of']}."
    if float(unallocated) > 0:
        if pending_notes:
            rationale += f" Left ${unallocated} unallocated; awaiting/blocked on: {'; '.join(pending_notes[:3])}."
        else:
            rationale += f" Left ${unallocated} unallocated due to scope/ad caps or negative projected net value."

    return {
        "creative_recommendations": creative_recs,
        "comparisons": comparisons,
        "evidence_refs": refs,
        "rationale": rationale,
    }


def _build_llm_prompt(
    evidence: dict[str, Any],
    placements: list[dict[str, Any]],
    ab_analyses: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: float | int,
) -> tuple[str, list[str]]:
    req = evidence["request"]
    ad_summaries = [
        {
            "ad_id": a["ad_id"],
            "ad_source": a["ad_source"],
            "brand": a["brand"],
            "ad_copy": a["ad_copy"],
            "cta": a["cta"],
            "media_path": a["media_path"],
        }
        for a in evidence["ads"]
    ]
    compact_context = {
        "request": req,
        "campaign_brief": evidence["brief"].get("content", ""),
        "scopes": evidence["scopes"],
        "ads": ad_summaries,
        "active_ad_limits": list(evidence["active_ad_limits"].values()),
        "computed_placements": placements,
        "ab_test_analyses": ab_analyses,
        "video_segments": evidence["video_segments"],
        "verified_allocations": allocations,
        "unallocated_budget_usd": unallocated,
    }
    user_prompt = (
        "Analyze the following verified case evidence and return the JSON response.\n\n"
        + json.dumps(compact_context, ensure_ascii=False, indent=2)
    )

    # Attach relevant local media files (.jpg / .mp4):
    # - Attach .mp4 videos only when video_segments exist or the question asks about video/timestamps.
    # - Attach .jpg images for prioritized campaign/peer ads (up to 2 files total).
    q_lower = req.get("question", "").lower()
    needs_video = bool(evidence["video_segments"]) or any(
        w in q_lower for w in ("video", "timestamp", "opening", "clip", "reel", "demo", "frame")
    )
    delivered_ad_ids = {d["ad_id"] for d in evidence["deliveries"]}
    media_paths: list[str] = []
    seen_m: set[str] = set()
    prioritized_ads = sorted(
        evidence["ads"],
        key=lambda a: (
            0 if a["ad_id"] in delivered_ad_ids else (1 if a["ad_source"] == "campaign" else 2),
            a["ad_id"],
        ),
    )
    for a in prioritized_ads:
        mp = a.get("resolved_media_path", "")
        if not mp or mp in seen_m:
            continue
        if mp.lower().endswith(".mp4") and not needs_video:
            continue
        seen_m.add(mp)
        media_paths.append(mp)
        if len(media_paths) >= 2:
            break
    return user_prompt, media_paths


def _verify_and_format_row(
    request: dict[str, Any],
    placements: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: float | int,
    synthesis: dict[str, Any],
    valid_source_ids: set[str],
) -> dict[str, str]:
    """Enforce output.csv contract: compact single-line JSON arrays, valid budget sum, valid refs."""
    budget = float(request["budget_usd"])
    alloc_sum = sum(float(a["allocation_usd"]) for a in allocations)
    unallocated_clean = _clean_num(max(0.0, round(budget - alloc_sum, 2)))

    creative_recs = synthesis.get("creative_recommendations")
    if not isinstance(creative_recs, list):
        creative_recs = []
    else:
        valid_ads = {sid for sid in valid_source_ids if sid.startswith("ad_")}
        cleaned_cr = []
        for cr in creative_recs:
            if not isinstance(cr, dict):
                continue
            cr_copy = dict(cr)
            if cr_copy.get("ad_variant_id") is not None and cr_copy["ad_variant_id"] not in valid_ads:
                cr_copy["ad_variant_id"] = None
            if cr_copy.get("source_id") and cr_copy["source_id"] not in valid_source_ids:
                cr_copy["source_id"] = request["case_id"]
            cleaned_cr.append(cr_copy)
        creative_recs = cleaned_cr

    comparisons = synthesis.get("comparisons")
    if not isinstance(comparisons, list):
        comparisons = []
    else:
        valid_ab_ids = {sid for sid in valid_source_ids if sid.startswith("ab-test_")}
        cleaned_comp = []
        for c in comparisons:
            if not isinstance(c, dict):
                continue
            c_copy = dict(c)
            if c_copy.get("status") == "proposed":
                c_copy["comparison_id"] = None
            elif c_copy.get("status") == "analyzed" and c_copy.get("comparison_id") not in valid_ab_ids:
                continue
            cleaned_comp.append(c_copy)
        comparisons = cleaned_comp

    evidence_refs = synthesis.get("evidence_refs")
    if not isinstance(evidence_refs, list):
        evidence_refs = []
    evidence_refs = [
        {"source_id": str(r.get("source_id", "")), "detail": str(r.get("detail", ""))}
        for r in evidence_refs
        if isinstance(r, dict) and r.get("source_id") in valid_source_ids
    ]
    if not evidence_refs:
        evidence_refs = [
            {
                "source_id": request["case_id"],
                "detail": f"Budget ${request['budget_usd']} USD, objective {request['objective']} as of {request['as_of']}.",
            }
        ]

    rationale = str(synthesis.get("rationale", "")).replace("\n", " ").strip()
    decision_metrics = _format_decision_metrics(placements)

    return {
        "case_id": request["case_id"],
        "allocations_json": json.dumps(allocations, ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": str(unallocated_clean),
        "decision_metrics_json": json.dumps(decision_metrics, ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(creative_recs, ensure_ascii=False, separators=(",", ":")),
        "comparisons_json": json.dumps(comparisons, ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(evidence_refs, ensure_ascii=False, separators=(",", ":")),
        "rationale": rationale,
    }


def _validate_llm_allocations(
    llm_allocs: Any,
    evidence: dict[str, Any],
    placements: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Validate LLM-proposed allocations against all hard constraints; return None if invalid."""
    if not isinstance(llm_allocs, list):
        return None
    budget = float(evidence["request"]["budget_usd"])
    gt_map = {(p["ad_variant_id"], p["scope_id"]): p for p in placements}
    scope_map = {s["scope_id"]: s for s in evidence["scopes"]}
    total = 0.0
    scope_totals: dict[str, float] = {}
    cleaned: list[dict[str, Any]] = []
    for a in llm_allocs:
        if not isinstance(a, dict) or not isinstance(a.get("scope"), dict):
            return None
        ad_id = a.get("ad_variant_id")
        sid = a["scope"].get("scope_id")
        try:
            amt = float(a.get("allocation_usd", 0))
        except Exception:
            return None
        if amt <= 0:
            return None
        gp = gt_map.get((ad_id, sid))
        if not gp or not gp["scope_eligible"] or gp["secondary"]["meets_limit"] is not True:
            return None
        if gp["primary"]["status"] != "confirmed" or amt > gp["effective_cap_usd"] + 1e-6:
            return None
        if evidence["request"]["objective"] == "net_value" and (
            gp["primary"]["value"] is None or float(gp["primary"]["value"]) <= 0
        ):
            return None
        total += amt
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
        cleaned.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": sid},
                "allocation_usd": _clean_num(amt),
            }
        )
    if total > budget + 1e-6:
        return None
    for sid, s_amt in scope_totals.items():
        s_cap = scope_map.get(sid, {}).get("max_spend_usd")
        if s_cap is not None and s_amt > float(s_cap) + 1e-6:
            return None
    return cleaned


def process_request(
    store: EvidenceStore,
    request: dict[str, Any],
    llm: LLMClient | None = None,
    save_trace: bool = True,
) -> dict[str, str]:
    """Run the full Marketing Budget Allocation Agent on one request."""
    evidence = retrieve_case_evidence(store, request)
    placements = compute_placement_metrics(evidence)
    ab_analyses = analyze_ab_tests(evidence)
    allocations, unallocated = solve_baseline_allocations(evidence, placements)

    valid_source_ids = (
        {request["case_id"], request["campaign_id"]}
        | {s["scope_id"] for s in evidence["scopes"]}
        | {a["ad_id"] for a in evidence["ads"]}
        | {d["delivery_id"] for d in evidence["deliveries"]}
        | {d["delivery_id"] for d in evidence.get("reference_deliveries", [])}
        | {r["report_id"] for r in evidence["outcome_reports"]}
        | {r["report_id"] for r in evidence["secondary_reports"]}
        | {l["limit_id"] for l in evidence["all_ad_limits"]}
        | {t["comparison_id"] for t in evidence["ab_tests"]}
        | {v["segment_report_id"] for v in evidence["video_segments"]}
    )

    fallback = _build_deterministic_fallback(
        evidence, placements, ab_analyses, allocations, unallocated
    )
    synthesis = fallback
    used_llm = False
    media_attached: list[str] = []

    if llm and llm.is_available:
        user_prompt, media_paths = _build_llm_prompt(
            evidence, placements, ab_analyses, allocations, unallocated
        )
        media_attached = [Path(mp).name for mp in media_paths]
        llm_out = llm.generate_json(SYSTEM_PROMPT, user_prompt, media_paths=media_paths)
        if isinstance(llm_out, dict):
            validated_allocs = _validate_llm_allocations(
                llm_out.get("allocations"), evidence, placements
            )
            if validated_allocs is not None:
                allocations = validated_allocs
                alloc_sum = sum(float(a["allocation_usd"]) for a in allocations)
                unallocated = _clean_num(max(0.0, round(float(request["budget_usd"]) - alloc_sum, 2)))
            synthesis = {
                "creative_recommendations": llm_out.get(
                    "creative_recommendations", fallback["creative_recommendations"]
                ),
                "comparisons": llm_out.get("comparisons", fallback["comparisons"]),
                "evidence_refs": llm_out.get("evidence_refs", fallback["evidence_refs"]),
                "rationale": llm_out.get("rationale", fallback["rationale"]),
            }
            used_llm = True

    row = _verify_and_format_row(
        request, placements, allocations, unallocated, synthesis, valid_source_ids
    )

    if save_trace:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        trace = {
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "used_llm": used_llm,
            "tools_called": [
                "get_campaign_brief",
                "get_case_scopes",
                "get_ads",
                "get_deliveries",
                "get_ad_limits",
                "get_outcome_reports",
                "get_secondary_reports",
                "get_ab_tests",
                "get_video_segments",
            ],
            "retrieved_counts": {
                "scopes": len(evidence["scopes"]),
                "ads": len(evidence["ads"]),
                "deliveries": len(evidence["deliveries"]),
                "outcome_reports": len(evidence["outcome_reports"]),
                "secondary_reports": len(evidence["secondary_reports"]),
                "ab_tests": len(evidence["ab_tests"]),
                "video_segments": len(evidence["video_segments"]),
            },
            "valid_source_ids": sorted(valid_source_ids),
            "output_row": row,
        }
        (TRACES_DIR / f"{request['case_id']}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return row
