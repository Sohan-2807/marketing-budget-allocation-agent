"""Deterministic metric computation, constraint checking, and baseline allocation solver."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _clean_num(val: float | int | None) -> float | int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)


def _extract_ad_unit_values_from_question(question: str) -> dict[str, float]:
    """Extract per-ad unit values if stated in the question text (e.g. '$22 for ad_09 and $25 for ad_11')."""
    values: dict[str, float] = {}
    for m in re.finditer(
        r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[\w\s]+?)?for\s+(ad_\d+)",
        question,
        re.IGNORECASE,
    ):
        values[m.group(2)] = float(m.group(1))
    for m in re.finditer(
        r"(?:and\s+)?\$(\d+(?:\.\d+)?)\s+for\s+(ad_\d+)",
        question,
        re.IGNORECASE,
    ):
        values[m.group(2)] = float(m.group(1))
    return values


def _extract_contribution_from_reason(reason: str) -> float | None:
    """Extract per-order contribution from ad_limits.reason if present."""
    if not reason:
        return None
    m = re.search(r"Contribution is \$(\d+(?:\.\d+)?)", reason, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _check_secondary_operator(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return False


def compute_placement_metrics(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute primary & secondary metrics and effective caps for every (ad_id, scope_id) in deliveries."""
    req = evidence["request"]
    as_of = req["as_of"]
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric_name = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])

    base_outcome_val = _to_float(req.get("outcome_value_usd")) or 0.0
    incentive_cost = _to_float(req.get("incentive_cost_usd")) or 0.0
    per_ad_values = _extract_ad_unit_values_from_question(req.get("question", ""))

    scope_map = {s["scope_id"]: s for s in evidence["scopes"]}
    ad_limits = evidence["active_ad_limits"]

    # Index outcome & secondary reports by delivery_id
    outcome_by_deliv: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in evidence["outcome_reports"]:
        outcome_by_deliv[r["delivery_id"]][r["event"]] = r

    sec_by_deliv: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in evidence["secondary_reports"]:
        sec_by_deliv[r["delivery_id"]][r["metric"]] = r

    # Group deliveries by (ad_id, scope_id)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in evidence["deliveries"]:
        grouped[(d["ad_id"], d["scope_id"])].append(d)

    placements: list[dict[str, Any]] = []
    for (ad_id, scope_id), delivs in sorted(grouped.items()):
        scope = scope_map.get(scope_id, {})
        total_spend = sum(float(d["spend_usd"]) for d in delivs)
        total_impressions = sum(int(d["impressions"]) for d in delivs)
        total_clicks = sum(int(d["clicks"]) for d in delivs)

        # Outcome aggregation for success_event
        out_reports = [
            outcome_by_deliv[d["delivery_id"]].get(success_event) for d in delivs
        ]
        out_status = "confirmed"
        total_outcomes: int | None = 0
        out_report_ids: list[str] = []
        if any(r is None for r in out_reports):
            out_status = "unavailable"
            total_outcomes = None
        else:
            for r in out_reports:
                assert r is not None
                out_report_ids.append(r["report_id"])
                if r["count"] is None or (r["settles_on"] and r["settles_on"] > as_of):
                    out_status = "pending"
                    total_outcomes = None
                    break
                total_outcomes = (total_outcomes or 0) + int(r["count"])

        # Eligibility and effective spend cap
        scope_eligible = bool(scope.get("eligible", 0) == 1)
        scope_cap = _to_float(scope.get("max_spend_usd"))
        ad_limit = ad_limits.get((scope_id, ad_id))
        ad_cap = _to_float(ad_limit.get("max_spend_usd")) if ad_limit else None

        caps = [c for c in (scope_cap, ad_cap) if c is not None]
        effective_cap = min(caps) if caps else float(req["budget_usd"])
        if not scope_eligible or (ad_limit and ad_limit.get("remaining_capacity") == 0):
            effective_cap = 0.0

        # Primary metric calculation (uses ad_limits.reason contribution if present)
        reason_contrib = _extract_contribution_from_reason(
            ad_limit.get("reason", "") if ad_limit else ""
        )
        effective_outcome_val = (
            reason_contrib
            if reason_contrib is not None
            else per_ad_values.get(ad_id, base_outcome_val)
        )
        unit_net_val = effective_outcome_val - incentive_cost

        primary_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
        primary_val: float | int | None = None
        primary_status = out_status
        projected_outcomes: int | None = None
        projected_net_value: float | None = None

        if out_status == "confirmed" and total_outcomes is not None:
            if objective == "cost_per_outcome":
                if total_outcomes > 0:
                    primary_val = round(total_spend / total_outcomes, 2)
                else:
                    primary_val = None
                    primary_status = "unavailable"
            elif objective == "max_confirmed_outcomes":
                primary_val = total_outcomes
                if total_spend > 0 and effective_cap > 0:
                    projected_outcomes = int((effective_cap / total_spend) * total_outcomes)
            elif objective == "net_value":
                primary_val = round(total_outcomes * unit_net_val - total_spend, 2)
                if total_spend > 0 and effective_cap > 0:
                    projected_outcomes = int((effective_cap / total_spend) * total_outcomes)
                    projected_net_value = round(
                        projected_outcomes * unit_net_val - effective_cap, 2
                    )

        # Secondary metric aggregation
        sec_reports = [
            sec_by_deliv[d["delivery_id"]].get(sec_metric_name) for d in delivs
        ]
        sec_status = "confirmed"
        sec_val: float | None = None
        meets_limit: bool | None = None
        total_num = 0
        total_den = 0
        sec_report_ids: list[str] = []

        if any(r is None for r in sec_reports):
            sec_status = "unavailable"
        else:
            for r in sec_reports:
                assert r is not None
                sec_report_ids.append(r["report_id"])
                if r["numerator"] is None or (r["settles_on"] and r["settles_on"] > as_of):
                    sec_status = "pending"
                    break
                total_num += int(r["numerator"])
                total_den += int(r["denominator"])

            if sec_status == "confirmed":
                if total_den <= 0:
                    sec_status = "unavailable"
                else:
                    sec_val = round(100.0 * total_num / total_den, 2)
                    meets_limit = _check_secondary_operator(sec_val, sec_op, sec_limit)

        placements.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "delivery_ids": [d["delivery_id"] for d in delivs],
                "spend_usd": round(total_spend, 2),
                "impressions": total_impressions,
                "clicks": total_clicks,
                "qualifying_outcomes": total_outcomes,
                "unit_net_value_usd": round(unit_net_val, 2) if objective == "net_value" else None,
                "projected_outcomes": projected_outcomes,
                "projected_net_value_usd": projected_net_value,
                "outcome_report_ids": out_report_ids,
                "secondary_report_ids": sec_report_ids,
                "secondary_numerator": total_num if sec_status == "confirmed" else None,
                "secondary_denominator": total_den if sec_status == "confirmed" else None,
                "scope_eligible": scope_eligible,
                "scope_max_spend_usd": scope_cap,
                "ad_limit": ad_limit,
                "effective_cap_usd": effective_cap,
                "primary": {
                    "name": objective,
                    "value": primary_val,
                    "unit": primary_unit,
                    "status": primary_status,
                },
                "secondary": {
                    "name": sec_metric_name,
                    "value": sec_val,
                    "unit": "percent",
                    "status": sec_status,
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": meets_limit,
                },
            }
        )

    return placements


def analyze_ab_tests(
    evidence: dict[str, Any],
) -> list[dict[str, Any]]:
    """Aggregate completed A/B tests from ab_tests.sqlite by comparison_id and arm_id."""
    req = evidence["request"]
    as_of = req["as_of"]
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric_name = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])
    base_outcome_val = _to_float(req.get("outcome_value_usd")) or 0.0
    incentive_cost = _to_float(req.get("incentive_cost_usd")) or 0.0
    per_ad_values = _extract_ad_unit_values_from_question(req.get("question", ""))

    deliv_map = {
        d["delivery_id"]: d
        for d in [*evidence["deliveries"], *evidence.get("reference_deliveries", [])]
    }
    outcome_by_deliv: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in evidence["outcome_reports"]:
        outcome_by_deliv[r["delivery_id"]][r["event"]] = r
    sec_by_deliv: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in evidence["secondary_reports"]:
        sec_by_deliv[r["delivery_id"]][r["metric"]] = r

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence["ab_tests"]:
        by_comp[row["comparison_id"]].append(row)

    results: list[dict[str, Any]] = []
    for comp_id, rows in sorted(by_comp.items()):
        arms_data: dict[str, dict[str, Any]] = {}
        for r in rows:
            arm_id = r["arm_id"]
            did = r["delivery_id"]
            d = deliv_map.get(did, {})
            if arm_id not in arms_data:
                arms_data[arm_id] = {
                    "arm_id": arm_id,
                    "delivery_ids": [],
                    "ad_ids": set(),
                    "spend_usd": 0.0,
                    "outcomes": 0,
                    "outcome_status": "confirmed",
                    "sec_num": 0,
                    "sec_den": 0,
                    "sec_status": "confirmed",
                }
            arm = arms_data[arm_id]
            arm["delivery_ids"].append(did)
            if d:
                arm["ad_ids"].add(d["ad_id"])
                arm["spend_usd"] += float(d["spend_usd"])

            out_r = outcome_by_deliv.get(did, {}).get(success_event)
            if out_r is None:
                arm["outcome_status"] = "unavailable"
            elif out_r["count"] is None or (out_r["settles_on"] and out_r["settles_on"] > as_of):
                if arm["outcome_status"] == "confirmed":
                    arm["outcome_status"] = "pending"
            elif arm["outcome_status"] == "confirmed":
                arm["outcomes"] += int(out_r["count"])

            sec_r = sec_by_deliv.get(did, {}).get(sec_metric_name)
            if sec_r is None:
                arm["sec_status"] = "unavailable"
            elif sec_r["numerator"] is None or (sec_r["settles_on"] and sec_r["settles_on"] > as_of):
                if arm["sec_status"] == "confirmed":
                    arm["sec_status"] = "pending"
            elif arm["sec_status"] == "confirmed":
                arm["sec_num"] += int(sec_r["numerator"])
                arm["sec_den"] += int(sec_r["denominator"])

        formatted_arms = []
        for arm_id, arm in sorted(arms_data.items()):
            pri_val = None
            if arm["outcome_status"] == "confirmed":
                if objective == "cost_per_outcome" and arm["outcomes"] > 0:
                    pri_val = round(arm["spend_usd"] / arm["outcomes"], 2)
                elif objective == "max_confirmed_outcomes":
                    pri_val = arm["outcomes"]
                elif objective == "net_value":
                    ad_id = next(iter(arm["ad_ids"]), "")
                    unit_v = per_ad_values.get(ad_id, base_outcome_val) - incentive_cost
                    pri_val = round(arm["outcomes"] * unit_v - arm["spend_usd"], 2)

            sec_val = None
            meets = None
            if arm["sec_status"] == "confirmed" and arm["sec_den"] > 0:
                sec_val = round(100.0 * arm["sec_num"] / arm["sec_den"], 2)
                meets = _check_secondary_operator(sec_val, sec_op, sec_limit)

            formatted_arms.append(
                {
                    "arm_id": arm_id,
                    "delivery_ids": arm["delivery_ids"],
                    "ad_ids": sorted(arm["ad_ids"]),
                    "spend_usd": round(arm["spend_usd"], 2),
                    "qualifying_outcomes": arm["outcomes"] if arm["outcome_status"] == "confirmed" else None,
                    "outcome_status": arm["outcome_status"],
                    "primary_value": pri_val,
                    "secondary_value_pct": sec_val,
                    "secondary_num": arm["sec_num"] if arm["sec_status"] == "confirmed" else None,
                    "secondary_den": arm["sec_den"] if arm["sec_status"] == "confirmed" else None,
                    "secondary_status": arm["sec_status"],
                    "meets_limit": meets,
                }
            )

        results.append(
            {
                "comparison_id": comp_id,
                "changed_element": rows[0]["changed_element"],
                "held_fixed": rows[0]["held_fixed"],
                "reported_on": rows[0]["reported_on"],
                "arms": formatted_arms,
            }
        )
    return results


def solve_baseline_allocations(
    evidence: dict[str, Any], placements: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float | int]:
    """Greedily allocate budget to eligible, passing, confirmed placements under caps."""
    req = evidence["request"]
    budget = float(req["budget_usd"])
    objective = req["objective"]
    q_lower = req.get("question", "").lower()
    no_partial = (
        "no partial block" in q_lower
        or "complete block" in q_lower
        or "full-budget alternative" in q_lower
        or "no partial placement" in q_lower
    )
    at_most_one = (
        "at most one" in q_lower
        or "one complete block" in q_lower
        or "full-budget alternative" in q_lower
    )
    is_projected_net = (
        objective == "net_value"
        and (
            "project " in q_lower
            or "full-budget alternative" in q_lower
            or "positive net value" in q_lower
        )
    )

    eligible_candidates = [
        p
        for p in placements
        if p["scope_eligible"]
        and p["effective_cap_usd"] > 0
        and p["primary"]["status"] == "confirmed"
        and p["primary"]["value"] is not None
        and p["secondary"]["status"] == "confirmed"
        and p["secondary"]["meets_limit"] is True
    ]

    if is_projected_net:
        eligible_candidates = [
            p
            for p in eligible_candidates
            if p.get("projected_net_value_usd") is not None
            and float(p["projected_net_value_usd"]) > 0
        ]
    elif objective == "net_value":
        eligible_candidates = [
            p for p in eligible_candidates if float(p["primary"]["value"]) > 0
        ]

    # Sort all passing candidates in objective order and allocate respecting both
    # per-(ad, scope) ad_limits and per-scope max_spend_usd.
    if objective == "cost_per_outcome":
        eligible_candidates.sort(key=lambda p: (float(p["primary"]["value"]), -p["effective_cap_usd"]))
    elif objective == "max_confirmed_outcomes":
        if no_partial:
            eligible_candidates.sort(
                key=lambda p: (
                    -int(p.get("projected_outcomes") or 0),
                    float(p["effective_cap_usd"]),
                )
            )
        else:
            eligible_candidates.sort(
                key=lambda p: (
                    -(float(p["qualifying_outcomes"] or 0) / max(float(p["spend_usd"]), 1e-6)),
                    -int(p["qualifying_outcomes"] or 0),
                )
            )
    elif objective == "net_value":
        if is_projected_net:
            eligible_candidates.sort(
                key=lambda p: -float(p.get("projected_net_value_usd") or 0.0)
            )
        else:
            eligible_candidates.sort(
                key=lambda p: -(float(p["primary"]["value"]) / max(float(p["spend_usd"]), 1e-6))
            )

    scope_remaining: dict[str, float] = {}
    for p in eligible_candidates:
        sid = p["scope_id"]
        if sid not in scope_remaining:
            s_cap = p["scope_max_spend_usd"]
            scope_remaining[sid] = float(s_cap) if s_cap is not None else budget

    remaining = budget
    allocations: list[dict[str, Any]] = []
    for p in eligible_candidates:
        if remaining <= 1e-9:
            break
        if at_most_one and len(allocations) >= 1:
            break
        sid = p["scope_id"]
        s_rem = scope_remaining.get(sid, 0.0)
        if s_rem <= 1e-9:
            continue
        cap = min(float(p["effective_cap_usd"]), s_rem)
        if no_partial and remaining + 1e-9 < cap:
            continue
        alloc = cap if no_partial else min(remaining, cap)
        if alloc > 0:
            allocations.append(
                {
                    "ad_variant_id": p["ad_variant_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": _clean_num(alloc),
                }
            )
            remaining = round(remaining - alloc, 2)
            scope_remaining[sid] = round(s_rem - alloc, 2)

    return allocations, _clean_num(max(0.0, remaining))
