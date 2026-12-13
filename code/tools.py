"""Deterministic evidence retrieval tools for the 8 SQLite DBs, campaign briefs, and media."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from config import BRIEFS_DIR, MEDIA_DIR, SQLITE_FILES


class EvidenceStore:
    """Cached read-only access to the challenge SQLite databases and campaign briefs."""

    def __init__(self) -> None:
        self._conns: dict[str, sqlite3.Connection] = {}
        self._briefs_by_campaign: dict[str, dict[str, str]] | None = None

    def _conn(self, db_name: str) -> sqlite3.Connection:
        if db_name not in self._conns:
            path = SQLITE_FILES[db_name]
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self._conns[db_name] = conn
        return self._conns[db_name]

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def _load_briefs(self) -> dict[str, dict[str, str]]:
        if self._briefs_by_campaign is not None:
            return self._briefs_by_campaign
        mapping: dict[str, dict[str, str]] = {}
        for md_path in sorted(BRIEFS_DIR.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                mapping[m.group(1)] = {
                    "campaign_id": m.group(1),
                    "file": md_path.name,
                    "content": text,
                }
        self._briefs_by_campaign = mapping
        return mapping

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        briefs = self._load_briefs()
        return briefs.get(
            campaign_id,
            {"campaign_id": campaign_id, "file": "", "content": ""},
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        rows = self._conn("case_scopes").execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        rows = self._conn("ads").execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            if d.get("media_path"):
                full_media = MEDIA_DIR.parent / d["media_path"]
                if not full_media.exists():
                    full_media = MEDIA_DIR / d["media_path"]
                d["resolved_media_path"] = str(full_media) if full_media.exists() else ""
            else:
                d["resolved_media_path"] = ""
            result.append(d)
        return result

    def get_deliveries(
        self, scope_ids: list[str], as_of: str, ad_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        sql = f"""
            SELECT * FROM delivery_report
            WHERE scope_id IN ({placeholders})
              AND delivery_date <= ?
        """
        params: list[Any] = [*scope_ids, as_of]
        if ad_ids:
            ad_ph = ",".join("?" for _ in ad_ids)
            sql += f" AND ad_id IN ({ad_ph})"
            params.extend(ad_ids)
        sql += " ORDER BY delivery_date, delivery_id"
        rows = self._conn("delivery_report").execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_deliveries_by_ids(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self._conn("delivery_report").execute(
            f"""
            SELECT * FROM delivery_report
            WHERE delivery_id IN ({placeholders})
              AND delivery_date <= ?
            ORDER BY delivery_date, delivery_id
            """,
            [*delivery_ids, as_of],
        ).fetchall()
        deliveries = [dict(r) for r in rows]
        if not deliveries:
            return []
        scope_ids = sorted({d["scope_id"] for d in deliveries})
        sc_ph = ",".join("?" for _ in scope_ids)
        scope_rows = self._conn("case_scopes").execute(
            f"SELECT * FROM case_scopes WHERE scope_id IN ({sc_ph})",
            scope_ids,
        ).fetchall()
        scope_map = {r["scope_id"]: dict(r) for r in scope_rows}
        for d in deliveries:
            d["scope_info"] = scope_map.get(d["scope_id"], {})
        return deliveries

    def get_peer_deliveries(
        self, peer_ad_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not peer_ad_ids:
            return []
        ad_ph = ",".join("?" for _ in peer_ad_ids)
        rows = self._conn("delivery_report").execute(
            f"""
            SELECT * FROM delivery_report
            WHERE ad_id IN ({ad_ph})
              AND delivery_date <= ?
            ORDER BY delivery_date, delivery_id
            """,
            [*peer_ad_ids, as_of],
        ).fetchall()
        deliveries = [dict(r) for r in rows]
        if not deliveries:
            return []
        scope_ids = sorted({d["scope_id"] for d in deliveries})
        sc_ph = ",".join("?" for _ in scope_ids)
        scope_rows = self._conn("case_scopes").execute(
            f"SELECT * FROM case_scopes WHERE scope_id IN ({sc_ph})",
            scope_ids,
        ).fetchall()
        scope_map = {r["scope_id"]: dict(r) for r in scope_rows}
        for d in deliveries:
            d["scope_info"] = scope_map.get(d["scope_id"], {})
        return deliveries

    def get_ad_limits(
        self, scope_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Return latest active limit per (scope_id, ad_id) as of `as_of`."""
        if not scope_ids:
            return {}
        placeholders = ",".join("?" for _ in scope_ids)
        rows = self._conn("ad_limits").execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({placeholders})
              AND reported_on <= ?
              AND effective_on <= ?
            ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
            """,
            [*scope_ids, as_of, as_of],
        ).fetchall()
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            key = (d["scope_id"], d["ad_id"])
            if key not in latest:
                latest[key] = d
        return latest

    def get_all_ad_limits_for_scopes(
        self, scope_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        rows = self._conn("ad_limits").execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({placeholders})
              AND reported_on <= ?
            ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
            """,
            [*scope_ids, as_of],
        ).fetchall()
        return [dict(r) for r in rows]

    def get_outcome_reports(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return latest report per (delivery_id, event) as of `as_of`."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self._conn("outcome_reports").execute(
            f"""
            SELECT * FROM outcome_reports
            WHERE delivery_id IN ({placeholders})
              AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            [*delivery_ids, as_of],
        ).fetchall()
        seen: set[tuple[str, str]] = set()
        latest: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            key = (d["delivery_id"], d["event"])
            if key not in seen:
                seen.add(key)
                latest.append(d)
        return latest

    def get_secondary_reports(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return latest report per (delivery_id, metric) as of `as_of`."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self._conn("secondary_reports").execute(
            f"""
            SELECT * FROM secondary_reports
            WHERE delivery_id IN ({placeholders})
              AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            [*delivery_ids, as_of],
        ).fetchall()
        seen: set[tuple[str, str]] = set()
        latest: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            key = (d["delivery_id"], d["metric"])
            if key not in seen:
                seen.add(key)
                latest.append(d)
        return latest

    def get_ab_tests(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return all rows for any comparison_id touching delivery_ids as of `as_of`."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_rows = self._conn("ab_tests").execute(
            f"""
            SELECT DISTINCT comparison_id FROM ab_tests
            WHERE delivery_id IN ({placeholders})
              AND reported_on <= ?
            """,
            [*delivery_ids, as_of],
        ).fetchall()
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_ph = ",".join("?" for _ in comp_ids)
        rows = self._conn("ab_tests").execute(
            f"""
            SELECT * FROM ab_tests
            WHERE comparison_id IN ({c_ph})
              AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            [*comp_ids, as_of],
        ).fetchall()
        return [dict(r) for r in rows]

    def get_video_segments(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self._conn("video_segment_metrics").execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({placeholders})
              AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms
            """,
            [*delivery_ids, as_of],
        ).fetchall()
        return [dict(r) for r in rows]


def retrieve_case_evidence(
    store: EvidenceStore, request: dict[str, Any]
) -> dict[str, Any]:
    """Retrieve all evidence for a marketing request strictly as of `as_of`."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]

    brief = store.get_campaign_brief(campaign_id)
    scopes = store.get_case_scopes(case_id)
    scope_ids = [s["scope_id"] for s in scopes]

    ads = store.get_ads(campaign_id)
    campaign_ads = [a for a in ads if a["ad_source"] == "campaign"]
    peer_ads = [a for a in ads if a["ad_source"] == "peer"]

    deliveries = store.get_deliveries(scope_ids, as_of)
    peer_deliveries = store.get_peer_deliveries(
        [a["ad_id"] for a in peer_ads], as_of
    )
    explicit_dids = sorted(
        set(re.findall(r"\bdelivery_\d+\b", request.get("question", "")))
        - {d["delivery_id"] for d in deliveries}
        - {d["delivery_id"] for d in peer_deliveries}
    )
    reference_deliveries = store.get_deliveries_by_ids(explicit_dids, as_of)

    all_delivery_ids = sorted(
        {d["delivery_id"] for d in deliveries}
        | {d["delivery_id"] for d in peer_deliveries}
        | {d["delivery_id"] for d in reference_deliveries}
    )

    ad_limits_map = store.get_ad_limits(scope_ids, as_of)
    all_ad_limits = store.get_all_ad_limits_for_scopes(scope_ids, as_of)

    outcome_reports = store.get_outcome_reports(all_delivery_ids, as_of)
    secondary_reports = store.get_secondary_reports(all_delivery_ids, as_of)
    ab_tests = store.get_ab_tests(all_delivery_ids, as_of)

    # Also include any deliveries referenced in ab_tests that weren't in scope_ids
    ab_extra_dids = sorted(
        {r["delivery_id"] for r in ab_tests} - set(all_delivery_ids)
    )
    if ab_extra_dids:
        reference_deliveries.extend(store.get_deliveries_by_ids(ab_extra_dids, as_of))
        outcome_reports.extend(store.get_outcome_reports(ab_extra_dids, as_of))
        secondary_reports.extend(store.get_secondary_reports(ab_extra_dids, as_of))
        all_delivery_ids = sorted(set(all_delivery_ids) | set(ab_extra_dids))

    video_segments = store.get_video_segments(all_delivery_ids, as_of)

    return {
        "request": request,
        "brief": brief,
        "scopes": scopes,
        "ads": ads,
        "campaign_ads": campaign_ads,
        "peer_ads": peer_ads,
        "deliveries": deliveries,
        "peer_deliveries": peer_deliveries,
        "reference_deliveries": reference_deliveries,
        "active_ad_limits": ad_limits_map,
        "all_ad_limits": all_ad_limits,
        "outcome_reports": outcome_reports,
        "secondary_reports": secondary_reports,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
    }
