"""
Modular RFP, Tender & Grant scraper for TenderPulse AI.

Supports:
1. Built-in `--demo` dataset (8 realistic multi-sector B2B opportunities).
2. Live public Grants.gov REST API (`search2`, no API key required).
3. Configurable public procurement RSS/Atom feeds via `EXTRA_RFP_RSS_FEEDS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger(__name__)


class TenderNotice(BaseModel):
    """Normalized tender/RFP/grant schema ready for embedding and DB upsert."""

    external_id: str
    source: str
    title: str
    agency: str
    category: str
    region: str
    budget_usd: float | None = None
    deadline: str | None = None
    url: str
    description: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    published_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_embedding_text(self) -> str:
        """Build a rich semantic representation for `nomic-embed-text-v1.5`."""
        budget = f"${self.budget_usd:,.0f}" if self.budget_usd else "Undisclosed"
        return (
            f"Title: {self.title}\n"
            f"Agency: {self.agency}\n"
            f"Category: {self.category}\n"
            f"Region: {self.region}\n"
            f"Budget: {budget}\n"
            f"Description: {self.description}"
        )


def get_demo_tenders() -> list[TenderNotice]:
    """Return a curated set of realistic B2B tenders, RFPs, and grants."""
    now = datetime.now(timezone.utc)
    return [
        TenderNotice(
            external_id="DEMO-RFP-2026-001",
            source="demo_portal",
            title="Zero-Trust Cloud Migration & SOC2 Modernization for Municipal Health Portal",
            agency="Department of Public Health & Digital Services",
            category="Cloud & Cybersecurity",
            region="North America",
            budget_usd=480000,
            deadline=(now + timedelta(days=24)).isoformat(),
            url="https://example.gov/tenders/zero-trust-health-portal",
            description=(
                "Seeking an experienced cloud security vendor to migrate legacy on-premise "
                "patient intake workloads to AWS/Azure GovCloud with Zero-Trust IAM, "
                "automated SIEM/SOAR telemetry, HIPAA & SOC2 Type II compliance controls, "
                "and 24/7 incident response SLA."
            ),
            raw_metadata={"set_aside": "Small Business", "contract_type": "Fixed Price"},
        ),
        TenderNotice(
            external_id="DEMO-RFP-2026-002",
            source="demo_portal",
            title="AI-Powered Document Triage & Multilingual Citizen Support Copilot",
            agency="Ministry of Electronics & Digital Governance",
            category="AI & Data Analytics",
            region="India",
            budget_usd=320000,
            deadline=(now + timedelta(days=19)).isoformat(),
            url="https://example.gov.in/tenders/ai-citizen-copilot",
            description=(
                "Design, fine-tune, and deploy an on-premise or VPC-isolated RAG and "
                "document extraction pipeline supporting English, Hindi, and Bengali. "
                "Requires open-weight LLMs, vector search (pgvector/Qdrant), audit logging, "
                "and sub-2-second P95 latency for 50,000 daily citizen queries."
            ),
            raw_metadata={"procurement_mode": "QCBS", "empanelment": "Open"},
        ),
        TenderNotice(
            external_id="DEMO-GRANT-2026-003",
            source="demo_portal",
            title="Grid-Scale Battery Telemetry & Predictive Maintenance Analytics Grant",
            agency="Clean Energy Innovation Directorate",
            category="CleanTech & IoT",
            region="Europe",
            budget_usd=750000,
            deadline=(now + timedelta(days=35)).isoformat(),
            url="https://example.europa.eu/grants/grid-battery-telemetry",
            description=(
                "Non-dilutive R&D grant for SMEs building edge-to-cloud IoT telemetry, "
                "time-series anomaly detection, and digital twin forecasting for utility-scale "
                "lithium-iron-phosphate storage facilities across EU member states."
            ),
            raw_metadata={"funding_rate": "70%", "trl_target": "TRL 6-8"},
        ),
        TenderNotice(
            external_id="DEMO-RFP-2026-004",
            source="demo_portal",
            title="Enterprise ERP Modernization & Automated GST/Tax Reconciliation Suite",
            agency="State Infrastructure Development Corporation",
            category="GovTech & ERP",
            region="India",
            budget_usd=610000,
            deadline=(now + timedelta(days=28)).isoformat(),
            url="https://example.gov.in/tenders/erp-tax-modernization",
            description=(
                "Implementation of a modular cloud ERP covering procurement, vendor billing, "
                "automated e-invoicing/GST reconciliation, role-based approval workflows, "
                "and executive BI dashboards with PostgreSQL backend."
            ),
            raw_metadata={"bid_bond_usd": 5000},
        ),
        TenderNotice(
            external_id="DEMO-RFP-2026-005",
            source="demo_portal",
            title="Clinical Trial Patient Recruitment & EHR Interoperability Platform (FHIR R4)",
            agency="National Biomedical Research Consortium",
            category="Healthcare IT",
            region="North America",
            budget_usd=540000,
            deadline=(now + timedelta(days=30)).isoformat(),
            url="https://example.org/rfp/fhir-clinical-recruitment",
            description=(
                "Build a HIPAA-compliant HL7 FHIR R4 integration layer and clinician-facing "
                "eligibility matching portal that screens anonymized EHR records against "
                "multi-site oncology trial criteria."
            ),
            raw_metadata={"compliance": ["HIPAA", "21 CFR Part 11"]},
        ),
        TenderNotice(
            external_id="DEMO-RFP-2026-006",
            source="demo_portal",
            title="Real-Time AML Transaction Monitoring & Sanctions Screening Engine",
            agency="Regional Cooperative Banking Network",
            category="FinTech & Compliance",
            region="APAC",
            budget_usd=410000,
            deadline=(now + timedelta(days=21)).isoformat(),
            url="https://example.sg/tenders/aml-sanctions-engine",
            description=(
                "Deploy a low-latency anti-money laundering rule + ML scoring engine with "
                "FATF/OFAC sanctions list fuzzy matching, case management UI, and "
                "explainable alert narratives for compliance analysts."
            ),
            raw_metadata={"sla": "99.95%"},
        ),
        TenderNotice(
            external_id="DEMO-RFP-2026-007",
            source="demo_portal",
            title="Adaptive STEM Assessment & Teacher Analytics LMS for Secondary Schools",
            agency="Metropolitan Education Authority",
            category="EdTech & SaaS",
            region="Europe",
            budget_usd=260000,
            deadline=(now + timedelta(days=17)).isoformat(),
            url="https://example.edu/tenders/adaptive-stem-lms",
            description=(
                "SaaS learning management and formative assessment platform with GDPR "
                "data residency in EU, WCAG 2.1 AA accessibility, LTI 1.3 integration, "
                "and automated mastery heatmaps for 120 public schools."
            ),
            raw_metadata={"gdpr_required": True},
        ),
        TenderNotice(
            external_id="DEMO-RFP-2026-008",
            source="demo_portal",
            title="Cold-Chain Vaccine & Perishable Logistics Visibility Platform",
            agency="Global Humanitarian Supply Alliance",
            category="Supply Chain & Logistics",
            region="Global",
            budget_usd=390000,
            deadline=(now + timedelta(days=26)).isoformat(),
            url="https://example.int/rfp/cold-chain-visibility",
            description=(
                "End-to-end shipment tracking, BLE/LoRaWAN temperature excursion alerting, "
                "customs document digitization, and route-risk forecasting across "
                "last-mile distribution hubs."
            ),
            raw_metadata={"currency": "USD"},
        ),
    ]


def fetch_grants_gov(rows: int = 10, timeout: float = 15.0) -> list[TenderNotice]:
    """Fetch open federal grant opportunities from the public Grants.gov v1 API."""
    endpoint = "https://api.grants.gov/v1/api/search2"
    payload = {
        "rows": rows,
        "oppStatuses": "posted",
        "sortBy": "openDate|desc",
    }
    notices: list[TenderNotice] = []
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json()

        opp_hits = data.get("data", {}).get("oppHits", []) or []
        for hit in opp_hits:
            opp_id = str(hit.get("id") or hit.get("number") or "").strip()
            title = (hit.get("title") or "").strip()
            if not opp_id or not title:
                continue
            agency = (hit.get("agency") or hit.get("agencyCode") or "US Federal Agency").strip()
            close_date = hit.get("closeDate")
            deadline_iso = None
            if close_date:
                try:
                    deadline_iso = datetime.strptime(close_date, "%m/%d/%Y").replace(
                        tzinfo=timezone.utc
                    ).isoformat()
                except ValueError:
                    deadline_iso = None

            opp_num = hit.get("number", opp_id)
            notices.append(
                TenderNotice(
                    external_id=f"GRANTSGOV-{opp_id}",
                    source="grants_gov",
                    title=title,
                    agency=agency,
                    category="Federal Grant",
                    region="North America",
                    budget_usd=None,
                    deadline=deadline_iso,
                    url=f"https://www.grants.gov/search-results-detail/{opp_id}",
                    description=(
                        f"Opportunity Number: {opp_num}. Agency: {agency}. "
                        f"Status: {hit.get('oppStatus', 'posted')}. "
                        f"Open Date: {hit.get('openDate', 'N/A')}."
                    ),
                    raw_metadata=hit,
                )
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Grants.gov fetch failed: %s", exc)
    return notices


def fetch_rss_feeds(feed_urls: list[str], timeout: float = 15.0) -> list[TenderNotice]:
    """Fetch and parse arbitrary public procurement RSS/Atom feeds."""
    notices: list[TenderNotice] = []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for feed_url in feed_urls:
            feed_url = feed_url.strip()
            if not feed_url:
                continue
            try:
                resp = client.get(feed_url)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "xml")
                items = soup.find_all("item") or soup.find_all("entry")
                for item in items[:15]:
                    title = (item.title.get_text(strip=True) if item.title else "").strip()
                    link_tag = item.link
                    link = ""
                    if link_tag:
                        link = link_tag.get("href") or link_tag.get_text(strip=True)
                    desc_tag = item.description or item.summary or item.content
                    desc = (
                        BeautifulSoup(desc_tag.get_text(), "html.parser").get_text(" ", strip=True)
                        if desc_tag
                        else title
                    )
                    if not title or not link:
                        continue
                    ext_hash = hashlib.sha256(link.encode("utf-8")).hexdigest()[:16]
                    notices.append(
                        TenderNotice(
                            external_id=f"RSS-{ext_hash}",
                            source="rss_feed",
                            title=title[:300],
                            agency="Public Procurement Portal",
                            category="General Procurement",
                            region="Global",
                            budget_usd=None,
                            deadline=None,
                            url=link,
                            description=desc[:4000],
                            raw_metadata={"feed_url": feed_url},
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("RSS feed '%s' fetch failed: %s", feed_url, exc)
    return notices


def collect_tenders(demo: bool = False, limit: int | None = None) -> list[TenderNotice]:
    """Collect tenders from demo dataset or live configured public sources."""
    if demo:
        tenders = get_demo_tenders()
    else:
        tenders: list[TenderNotice] = []
        tenders.extend(fetch_grants_gov(rows=10))
        extra_feeds = [
            u for u in os.getenv("EXTRA_RFP_RSS_FEEDS", "").split(",") if u.strip()
        ]
        if extra_feeds:
            tenders.extend(fetch_rss_feeds(extra_feeds))
        if not tenders:
            logger.warning(
                "No live tenders retrieved; falling back to built-in demo dataset."
            )
            tenders = get_demo_tenders()

    if limit and limit > 0:
        tenders = tenders[:limit]
    return tenders


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="TenderPulse AI Scraper")
    parser.add_argument("--demo", action="store_true", help="Use built-in demo dataset")
    parser.add_argument("--limit", type=int, default=None, help="Max tenders to return")
    args = parser.parse_args()

    results = collect_tenders(demo=args.demo, limit=args.limit)
    print(json.dumps([t.model_dump() for t in results], indent=2))
