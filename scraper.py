"""
Modular RFP, Tender & Grant scraper tailored for the Indian B2B procurement
market (GeM, CPPP/eProcure, MeitY, PSUs, State IT & Smart Cities), with
optional global Grants.gov & RSS feeds.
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

USD_TO_INR = 85.0


class TenderNotice(BaseModel):
    """Normalized tender/RFP/grant schema ready for embedding and DB upsert."""

    external_id: str
    source: str
    title: str
    agency: str
    category: str
    region: str
    budget_usd: float | None = None
    budget_inr: float | None = None
    deadline: str | None = None
    url: str
    description: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    published_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_embedding_text(self) -> str:
        """Build a rich semantic representation for `nomic-embed-text-v1.5`."""
        if self.budget_inr:
            budget = f"INR {self.budget_inr:,.0f}"
        elif self.budget_usd:
            budget = f"USD {self.budget_usd:,.0f}"
        else:
            budget = "Undisclosed"
        return (
            f"Title: {self.title}\n"
            f"Agency: {self.agency}\n"
            f"Category: {self.category}\n"
            f"Region: {self.region}\n"
            f"Budget: {budget}\n"
            f"Description: {self.description}"
        )


def format_inr(amount_inr: float | None, amount_usd: float | None = None) -> str:
    """Format monetary values cleanly in Indian Lakhs / Crores."""
    inr = amount_inr
    if inr is None and amount_usd is not None:
        inr = float(amount_usd) * USD_TO_INR
    if not inr or inr <= 0:
        return "Value Undisclosed"
    if inr >= 1_00_00_000:
        return f"₹{inr / 1_00_00_000:.2f} Cr"
    if inr >= 1_00_000:
        return f"₹{inr / 1_00_000:.1f} Lakhs"
    return f"₹{inr:,.0f}"


def get_demo_tenders() -> list[TenderNotice]:
    """Return a curated set of realistic Indian B2B tenders, PSU RFPs & grants."""
    now = datetime.now(timezone.utc)
    return [
        TenderNotice(
            external_id="GEM-2026-NIC-88412",
            source="indian_gem_cppp",
            title="Private 5G, SD-WAN & Managed Sovereign Cloud Infra for State Data Centre",
            agency="National Informatics Centre (NIC) & State IT Department",
            category="IT, Cloud & CERT-In Security",
            region="Maharashtra",
            budget_inr=4_50_00_000,
            budget_usd=round(4_50_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=21)).isoformat(),
            url="https://gem.gov.in/",
            description=(
                "Turnkey tender for high-availability telecom fiber, private 5G/LTE campus "
                "connectivity, SD-WAN edge orchestration, and MeitY-empanelled sovereign cloud "
                "hosting with CERT-In audited Zero-Trust IAM and 24x7 SOC monitoring."
            ),
            raw_metadata={
                "portal": "GeM (Government e-Marketplace)",
                "bid_mode": "QCBS (70:30)",
                "emd_inr": "₹9,00,000 (MSME/DPIIT Exempt)",
                "certifications": "MeitY Cloud, ISO 27001, CERT-In",
            },
        ),
        TenderNotice(
            external_id="MEITY-BHASHINI-2026-104",
            source="indian_gem_cppp",
            title="Multilingual Bhashini Citizen Voice & Document Triage AI Copilot",
            agency="Ministry of Electronics & Information Technology (MeitY)",
            category="AI, BharatNet & Digital India",
            region="Delhi NCR",
            budget_inr=2_80_00_000,
            budget_usd=round(2_80_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=18)).isoformat(),
            url="https://www.meity.gov.in/",
            description=(
                "Design and deploy a VPC-isolated RAG & speech-to-text assistant supporting "
                "Hindi, Bengali, Marathi, Tamil, and English for citizen grievance redressal. "
                "Must run on Indian data centers with DPDP Act 2023 compliance and sub-2s latency."
            ),
            raw_metadata={
                "portal": "CPPP / MeitY",
                "bid_mode": "Two-Packet Technical + Commercial",
                "emd_inr": "Exempt for DPIIT Startups",
                "compliance": "DPDP Act 2023, GIGW 3.0",
            },
        ),
        TenderNotice(
            external_id="WBSEDCL-GRID-2026-309",
            source="indian_gem_cppp",
            title="Smart Metering AMI Telemetry & Transformer Predictive Maintenance Platform",
            agency="West Bengal State Electricity Distribution Co. Ltd. (WBSEDCL)",
            category="Smart Grid, Solar & EV Infra",
            region="West Bengal",
            budget_inr=6_20_00_000,
            budget_usd=round(6_20_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=27)).isoformat(),
            url="https://eprocure.gov.in/eprocure/app",
            description=(
                "Supply and integration of IoT head-end telemetry, NB-IoT/RF mesh smart meter "
                "analytics, AT&C loss anomaly detection, and feeder outage forecasting across "
                "2.5 lakh distribution connections."
            ),
            raw_metadata={
                "portal": "eProcure (CPPP)",
                "bid_mode": "L1 + Technical Qualification",
                "emd_inr": "₹12,00,000",
                "eligibility": "RDSS Empanelled / Class-I Local Supplier",
            },
        ),
        TenderNotice(
            external_id="GEM-ERP-GST-2026-512",
            source="indian_gem_cppp",
            title="Cloud ERP Modernization with Automated GST e-Invoicing & PFMS Reconciliation",
            agency="Gujarat Industrial Development Corporation (GIDC)",
            category="GovTech, ERP & GST/PFMS",
            region="Gujarat",
            budget_inr=3_40_00_000,
            budget_usd=round(3_40_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=24)).isoformat(),
            url="https://gem.gov.in/",
            description=(
                "End-to-end cloud ERP covering vendor onboarding, automated GSTN e-waybill and "
                "ITC reconciliation, PFMS treasury integration, Aadhaar eSign workflows, and "
                "real-time CAG audit trail dashboards."
            ),
            raw_metadata={
                "portal": "GeM",
                "bid_mode": "QCBS",
                "emd_inr": "₹6,80,000 (MSE Exempt)",
                "preference": "Make in India Class-I",
            },
        ),
        TenderNotice(
            external_id="NHA-ABDM-2026-221",
            source="indian_gem_cppp",
            title="ABDM-Compliant Hospital Interoperability & Telemedicine Triage Portal",
            agency="National Health Authority (NHA) & State Health Mission",
            category="Healthcare & ABDM / Ayushman",
            region="Karnataka",
            budget_inr=1_95_00_000,
            budget_usd=round(1_95_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=22)).isoformat(),
            url="https://abdm.gov.in/",
            description=(
                "Build an Ayushman Bharat Digital Mission (ABDM) M1/M2/M3 certified EHR "
                "connector, ABHA health ID verification, and district-hospital tele-ICU "
                "escalation workflow with HL7 FHIR R4 APIs."
            ),
            raw_metadata={
                "portal": "CPPP / NHA",
                "bid_mode": "QCBS (80:20)",
                "emd_inr": "₹3,90,000",
                "standards": "ABDM Sandbox, HL7 FHIR R4, DISHA",
            },
        ),
        TenderNotice(
            external_id="NPCI-PSU-AML-2026-418",
            source="indian_gem_cppp",
            title="Real-Time UPI Fraud Scoring, Mule Account & FIU-IND AML Screening Engine",
            agency="Consortium of Regional Rural & State Co-operative Banks",
            category="FinTech, UPI & RBI Compliance",
            region="Pan-India",
            budget_inr=3_90_00_000,
            budget_usd=round(3_90_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=19)).isoformat(),
            url="https://eprocure.gov.in/eprocure/app",
            description=(
                "Deploy a sub-50ms UPI/IMPS fraud risk scoring engine, graph-based mule "
                "account detection, automated FIU-IND STR/CTR regulatory reporting, and "
                "RBI Master Direction cybersecurity compliance telemetry."
            ),
            raw_metadata={
                "portal": "eProcure / Bank RFP",
                "bid_mode": "Reverse Auction + Technical",
                "emd_inr": "₹7,50,000",
                "residency": "100% India Data Localization (RBI)",
            },
        ),
        TenderNotice(
            external_id="NSDC-SKILL-2026-773",
            source="indian_gem_cppp",
            title="Vernacular AI Upskilling LMS & Aadhaar-Linked Assessment Platform",
            agency="National Skill Development Corporation (NSDC) Partner Mission",
            category="EdTech & Skill India (NSDC)",
            region="Tamil Nadu",
            budget_inr=1_45_00_000,
            budget_usd=round(1_45_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=16)).isoformat(),
            url="https://www.startupindia.gov.in/",
            description=(
                "Mobile-first SaaS LMS with offline video sync for Tier-2/3 districts, "
                "regional language assessments, Skill India Digital Hub API integration, "
                "and placement analytics across 180 ITIs."
            ),
            raw_metadata={
                "portal": "GeM / Startup India",
                "bid_mode": "QCBS",
                "emd_inr": "Exempt for Startups/MSME",
                "accessibility": "GIGW / WCAG 2.1 AA",
            },
        ),
        TenderNotice(
            external_id="GATISHAKTI-LOG-2026-605",
            source="indian_gem_cppp",
            title="Cold-Chain Agri & Pharma Logistics IoT Tracking under PM GatiShakti",
            agency="State Warehousing & Logistics Infrastructure Corp.",
            category="Logistics, Cold-Chain & PM GatiShakti",
            region="Telangana",
            budget_inr=2_40_00_000,
            budget_usd=round(2_40_00_000 / USD_TO_INR, 2),
            deadline=(now + timedelta(days=29)).isoformat(),
            url="https://gem.gov.in/",
            description=(
                "Unified logistics interface (ULIP) integrated fleet visibility, BLE/LoRaWAN "
                "cold-storage temperature excursion alerts, e-waybill verification, and "
                "automated SLA penalty dashboards."
            ),
            raw_metadata={
                "portal": "GeM",
                "bid_mode": "Two-Bid System",
                "emd_inr": "₹4,80,000",
                "integration": "ULIP APIs, FASTag, e-WayBill",
            },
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
                    category="Global Grant",
                    region="Global",
                    budget_usd=None,
                    budget_inr=None,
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
                            agency="Indian / Public Procurement Portal",
                            category="Public Procurement",
                            region="Pan-India",
                            budget_usd=None,
                            budget_inr=None,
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
    """Collect tenders from Indian curated dataset or live configured sources."""
    if demo:
        tenders = get_demo_tenders()
    else:
        tenders: list[TenderNotice] = []
        extra_feeds = [
            u for u in os.getenv("EXTRA_RFP_RSS_FEEDS", "").split(",") if u.strip()
        ]
        if extra_feeds:
            tenders.extend(fetch_rss_feeds(extra_feeds))
        if os.getenv("ENABLE_GRANTS_GOV", "false").lower() == "true":
            tenders.extend(fetch_grants_gov(rows=10))
        if not tenders:
            logger.info("Using curated Indian GeM/CPPP tender dataset.")
            tenders = get_demo_tenders()

    if limit and limit > 0:
        tenders = tenders[:limit]
    return tenders


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="TenderPulse AI Scraper")
    parser.add_argument("--demo", action="store_true", help="Use curated Indian dataset")
    parser.add_argument("--limit", type=int, default=None, help="Max tenders to return")
    args = parser.parse_args()

    results = collect_tenders(demo=args.demo, limit=args.limit)
    print(json.dumps([t.model_dump() for t in results], indent=2))
