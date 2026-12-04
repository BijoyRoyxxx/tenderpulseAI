"""
TenderPulse AI — High-Speed FastAPI Web App & API Server (India Edition).

Replaces Streamlit with a crisp, instantaneous iOS Liquid Glass frontend
(`static/index.html`) powered by the same in-process CPU
`nomic-ai/nomic-embed-text-v1.5` singleton and `Qwen/Qwen3-4B` bid drafter.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from supabase import Client, create_client

from embedder import cosine_similarity, get_embedder
from llm_drafter import generate_bid_brief
from scraper import USD_TO_INR, fetch_grants_gov, format_inr, get_demo_tenders
from webhook_server import router as webhook_router

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("tenderpulse.web")

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "static" / "index.html"

app = FastAPI(title="TenderPulse AI India", version="2.0.0")
app.include_router(webhook_router)

_DEMO_CACHE: list[dict[str, Any]] | None = None
_GRANTS_CACHE: list[dict[str, Any]] | None = None


def _get_supabase() -> Client | None:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_ANON_KEY", "").strip()
    )
    if not url or not key or "your-project-ref" in url:
        return None
    return create_client(url, key)


def _get_indian_demo_tenders() -> list[dict[str, Any]]:
    global _DEMO_CACHE
    if _DEMO_CACHE is None:
        embedder = get_embedder()
        demos = get_demo_tenders()
        vectors = embedder.embed_documents([t.to_embedding_text() for t in demos])
        rows = []
        for t, vec in zip(demos, vectors):
            d = t.model_dump()
            d["embedding"] = vec
            d["budget_display"] = format_inr(d.get("budget_inr"), d.get("budget_usd"))
            rows.append(d)
        _DEMO_CACHE = rows
    return _DEMO_CACHE


def _get_live_grants() -> list[dict[str, Any]]:
    global _GRANTS_CACHE
    if _GRANTS_CACHE is None:
        live = fetch_grants_gov(rows=12)
        if not live:
            return []
        embedder = get_embedder()
        vectors = embedder.embed_documents([t.to_embedding_text() for t in live])
        rows = []
        for t, vec in zip(live, vectors):
            d = t.model_dump()
            d["embedding"] = vec
            d["budget_display"] = format_inr(d.get("budget_inr"), d.get("budget_usd"))
            rows.append(d)
        _GRANTS_CACHE = rows
    return _GRANTS_CACHE


class MatchRequest(BaseModel):
    company_name: str = "Jio Enterprise & Digital Solutions"
    profile_text: str = Field(..., min_length=3)
    source_mode: str = "indian"
    threshold: float = 0.44
    top_k: int = 4


class BriefRequest(BaseModel):
    company_name: str
    capability_profile: str
    tender: dict[str, Any]
    similarity_score: float = 0.65


class TrialRequest(BaseModel):
    company_name: str
    email: str
    region: str = "Pan-India"
    min_budget_lakhs: float = 25.0
    capability_profile: str


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    sb = _get_supabase()
    llm_model = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B")
    llm_configured = bool(os.getenv("LLM_API_KEY", "").strip()) or (
        "localhost" in os.getenv("LLM_BASE_URL", "")
    )
    return {
        "status": "ok",
        "embedder": "nomic-ai/nomic-embed-text-v1.5",
        "supabase_connected": sb is not None,
        "llm_configured": llm_configured,
        "llm_model": llm_model,
    }


@app.post("/api/match")
def api_match(req: MatchRequest) -> dict[str, Any]:
    embedder = get_embedder()
    query_vec = embedder.embed_query(req.profile_text)
    sb = _get_supabase()

    if req.source_mode == "indian" and sb is not None:
        try:
            resp = sb.rpc(
                "match_tenders_for_profile",
                {
                    "query_embedding": query_vec,
                    "match_threshold": req.threshold,
                    "match_count": req.top_k,
                },
            ).execute()
            if resp.data:
                for item in resp.data:
                    item["budget_display"] = format_inr(
                        item.get("budget_inr"), item.get("budget_usd")
                    )
                return {
                    "source_label": "Supabase Live Indian Tender Index",
                    "matches": resp.data,
                }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Supabase RPC fallback: %s", exc)

    if req.source_mode == "grants":
        pool = _get_live_grants()
        source_label = "Live Grants.gov Feed"
    else:
        pool = _get_indian_demo_tenders()
        source_label = "Indian GeM, CPPP & PSU Tender Library"

    scored: list[dict[str, Any]] = []
    for row in pool:
        sim = cosine_similarity(query_vec, row["embedding"])
        if sim >= req.threshold:
            clean = {k: v for k, v in row.items() if k != "embedding"}
            clean["similarity"] = sim
            scored.append(clean)

    scored.sort(key=lambda r: r["similarity"], reverse=True)
    return {"source_label": source_label, "matches": scored[: req.top_k]}


@app.post("/api/brief")
def api_brief(req: BriefRequest) -> dict[str, Any]:
    brief = generate_bid_brief(
        company_name=req.company_name,
        capability_profile=req.capability_profile,
        tender=req.tender,
        similarity_score=req.similarity_score,
    )
    return brief.model_dump()


@app.post("/api/trial")
def api_trial(req: TrialRequest) -> dict[str, str]:
    if not req.company_name.strip() or "@" not in req.email or len(req.capability_profile.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Please enter a company name, valid work email, and capability summary (20+ chars).",
        )

    embedder = get_embedder()
    vec = embedder.embed_query(req.capability_profile)
    trial_days = int(os.getenv("TRIAL_DAYS", "7"))
    trial_end = (datetime.now(timezone.utc) + timedelta(days=trial_days)).isoformat()
    min_usd = round((req.min_budget_lakhs * 1_00_000) / USD_TO_INR, 2)

    sb = _get_supabase()
    if sb is None:
        return {
            "status": "demo",
            "message": (
                f"Profile verified for {req.company_name}! Add SUPABASE_URL & SUPABASE_SERVICE_ROLE_KEY "
                f"in .env to persist your 7-day trial and 7:00 AM IST email digests."
            ),
        }

    sb.table("subscribers").upsert(
        {
            "email": req.email.strip().lower(),
            "company_name": req.company_name.strip(),
            "capability_profile": req.capability_profile.strip(),
            "preferred_regions": [req.region],
            "preferred_categories": [],
            "min_budget_usd": min_usd,
            "embedding": vec,
            "subscription_status": "trialing",
            "trial_ends_at": trial_end,
        },
        on_conflict="email",
    ).execute()
    return {
        "status": "active",
        "message": (
            f"Welcome aboard, {req.company_name}! Your 7-day free trial is active through {trial_end[:10]}. "
            f"Your first GeM/CPPP morning digest arrives at 7:00 AM IST."
        ),
    }


@app.get("/api/billing/status")
def api_billing_status(email: str = Query(...)) -> dict[str, str]:
    rzp_base = os.getenv("RAZORPAY_PAYMENT_LINK", "https://rzp.io/l/tenderpulse-pro")
    stripe_base = os.getenv("STRIPE_PAYMENT_LINK", "https://buy.stripe.com/test_tenderpulse")
    q = urlencode({"prefilled_email": email.strip()})
    rzp_url = f"{rzp_base}?{q}"
    stripe_url = f"{stripe_base}?{q}"

    sb = _get_supabase()
    if sb is None:
        return {
            "message": "Demo mode active — connect Supabase in .env to check live subscriber records.",
            "razorpay_url": rzp_url,
            "stripe_url": stripe_url,
        }

    res = (
        sb.table("subscribers")
        .select("company_name, subscription_status, trial_ends_at, payment_provider")
        .eq("email", email.strip().lower())
        .execute()
    )
    if not res.data:
        return {
            "message": "No account found for that email yet. Start your 7-day trial first!",
            "razorpay_url": rzp_url,
            "stripe_url": stripe_url,
        }

    sub = res.data[0]
    return {
        "message": (
            f"{sub['company_name']} — Status: {sub['subscription_status'].upper()} "
            f"(Trial ends {str(sub['trial_ends_at'])[:10]} | Provider: {sub.get('payment_provider') or 'Free Trial'})"
        ),
        "razorpay_url": rzp_url,
        "stripe_url": stripe_url,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8501"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
