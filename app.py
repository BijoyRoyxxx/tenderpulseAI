"""
TenderPulse AI — Streamlit B2B Onboarding, Live Semantic Matcher & Billing Portal.

Uses the exact same in-process CPU `nomic-ai/nomic-embed-text-v1.5` singleton
as the GitHub Actions cron pipeline for consistent 768-dim cosine matching.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import streamlit as st
from dotenv import load_dotenv
from supabase import Client, create_client

from embedder import NomicEmbedder, cosine_similarity, get_embedder
from llm_drafter import generate_bid_brief
from scraper import get_demo_tenders

load_dotenv()

st.set_page_config(
    page_title="TenderPulse AI — B2B RFP & Grant Auto-Matcher",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Authoritative B2B SaaS Styling (Warm Off-White / Slate / Deep Teal)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp {
        background-color: #F8F7F4;
        color: #0F172A;
      }
      .tp-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
      }
      .tp-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0F766E;
        margin-bottom: 4px;
      }
      .tp-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 6px 0;
      }
      .tp-sub {
        font-size: 0.96rem;
        color: #475569;
        margin: 0;
      }
      .tp-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 14px;
      }
      .tp-badge {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 3px 10px;
        border-radius: 999px;
      }
      .tp-badge-warn {
        display: inline-block;
        background: #FEF3C7;
        color: #B45309;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 3px 10px;
        border-radius: 999px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

REGIONS = ["North America", "Europe", "India", "APAC", "Global"]
CATEGORIES = [
    "Cloud & Cybersecurity",
    "AI & Data Analytics",
    "CleanTech & IoT",
    "GovTech & ERP",
    "Healthcare IT",
    "FinTech & Compliance",
    "EdTech & SaaS",
    "Supply Chain & Logistics",
    "Federal Grant",
]

SAMPLE_PROFILES = {
    "Cloud & Zero-Trust Security Integrator": (
        "We are a B2B cloud security and DevSecOps consultancy specializing in "
        "Zero-Trust IAM, AWS/Azure GovCloud migrations, SOC2 Type II & HIPAA "
        "compliance automation, SIEM/SOAR telemetry, and 24/7 managed incident response."
    ),
    "Enterprise AI & Multilingual RAG Studio": (
        "Applied AI engineering firm building VPC-isolated RAG pipelines, "
        "multilingual citizen/customer copilots (English, Hindi, Bengali), "
        "pgvector semantic search, and open-weight LLM document extraction."
    ),
    "FinTech RegTech & AML Analytics": (
        "RegTech SaaS vendor providing real-time AML transaction monitoring, "
        "FATF/OFAC sanctions screening, fuzzy entity resolution, and explainable "
        "compliance case management for banks and cooperatives."
    ),
}


@st.cache_resource(show_spinner="Loading nomic-embed-text-v1.5 (CPU, 768-dim)...")
def load_embedder_singleton() -> NomicEmbedder:
    return get_embedder()


@st.cache_data(show_spinner=False)
def load_demo_tenders_with_vectors() -> list[dict[str, Any]]:
    embedder = load_embedder_singleton()
    demos = get_demo_tenders()
    vectors = embedder.embed_documents([t.to_embedding_text() for t in demos])
    rows = []
    for t, vec in zip(demos, vectors):
        d = t.model_dump()
        d["embedding"] = vec
        rows.append(d)
    return rows


def get_supabase() -> Client | None:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_ANON_KEY", "").strip()
    )
    if not url or not key or "your-project-ref" in url:
        return None
    return create_client(url, key)


def match_tenders_live(
    profile_text: str,
    threshold: float,
    top_k: int,
    sb: Client | None,
) -> tuple[list[dict[str, Any]], str]:
    """Match a capability profile against Supabase pgvector or in-memory demo tenders."""
    embedder = load_embedder_singleton()
    query_vec = embedder.embed_query(profile_text)

    if sb is not None:
        try:
            resp = sb.rpc(
                "match_tenders_for_profile",
                {
                    "query_embedding": query_vec,
                    "match_threshold": threshold,
                    "match_count": top_k,
                },
            ).execute()
            if resp.data:
                return resp.data, "Supabase pgvector (768-dim HNSW)"
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Supabase RPC unavailable ({exc}); using built-in demo index.")

    demo_rows = load_demo_tenders_with_vectors()
    scored = []
    for row in demo_rows:
        sim = cosine_similarity(query_vec, row["embedding"])
        if sim >= threshold:
            item = dict(row)
            item["similarity"] = sim
            scored.append(item)
    scored.sort(key=lambda r: r["similarity"], reverse=True)
    return scored[:top_k], "In-Memory Demo Index (nomic-embed-text-v1.5)"


# ------------------------------------------------------------------------------
# Sidebar: System Telemetry & Configuration
# ------------------------------------------------------------------------------
sb_client = get_supabase()
with st.sidebar:
    st.markdown("### System Status")
    st.success("Embedder: `nomic-embed-text-v1.5` (CPU)")
    if sb_client is not None:
        st.success("Vector Store: Supabase `pgvector` Connected")
    else:
        st.info("Vector Store: Demo Mode (Set `.env` for Supabase)")

    llm_model = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B")
    llm_configured = bool(os.getenv("LLM_API_KEY", "").strip()) or (
        "localhost" in os.getenv("LLM_BASE_URL", "")
    )
    if llm_configured:
        st.success(f"Bid Drafter: `{llm_model}`")
    else:
        st.warning("Bid Drafter: Fallback Mode (Set `LLM_API_KEY`)")

    st.divider()
    st.caption(
        "Daily digest runs automatically at **01:30 UTC / 07:00 AM IST** via GitHub Actions."
    )

# ------------------------------------------------------------------------------
# Main Header
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="tp-header">
      <div class="tp-kicker">TenderPulse AI &bull; Automated B2B Capture Intelligence</div>
      <div class="tp-title">Stop Manually Hunting RFPs, Tenders &amp; Grants</div>
      <p class="tp-sub">
        In-process 768-dim semantic matching (<code>nomic-embed-text-v1.5</code>) paired with
        structured Go/No-Go AI Bid Briefs delivered to your inbox every morning.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_matcher, tab_onboard, tab_billing = st.tabs(
    ["1. Live Semantic Matcher", "2. Start 7-Day Free Trial", "3. Billing & Plan Status"]
)

# ==============================================================================
# TAB 1: Live Semantic Matcher
# ==============================================================================
with tab_matcher:
    col_left, col_right = st.columns([2, 1])
    with col_left:
        preset = st.selectbox(
            "Load a sample B2B capability profile (or write your own below):",
            options=["Custom Profile"] + list(SAMPLE_PROFILES.keys()),
        )
        default_profile = (
            SAMPLE_PROFILES[preset]
            if preset != "Custom Profile"
            else SAMPLE_PROFILES["Cloud & Zero-Trust Security Integrator"]
        )
        profile_input = st.text_area(
            "Your Company Capability Profile",
            value=default_profile,
            height=130,
            help="Describe your core services, certifications, tech stack, and target sectors.",
        )
    with col_right:
        company_input = st.text_input("Company Name (for AI Bid Brief)", value="Acme Cloud Systems")
        threshold_input = st.slider("Minimum Cosine Similarity", 0.30, 0.85, 0.45, 0.01)
        top_k_input = st.slider("Max Results", 1, 10, 5)

    if st.button("Run Live Semantic Match", type="primary", use_container_width=True):
        if not profile_input.strip():
            st.error("Please enter a capability profile.")
        else:
            with st.spinner("Embedding profile & searching 768-dim tender index..."):
                matches, source_label = match_tenders_live(
                    profile_input, threshold_input, top_k_input, sb_client
                )
            st.session_state["live_matches"] = matches
            st.session_state["live_source"] = source_label
            st.session_state["live_profile"] = profile_input
            st.session_state["live_company"] = company_input

    if "live_matches" in st.session_state:
        matches = st.session_state["live_matches"]
        st.caption(
            f"Source: **{st.session_state['live_source']}** &bull; Found **{len(matches)}** match(es)"
        )
        if not matches:
            st.info("No tenders exceeded the similarity threshold. Try lowering the slider.")
        for idx, m in enumerate(matches):
            sim = float(m.get("similarity", 0.0))
            budget = f"${float(m['budget_usd']):,.0f}" if m.get("budget_usd") else "Undisclosed"
            st.markdown(
                f"""
                <div class="tp-card">
                  <span class="tp-badge">{sim * 100:.1f}% Semantic Match</span>
                  <h4 style="margin:8px 0 4px 0;color:#0F172A;">{m['title']}</h4>
                  <p style="margin:0 0 8px 0;font-size:0.88rem;color:#475569;">
                    <strong>Agency:</strong> {m['agency']} &nbsp;|&nbsp;
                    <strong>Region:</strong> {m['region']} &nbsp;|&nbsp;
                    <strong>Category:</strong> {m['category']} &nbsp;|&nbsp;
                    <strong>Budget:</strong> {budget}
                  </p>
                  <p style="margin:0;font-size:0.92rem;color:#1E293B;">{m['description']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            btn_col, link_col = st.columns([1, 4])
            with btn_col:
                if st.button("Draft AI Bid Brief", key=f"brief_{idx}"):
                    with st.spinner("Generating structured JSON Bid Brief..."):
                        brief = generate_bid_brief(
                            company_name=st.session_state["live_company"],
                            capability_profile=st.session_state["live_profile"],
                            tender=m,
                            similarity_score=sim,
                        )
                    st.session_state[f"brief_data_{idx}"] = brief.model_dump()
            with link_col:
                st.markdown(f"[Open Official Notice]({m['url']})")

            if f"brief_data_{idx}" in st.session_state:
                with st.expander("Structured AI Bid Brief (JSON)", expanded=True):
                    st.json(st.session_state[f"brief_data_{idx}"])

# ==============================================================================
# TAB 2: 7-Day Free Trial Onboarding
# ==============================================================================
with tab_onboard:
    st.subheader("Activate Your 7-Day Free Trial")
    st.write(
        "Receive daily matched RFP/Tender digests and AI Bid Briefs at **07:00 AM IST**. "
        "No credit card required for the 7-day trial."
    )
    with st.form("onboarding_form"):
        c1, c2 = st.columns(2)
        with c1:
            ob_company = st.text_input("Company Name *", placeholder="e.g., Meridian GovTech Pvt Ltd")
            ob_email = st.text_input("Work Email *", placeholder="capture@meridiangov.com")
            ob_min_budget = st.number_input(
                "Minimum Contract Value (USD)", min_value=0, value=50000, step=10000
            )
        with c2:
            ob_regions = st.multiselect("Preferred Regions", REGIONS, default=["Global"])
            ob_categories = st.multiselect(
                "Preferred Categories", CATEGORIES, default=["Cloud & Cybersecurity"]
            )
        ob_profile = st.text_area(
            "Company Capability Profile *",
            height=130,
            placeholder="Describe your services, past performance, certifications (ISO/SOC2/HIPAA), and ideal contract scope...",
        )
        submitted = st.form_submit_button("Start 7-Day Free Trial", type="primary")

    if submitted:
        if not ob_company.strip() or "@" not in ob_email or len(ob_profile.strip()) < 20:
            st.error("Please provide a valid company name, work email, and capability profile (20+ chars).")
        else:
            embedder = load_embedder_singleton()
            vec = embedder.embed_query(ob_profile)
            trial_days = int(os.getenv("TRIAL_DAYS", "7"))
            trial_end = (datetime.now(timezone.utc) + timedelta(days=trial_days)).isoformat()

            if sb_client is None:
                st.warning(
                    "Supabase is not configured in `.env`. Profile embedded (768-dim) locally, "
                    "but database persistence is disabled in demo mode."
                )
            else:
                payload = {
                    "email": ob_email.strip().lower(),
                    "company_name": ob_company.strip(),
                    "capability_profile": ob_profile.strip(),
                    "preferred_regions": ob_regions,
                    "preferred_categories": ob_categories,
                    "min_budget_usd": ob_min_budget,
                    "embedding": vec,
                    "subscription_status": "trialing",
                    "trial_ends_at": trial_end,
                }
                sb_client.table("subscribers").upsert(payload, on_conflict="email").execute()
                st.success(
                    f"Welcome, **{ob_company}**! Your 7-day free trial is active through "
                    f"**{trial_end[:10]}**. Your first digest will arrive at 07:00 AM IST."
                )

# ==============================================================================
# TAB 3: Billing & Subscription Portal
# ==============================================================================
with tab_billing:
    st.subheader("Subscription & Billing Portal")
    lookup_email = st.text_input("Enter your registered work email", key="billing_email")

    if st.button("Check Subscription Status"):
        if sb_client is None:
            st.info("Connect Supabase in `.env` to look up live subscriber records.")
        elif not lookup_email.strip():
            st.error("Enter an email address.")
        else:
            res = (
                sb_client.table("subscribers")
                .select("company_name, subscription_status, trial_ends_at, payment_provider")
                .eq("email", lookup_email.strip().lower())
                .execute()
            )
            if not res.data:
                st.warning("No subscriber found for that email. Start a 7-day trial in Tab 2.")
            else:
                sub = res.data[0]
                status = sub["subscription_status"]
                badge_cls = "tp-badge" if status in ("active", "trialing") else "tp-badge-warn"
                st.markdown(
                    f"""
                    <div class="tp-card">
                      <span class="{badge_cls}">Status: {status.upper()}</span>
                      <h4 style="margin:8px 0 4px 0;">{sub['company_name']}</h4>
                      <p style="margin:0;color:#475569;font-size:0.9rem;">
                        Trial Ends: {str(sub['trial_ends_at'])[:10]} &nbsp;|&nbsp;
                        Provider: {sub.get('payment_provider') or 'None (Free Trial)'}
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("#### Upgrade to TenderPulse Pro ($49/mo or ₹3,999/mo)")
    b1, b2 = st.columns(2)
    rzp_base = os.getenv("RAZORPAY_PAYMENT_LINK", "https://rzp.io/l/tenderpulse-pro")
    stripe_base = os.getenv("STRIPE_PAYMENT_LINK", "https://buy.stripe.com/test_tenderpulse")
    email_param = urlencode({"prefilled_email": lookup_email.strip()}) if lookup_email.strip() else ""
    rzp_url = f"{rzp_base}?{email_param}" if email_param else rzp_base
    stripe_url = f"{stripe_base}?{email_param}" if email_param else stripe_base

    with b1:
        st.link_button("Pay with Razorpay (India / UPI / Cards)", rzp_url, use_container_width=True)
    with b2:
        st.link_button("Pay with Stripe (Global Cards)", stripe_url, use_container_width=True)
