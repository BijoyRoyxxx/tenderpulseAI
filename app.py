"""
TenderPulse AI — Humanized B2B Tender, RFP & Grant Concierge.

Styled with a cohesive Royal Indigo & Imperial Gold palette on warm ivory,
powered in-process by `nomic-ai/nomic-embed-text-v1.5` on CPU.
"""

from __future__ import annotations

import html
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
    page_title="TenderPulse AI — Your Daily Bid & Grant Concierge",
    page_icon="👑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Single Royal Color Palette: Royal Indigo (#1E1B4B) & Imperial Gold (#C59B27)
# on Warm Ivory (#FAF8F5)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1E1B4B;
      }

      .stApp {
        background-color: #FAF8F5;
      }

      /* Sidebar */
      section[data-testid="stSidebar"] {
        background-color: #1E1B4B;
        color: #FAF8F5;
      }
      section[data-testid="stSidebar"] * {
        color: #F3F0E6 !important;
      }
      section[data-testid="stSidebar"] .stAlert {
        background-color: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(197, 155, 39, 0.35) !important;
      }

      /* Primary Buttons */
      .stButton > button[kind="primary"],
      div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(135deg, #1E1B4B 0%, #312E81 100%) !important;
        color: #FAF8F5 !important;
        border: 1px solid #C59B27 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.25rem !important;
        transition: all 0.2s ease !important;
      }
      .stButton > button[kind="primary"]:hover,
      div[data-testid="stFormSubmitButton"] > button:hover {
        box-shadow: 0 6px 18px rgba(30, 27, 75, 0.22) !important;
        transform: translateY(-1px);
      }

      /* Secondary Buttons */
      .stButton > button {
        border-radius: 10px !important;
        border: 1px solid #D6CFC2 !important;
        color: #1E1B4B !important;
        background: #FFFFFF !important;
        font-weight: 600 !important;
      }
      .stButton > button:hover {
        border-color: #C59B27 !important;
        background: #FEF9E7 !important;
      }

      /* Tabs */
      .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #E6E0D4;
      }
      .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
        font-weight: 600;
        color: #6E6B8A;
      }
      .stTabs [aria-selected="true"] {
        color: #1E1B4B !important;
        border-bottom: 3px solid #C59B27 !important;
        background-color: rgba(197, 155, 39, 0.08) !important;
      }

      /* Hero Header */
      .royal-hero {
        background: linear-gradient(135deg, #1E1B4B 0%, #2A2563 100%);
        border: 1px solid #C59B27;
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 22px;
        box-shadow: 0 12px 30px rgba(30, 27, 75, 0.12);
      }
      .royal-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #E6C15A;
        margin-bottom: 8px;
      }
      .royal-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1.15;
        color: #FAF8F5;
        margin: 0 0 10px 0;
      }
      .royal-sub {
        font-size: 1rem;
        color: #DDD9CE;
        line-height: 1.55;
        margin: 0;
        max-width: 760px;
      }

      /* Opportunity Cards */
      .royal-card {
        background: #FFFFFF;
        border: 1px solid #E6E0D4;
        border-radius: 14px;
        padding: 22px 24px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(30, 27, 75, 0.04);
      }
      .royal-card:hover {
        border-color: #C59B27;
      }
      .royal-pill {
        display: inline-block;
        background: #FEF9E7;
        color: #8A6914;
        border: 1px solid #E6C15A;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 12px;
        border-radius: 999px;
      }
      .royal-pill-go {
        display: inline-block;
        background: #ECFDF5;
        color: #166534;
        border: 1px solid #86EFAC;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 12px;
        border-radius: 999px;
      }
      .royal-pill-warn {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FCD34D;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 12px;
        border-radius: 999px;
      }
      .royal-meta {
        font-size: 0.88rem;
        color: #5C587A;
        margin: 6px 0 10px 0;
      }
      .royal-brief-box {
        background: #FAF8F5;
        border: 1px solid #E6E0D4;
        border-left: 4px solid #C59B27;
        border-radius: 10px;
        padding: 18px 20px;
        margin: 8px 0 16px 0;
      }
      .royal-win-theme {
        background: #FFFFFF;
        border: 1px dashed #C59B27;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 10px 0 14px 0;
        color: #1E1B4B;
        font-size: 0.92rem;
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
    "Cloud & Zero-Trust Security Team": (
        "We help public-sector and healthcare organizations modernize legacy systems "
        "into secure AWS and Azure GovCloud environments. Our team handles Zero-Trust "
        "identity, SOC2 Type II & HIPAA compliance, 24/7 security monitoring, and "
        "incident response."
    ),
    "Enterprise AI & Multilingual Copilot Studio": (
        "We build private, VPC-hosted AI assistants and document-triage systems "
        "for government and enterprise teams, with strong support for English, Hindi, "
        "and Bengali, audit-ready logging, and fast semantic search."
    ),
    "FinTech Compliance & Risk Analytics": (
        "We provide real-time anti-money-laundering (AML) transaction monitoring, "
        "sanctions screening, and clear, explainable investigation dashboards for "
        "banks and financial cooperatives."
    ),
}


@st.cache_resource(show_spinner="Waking up your matching engine...")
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
    """Match a capability profile against saved workspace tenders or demo library."""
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
                return resp.data, "Your Live Tender Library"
        except Exception:  # noqa: BLE001
            pass

    demo_rows = load_demo_tenders_with_vectors()
    scored = []
    for row in demo_rows:
        sim = cosine_similarity(query_vec, row["embedding"])
        if sim >= threshold:
            item = dict(row)
            item["similarity"] = sim
            scored.append(item)
    scored.sort(key=lambda r: r["similarity"], reverse=True)
    return scored[:top_k], "Curated Sample Tender Library"


def _render_human_brief(brief: dict[str, Any]) -> None:
    """Render an executive, human-friendly bid brief card instead of raw JSON."""
    decision = brief.get("go_no_go", "CONDITIONAL_GO")
    if decision == "GO":
        pill_cls, label = "royal-pill-go", "Strong Go"
    elif decision == "CONDITIONAL_GO":
        pill_cls, label = "royal-pill-warn", "Worth Exploring"
    else:
        pill_cls, label = "royal-pill", "Likely Pass"

    reasons_html = "".join(
        f"<li style='margin-bottom:4px;'>{html.escape(r)}</li>"
        for r in brief.get("alignment_reasons", [])
    )
    risks_html = "".join(
        f"<li style='margin-bottom:4px;'>{html.escape(r)}</li>"
        for r in brief.get("risk_flags", [])
    )
    actions_html = "".join(
        f"<li style='margin-bottom:4px;'>{html.escape(a)}</li>"
        for a in brief.get("action_checklist", [])
    )

    st.markdown(
        f"""
        <div class="royal-brief-box">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
            <span class="{pill_cls}">{label} &bull; Fit Score {brief.get('fit_score', 0)}/100</span>
            <span style="font-size:0.84rem;color:#5C587A;font-weight:600;">
              Estimated Prep Time: ~{brief.get('estimated_effort_hours', 24)} hours
            </span>
          </div>
          <p style="margin:0 0 10px 0;font-size:0.95rem;line-height:1.55;color:#1E1B4B;">
            {html.escape(brief.get('executive_summary', ''))}
          </p>
          <div class="royal-win-theme">
            <strong style="color:#8A6914;">Recommended Winning Angle:</strong>
            {html.escape(brief.get('recommended_win_theme', ''))}
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;">
            <div>
              <div style="font-size:0.85rem;font-weight:700;color:#1E1B4B;margin-bottom:4px;">Why Your Team Fits</div>
              <ul style="margin:0 0 0 18px;padding:0;font-size:0.88rem;color:#3E3A5E;">{reasons_html}</ul>
            </div>
            <div>
              <div style="font-size:0.85rem;font-weight:700;color:#92400E;margin-bottom:4px;">Watch-Outs &amp; Checks</div>
              <ul style="margin:0 0 0 18px;padding:0;font-size:0.88rem;color:#3E3A5E;">{risks_html}</ul>
            </div>
            <div>
              <div style="font-size:0.85rem;font-weight:700;color:#166534;margin-bottom:4px;">Your Next Steps</div>
              <ul style="margin:0 0 0 18px;padding:0;font-size:0.88rem;color:#3E3A5E;">{actions_html}</ul>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Sidebar: Warm, Humanized Workspace Status
# ------------------------------------------------------------------------------
sb_client = get_supabase()
with st.sidebar:
    st.markdown("## 👑 TenderPulse AI")
    st.caption("Your quiet, reliable capture partner.")
    st.divider()

    st.success("Matching Engine: Ready")
    if sb_client is not None:
        st.success("Workspace: Connected")
    else:
        st.info("Workspace: Interactive Demo Mode")

    llm_configured = bool(os.getenv("LLM_API_KEY", "").strip()) or (
        "localhost" in os.getenv("LLM_BASE_URL", "")
    )
    if llm_configured:
        st.success("Proposal Brief Writer: AI Active")
    else:
        st.info("Proposal Brief Writer: Instant Guided Mode")

    st.divider()
    st.markdown("**Daily Morning Digest**")
    st.caption(
        "Every morning at **7:00 AM IST**, we scan new public tenders and grants "
        "and send only the best fits straight to your inbox."
    )

# ------------------------------------------------------------------------------
# Hero Banner
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="royal-hero">
      <div class="royal-kicker">TenderPulse AI &bull; B2B Opportunity Concierge</div>
      <div class="royal-title">Wake up to the exact tenders &amp; grants your team was built to win.</div>
      <p class="royal-sub">
        Describe what your company does in plain English. We read hundreds of RFPs,
        match the strongest opportunities to your strengths, and prepare a clear
        Go / No-Go brief before your morning coffee.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_matcher, tab_onboard, tab_billing = st.tabs(
    ["Find Matching Tenders", "Start Your 7-Day Free Trial", "Manage Plan & Billing"]
)

# ==============================================================================
# TAB 1: Find Matching Tenders
# ==============================================================================
with tab_matcher:
    col_left, col_right = st.columns([2.2, 1])
    with col_left:
        preset = st.selectbox(
            "Try a sample company profile, or write your own below:",
            options=["Write My Own"] + list(SAMPLE_PROFILES.keys()),
        )
        default_profile = (
            SAMPLE_PROFILES[preset]
            if preset != "Write My Own"
            else SAMPLE_PROFILES["Cloud & Zero-Trust Security Team"]
        )
        profile_input = st.text_area(
            "What does your company do best?",
            value=default_profile,
            height=135,
            help="Mention your core services, certifications, industries you serve, and ideal project scope.",
        )
    with col_right:
        company_input = st.text_input(
            "Your Company Name",
            value="Meridian Cloud Partners",
            help="Used to personalize your executive bid brief.",
        )
        strictness = st.select_slider(
            "Match Strictness",
            options=["Broad Discovery", "Balanced", "High Precision"],
            value="Balanced",
            help="Choose whether to cast a wide net or show only tight capability fits.",
        )
        threshold_map = {
            "Broad Discovery": 0.38,
            "Balanced": 0.45,
            "High Precision": 0.58,
        }
        top_k_input = st.slider("How many opportunities to show", 1, 8, 4)

    if st.button("Find My Best Opportunities", type="primary", use_container_width=True):
        if not profile_input.strip():
            st.error("Tell us a little about your company first so we can match opportunities.")
        else:
            with st.spinner("Reading open tenders and ranking the best fits for your team..."):
                matches, source_label = match_tenders_live(
                    profile_input, threshold_map[strictness], top_k_input, sb_client
                )
            st.session_state["live_matches"] = matches
            st.session_state["live_source"] = source_label
            st.session_state["live_profile"] = profile_input
            st.session_state["live_company"] = company_input

    if "live_matches" in st.session_state:
        matches = st.session_state["live_matches"]
        st.caption(
            f"Showing **{len(matches)}** matched opportunit{'y' if len(matches) == 1 else 'ies'} "
            f"from **{st.session_state['live_source']}**"
        )
        if not matches:
            st.info(
                "No opportunities cleared that bar. Try switching Match Strictness to "
                "**Broad Discovery** or adding more detail about your services."
            )
        for idx, m in enumerate(matches):
            sim = float(m.get("similarity", 0.0))
            match_pct = int(round(sim * 100))
            budget = (
                f"${float(m['budget_usd']):,.0f}" if m.get("budget_usd") else "Budget Undisclosed"
            )
            deadline_raw = str(m.get("deadline") or "")[:10]
            deadline_str = f"Due {deadline_raw}" if deadline_raw else "Open Deadline"

            st.markdown(
                f"""
                <div class="royal-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <span class="royal-pill">{match_pct}% Capability Fit</span>
                    <span style="font-size:0.82rem;color:#6E6B8A;font-weight:600;">{html.escape(deadline_str)}</span>
                  </div>
                  <h4 style="margin:10px 0 4px 0;color:#1E1B4B;font-size:1.15rem;">{html.escape(m['title'])}</h4>
                  <div class="royal-meta">
                    <strong>{html.escape(m['agency'])}</strong> &bull;
                    {html.escape(m['region'])} &bull;
                    {html.escape(m['category'])} &bull;
                    <strong>{budget}</strong>
                  </div>
                  <p style="margin:0;font-size:0.93rem;color:#3E3A5E;line-height:1.55;">
                    {html.escape(m['description'])}
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            btn_col, link_col = st.columns([1.4, 3.6])
            with btn_col:
                if st.button("Prepare Executive Brief", key=f"brief_{idx}"):
                    with st.spinner("Putting together your Go / No-Go brief..."):
                        brief = generate_bid_brief(
                            company_name=st.session_state["live_company"],
                            capability_profile=st.session_state["live_profile"],
                            tender=m,
                            similarity_score=sim,
                        )
                    st.session_state[f"brief_data_{idx}"] = brief.model_dump()
            with link_col:
                st.markdown(
                    f"<div style='padding-top:8px;'><a href='{html.escape(m['url'])}' target='_blank' "
                    f"style='color:#1E1B4B;font-weight:600;text-decoration:underline;'>"
                    f"Read Official Notice &rarr;</a></div>",
                    unsafe_allow_html=True,
                )

            if f"brief_data_{idx}" in st.session_state:
                _render_human_brief(st.session_state[f"brief_data_{idx}"])

# ==============================================================================
# TAB 2: Start Your 7-Day Free Trial
# ==============================================================================
with tab_onboard:
    st.subheader("Get your morning tender digest — free for 7 days")
    st.write(
        "No credit card needed. Tell us what you win best, and we'll send curated "
        "opportunities and executive briefs to your inbox every morning at **7:00 AM IST**."
    )
    with st.form("onboarding_form"):
        c1, c2 = st.columns(2)
        with c1:
            ob_company = st.text_input("Company Name *", placeholder="e.g., Meridian GovTech Pvt Ltd")
            ob_email = st.text_input("Work Email *", placeholder="you@company.com")
            ob_min_budget = st.number_input(
                "Minimum Project Value (USD)", min_value=0, value=50000, step=10000
            )
        with c2:
            ob_regions = st.multiselect("Regions You Serve", REGIONS, default=["Global"])
            ob_categories = st.multiselect(
                "Industries & Sectors", CATEGORIES, default=["Cloud & Cybersecurity"]
            )
        ob_profile = st.text_area(
            "Describe Your Capabilities *",
            height=135,
            placeholder="Share your core services, certifications (ISO, SOC2, HIPAA), past wins, and ideal contract size...",
        )
        submitted = st.form_submit_button("Start My 7-Day Free Trial", type="primary")

    if submitted:
        if not ob_company.strip() or "@" not in ob_email or len(ob_profile.strip()) < 20:
            st.error("Please enter your company name, a valid work email, and a short capability summary.")
        else:
            embedder = load_embedder_singleton()
            vec = embedder.embed_query(ob_profile)
            trial_days = int(os.getenv("TRIAL_DAYS", "7"))
            trial_end = (datetime.now(timezone.utc) + timedelta(days=trial_days)).isoformat()

            if sb_client is None:
                st.info(
                    f"Everything looks great, **{ob_company}**! Connect your Supabase workspace in `.env` "
                    "to save your profile and start receiving daily 7:00 AM IST emails."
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
                    f"Welcome aboard, **{ob_company}**! Your 7-day free trial is active through "
                    f"**{trial_end[:10]}**. Look out for your first morning digest at 7:00 AM IST."
                )

# ==============================================================================
# TAB 3: Manage Plan & Billing
# ==============================================================================
with tab_billing:
    st.subheader("Your Plan & Billing")
    lookup_email = st.text_input(
        "Check your account status by work email",
        placeholder="you@company.com",
        key="billing_email",
    )

    if st.button("View My Account Status"):
        if sb_client is None:
            st.info("Connect your Supabase workspace in `.env` to look up live account details.")
        elif not lookup_email.strip():
            st.error("Please enter your work email.")
        else:
            res = (
                sb_client.table("subscribers")
                .select("company_name, subscription_status, trial_ends_at, payment_provider")
                .eq("email", lookup_email.strip().lower())
                .execute()
            )
            if not res.data:
                st.warning("We couldn't find an account with that email yet. Start your free trial in the previous tab!")
            else:
                sub = res.data[0]
                status = sub["subscription_status"]
                badge_cls = "royal-pill-go" if status in ("active", "trialing") else "royal-pill-warn"
                friendly_status = {
                    "trialing": "7-Day Free Trial Active",
                    "active": "Pro Plan Active",
                    "past_due": "Payment Needs Attention",
                    "canceled": "Canceled",
                    "expired": "Trial Ended",
                }.get(status, status.title())
                st.markdown(
                    f"""
                    <div class="royal-card">
                      <span class="{badge_cls}">{friendly_status}</span>
                      <h4 style="margin:10px 0 4px 0;color:#1E1B4B;">{html.escape(sub['company_name'])}</h4>
                      <p style="margin:0;color:#5C587A;font-size:0.9rem;">
                        Trial Valid Until: {str(sub['trial_ends_at'])[:10]} &bull;
                        Billing Method: {sub.get('payment_provider') or 'Free Trial (No Card Charged)'}
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("#### Upgrade to TenderPulse Pro — $49/mo or ₹3,999/mo")
    st.caption("Unlimited daily matched tenders, AI Go/No-Go briefs, and priority morning delivery.")
    b1, b2 = st.columns(2)
    rzp_base = os.getenv("RAZORPAY_PAYMENT_LINK", "https://rzp.io/l/tenderpulse-pro")
    stripe_base = os.getenv("STRIPE_PAYMENT_LINK", "https://buy.stripe.com/test_tenderpulse")
    email_param = urlencode({"prefilled_email": lookup_email.strip()}) if lookup_email.strip() else ""
    rzp_url = f"{rzp_base}?{email_param}" if email_param else rzp_base
    stripe_url = f"{stripe_base}?{email_param}" if email_param else stripe_base

    with b1:
        st.link_button("Continue with Razorpay (India / UPI / Cards)", rzp_url, use_container_width=True)
    with b2:
        st.link_button("Continue with Stripe (Global Cards)", stripe_url, use_container_width=True)
