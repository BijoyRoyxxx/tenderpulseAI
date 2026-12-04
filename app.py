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
from scraper import fetch_grants_gov, get_demo_tenders

load_dotenv()

st.set_page_config(
    page_title="TenderPulse AI — Your Daily Bid & Grant Concierge",
    page_icon="👑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# iOS Liquid Glass UI + Single Royal Palette (Royal Indigo #1E1B4B & Imperial Gold #C59B27)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      /* Hide Streamlit Chrome / Black Deploy Bar completely */
      header[data-testid="stHeader"],
      [data-testid="stToolbar"],
      [data-testid="stDecoration"],
      [data-testid="stStatusWidget"],
      .stDeployButton,
      #MainMenu,
      footer {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
      }

      .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1180px !important;
      }

      html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Plus Jakarta Sans', sans-serif;
        color: #1E1B4B;
        color-scheme: light !important;
      }

      /* Luminous Ambient Canvas for Liquid Glass Refraction */
      .stApp {
        background:
          radial-gradient(circle at 12% 10%, rgba(197, 155, 39, 0.20) 0%, transparent 42%),
          radial-gradient(circle at 88% 18%, rgba(49, 46, 129, 0.16) 0%, transparent 45%),
          radial-gradient(circle at 50% 90%, rgba(197, 155, 39, 0.12) 0%, transparent 50%),
          linear-gradient(160deg, #F8F5EE 0%, #EDE9DF 55%, #F5F2EA 100%) !important;
        background-attachment: fixed !important;
      }

      /* Force crisp Royal Indigo contrast on all main-area labels & text */
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] label,
      [data-testid="stAppViewContainer"] .stMarkdown p,
      [data-testid="stAppViewContainer"] .stCaption,
      [data-testid="stAppViewContainer"] h1,
      [data-testid="stAppViewContainer"] h2,
      [data-testid="stAppViewContainer"] h3,
      [data-testid="stAppViewContainer"] h4 {
        color: #1E1B4B !important;
      }
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p {
        font-weight: 600 !important;
        font-size: 0.92rem !important;
      }

      /* Frosted Royal Glass Sidebar */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(30, 27, 75, 0.90) 0%, rgba(22, 19, 58, 0.95) 100%) !important;
        backdrop-filter: blur(30px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(30px) saturate(180%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.18) !important;
        box-shadow: inset -1px 0 0 rgba(197, 155, 39, 0.28);
        color: #FAF8F5;
      }
      section[data-testid="stSidebar"] * {
        color: #F6F3EA !important;
      }
      section[data-testid="stSidebar"] .stAlert {
        background: rgba(255, 255, 255, 0.10) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.22) !important;
        border-radius: 18px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25);
      }

      /* Liquid Glass Inputs, Textareas & Selectboxes (Light Frosted Glass, Dark Text) */
      .stTextInput > div > div,
      .stTextArea > div > div,
      .stSelectbox > div > div,
      .stNumberInput > div > div,
      .stMultiSelect > div > div,
      [data-baseweb="input"],
      [data-baseweb="textarea"],
      [data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.72) !important;
        backdrop-filter: blur(22px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
        border: 1px solid rgba(255, 255, 255, 0.88) !important;
        border-radius: 18px !important;
        color: #1E1B4B !important;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.95),
          0 6px 20px rgba(30, 27, 75, 0.06) !important;
      }
      .stTextInput input,
      .stTextArea textarea,
      .stNumberInput input,
      [data-baseweb="select"] span,
      [data-baseweb="select"] div,
      [data-baseweb="input"] input,
      [data-baseweb="textarea"] textarea {
        background: transparent !important;
        color: #1E1B4B !important;
        -webkit-text-fill-color: #1E1B4B !important;
        caret-color: #1E1B4B !important;
      }
      .stTextInput input::placeholder,
      .stTextArea textarea::placeholder {
        color: #6E6B8A !important;
        -webkit-text-fill-color: #6E6B8A !important;
      }
      .stTextInput > div > div:focus-within,
      .stTextArea > div > div:focus-within,
      [data-baseweb="select"] > div:focus-within {
        border-color: rgba(197, 155, 39, 0.85) !important;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.95),
          0 0 0 3px rgba(197, 155, 39, 0.20) !important;
      }

      /* Royal Indigo & Gold Sliders (Override Streamlit Red) */
      [data-testid="stSlider"] [role="slider"] {
        background-color: #C59B27 !important;
        border: 2px solid #FFFFFF !important;
        box-shadow: 0 2px 10px rgba(30, 27, 75, 0.28) !important;
      }
      [data-testid="stSlider"] [data-testid="stTickBarMin"],
      [data-testid="stSlider"] [data-testid="stTickBarMax"],
      [data-testid="stSlider"] div[data-testid="stThumbValue"] {
        color: #1E1B4B !important;
        font-weight: 700 !important;
      }
      [data-baseweb="slider"] > div > div > div:first-child {
        background: rgba(30, 27, 75, 0.16) !important;
      }
      [data-baseweb="slider"] > div > div > div:nth-child(2) {
        background: linear-gradient(90deg, #1E1B4B, #C59B27) !important;
      }

      /* Liquid Glass Primary Pill Buttons */
      .stButton > button[kind="primary"],
      div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(135deg, rgba(30, 27, 75, 0.92) 0%, rgba(49, 46, 129, 0.88) 100%) !important;
        backdrop-filter: blur(18px) saturate(180%) !important;
        color: #FAF8F5 !important;
        border: 1px solid rgba(230, 193, 90, 0.72) !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        padding: 0.7rem 1.6rem !important;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.38),
          0 12px 26px rgba(30, 27, 75, 0.22) !important;
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
      }
      .stButton > button[kind="primary"] p,
      div[data-testid="stFormSubmitButton"] > button p {
        color: #FAF8F5 !important;
      }
      .stButton > button[kind="primary"]:hover,
      div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-2px) scale(1.01);
        box-shadow:
          inset 0 1px 2px rgba(255, 255, 255, 0.48),
          0 16px 32px rgba(30, 27, 75, 0.28) !important;
      }

      /* Liquid Glass Secondary Pill Buttons */
      .stButton > button,
      .stLinkButton > a {
        background: rgba(255, 255, 255, 0.68) !important;
        backdrop-filter: blur(18px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
        border: 1px solid rgba(255, 255, 255, 0.88) !important;
        border-radius: 999px !important;
        color: #1E1B4B !important;
        font-weight: 600 !important;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.95),
          0 6px 16px rgba(30, 27, 75, 0.06) !important;
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
      }
      .stButton > button p,
      .stLinkButton > a p {
        color: #1E1B4B !important;
      }
      .stButton > button:hover,
      .stLinkButton > a:hover {
        background: rgba(254, 249, 231, 0.86) !important;
        border-color: rgba(197, 155, 39, 0.65) !important;
        transform: translateY(-1px);
      }

      /* Floating Segmented Liquid Glass Tabs */
      .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.60) !important;
        backdrop-filter: blur(22px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
        border: 1px solid rgba(255, 255, 255, 0.85) !important;
        border-radius: 999px !important;
        padding: 5px !important;
        gap: 6px !important;
        width: fit-content !important;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.95),
          0 8px 22px rgba(30, 27, 75, 0.06) !important;
      }
      .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 999px !important;
        padding: 8px 20px !important;
        font-weight: 600 !important;
        color: #3E3A5E !important;
        border: none !important;
      }
      .stTabs [data-baseweb="tab"] p {
        color: #3E3A5E !important;
      }
      .stTabs [aria-selected="true"] {
        color: #FAF8F5 !important;
        background: linear-gradient(135deg, rgba(30, 27, 75, 0.94), rgba(49, 46, 129, 0.90)) !important;
        box-shadow:
          inset 0 1px 1px rgba(255, 255, 255, 0.35),
          0 4px 14px rgba(30, 27, 75, 0.22) !important;
      }
      .stTabs [aria-selected="true"] p {
        color: #FAF8F5 !important;
      }
      .stTabs [data-baseweb="tab-highlight"],
      .stTabs [data-baseweb="tab-border"] {
        display: none !important;
      }

      /* Royal Liquid Glass Hero */
      .royal-hero {
        position: relative;
        background: linear-gradient(135deg, rgba(30, 27, 75, 0.88) 0%, rgba(49, 46, 129, 0.80) 100%);
        backdrop-filter: blur(28px) saturate(190%);
        -webkit-backdrop-filter: blur(28px) saturate(190%);
        border: 1px solid rgba(230, 193, 90, 0.48);
        border-radius: 26px;
        padding: 30px 34px;
        margin-bottom: 24px;
        box-shadow:
          inset 0 1px 2px rgba(255, 255, 255, 0.35),
          0 20px 44px rgba(30, 27, 75, 0.16);
      }
      .royal-kicker {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #F0D27A;
        margin-bottom: 8px;
      }
      .royal-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 2.4rem;
        font-weight: 700;
        line-height: 1.14;
        color: #FAF8F5;
        margin: 0 0 10px 0;
      }
      .royal-sub {
        font-size: 1rem;
        color: rgba(247, 244, 238, 0.88);
        line-height: 1.55;
        margin: 0;
        max-width: 760px;
      }

      /* Liquid Glass Opportunity Cards */
      .royal-card {
        background: rgba(255, 255, 255, 0.56);
        backdrop-filter: blur(24px) saturate(180%);
        -webkit-backdrop-filter: blur(24px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.78);
        border-radius: 24px;
        padding: 22px 26px;
        margin-bottom: 14px;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.92),
          0 10px 30px rgba(30, 27, 75, 0.06);
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
      }
      .royal-card:hover {
        background: rgba(255, 255, 255, 0.70);
        border-color: rgba(197, 155, 39, 0.55);
        transform: translateY(-2px);
      }

      /* Specular Glass Pills */
      .royal-pill {
        display: inline-block;
        background: rgba(254, 249, 231, 0.78);
        backdrop-filter: blur(10px);
        color: #8A6914;
        border: 1px solid rgba(230, 193, 90, 0.75);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9);
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 13px;
        border-radius: 999px;
      }
      .royal-pill-go {
        display: inline-block;
        background: rgba(236, 253, 245, 0.82);
        backdrop-filter: blur(10px);
        color: #166534;
        border: 1px solid rgba(134, 239, 172, 0.8);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9);
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 13px;
        border-radius: 999px;
      }
      .royal-pill-warn {
        display: inline-block;
        background: rgba(254, 243, 199, 0.82);
        backdrop-filter: blur(10px);
        color: #92400E;
        border: 1px solid rgba(252, 211, 77, 0.8);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9);
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 13px;
        border-radius: 999px;
      }
      .royal-meta {
        font-size: 0.88rem;
        color: #5C587A;
        margin: 6px 0 10px 0;
      }

      /* Liquid Glass Executive Brief Panel */
      .royal-brief-box {
        background: rgba(255, 255, 255, 0.64);
        backdrop-filter: blur(26px) saturate(185%);
        -webkit-backdrop-filter: blur(26px) saturate(185%);
        border: 1px solid rgba(255, 255, 255, 0.82);
        border-left: 4px solid #C59B27;
        border-radius: 22px;
        padding: 20px 24px;
        margin: 10px 0 18px 0;
        box-shadow:
          inset 0 1px 1.5px rgba(255, 255, 255, 0.95),
          0 12px 32px rgba(30, 27, 75, 0.08);
      }
      .royal-win-theme {
        background: rgba(254, 249, 231, 0.58);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(197, 155, 39, 0.35);
        border-radius: 14px;
        padding: 11px 15px;
        margin: 10px 0 14px 0;
        color: #1E1B4B;
        font-size: 0.92rem;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8);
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


@st.cache_data(ttl=1800, show_spinner="Fetching live public grants from Grants.gov...")
def load_live_grants_with_vectors() -> list[dict[str, Any]]:
    live = fetch_grants_gov(rows=12)
    if not live:
        return []
    embedder = load_embedder_singleton()
    vectors = embedder.embed_documents([t.to_embedding_text() for t in live])
    rows = []
    for t, vec in zip(live, vectors):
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
    source_mode: str = "Curated Multi-Sector Samples",
) -> tuple[list[dict[str, Any]], str]:
    """Match a capability profile against saved workspace, live Grants.gov, or curated samples."""
    embedder = load_embedder_singleton()
    query_vec = embedder.embed_query(profile_text)

    if source_mode == "Workspace Library (Supabase)" and sb is not None:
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
                return resp.data, "Your Live Workspace Library"
        except Exception:  # noqa: BLE001
            pass

    if source_mode == "Live Public Grants (Grants.gov)":
        live_rows = load_live_grants_with_vectors()
        if live_rows:
            scored = []
            for row in live_rows:
                sim = cosine_similarity(query_vec, row["embedding"])
                if sim >= threshold:
                    item = dict(row)
                    item["similarity"] = sim
                    scored.append(item)
            scored.sort(key=lambda r: r["similarity"], reverse=True)
            return scored[:top_k], "Live Grants.gov Feed"

    demo_rows = load_demo_tenders_with_vectors()
    scored = []
    for row in demo_rows:
        sim = cosine_similarity(query_vec, row["embedding"])
        if sim >= threshold:
            item = dict(row)
            item["similarity"] = sim
            scored.append(item)
    scored.sort(key=lambda r: r["similarity"], reverse=True)
    return scored[:top_k], "Curated Multi-Sector Sample Library"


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


def _sidebar_glass_pill(label: str, value: str, dot_color: str = "#34D399") -> None:
    st.markdown(
        f"""
        <div style="
          background: rgba(255, 255, 255, 0.10);
          backdrop-filter: blur(16px);
          -webkit-backdrop-filter: blur(16px);
          border: 1px solid rgba(255, 255, 255, 0.22);
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24);
          border-radius: 16px;
          padding: 12px 14px;
          margin-bottom: 10px;
        ">
          <div style="display:flex;align-items:center;gap:8px;font-size:0.78rem;color:#E6C15A;font-weight:700;letter-spacing:0.04em;text-transform:uppercase;">
            <span style="width:8px;height:8px;border-radius:999px;background:{dot_color};display:inline-block;box-shadow:0 0 8px {dot_color};"></span>
            {html.escape(label)}
          </div>
          <div style="font-size:0.93rem;color:#FAF8F5;font-weight:600;margin-top:3px;">
            {html.escape(value)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_notice_dossier(tender: dict[str, Any]) -> None:
    """Render an inline Liquid Glass RFP/Grant dossier with real procurement metadata."""
    meta = tender.get("raw_metadata") or {}
    meta_items = "".join(
        f"<span style='display:inline-block;background:rgba(30,27,75,0.06);padding:4px 10px;"
        f"border-radius:999px;font-size:0.8rem;color:#1E1B4B;margin:0 6px 6px 0;'>"
        f"<strong>{html.escape(str(k).replace('_', ' ').title())}:</strong> {html.escape(str(v))}</span>"
        for k, v in meta.items()
    )
    meta_block = (
        f"<div style='margin-top:10px;'>{meta_items}</div>"
        if meta_items
        else ""
    )
    budget = f"${float(tender['budget_usd']):,.0f}" if tender.get("budget_usd") else "Undisclosed"
    deadline = str(tender.get("deadline") or "Open")[:10]
    st.markdown(
        f"""
        <div class="royal-brief-box" style="border-left-color:#1E1B4B;">
          <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#8A6914;margin-bottom:6px;">
            Official Opportunity Dossier &bull; Ref {html.escape(str(tender.get('external_id', 'N/A')))}
          </div>
          <div style="font-size:1.05rem;font-weight:700;color:#1E1B4B;margin-bottom:6px;">
            {html.escape(tender.get('title', ''))}
          </div>
          <div style="font-size:0.88rem;color:#5C587A;margin-bottom:10px;">
            <strong>Issuing Authority:</strong> {html.escape(tender.get('agency', 'N/A'))} &nbsp;|&nbsp;
            <strong>Estimated Value:</strong> {budget} &nbsp;|&nbsp;
            <strong>Submission Deadline:</strong> {html.escape(deadline)}
          </div>
          <p style="margin:0;font-size:0.93rem;line-height:1.6;color:#1E1B4B;">
            {html.escape(tender.get('description', ''))}
          </p>
          {meta_block}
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
    st.markdown(
        "<p style='color:#DDD9CE;font-size:0.88rem;margin-top:-8px;'>Your quiet, reliable capture partner.</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    _sidebar_glass_pill("Matching Engine", "Ready & Running Locally", "#34D399")
    if sb_client is not None:
        _sidebar_glass_pill("Workspace", "Connected to Supabase", "#34D399")
    else:
        _sidebar_glass_pill("Workspace", "Interactive Demo & Live Grants", "#F0D27A")

    llm_configured = bool(os.getenv("LLM_API_KEY", "").strip()) or (
        "localhost" in os.getenv("LLM_BASE_URL", "")
    )
    if llm_configured:
        _sidebar_glass_pill("Proposal Brief Writer", "AI Strategist Active", "#34D399")
    else:
        _sidebar_glass_pill("Proposal Brief Writer", "Instant Guided Briefs", "#F0D27A")

    st.divider()
    st.markdown("**Daily Morning Digest**")
    st.markdown(
        "<p style='color:#DDD9CE;font-size:0.85rem;line-height:1.5;'>"
        "Every morning at <strong>7:00 AM IST</strong>, we scan new public tenders and grants "
        "and send only the best fits straight to your inbox.</p>",
        unsafe_allow_html=True,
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
        source_options = ["Curated Multi-Sector Samples", "Live Public Grants (Grants.gov)"]
        if sb_client is not None:
            source_options.insert(0, "Workspace Library (Supabase)")
        source_mode = st.selectbox(
            "Opportunity Source",
            options=source_options,
            help="Switch between multi-sector sample RFPs or live US federal grants from Grants.gov.",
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
            for k in list(st.session_state.keys()):
                if k.startswith(("brief_data_", "dossier_open_")):
                    del st.session_state[k]
            with st.spinner("Reading open tenders and ranking the best fits for your team..."):
                matches, source_label = match_tenders_live(
                    profile_input,
                    threshold_map[strictness],
                    top_k_input,
                    sb_client,
                    source_mode=source_mode,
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

            btn_col, dossier_col, link_col = st.columns([1.45, 1.45, 2.1])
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
            with dossier_col:
                if st.button("View Full RFP Dossier", key=f"dossier_{idx}"):
                    st.session_state[f"dossier_open_{idx}"] = not st.session_state.get(
                        f"dossier_open_{idx}", False
                    )
            with link_col:
                portal_label = (
                    "Open Grant on Grants.gov &rarr;"
                    if m.get("source") == "grants_gov"
                    else "Visit Official Portal &rarr;"
                )
                st.markdown(
                    f"<div style='padding-top:9px;'><a href='{html.escape(m['url'])}' target='_blank' "
                    f"style='color:#1E1B4B;font-weight:600;text-decoration:underline;'>"
                    f"{portal_label}</a></div>",
                    unsafe_allow_html=True,
                )

            if st.session_state.get(f"dossier_open_{idx}"):
                _render_notice_dossier(m)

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
