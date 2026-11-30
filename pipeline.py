"""
Core TenderPulse AI daily matching & digest pipeline.

Workflow:
1. Expire any lapsed 7-day free trials in Supabase.
2. Scrape/collect new tenders (or `--demo` dataset).
3. Embed unseen tenders in-process on CPU with `nomic-ai/nomic-embed-text-v1.5`.
4. Upsert tenders into Supabase (`public.tenders`).
5. Match active/trialing subscribers via `pgvector` cosine similarity RPC.
6. Draft structured JSON bid briefs via `llm_drafter.py` (Qwen3-4B / OpenAI-compatible).
7. Send personalized HTML digest emails via Resend and record `match_logs`.
"""

from __future__ import annotations

import argparse
import html
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import resend
from dotenv import load_dotenv
from supabase import Client, create_client

from embedder import cosine_similarity, get_embedder
from llm_drafter import BidBrief, generate_bid_brief
from scraper import TenderNotice, collect_tenders

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("tenderpulse.pipeline")


def get_supabase_client() -> Client | None:
    """Create a Supabase service-role client if credentials are configured."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key or "your-project-ref" in url:
        return None
    return create_client(url, key)


def expire_lapsed_trials(sb: Client) -> int:
    """Mark expired 7-day trials as `expired` before running matching."""
    now_iso = datetime.now(timezone.utc).isoformat()
    resp = (
        sb.table("subscribers")
        .update({"subscription_status": "expired"})
        .eq("subscription_status", "trialing")
        .lt("trial_ends_at", now_iso)
        .execute()
    )
    count = len(resp.data or [])
    if count:
        logger.info("Expired %d lapsed trial subscriber(s).", count)
    return count


def filter_unseen_tenders(sb: Client, tenders: list[TenderNotice]) -> list[TenderNotice]:
    """Return only tenders not already stored in `public.tenders`."""
    if not tenders:
        return []
    ext_ids = [t.external_id for t in tenders]
    resp = (
        sb.table("tenders")
        .select("external_id")
        .in_("external_id", ext_ids)
        .execute()
    )
    existing = {row["external_id"] for row in (resp.data or [])}
    unseen = [t for t in tenders if t.external_id not in existing]
    logger.info(
        "Collected %d tender(s); %d new after deduplication.",
        len(tenders),
        len(unseen),
    )
    return unseen


def passes_subscriber_filters(subscriber: dict[str, Any], tender: dict[str, Any]) -> bool:
    """Apply optional region, category, and minimum-budget constraints."""
    pref_regions = [r.lower() for r in (subscriber.get("preferred_regions") or []) if r]
    tender_region = (tender.get("region") or "").lower()
    if pref_regions and "global" not in pref_regions and tender_region != "global":
        if tender_region not in pref_regions:
            return False

    pref_cats = [c.lower() for c in (subscriber.get("preferred_categories") or []) if c]
    tender_cat = (tender.get("category") or "").lower()
    if pref_cats and tender_cat and tender_cat not in pref_cats:
        return False

    min_budget = float(subscriber.get("min_budget_usd") or 0)
    tender_budget = tender.get("budget_usd")
    if min_budget > 0 and tender_budget is not None and float(tender_budget) < min_budget:
        return False

    return True


def render_digest_html(
    company_name: str,
    matches: list[tuple[dict[str, Any], float, BidBrief]],
) -> str:
    """Render an executive B2B HTML digest email for matched tenders."""
    cards_html = []
    for tender, score, brief in matches:
        badge_color = (
            "#0F766E"
            if brief.go_no_go == "GO"
            else "#B45309"
            if brief.go_no_go == "CONDITIONAL_GO"
            else "#64748B"
        )
        budget_str = (
            f"${float(tender['budget_usd']):,.0f}"
            if tender.get("budget_usd")
            else "Undisclosed"
        )
        reasons_li = "".join(
            f"<li style='margin-bottom:4px;'>{html.escape(r)}</li>"
            for r in brief.alignment_reasons[:4]
        )
        risks_li = "".join(
            f"<li style='margin-bottom:4px;'>{html.escape(r)}</li>"
            for r in brief.risk_flags[:3]
        )
        actions_li = "".join(
            f"<li style='margin-bottom:4px;'>{html.escape(a)}</li>"
            for a in brief.action_checklist[:4]
        )

        cards_html.append(
            f"""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:20px;margin-bottom:18px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span style="background:{badge_color};color:#FFFFFF;font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;">
                  {html.escape(brief.go_no_go)} &bull; Fit {brief.fit_score}/100 ({score * 100:.1f}% semantic)
                </span>
              </div>
              <h2 style="margin:8px 0 6px 0;font-size:18px;color:#0F172A;">
                <a href="{html.escape(tender.get('url', '#'))}" style="color:#0F172A;text-decoration:none;">
                  {html.escape(tender.get('title', 'Untitled Opportunity'))}
                </a>
              </h2>
              <p style="margin:0 0 12px 0;font-size:13px;color:#475569;">
                <strong>Agency:</strong> {html.escape(tender.get('agency', 'N/A'))} &nbsp;|&nbsp;
                <strong>Region:</strong> {html.escape(tender.get('region', 'N/A'))} &nbsp;|&nbsp;
                <strong>Budget:</strong> {budget_str} &nbsp;|&nbsp;
                <strong>Est. Effort:</strong> ~{brief.estimated_effort_hours}h
              </p>
              <p style="margin:0 0 12px 0;font-size:14px;color:#1E293B;line-height:1.5;">
                {html.escape(brief.executive_summary)}
              </p>
              <div style="background:#F8FAFC;border-left:3px solid #0F766E;padding:10px 12px;margin-bottom:12px;font-size:13px;color:#0F172A;">
                <strong>Recommended Win Theme:</strong> {html.escape(brief.recommended_win_theme)}
              </div>
              <p style="margin:8px 0 4px 0;font-size:13px;font-weight:700;color:#0F172A;">Why You Match</p>
              <ul style="margin:0 0 10px 18px;padding:0;font-size:13px;color:#334155;">{reasons_li}</ul>
              <p style="margin:8px 0 4px 0;font-size:13px;font-weight:700;color:#9A3412;">Risk &amp; Compliance Flags</p>
              <ul style="margin:0 0 10px 18px;padding:0;font-size:13px;color:#334155;">{risks_li}</ul>
              <p style="margin:8px 0 4px 0;font-size:13px;font-weight:700;color:#0F172A;">Immediate Action Checklist</p>
              <ul style="margin:0 0 14px 18px;padding:0;font-size:13px;color:#334155;">{actions_li}</ul>
              <a href="{html.escape(tender.get('url', '#'))}"
                 style="display:inline-block;background:#0F172A;color:#FFFFFF;text-decoration:none;font-size:13px;font-weight:600;padding:9px 16px;border-radius:6px;">
                Review Official Notice &rarr;
              </a>
            </div>
            """
        )

    return f"""
    <html>
      <body style="margin:0;padding:24px;background:#F8F7F4;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
        <div style="max-width:680px;margin:0 auto;">
          <div style="margin-bottom:20px;">
            <div style="font-size:12px;font-weight:700;letter-spacing:0.08em;color:#0F766E;text-transform:uppercase;">
              TenderPulse AI &bull; Daily Capture Digest
            </div>
            <h1 style="margin:6px 0 4px 0;font-size:22px;color:#0F172A;">
              {len(matches)} High-Fit Opportunit{'y' if len(matches) == 1 else 'ies'} for {html.escape(company_name)}
            </h1>
            <p style="margin:0;font-size:13px;color:#64748B;">
              Matched via 768-dim semantic embeddings (nomic-embed-text-v1.5) + AI Bid Briefs.
            </p>
          </div>
          {''.join(cards_html)}
          <p style="font-size:12px;color:#64748B;text-align:center;margin-top:24px;">
            TenderPulse AI &bull; Automated B2B Tender, RFP &amp; Grant Intelligence
          </p>
        </div>
      </body>
    </html>
    """


def send_digest_email(
    to_email: str,
    company_name: str,
    matches: list[tuple[dict[str, Any], float, BidBrief]],
) -> bool:
    """Send the daily HTML digest via Resend."""
    api_key = os.getenv("RESEND_API_KEY", "").strip()
    from_email = os.getenv("RESEND_FROM_EMAIL", "TenderPulse AI <onboarding@resend.dev>").strip()
    if not api_key or "your_resend" in api_key:
        logger.warning("RESEND_API_KEY not configured; skipping email to %s.", to_email)
        return False

    resend.api_key = api_key
    subject = f"[TenderPulse AI] {len(matches)} Matched RFP/Grant Briefs for {company_name}"
    html_body = render_digest_html(company_name, matches)
    resend.Emails.send(
        {
            "from": from_email,
            "to": [to_email],
            "subject": subject,
            "html": html_body,
        }
    )
    logger.info("Sent digest email with %d match(es) to %s.", len(matches), to_email)
    return True


def run_pipeline(demo: bool = False, dry_run: bool = False, limit: int | None = None) -> None:
    """Execute the end-to-end TenderPulse AI pipeline."""
    threshold = float(os.getenv("MATCH_THRESHOLD", "0.58"))
    max_per_digest = int(os.getenv("MAX_MATCHES_PER_DIGEST", "5"))

    sb = get_supabase_client()
    if sb is None and not dry_run:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required unless --dry-run is set."
        )

    if sb is not None and not dry_run:
        expire_lapsed_trials(sb)

    tenders = collect_tenders(demo=demo, limit=limit)
    if sb is not None and not dry_run:
        tenders = filter_unseen_tenders(sb, tenders)

    if not tenders:
        logger.info("No new tenders to process. Exiting cleanly.")
        return

    embedder = get_embedder()
    doc_texts = [t.to_embedding_text() for t in tenders]
    doc_vectors = embedder.embed_documents(doc_texts)

    if sb is None:
        # Local dry-run without Supabase: match against a sample B2B profile
        sample_profile = (
            "Cloud cybersecurity, Zero-Trust IAM, SOC2/HIPAA compliance, "
            "enterprise RAG/AI copilots, and government digital transformation."
        )
        query_vec = embedder.embed_query(sample_profile)
        logger.info("Running offline --dry-run semantic match against sample B2B profile...")
        for tender, vec in zip(tenders, doc_vectors):
            sim = cosine_similarity(query_vec, vec)
            logger.info("  [%.3f] %s (%s)", sim, tender.title, tender.region)
        return

    # Upsert new tenders into Supabase
    inserted_tenders: list[dict[str, Any]] = []
    if not dry_run:
        rows = []
        for tender, vec in zip(tenders, doc_vectors):
            row = tender.model_dump()
            row["embedding"] = vec
            rows.append(row)
        resp = sb.table("tenders").upsert(rows, on_conflict="external_id").execute()
        inserted_tenders = resp.data or []
        logger.info("Upserted %d tender(s) into Supabase.", len(inserted_tenders))
    else:
        for tender, vec in zip(tenders, doc_vectors):
            d = tender.model_dump()
            d["id"] = tender.external_id
            d["embedding"] = vec
            inserted_tenders.append(d)

    # Match each tender to eligible subscribers via pgvector RPC
    subscriber_matches: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    subscriber_cache: dict[str, dict[str, Any]] = {}

    for tender_row in inserted_tenders:
        rpc_resp = sb.rpc(
            "match_subscribers_for_tender",
            {
                "query_embedding": tender_row["embedding"],
                "match_threshold": threshold,
                "match_count": 50,
            },
        ).execute()

        for sub in (rpc_resp.data or []):
            if not passes_subscriber_filters(sub, tender_row):
                continue
            sub_id = sub["id"]
            subscriber_cache[sub_id] = sub
            subscriber_matches[sub_id].append((tender_row, float(sub["similarity"])))

    logger.info("Found candidate matches for %d subscriber(s).", len(subscriber_matches))

    # Generate Bid Briefs, send Resend digests, and write match_logs
    for sub_id, pairs in subscriber_matches.items():
        sub = subscriber_cache[sub_id]
        pairs.sort(key=lambda item: item[1], reverse=True)
        top_pairs = pairs[:max_per_digest]

        enriched: list[tuple[dict[str, Any], float, BidBrief]] = []
        for tender_row, sim in top_pairs:
            brief = generate_bid_brief(
                company_name=sub["company_name"],
                capability_profile=sub["capability_profile"],
                tender=tender_row,
                similarity_score=sim,
            )
            enriched.append((tender_row, sim, brief))

        if dry_run:
            logger.info(
                "[DRY RUN] Would email %s (%s) with %d match(es).",
                sub["email"],
                sub["company_name"],
                len(enriched),
            )
            continue

        sent = send_digest_email(sub["email"], sub["company_name"], enriched)
        for tender_row, sim, brief in enriched:
            sb.table("match_logs").upsert(
                {
                    "subscriber_id": sub_id,
                    "tender_id": tender_row["id"],
                    "similarity_score": sim,
                    "bid_brief": brief.model_dump(),
                },
                on_conflict="subscriber_id,tender_id",
            ).execute()

        if sent:
            sb.table("subscribers").update(
                {"last_digest_sent_at": datetime.now(timezone.utc).isoformat()}
            ).eq("id", sub_id).execute()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TenderPulse AI Pipeline Runner")
    parser.add_argument("--demo", action="store_true", help="Ingest built-in demo tenders")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run matching without writing to Supabase or sending emails",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tenders")
    args = parser.parse_args()

    run_pipeline(demo=args.demo, dry_run=args.dry_run, limit=args.limit)
