"""
Structured JSON Bid Brief generator using a lightweight open-weight LLM
(e.g., `Qwen/Qwen3-4B` or `Qwen/Qwen2.5-3B-Instruct`) over any OpenAI-compatible
endpoint (Hugging Face Inference Providers, Groq, or local Ollama).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1")
DEFAULT_LLM_API_KEY = os.getenv("LLM_API_KEY", "")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B")


class BidBrief(BaseModel):
    """Structured go/no-go bid brief returned by the LLM."""

    fit_score: int = Field(..., ge=0, le=100, description="0-100 strategic fit score")
    go_no_go: Literal["GO", "CONDITIONAL_GO", "NO_GO"] = Field(
        ..., description="Bid recommendation"
    )
    executive_summary: str = Field(..., min_length=10)
    recommended_win_theme: str = Field(..., min_length=5)
    alignment_reasons: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    action_checklist: list[str] = Field(default_factory=list)
    estimated_effort_hours: int = Field(default=24, ge=1, le=2000)


SYSTEM_PROMPT = """You are a senior B2B Capture Manager and Bid Strategist.
Analyze the vendor's capability profile against the RFP/Tender/Grant notice and return ONLY a valid JSON object matching this exact schema:
{
  "fit_score": <integer 0-100>,
  "go_no_go": "<GO | CONDITIONAL_GO | NO_GO>",
  "executive_summary": "<2-3 sentence executive assessment>",
  "recommended_win_theme": "<1 concise differentiating win theme>",
  "alignment_reasons": ["<reason 1>", "<reason 2>", "<reason 3>"],
  "risk_flags": ["<risk or compliance gap 1>", "<risk 2>"],
  "action_checklist": ["<concrete next step 1>", "<step 2>", "<step 3>"],
  "estimated_effort_hours": <integer>
}
Do not include markdown code fences, commentary, or extra keys."""


def _strip_thinking_and_fences(raw_text: str) -> str:
    """Remove Qwen3 `<think>...</think>` blocks and markdown JSON fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()
    return cleaned


def _fallback_brief(
    company_name: str,
    tender: dict[str, Any],
    similarity_score: float,
    reason: str,
) -> BidBrief:
    """Deterministic fallback brief when the LLM endpoint is unconfigured or fails."""
    fit = max(35, min(95, int(round(similarity_score * 100))))
    decision: Literal["GO", "CONDITIONAL_GO", "NO_GO"] = (
        "GO" if fit >= 70 else "CONDITIONAL_GO" if fit >= 55 else "NO_GO"
    )
    return BidBrief(
        fit_score=fit,
        go_no_go=decision,
        executive_summary=(
            f"{company_name} shows a {fit}% semantic alignment with "
            f"'{tender.get('title', 'this opportunity')}' issued by "
            f"{tender.get('agency', 'the contracting authority')}. "
            f"(Generated via deterministic fallback: {reason})"
        ),
        recommended_win_theme=(
            "Deliver a compliant, milestone-driven implementation backed by proven domain delivery."
        ),
        alignment_reasons=[
            f"Strong semantic capability overlap ({similarity_score:.2f} cosine similarity).",
            f"Category alignment in {tender.get('category', 'General Procurement')}.",
            f"Regional scope matches {tender.get('region', 'target jurisdiction')}.",
        ],
        risk_flags=[
            "Verify mandatory certifications, insurance, and local registration before submission.",
            "Confirm submission deadline and Q&A cut-off dates on the source portal.",
        ],
        action_checklist=[
            "Download full RFP packet and compliance matrix from source URL.",
            "Confirm technical lead availability and partner/subcontractor needs.",
            "Draft executive summary and pricing schedule 72 hours prior to deadline.",
        ],
        estimated_effort_hours=32,
    )


def generate_bid_brief(
    company_name: str,
    capability_profile: str,
    tender: dict[str, Any],
    similarity_score: float,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 30.0,
) -> BidBrief:
    """
    Generate a structured `BidBrief` for a matched (subscriber, tender) pair.

    Falls back gracefully to a deterministic brief if `LLM_API_KEY` is missing
    (for non-local endpoints) or if the endpoint errors out.
    """
    resolved_base_url = (base_url or os.getenv("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL).strip()
    resolved_api_key = (api_key or os.getenv("LLM_API_KEY") or DEFAULT_LLM_API_KEY).strip()
    resolved_model = (model or os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()

    is_local_ollama = "localhost" in resolved_base_url or "127.0.0.1" in resolved_base_url
    if not resolved_api_key and not is_local_ollama:
        return _fallback_brief(
            company_name, tender, similarity_score, "LLM_API_KEY not configured"
        )

    effective_key = resolved_api_key or "ollama"
    client = OpenAI(base_url=resolved_base_url, api_key=effective_key, timeout=timeout)

    budget_str = (
        f"${tender['budget_usd']:,.0f}" if tender.get("budget_usd") else "Undisclosed"
    )
    user_prompt = (
        f"VENDOR: {company_name}\n"
        f"VENDOR CAPABILITY PROFILE:\n{capability_profile.strip()}\n\n"
        f"TENDER / RFP OPPORTUNITY:\n"
        f"- Title: {tender.get('title', 'N/A')}\n"
        f"- Agency: {tender.get('agency', 'N/A')}\n"
        f"- Category: {tender.get('category', 'N/A')}\n"
        f"- Region: {tender.get('region', 'N/A')}\n"
        f"- Estimated Budget (USD): {budget_str}\n"
        f"- Deadline: {tender.get('deadline', 'N/A')}\n"
        f"- Semantic Similarity Score: {similarity_score:.3f}\n"
        f"- Description:\n{tender.get('description', '')[:3000]}\n"
    )

    try:
        response = client.chat.completions.create(
            model=resolved_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=700,
        )
        content = response.choices[0].message.content or ""
        cleaned_json = _strip_thinking_and_fences(content)
        payload = json.loads(cleaned_json)
        return BidBrief.model_validate(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning("LLM returned malformed JSON (%s); using fallback brief.", exc)
        return _fallback_brief(company_name, tender, similarity_score, "invalid LLM JSON")
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM request failed (%s); using fallback brief.", exc)
        return _fallback_brief(company_name, tender, similarity_score, str(exc))
