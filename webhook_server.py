"""
Lightweight FastAPI webhook listener for Razorpay & Stripe subscription events.

Exposes `router` (included in `app.py`) and a standalone `app` instance
for dedicated webhook deployments.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Header, HTTPException, Request
from supabase import Client, create_client

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("tenderpulse.webhook")

router = APIRouter()
app = FastAPI(title="TenderPulse AI Billing Webhooks", version="1.0.0")


def _get_supabase() -> Client:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise HTTPException(status_code=500, detail="Supabase credentials not configured.")
    return create_client(url, key)


def _verify_razorpay_signature(body: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def _verify_stripe_signature(body: bytes, sig_header: str, secret: str) -> bool:
    """Verify Stripe `Stripe-Signature: t=...,v1=...` header without extra SDKs."""
    parts: dict[str, str] = {}
    for item in sig_header.split(","):
        if "=" in item:
            k, v = item.strip().split("=", 1)
            parts[k] = v
    timestamp = parts.get("t", "")
    v1_sig = parts.get("v1", "")
    if not timestamp or not v1_sig:
        return False
    signed_payload = f"{timestamp}.".encode("utf-8") + body
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, v1_sig)


def _update_subscriber_billing(
    email: str | None,
    status: str,
    provider: str,
    customer_id: str | None = None,
    subscription_id: str | None = None,
) -> None:
    if not email:
        logger.warning("Webhook event missing customer email; skipping DB update.")
        return
    sb = _get_supabase()
    update_payload: dict[str, Any] = {
        "subscription_status": status,
        "payment_provider": provider,
    }
    if customer_id:
        update_payload["external_customer_id"] = customer_id
    if subscription_id:
        update_payload["external_subscription_id"] = subscription_id

    sb.table("subscribers").update(update_payload).eq("email", email.strip().lower()).execute()
    logger.info("Updated %s -> status=%s (%s)", email, status, provider)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "tenderpulse-webhooks"}


@router.post("/webhooks/razorpay")
async def razorpay_webhook(
    request: Request,
    x_razorpay_signature: str = Header(default=""),
) -> dict[str, str]:
    secret = os.getenv("RAZORPAY_WEBHOOK_SECRET", "").strip()
    raw_body = await request.body()
    if secret and not _verify_razorpay_signature(raw_body, x_razorpay_signature, secret):
        raise HTTPException(status_code=400, detail="Invalid Razorpay signature")

    payload = json.loads(raw_body.decode("utf-8"))
    event = payload.get("event", "")
    sub_entity = payload.get("payload", {}).get("subscription", {}).get("entity", {})
    pay_entity = payload.get("payload", {}).get("payment", {}).get("entity", {})

    notes = sub_entity.get("notes") or pay_entity.get("notes") or {}
    email = notes.get("email") or pay_entity.get("email")
    sub_id = sub_entity.get("id")
    cust_id = sub_entity.get("customer_id") or pay_entity.get("customer_id")

    if event in ("subscription.activated", "subscription.charged", "payment.captured"):
        _update_subscriber_billing(email, "active", "razorpay", cust_id, sub_id)
    elif event in ("subscription.halted", "payment.failed"):
        _update_subscriber_billing(email, "past_due", "razorpay", cust_id, sub_id)
    elif event in ("subscription.cancelled", "subscription.completed"):
        _update_subscriber_billing(email, "canceled", "razorpay", cust_id, sub_id)

    return {"status": "processed", "event": event}


@router.post("/webhooks/stripe")
async def stripe_webhook(
    request: Request,
    stripe_signature: str = Header(default=""),
) -> dict[str, str]:
    secret = os.getenv("STRIPE_WEBHOOK_SECRET", "").strip()
    raw_body = await request.body()
    if secret and not _verify_stripe_signature(raw_body, stripe_signature, secret):
        raise HTTPException(status_code=400, detail="Invalid Stripe signature")

    payload = json.loads(raw_body.decode("utf-8"))
    event_type = payload.get("type", "")
    obj = payload.get("data", {}).get("object", {})

    email = (
        obj.get("customer_email")
        or (obj.get("customer_details") or {}).get("email")
        or (obj.get("metadata") or {}).get("email")
    )
    cust_id = obj.get("customer")
    sub_id = obj.get("subscription") or (obj.get("id") if "sub_" in str(obj.get("id", "")) else None)

    if event_type in ("checkout.session.completed", "invoice.payment_succeeded"):
        _update_subscriber_billing(email, "active", "stripe", cust_id, sub_id)
    elif event_type == "invoice.payment_failed":
        _update_subscriber_billing(email, "past_due", "stripe", cust_id, sub_id)
    elif event_type == "customer.subscription.deleted":
        _update_subscriber_billing(email, "canceled", "stripe", cust_id, sub_id)

    return {"status": "processed", "event": event_type}


app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("WEBHOOK_PORT", "8000"))
    uvicorn.run("webhook_server:app", host="0.0.0.0", port=port, reload=False)
