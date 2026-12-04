# TenderPulse AI

**Automated B2B Tender, RFP & Grant Auto-Matcher** powered by in-process CPU embeddings (`nomic-ai/nomic-embed-text-v1.5`, 768-dim), Supabase `pgvector`, lightweight open-weight LLM bid briefs (`Qwen/Qwen3-4B`), Resend daily digests, and Razorpay/Stripe subscription billing.

---

## Architecture Overview

1. **In-Process Embedding Engine (`embedder.py`)**: Thread-safe CPU singleton for `nomic-ai/nomic-embed-text-v1.5` (`trust_remote_code=True`, `8,192`-token context, `768`-dim normalized vectors) using `search_document:` for tenders and `search_query:` for company capability profiles.
2. **Bid Drafting Engine (`llm_drafter.py`)**: Calls any OpenAI-compatible endpoint (`Qwen/Qwen3-4B` via Hugging Face Inference Providers, Groq, or local Ollama `qwen3:4b`) to generate validated JSON `BidBrief` objects (with deterministic fallback if unconfigured).
3. **Modular Scraper (`scraper.py`)**: Includes a built-in `--demo` dataset (8 realistic multi-sector RFPs/grants), live Grants.gov v1 API integration, and configurable `EXTRA_RFP_RSS_FEEDS`.
4. **Daily Pipeline (`pipeline.py`)**: Expires lapsed 7-day trials, deduplicates & embeds new tenders, matches active/trialing subscribers via Supabase `pgvector` RPC, drafts AI bid briefs, and sends HTML digest emails via Resend.
5. **High-Speed FastAPI + iOS Liquid Glass Portal (`app.py` + `static/index.html`)**: Instant zero-reload UI tailored for Indian GeM, CPPP & PSU tenders (`₹ Lakhs/Crores`, MSME/DPIIT EMD checks, 7-Day Free Trial, Razorpay UPI/Cards billing).
6. **Payment Webhooks (`webhook_server.py`)**: FastAPI listener verifying Razorpay & Stripe HMAC-SHA256 signatures and updating `public.subscribers` in Supabase.

---

## 1. Local Setup

```bash
cd tenderpulse-ai
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### Run the TenderPulse AI Web App (FastAPI + Liquid Glass UI)
```bash
uvicorn app:app --host 0.0.0.0 --port 8501
```

### Test the Scraper & Pipeline Locally
```bash
# Inspect built-in demo tenders
python scraper.py --demo

# Run offline dry-run matching (loads nomic-embed-text-v1.5 on CPU)
python pipeline.py --demo --dry-run
```

### Run the FastAPI Payment Webhook Server
```bash
uvicorn webhook_server:app --host 0.0.0.0 --port 8000
```

---

## 2. Supabase Database & `pgvector` Setup

1. Create a new Supabase project.
2. Open the **SQL Editor** in your Supabase Dashboard.
3. Paste the entire contents of [`sql/schema.sql`](sql/schema.sql) and click **Run**.
   - Enables `vector` (`pgvector`) and `pgcrypto`.
   - Creates `subscribers`, `tenders`, and `match_logs` with `vector(768)` HNSW cosine indexes.
   - Creates `match_subscribers_for_tender` and `match_tenders_for_profile` RPC functions.
4. Copy your **Project URL**, **service_role key**, and **anon key** into `.env`.

---

## 3. GitHub Actions Daily Cron (`01:30 UTC` / `07:00 AM IST`)

The workflow [`.github/workflows/daily_digest.yml`](.github/workflows/daily_digest.yml) caches `~/.cache/huggingface` via `actions/cache@v4` so the 274 MB `nomic-embed-text-v1.5` weights load instantaneously on repeat runs.

Add these **Repository Secrets** under **Settings → Secrets and variables → Actions**:

| Secret Name | Purpose |
| --- | --- |
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | Service-role key for pipeline upserts & RPCs |
| `LLM_BASE_URL` | OpenAI-compatible base URL (e.g. `https://router.huggingface.co/v1`) |
| `LLM_API_KEY` | API key for Hugging Face / Groq (or `ollama` for local) |
| `LLM_MODEL` | Model ID (e.g. `Qwen/Qwen3-4B` or `Qwen/Qwen2.5-3B-Instruct`) |
| `RESEND_API_KEY` | Resend API key for daily digest emails |
| `RESEND_FROM_EMAIL` | Verified sender address (e.g. `TenderPulse AI <alerts@yourdomain.com>`) |

Optional **Repository Variables**:
- `MATCH_THRESHOLD` (default `0.58`)
- `MAX_MATCHES_PER_DIGEST` (default `5`)
