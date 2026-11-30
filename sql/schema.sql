-- ==============================================================================
-- TenderPulse AI — Supabase PostgreSQL + pgvector Schema (768-dim)
-- Run this in the Supabase SQL Editor once before starting the app/pipeline.
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ------------------------------------------------------------------------------
-- 1. Subscribers (B2B organizations with 768-dim capability embeddings)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.subscribers (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email text UNIQUE NOT NULL,
    company_name text NOT NULL,
    capability_profile text NOT NULL,
    preferred_regions text[] NOT NULL DEFAULT '{}',
    preferred_categories text[] NOT NULL DEFAULT '{}',
    min_budget_usd numeric NOT NULL DEFAULT 0,
    embedding vector(768) NOT NULL,
    subscription_status text NOT NULL DEFAULT 'trialing'
        CHECK (subscription_status IN ('trialing', 'active', 'past_due', 'canceled', 'expired')),
    trial_ends_at timestamptz NOT NULL DEFAULT (now() + interval '7 days'),
    payment_provider text CHECK (payment_provider IN ('razorpay', 'stripe')),
    external_customer_id text,
    external_subscription_id text,
    last_digest_sent_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------------------------
-- 2. Tenders / RFPs / Grants (768-dim document embeddings)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.tenders (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    external_id text UNIQUE NOT NULL,
    source text NOT NULL,
    title text NOT NULL,
    agency text NOT NULL,
    category text NOT NULL,
    region text NOT NULL,
    budget_usd numeric,
    deadline timestamptz,
    url text NOT NULL,
    description text NOT NULL,
    raw_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768) NOT NULL,
    published_at timestamptz NOT NULL DEFAULT now(),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------------------------
-- 3. Match Logs (Deduplication + audit trail of sent bid briefs)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.match_logs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    subscriber_id uuid NOT NULL REFERENCES public.subscribers(id) ON DELETE CASCADE,
    tender_id uuid NOT NULL REFERENCES public.tenders(id) ON DELETE CASCADE,
    similarity_score float8 NOT NULL,
    bid_brief jsonb,
    emailed_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (subscriber_id, tender_id)
);

-- ------------------------------------------------------------------------------
-- 4. Indexes (HNSW cosine similarity + operational filters)
-- ------------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_subscribers_embedding_hnsw
    ON public.subscribers USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_tenders_embedding_hnsw
    ON public.tenders USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_subscribers_status
    ON public.subscribers (subscription_status, trial_ends_at);

CREATE INDEX IF NOT EXISTS idx_tenders_published_at
    ON public.tenders (published_at DESC);

CREATE INDEX IF NOT EXISTS idx_match_logs_subscriber
    ON public.match_logs (subscriber_id, emailed_at DESC);

-- ------------------------------------------------------------------------------
-- 5. Updated-at trigger for subscribers
-- ------------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_subscribers_updated_at ON public.subscribers;
CREATE TRIGGER trg_subscribers_updated_at
    BEFORE UPDATE ON public.subscribers
    FOR EACH ROW
    EXECUTE FUNCTION public.set_updated_at();

-- ------------------------------------------------------------------------------
-- 6. RPC: Match active/trialing subscribers for a newly ingested tender
-- ------------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.match_subscribers_for_tender(
    query_embedding vector(768),
    match_threshold float8 DEFAULT 0.58,
    match_count int DEFAULT 50
)
RETURNS TABLE (
    id uuid,
    email text,
    company_name text,
    capability_profile text,
    preferred_regions text[],
    preferred_categories text[],
    min_budget_usd numeric,
    subscription_status text,
    trial_ends_at timestamptz,
    similarity float8
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        s.id,
        s.email,
        s.company_name,
        s.capability_profile,
        s.preferred_regions,
        s.preferred_categories,
        s.min_budget_usd,
        s.subscription_status,
        s.trial_ends_at,
        1 - (s.embedding <=> query_embedding) AS similarity
    FROM public.subscribers s
    WHERE (
        s.subscription_status = 'active'
        OR (s.subscription_status = 'trialing' AND s.trial_ends_at > now())
    )
    AND 1 - (s.embedding <=> query_embedding) >= match_threshold
    ORDER BY s.embedding <=> query_embedding ASC
    LIMIT match_count;
$$;

-- ------------------------------------------------------------------------------
-- 7. RPC: Match relevant tenders for a subscriber's capability profile
--    (Used by Streamlit live test-matcher against stored Supabase tenders)
-- ------------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.match_tenders_for_profile(
    query_embedding vector(768),
    match_threshold float8 DEFAULT 0.45,
    match_count int DEFAULT 10
)
RETURNS TABLE (
    id uuid,
    external_id text,
    source text,
    title text,
    agency text,
    category text,
    region text,
    budget_usd numeric,
    deadline timestamptz,
    url text,
    description text,
    similarity float8
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        t.id,
        t.external_id,
        t.source,
        t.title,
        t.agency,
        t.category,
        t.region,
        t.budget_usd,
        t.deadline,
        t.url,
        t.description,
        1 - (t.embedding <=> query_embedding) AS similarity
    FROM public.tenders t
    WHERE 1 - (t.embedding <=> query_embedding) >= match_threshold
    ORDER BY t.embedding <=> query_embedding ASC
    LIMIT match_count;
$$;
