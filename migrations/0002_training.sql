-- LoraServe platform schema (M5): dataset metadata, training job queue columns
-- and evaluation provenance.

ALTER TABLE datasets ADD COLUMN IF NOT EXISTS sha256 text NOT NULL DEFAULT '';
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS size_bytes bigint NOT NULL DEFAULT 0
    CHECK (size_bytes >= 0);

ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS base_model text NOT NULL DEFAULT '';
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS adapter_name text NOT NULL DEFAULT '';
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS hyperparams jsonb NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 0
    CHECK (attempts >= 0);
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS progress double precision NOT NULL DEFAULT 0
    CHECK (progress >= 0 AND progress <= 1);
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS cancel_requested boolean NOT NULL DEFAULT false;
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS heartbeat_at timestamptz;
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS result_adapter_id uuid
    REFERENCES adapters(id) ON DELETE SET NULL;
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS client_token text;
ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();

-- Submission idempotency: at most one job per (tenant, client_token).
CREATE UNIQUE INDEX IF NOT EXISTS training_jobs_tenant_client_token
    ON training_jobs (tenant_id, client_token) WHERE client_token IS NOT NULL;
-- Queue scan + stale lease recovery.
CREATE INDEX IF NOT EXISTS training_jobs_queue_idx
    ON training_jobs (status, heartbeat_at);
