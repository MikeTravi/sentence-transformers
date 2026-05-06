-- Enable pgvector extension (requires Postgres 11+ and pgvector installed)
CREATE EXTENSION IF NOT EXISTS vector;

-- Add the 6-dimensional flavor vector column
ALTER TABLE whiskies
    ADD COLUMN IF NOT EXISTS flavor_vec vector(6);

-- Populate from existing score columns
UPDATE whiskies
SET flavor_vec = ARRAY[sweet, sour, salt, bitter, umami, oleo]::vector
WHERE flavor_vec IS NULL;

-- HNSW index for sub-linear cosine similarity search
-- m=16, ef_construction=64 are good defaults for ~100–10k rows
CREATE INDEX IF NOT EXISTS whiskies_flavor_hnsw_idx
    ON whiskies USING hnsw (flavor_vec vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
