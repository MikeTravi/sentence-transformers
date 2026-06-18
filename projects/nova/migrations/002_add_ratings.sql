-- Stores user ratings to support offline retraining of collaborative models.
-- ON CONFLICT clause in the application layer handles upserts.
CREATE TABLE IF NOT EXISTS ratings (
    id          SERIAL PRIMARY KEY,
    "user"      TEXT        NOT NULL,
    whisky      TEXT        NOT NULL,
    rating      SMALLINT    NOT NULL CHECK (rating BETWEEN 1 AND 5),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE ("user", whisky)
);

CREATE INDEX IF NOT EXISTS ratings_user_idx   ON ratings ("user");
CREATE INDEX IF NOT EXISTS ratings_whisky_idx ON ratings (whisky);
