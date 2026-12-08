-- sql/schema.sql - Neon Postgres schema (also created automatically by services/neon_db.init_db)
CREATE TABLE IF NOT EXISTS chats (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    route TEXT DEFAULT 'nontech',
    prompt TEXT,
    response TEXT,
    model TEXT,
    web_source TEXT,
    tokens INT DEFAULT 0,
    time_ms INT DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS feedback (
    id SERIAL PRIMARY KEY,
    session_id TEXT,
    message_id INT REFERENCES chats(id),
    rating TEXT CHECK (rating IN ('good','bad')),
    prompt_text TEXT,
    response_text TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    last_seen TIMESTAMPTZ DEFAULT NOW(),
    total_msgs INT DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chats_session ON chats(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_chats_created ON chats(created_at DESC);
