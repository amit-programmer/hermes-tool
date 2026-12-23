"""
File: services/neon_db.py
Neon Database - Serverless Postgres, Free tier
Kaam: Prompt + Response + Feedback + Session sab save hoga, restart par bhi rahega.
DATABASE_URL na ho to safe RAM fallback chalta rahega.
"""
import os

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except Exception:
    psycopg2 = None
    RealDictCursor = None


def _get_database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def get_conn():
    db_url = _get_database_url()
    if not db_url or not psycopg2:
        return None
    url = db_url
    if "sslmode" not in url:
        url += ("&" if "?" in url else "?") + "sslmode=require"
    return psycopg2.connect(url, cursor_factory=RealDictCursor, connect_timeout=5)


def init_db() -> bool:
    """Create Neon tables if absent; safely returns False when DATABASE_URL is unset."""
    conn = get_conn()
    if not conn:
        print("[Neon] DATABASE_URL nahi hai, DB band hai, RAM mode chalega")
        return False
    cur = conn.cursor()
    cur.execute(
        """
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
        reason TEXT DEFAULT '',
        created_at TIMESTAMPTZ DEFAULT NOW()
    );
    ALTER TABLE feedback ADD COLUMN IF NOT EXISTS reason TEXT DEFAULT '';
    CREATE TABLE IF NOT EXISTS shared_notes (
        id TEXT PRIMARY KEY,
        session_id TEXT,
        title TEXT,
        prompt_text TEXT,
        response_text TEXT,
        created_at TIMESTAMPTZ DEFAULT NOW()
    );
    CREATE TABLE IF NOT EXISTS docs (
        session_id TEXT NOT NULL,
        file_hash TEXT NOT NULL,
        filename TEXT NOT NULL,
        extracted_text TEXT NOT NULL,
        doc_type TEXT DEFAULT 'doc',
        schema_version TEXT DEFAULT 'v6',
        identity_json TEXT DEFAULT '',
        created_at TIMESTAMPTZ DEFAULT NOW(),
        PRIMARY KEY (session_id, file_hash)
    );
    ALTER TABLE docs ADD COLUMN IF NOT EXISTS schema_version TEXT DEFAULT 'v5';
    ALTER TABLE docs ADD COLUMN IF NOT EXISTS identity_json TEXT DEFAULT '';
    CREATE TABLE IF NOT EXISTS image_identities (
        file_hash TEXT PRIMARY KEY,
        identity_json TEXT NOT NULL,
        updated_at TIMESTAMPTZ DEFAULT NOW()
    );
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        last_seen TIMESTAMPTZ DEFAULT NOW(),
        total_msgs INT DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_chats_session ON chats(session_id, created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_chats_created ON chats(created_at DESC);
    """
    )
    conn.commit()
    cur.close()
    conn.close()
    print("[Neon] Tables ready")
    return True


def save_chat(
    session_id: str,
    route: str,
    prompt: str,
    response: str,
    model: str = "",
    web_source: str = "",
    tokens: int = 0,
    time_ms: int = 0,
):
    """Persist prompt + response and touch session row in Neon."""
    conn = get_conn()
    if not conn:
        return None
    sid = (session_id or "default")[:120]
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO chats (session_id, role, route, prompt, response, model, web_source, tokens, time_ms) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (
                sid,
                "user+assistant",
                route,
                (prompt or "")[:5000],
                (response or "")[:20000],
                model,
                web_source,
                int(tokens or 0),
                int(time_ms or 0),
            ),
        )
        row = cur.fetchone()
        cur.execute(
            "INSERT INTO sessions (session_id, last_seen, total_msgs) VALUES (%s, NOW(), 1) "
            "ON CONFLICT (session_id) DO UPDATE SET last_seen=NOW(), total_msgs=sessions.total_msgs+1",
            (sid,),
        )
        conn.commit()
        mid = row["id"] if row else None
        cur.close()
        conn.close()
        return mid
    except Exception as e:
        print(f"[Neon] save fail: {e}")
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return None


def save_feedback(
    session_id: str,
    message_id,
    rating: str,
    prompt_text: str,
    response_text: str,
    reason: str = "",
) -> bool:
    """Persist good/bad rating and optional user correction reason in Neon feedback table."""
    if rating not in ("good", "bad"):
        return False
    conn = get_conn()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        mid = int(message_id) if isinstance(message_id, int) or (isinstance(message_id, str) and message_id.isdigit()) else None
        cur.execute(
            "INSERT INTO feedback (session_id, message_id, rating, prompt_text, response_text, reason) VALUES (%s,%s,%s,%s,%s,%s)",
            (
                (session_id or "default")[:120],
                mid,
                rating,
                (prompt_text or "")[:2000],
                (response_text or "")[:5000],
                (reason or "")[:500],
            ),
        )
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"[Neon] feedback fail: {e}")
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return False


def save_note(note_id: str, title: str, prompt_text: str, response_text: str, session_id: str = "default") -> bool:
    """Persist shared/exported note in Neon shared_notes table when configured."""
    conn = get_conn()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO shared_notes (id, session_id, title, prompt_text, response_text) VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT (id) DO NOTHING",
            (note_id[:64], (session_id or "default")[:120], (title or "")[:200], (prompt_text or "")[:5000], (response_text or "")[:50000]),
        )
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"[Neon] note save fail: {e}")
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return False


def get_note(note_id: str):
    """Fetch a shared note by ID from Neon shared_notes."""
    conn = get_conn()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, session_id, title, prompt_text, response_text, created_at FROM shared_notes WHERE id=%s", (note_id[:64],))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if not row:
            return None
        return dict(row)
    except Exception:
        return None


def save_doc(
    session_id: str,
    file_hash: str,
    filename: str,
    extracted_text: str,
    doc_type: str = "doc",
) -> bool:
    """P2: Persist uploaded PDF/image extracted text in Neon `docs` table across session expiry."""
    conn = get_conn()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO docs (session_id, file_hash, filename, extracted_text, doc_type) VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT (session_id, file_hash) DO UPDATE SET filename=EXCLUDED.filename, extracted_text=EXCLUDED.extracted_text, doc_type=EXCLUDED.doc_type, created_at=NOW()",
            (
                (session_id or "default")[:120],
                (file_hash or "")[:64],
                (filename or "file")[:255],
                (extracted_text or "")[:120000],
                (doc_type or "doc")[:20],
            ),
        )
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"[Neon] save_doc fail: {e}")
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return False


_RAM_IDENTITIES = {}


def save_image_identity(file_hash: str, identity_data: dict) -> bool:
    """Persist verified character identity keyed by image_hash (with safe RAM fallback)."""
    import json as _json
    fh = (file_hash or "").strip()[:64]
    if not fh or not isinstance(identity_data, dict):
        return False
    _RAM_IDENTITIES[fh] = dict(identity_data)
    conn = get_conn()
    if not conn:
        return True
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO image_identities (file_hash, identity_json, updated_at) VALUES (%s,%s,NOW()) "
            "ON CONFLICT (file_hash) DO UPDATE SET identity_json=EXCLUDED.identity_json, updated_at=NOW()",
            (fh, _json.dumps(identity_data, ensure_ascii=False)),
        )
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception:
        try:
            conn.rollback()
            conn.close()
        except Exception:
            pass
        return True


def get_image_identity(file_hash: str):
    """Fetch cached character identity by image_hash from Neon or RAM fallback."""
    import json as _json
    fh = (file_hash or "").strip()[:64]
    if not fh:
        return None
    if fh in _RAM_IDENTITIES:
        return dict(_RAM_IDENTITIES[fh])
    conn = get_conn()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute("SELECT identity_json FROM image_identities WHERE file_hash=%s LIMIT 1", (fh,))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row and row.get("identity_json"):
            parsed = _json.loads(row["identity_json"])
            if isinstance(parsed, dict):
                _RAM_IDENTITIES[fh] = parsed
                return parsed
    except Exception:
        pass
    return None


def get_docs_for_session(session_id: str, limit: int = 3) -> list:
    """P2: Restore persisted session docs from Neon when STM expires."""
    conn = get_conn()
    if not conn:
        return []
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT filename, extracted_text, doc_type, file_hash FROM docs WHERE session_id=%s ORDER BY created_at ASC LIMIT %s",
            ((session_id or "default")[:120], max(1, int(limit))),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def get_doc_by_hash(file_hash: str):
    """Rule 5: Look up previously ingested doc/media JSON by content hash across sessions."""
    fhash = (file_hash or "").strip()[:64]
    if not fhash:
        return None
    conn = get_conn()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT filename, extracted_text, doc_type, file_hash FROM docs WHERE file_hash=%s ORDER BY created_at DESC LIMIT 1",
            (fhash,),
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        return dict(row) if row else None
    except Exception:
        return None


def get_history(session_id: str, limit: int = 4) -> list:
    """Load bounded recent history for a session from Neon (2 coding/browser, 4 nontech)."""
    conn = get_conn()
    if not conn:
        return []
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT prompt, response FROM chats WHERE session_id=%s ORDER BY created_at DESC LIMIT %s",
            ((session_id or "default")[:120], max(1, int(limit))),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return list(reversed(rows))
    except Exception:
        return []


def prune_old_sessions(max_age_hours: int = 1) -> int:
    """Delete stale sessions older than max_age_hours from Neon (Issue #15)."""
    conn = get_conn()
    if not conn:
        return 0
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM sessions WHERE last_seen < NOW() - (%s || ' hours')::interval",
            (str(max(1, int(max_age_hours))),),
        )
        deleted = cur.rowcount or 0
        conn.commit()
        cur.close()
        conn.close()
        return deleted
    except Exception:
        return 0


def get_stats() -> dict:
    """Return aggregate Neon chat/route/feedback counts."""
    conn = get_conn()
    if not conn:
        return {"db": "off"}
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) as total FROM chats")
        total = cur.fetchone()["total"]
        cur.execute("SELECT route, COUNT(*) as c FROM chats GROUP BY route")
        by_route = cur.fetchall()
        cur.execute("SELECT rating, COUNT(*) as c FROM feedback GROUP BY rating")
        by_feedback = cur.fetchall()
        cur.close()
        conn.close()
        return {
            "db": "on",
            "total_chats": total,
            "by_route": by_route,
            "by_feedback": by_feedback,
        }
    except Exception as e:
        return {"db": "error", "error": str(e)}


def search_old_chats(keyword: str, limit: int = 5) -> list:
    """Search past prompts/responses in Neon."""
    conn = get_conn()
    if not conn:
        return []
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT session_id, prompt, response, created_at FROM chats "
            "WHERE prompt ILIKE %s OR response ILIKE %s ORDER BY created_at DESC LIMIT %s",
            (f"%{keyword}%", f"%{keyword}%", max(1, int(limit))),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows
    except Exception:
        return []
