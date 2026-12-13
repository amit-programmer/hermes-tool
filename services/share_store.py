"""
File: services/share_store.py
Share / Export store for `/v1/share` -> `/share/<share_id>` public read-only Somi Notes links.
Uses /data/share on Linux HF Space when /data exists, else ./data/share locally.
"""
import json
import os
import re
import sys
import threading
import time
import uuid
from typing import Optional

from services.neon_db import get_note as neon_get_note, save_note as neon_save_note

_lock = threading.Lock()
if sys.platform != "win32" and os.path.exists("/data"):
    SHARE_DIR = "/data/share"
else:
    SHARE_DIR = os.path.abspath("./data/share")


def create_share(prompt: str, response: str, session_id: str = "default") -> str:
    """Persist prompt + response to a shareable JSON note file (and Neon when configured) and return share_id."""
    os.makedirs(SHARE_DIR, exist_ok=True)
    sid = uuid.uuid4().hex[:10]
    data = {
        "id": sid,
        "prompt": (prompt or "")[:5000],
        "response": (response or "")[:50000],
        "created_at": time.strftime("%d %b %Y, %I:%M %p"),
    }
    path = os.path.join(SHARE_DIR, f"{sid}.json")
    with _lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    neon_save_note(sid, (prompt or "Somi Shared Note")[:120], data["prompt"], data["response"], session_id)
    return sid


def get_share(sid: str) -> Optional[dict]:
    """Load shared note by ID from disk or Neon fallback."""
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", sid or "")
    if not clean_id:
        return None
    path = os.path.join(SHARE_DIR, f"{clean_id}.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    row = neon_get_note(clean_id)
    if row:
        return {
            "id": row.get("id", clean_id),
            "prompt": row.get("prompt_text", ""),
            "response": row.get("response_text", ""),
            "created_at": str(row.get("created_at") or ""),
        }
    return None
