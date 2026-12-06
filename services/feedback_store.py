"""
File: services/feedback_store.py
POST /v1/feedback  -> {prompt_id, prompt_text, response_text, rating: good/bad, retry: bool}
GET  /v1/feedback  -> counts (admin check ke liye)
Thread-safe, file-based, no DB, no paisa.
"""
import json
import os
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_FILE = Path("/data/feedback.jsonl") if os.path.exists("/data") else Path("./data/feedback.jsonl")
_FILE.parent.mkdir(parents=True, exist_ok=True)


def save_feedback(prompt_id: str, prompt_text: str, response_text: str, rating: str, retry: bool = False) -> dict:
    if rating not in ("good", "bad"):
        return {"ok": False, "error": "rating must be good/bad"}
    if not prompt_id or len(prompt_text or "") > 5000 or len(response_text or "") > 20000:
        return {"ok": False, "error": "invalid payload"}
    rec = {
        "ts": int(time.time()),
        "prompt_id": prompt_id[:80],
        "prompt_text": (prompt_text or "")[:2000],
        "response_text": (response_text or "")[:5000],
        "rating": rating,
        "retry": bool(retry),
    }
    with _lock:
        _FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"ok": True}


def get_counts() -> dict:
    good = bad = retry_n = 0
    if not _FILE.exists():
        return {"good": 0, "bad": 0, "retry": 0}
    with open(_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("rating") == "good":
                good += 1
            elif r.get("rating") == "bad":
                bad += 1
            if r.get("retry"):
                retry_n += 1
    return {"good": good, "bad": bad, "retry": retry_n}
