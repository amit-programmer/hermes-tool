"""
File: services/feedback_store.py
POST /v1/feedback  -> {prompt_id, prompt_text, response_text, rating: good/bad, retry: bool}
GET  /v1/feedback  -> counts (admin check ke liye)
Thread-safe, file-based, no DB, no paisa.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

_lock = threading.Lock()
if sys.platform != "win32" and os.path.exists("/data"):
    _FILE = Path("/data/feedback.jsonl")
else:
    _FILE = Path("./data/feedback.jsonl")
_SESSION_GUIDANCE: Dict[str, List[str]] = {}


def _detect_good_style_hint(response_text: str) -> str:
    txt = response_text or ""
    hints = []
    if "```" in txt or "File:" in txt:
        hints.append("User liked clean File: header + single code block format")
    elif "\n1." in txt or "\n-" in txt:
        hints.append("User liked crisp bullet/numbered points")
    if len(txt) < 700:
        hints.append("keep concise direct tone")
    if not hints:
        hints.append("Maintain the same clear, helpful style as the liked response")
    return ", ".join(hints)


def record_session_guidance(
    session_id: str,
    rating: str,
    reason: str = "",
    response_text: str = "",
) -> None:
    """Remember user's good style preference or bad correction rule per session."""
    sid = (session_id or "").strip()
    if not sid:
        return
    clean_reason = " ".join((reason or "").split())[:240]
    with _lock:
        rules = _SESSION_GUIDANCE.setdefault(sid, [])
        if rating == "good":
            entry = f"KEEP STYLE: {_detect_good_style_hint(response_text)}"
        elif rating == "bad" and clean_reason:
            entry = f"FIX RULE (avoid repeating): {clean_reason}"
        else:
            return
        if entry not in rules:
            rules.append(entry)
        if len(rules) > 4:
            _SESSION_GUIDANCE[sid] = rules[-4:]


def get_session_guidance(session_id: str = "") -> str:
    """Return active per-session style preferences & bad-response corrections."""
    sid = (session_id or "").strip()
    if not sid:
        return ""
    with _lock:
        rules = list(_SESSION_GUIDANCE.get(sid, []))
    return "\n".join(rules)


def save_feedback(
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    rating: str,
    retry: bool = False,
    reason: str = "",
    session_id: str = "",
) -> dict:
    if rating not in ("good", "bad"):
        return {"ok": False, "error": "rating must be good/bad"}
    if not prompt_id or len(prompt_text or "") > 5000 or len(response_text or "") > 20000:
        return {"ok": False, "error": "invalid payload"}
    clean_reason = (reason or "").strip()[:500]
    rec = {
        "ts": int(time.time()),
        "session_id": (session_id or "default")[:120],
        "prompt_id": prompt_id[:80],
        "prompt_text": (prompt_text or "")[:2000],
        "response_text": (response_text or "")[:5000],
        "rating": rating,
        "reason": clean_reason,
        "retry": bool(retry),
    }
    with _lock:
        _FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    record_session_guidance(session_id, rating, reason=clean_reason, response_text=response_text)
    return {"ok": True, "reason": clean_reason}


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
