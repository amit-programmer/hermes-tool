"""
File: services/notes_store.py
Shareable & Exportable Notes store for "Send and Export" response links (/notes/<note_id>).
Persists cleanly to /data/shared_notes.json (or ./data/shared_notes.json) + Neon Postgres when enabled.
"""
import html
import json
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from services.neon_db import get_note as neon_get_note, save_note as neon_save_note

_lock = threading.Lock()
if sys.platform != "win32" and os.path.exists("/data"):
    _NOTES_FILE = Path("/data/shared_notes.json")
else:
    _NOTES_FILE = Path("./data/shared_notes.json")


def _load_all() -> dict:
    if not _NOTES_FILE.exists():
        return {}
    try:
        data = json.loads(_NOTES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_all(data: dict) -> None:
    _NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    _NOTES_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _derive_title(prompt_text: str, response_text: str) -> str:
    p = re.sub(r"\s+", " ", (prompt_text or "").strip())
    if p:
        return p[:80] + ("..." if len(p) > 80 else "")
    first = re.sub(r"\s+", " ", (response_text or "").strip().splitlines()[0] if response_text else "")
    return (first[:80] or "Somi Shared Note")


def create_shared_note(
    prompt_text: str,
    response_text: str,
    title: str = "",
    session_id: str = "",
) -> dict:
    """Create a persistent shareable note and return its ID and relative URL."""
    resp = (response_text or "").strip()
    if not resp:
        return {"ok": False, "error": "Empty response cannot be exported"}

    note_id = f"note_{uuid.uuid4().hex[:10]}"
    clean_title = (title or "").strip()[:140] or _derive_title(prompt_text, resp)
    created_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    record = {
        "id": note_id,
        "title": clean_title,
        "prompt_text": (prompt_text or "")[:5000],
        "response_text": resp[:50000],
        "session_id": (session_id or "default")[:120],
        "created_at": created_iso,
        "ts": int(time.time()),
    }

    with _lock:
        data = _load_all()
        if len(data) > 500:
            oldest = sorted(data.items(), key=lambda kv: kv[1].get("ts", 0))[:50]
            for k, _ in oldest:
                data.pop(k, None)
        data[note_id] = record
        _save_all(data)

    neon_save_note(note_id, clean_title, record["prompt_text"], record["response_text"], record["session_id"])
    return {
        "ok": True,
        "note_id": note_id,
        "title": clean_title,
        "url": f"/notes/{note_id}",
        "created_at": created_iso,
    }


def get_shared_note(note_id: str) -> Optional[dict]:
    """Fetch a shared note from local store or Neon Postgres fallback."""
    nid = re.sub(r"[^a-zA-Z0-9_-]", "", note_id or "")
    if not nid:
        return None
    with _lock:
        data = _load_all()
        if nid in data:
            return data[nid]
    return neon_get_note(nid)


def render_note_html(note: dict) -> str:
    """Render a shared note as clean, printable, exportable study/work notes HTML."""
    title_esc = html.escape(note.get("title") or "Somi Note")
    prompt_esc = html.escape(note.get("prompt_text") or "")
    created_esc = html.escape(str(note.get("created_at") or ""))
    resp_json = json.dumps(note.get("response_text") or "")
    title_json = json.dumps(note.get("title") or "somi-note")
    resp_esc = html.escape(note.get("response_text") or "")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title_esc} — Somi Notes</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {{ --bg:#F8F7F4; --paper:#FFFFFF; --ink:#161614; --muted:#666560; --line:#E5E2D9; --accent:#0F7A4D; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); line-height:1.65; }}
    .topbar {{ background:var(--paper); border-bottom:1px solid var(--line); padding:12px 20px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
    .brand {{ font-weight:700; font-size:15px; }}
    .brand span {{ color:var(--accent); }}
    .tools {{ display:flex; gap:8px; flex-wrap:wrap; }}
    .btn {{ border:1px solid var(--line); background:var(--paper); color:var(--ink); border-radius:7px; padding:6px 12px; font-size:13px; cursor:pointer; text-decoration:none; font-weight:500; }}
    .btn:hover {{ border-color:#B7B3A8; }}
    .btn.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    .sheet {{ max-width:820px; margin:28px auto; background:var(--paper); border:1px solid var(--line); border-radius:12px; padding:32px 36px; box-shadow:0 4px 18px rgba(0,0,0,0.04); }}
    .meta {{ font-size:12px; color:var(--muted); margin-bottom:8px; }}
    h1 {{ margin:0 0 18px; font-size:24px; line-height:1.3; border-bottom:1px solid var(--line); padding-bottom:14px; }}
    .prompt-box {{ background:#F4F3EE; border-left:3px solid var(--accent); padding:10px 14px; border-radius:6px; margin-bottom:20px; font-size:13.5px; color:#3B3A35; white-space:pre-wrap; }}
    .note-body {{ font-size:15px; }}
    .note-body pre {{ background:#17181A; color:#F2F4F8; padding:14px; border-radius:8px; overflow-x:auto; font-size:13px; }}
    .note-body code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
    @media print {{ .topbar {{ display:none; }} body {{ background:#fff; }} .sheet {{ border:none; box-shadow:none; margin:0; padding:0; }} }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">Somi<span>.</span> Shared Note</div>
    <div class="tools">
      <button class="btn" onclick="copyNote()">Copy Note</button>
      <button class="btn" onclick="downloadMd()">Download .md</button>
      <button class="btn primary" onclick="window.print()">Print / Save PDF</button>
      <a class="btn" href="/chat-v2">Open Chat</a>
    </div>
  </header>
  <main class="sheet">
    <div class="meta">Exported Note &bull; {created_esc}</div>
    <h1>{title_esc}</h1>
    {f'<div class="prompt-box"><strong>Prompt:</strong> {prompt_esc}</div>' if prompt_esc else ''}
    <article id="noteBody" class="note-body"><pre style="white-space:pre-wrap">{resp_esc}</pre></article>
  </main>
  <script>
    const rawMd = {resp_json};
    const noteTitle = {title_json};
    const bodyEl = document.getElementById("noteBody");
    if (window.marked && typeof window.marked.parse === "function") {{
      bodyEl.innerHTML = window.marked.parse(rawMd);
    }}
    async function copyNote() {{
      try {{ await navigator.clipboard.writeText(rawMd); alert("Note copied!"); }} catch {{}}
    }}
    function downloadMd() {{
      const slug = (noteTitle || "somi-note").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40) || "somi-note";
      const blob = new Blob(["# " + noteTitle + "\\n\\n" + rawMd], {{ type: "text/markdown;charset=utf-8" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = slug + ".md";
      a.click();
    }}
  </script>
</body>
</html>"""
