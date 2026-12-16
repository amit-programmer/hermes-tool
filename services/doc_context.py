"""
File: services/doc_context.py
Unified Document Context layer for ALL routes (Non-tech, Coding, Image, PDF).
- Isolates image attachments from old PDFs (`if image_attached: no PDF context mixed`)
- Passes small PDFs (<= 2000 tokens / <= 8000 chars) in full directly without top-k chunking
- Restores expired session docs cleanly from Neon Postgres `docs` table when enabled
- Computes SHA256 doc_hash + cache category (`chat` | `doc` | `image`)
"""
import hashlib
import os
import re
from typing import List, Optional, Tuple

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

from big_file_handler import extract_chunks, find_relevant_chunks
from services.neon_db import get_docs_for_session as neon_get_docs
from session_memory import session_memory_store

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".ico")
_VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".avi", ".mov")
_SMALL_PDF_CHAR_LIMIT = 8000  # ~2000 tokens -> pass whole doc without chunking
_MEDIA_CACHE_DIR = (
    "/data/media_cache"
    if (os.path.exists("/data") and os.access("/data", os.W_OK))
    else os.path.abspath("./media_cache")
)

_ATTACHED_WRAPPER_RE = re.compile(
    r"\[ATTACHED FILE:\s*(?P<fname>[^\]]+?)\s*\([^\)]*\)\]\s*--- BEGIN FILE CONTENT ---\s*(?P<body>.*?)\s*--- END FILE CONTENT ---\s*(?:User Question:\s*(?P<q>.*))?$",
    re.DOTALL,
)


def is_image_doc(filename: str = "", content: str = "") -> bool:
    """Return True if attachment is an image or image OCR/Universal analysis block."""
    fn = (filename or "").strip().lower()
    if fn.endswith(_IMAGE_EXTS):
        return True
    c = content or ""
    if '"file_type": "image"' in c:
        return True
    return (
        "[IMAGE FACTS]" in c
        or "[IMAGE FACTS JSON]" in c
        or "IMAGE ANALYSIS" in c
        or "Image (" in c[:200]
        or "Image Document:" in c[:200]
    )


def is_video_doc(filename: str = "", content: str = "") -> bool:
    """Return True if attachment is a video/audio media doc or [VIDEO FACTS] block."""
    fn = (filename or "").strip().lower()
    if fn.endswith(_VIDEO_EXTS) or fn.endswith((".mp3", ".wav", ".m4a", ".ogg", ".flac")):
        return True
    c = content or ""
    if '"file_type": "video"' in c or '"file_type": "audio"' in c:
        return True
    return "[VIDEO FACTS]" in c or "[AUDIO FACTS]" in c or "Video File:" in c[:200]


def classify_doc_type(filename: str = "", content: str = "") -> str:
    """Classify document type as 'image', 'video', or 'doc'."""
    if is_image_doc(filename, content):
        return "image"
    if is_video_doc(filename, content):
        return "video"
    return "doc"


def save_session_media_thumb(
    session_id: Optional[str], data_uri: str, doc_hash: str = ""
) -> None:
    """Persist compact 384px JPEG thumbnail keyed by (session_id, doc_hash) and session_id."""
    if not session_id or not data_uri or not data_uri.startswith("data:image/"):
        return
    safe_sid = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)[:80]
    safe_dh = re.sub(r"[^a-zA-Z0-9_.-]", "_", doc_hash or "")[:32]
    names = ([f"{safe_sid}__{safe_dh}.thumb"] if safe_dh else []) + [f"{safe_sid}.thumb"]
    for cache_dir in (_MEDIA_CACHE_DIR, os.path.abspath("./media_cache")):
        try:
            os.makedirs(cache_dir, exist_ok=True)
            for fname in names:
                path = os.path.join(cache_dir, fname)
                with open(path, "w", encoding="ascii") as fh:
                    fh.write(data_uri)
            return
        except Exception:
            continue


def get_session_media_thumb(session_id: Optional[str], doc_hash: str = "") -> str:
    """Load saved 384px preview data URI preferring exact (session_id, doc_hash), or '' if absent."""
    if not session_id:
        return ""
    safe_sid = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)[:80]
    safe_dh = re.sub(r"[^a-zA-Z0-9_.-]", "_", doc_hash or "")[:32]
    names = ([f"{safe_sid}__{safe_dh}.thumb"] if safe_dh else []) + [f"{safe_sid}.thumb"]
    for cache_dir in (_MEDIA_CACHE_DIR, os.path.abspath("./media_cache")):
        for fname in names:
            try:
                path = os.path.join(cache_dir, fname)
                if os.path.exists(path):
                    with open(path, "r", encoding="ascii") as fh:
                        return fh.read().strip()
            except Exception:
                continue
    return ""


def extract_pdf_text(path: str) -> str:
    """Read full plain text from all pages of a PDF file."""
    if PdfReader is None:
        return ""
    reader = PdfReader(path)
    return "\n".join((p.extract_text() or "") for p in reader.pages).strip()


def extract_pdf_projects(pdf_text: str) -> List[str]:
    """Deterministically extract numbered project entries (1. Project - Stack - Details) from PDF/doc text."""
    projects: List[str] = []
    for m in re.finditer(r"^\s*\d+\.\s+(.+)$", pdf_text or "", re.M):
        item = m.group(1).strip()
        if item:
            projects.append(item)
    return projects


def split_attached_message(raw_msg: str) -> Tuple[str, str]:
    """
    If frontend injected `[ATTACHED FILE: ...] --- BEGIN FILE CONTENT --- ... User Question: ...`,
    separate (clean_user_prompt, inline_doc_body). Otherwise return (raw_msg, "").
    """
    txt = (raw_msg or "").strip()
    m = _ATTACHED_WRAPPER_RE.match(txt)
    if not m:
        return txt, ""
    fname = (m.group("fname") or "file").strip()
    body = (m.group("body") or "").strip()
    q = (m.group("q") or "").strip() or f"Analyze {fname}"
    doc_block = f"DOCUMENT: {fname}\n{body}" if body else ""
    return q, doc_block


def _format_selected_body(raw_doc: str, filename: str, user_prompt: str) -> str:
    """Keep entire small docs (<= 2000 tokens / 8000 chars) verbatim; chunk only large docs."""
    if len(raw_doc) <= _SMALL_PDF_CHAR_LIMIT:
        return raw_doc
    chunks = extract_chunks(raw_doc, filename)
    top_chunks = find_relevant_chunks(user_prompt, chunks, top_k=3)
    selected = "\n\n".join(c.get("text", "") for c in top_chunks if c.get("text"))
    return (selected or raw_doc)[:_SMALL_PDF_CHAR_LIMIT]


def get_doc_context_typed(
    session_id: Optional[str],
    user_prompt: str,
    fallback_doc_text: str = "",
) -> Tuple[str, str, str]:
    """
    Fetch active document context cleanly isolated between images and PDFs/docs.
    Returns (formatted_doc_text, sha256_doc_hash, cache_category).
    cache_category is one of 'image' | 'doc' | 'chat'.
    """
    p_low = (user_prompt or "").lower()
    asks_image = any(k in p_low for k in ("image", "photo", "pic", "logo", "screenshot", "picture", "circle", "font", "kata hua", "background", "text color"))
    asks_video = any(k in p_low for k in ("video", "clip", "frame", "audio", "bola gaya", "pehle kya", "baad me"))
    asks_pdf = any(k in p_low for k in ("pdf", "project", "document", "resume", "report", "file me"))

    fb = (fallback_doc_text or "").strip()
    fb_type = classify_doc_type("", fb) if fb else "chat"

    doc_items = []
    if session_id:
        sess = session_memory_store.get_session(session_id)
        pinned = getattr(sess, "pinned_documents", None) if sess else None
        if pinned:
            raw_items = list(pinned.values()) if isinstance(pinned, dict) else list(pinned)
            for d in raw_items:
                txt = (d.extracted_text or "").strip()
                if txt:
                    doc_items.append((d.filename, txt, classify_doc_type(d.filename, txt)))
        else:
            # P2: Restore docs from Neon Postgres if STM session expired
            restored = neon_get_docs(session_id)
            for row in restored or []:
                fn = row.get("filename") or "restored_doc"
                txt = (row.get("extracted_text") or "").strip()
                if txt:
                    dt = row.get("doc_type") if row.get("doc_type") in ("image", "video", "doc") else classify_doc_type(fn, txt)
                    doc_items.append((fn, txt, dt))

    # Rule 1: Media isolation — NEVER mix old PDF context when handling an image or video
    if fb_type in ("image", "video"):
        doc_text = (fb if fb.startswith("DOCUMENT:") else f"DOCUMENT: {fb_type}\n{fb}")[:_SMALL_PDF_CHAR_LIMIT]
        doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
        return doc_text, doc_hash, fb_type

    if doc_items:
        latest_type = doc_items[-1][2]
        if asks_video or (latest_type == "video" and not asks_image and not asks_pdf):
            vid_items = [item for item in doc_items if item[2] == "video"]
            if vid_items:
                fn, txt, _ = vid_items[-1]
                doc_text = f"DOCUMENT: {fn}\n{txt[:_SMALL_PDF_CHAR_LIMIT]}"
                doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
                return doc_text, doc_hash, "video"

        if asks_image or (latest_type == "image" and not asks_pdf):
            img_items = [item for item in doc_items if item[2] == "image"]
            if img_items:
                fn, txt, _ = img_items[-1]
                doc_text = f"DOCUMENT: {fn}\n{txt[:_SMALL_PDF_CHAR_LIMIT]}"
                doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
                return doc_text, doc_hash, "image"

        non_media_items = [item for item in doc_items if item[2] == "doc"]
        if non_media_items:
            parts: List[str] = []
            for fn, txt, _ in non_media_items[-2:]:
                body = _format_selected_body(txt, fn, user_prompt)
                parts.append(f"DOCUMENT: {fn}\n{body}")
            doc_text = "\n\n".join(parts)[:_SMALL_PDF_CHAR_LIMIT]
            doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
            return doc_text, doc_hash, "doc"

    if fb:
        body = _format_selected_body(fb, "attached", user_prompt)
        doc_text = (body if body.startswith("DOCUMENT:") else f"DOCUMENT: attached\n{body}")[:_SMALL_PDF_CHAR_LIMIT]
        doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
        cat = classify_doc_type("", doc_text)
        return doc_text, doc_hash, cat

    return "", "", "chat"


def get_doc_context(
    session_id: Optional[str],
    user_prompt: str,
    fallback_doc_text: str = "",
) -> Tuple[str, str]:
    """Backward-compatible wrapper returning (formatted_doc_text, sha256_doc_hash)."""
    doc_text, doc_hash, _ = get_doc_context_typed(
        session_id, user_prompt, fallback_doc_text=fallback_doc_text
    )
    return doc_text, doc_hash
