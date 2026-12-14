"""
File: services/doc_context.py
Unified Document Context layer for ALL routes (Non-tech, Coding, Image, PDF).
- Isolates image attachments from old PDFs (`if image_attached: no PDF context mixed`)
- Passes small PDFs (<= 2000 tokens / <= 8000 chars) in full directly without top-k chunking
- Restores expired session docs cleanly from Neon Postgres `docs` table when enabled
- Computes SHA256 doc_hash + cache category (`chat` | `doc` | `image`)
"""
import hashlib
import re
from typing import List, Optional, Tuple

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

from big_file_handler import extract_chunks, find_relevant_chunks
from services.neon_db import get_docs_for_session as neon_get_docs
from session_memory import session_memory_store

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
_SMALL_PDF_CHAR_LIMIT = 8000  # ~2000 tokens -> pass whole doc without chunking

_ATTACHED_WRAPPER_RE = re.compile(
    r"\[ATTACHED FILE:\s*(?P<fname>[^\]]+?)\s*\([^\)]*\)\]\s*--- BEGIN FILE CONTENT ---\s*(?P<body>.*?)\s*--- END FILE CONTENT ---\s*(?:User Question:\s*(?P<q>.*))?$",
    re.DOTALL,
)


def is_image_doc(filename: str = "", content: str = "") -> bool:
    """Return True if attachment is an image or image OCR analysis block."""
    fn = (filename or "").strip().lower()
    if fn.endswith(_IMAGE_EXTS):
        return True
    c = content or ""
    return "IMAGE ANALYSIS" in c or "Image (" in c[:200]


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
    asks_image = any(k in p_low for k in ("image", "photo", "pic", "logo", "screenshot", "picture"))
    asks_pdf = any(k in p_low for k in ("pdf", "project", "document", "resume", "report", "file me"))

    fb = (fallback_doc_text or "").strip()
    fb_is_image = bool(fb and is_image_doc("", fb))

    doc_items = []
    if session_id:
        sess = session_memory_store.get_session(session_id)
        pinned = getattr(sess, "pinned_documents", None) if sess else None
        if pinned:
            raw_items = list(pinned.values()) if isinstance(pinned, dict) else list(pinned)
            for d in raw_items:
                txt = (d.extracted_text or "").strip()
                if txt:
                    doc_items.append((d.filename, txt, is_image_doc(d.filename, txt)))
        else:
            # P2: Restore docs from Neon Postgres if STM session expired
            restored = neon_get_docs(session_id)
            for row in restored or []:
                fn = row.get("filename") or "restored_doc"
                txt = (row.get("extracted_text") or "").strip()
                if txt:
                    doc_items.append((fn, txt, (row.get("doc_type") == "image") or is_image_doc(fn, txt)))

    # Rule 1: Image isolation — NEVER mix old PDF context when handling an image
    if fb_is_image:
        doc_text = (fb if fb.startswith("DOCUMENT:") else f"DOCUMENT: image\n{fb}")[:_SMALL_PDF_CHAR_LIMIT]
        doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
        return doc_text, doc_hash, "image"

    if doc_items:
        latest_is_img = doc_items[-1][2]
        use_image = asks_image or (latest_is_img and not asks_pdf)
        if use_image:
            img_items = [item for item in doc_items if item[2]]
            if img_items:
                fn, txt, _ = img_items[-1]
                doc_text = f"DOCUMENT: {fn}\n{txt[:_SMALL_PDF_CHAR_LIMIT]}"
                doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
                return doc_text, doc_hash, "image"

        non_img_items = [item for item in doc_items if not item[2]]
        if non_img_items:
            parts: List[str] = []
            for fn, txt, _ in non_img_items[-2:]:
                body = _format_selected_body(txt, fn, user_prompt)
                parts.append(f"DOCUMENT: {fn}\n{body}")
            doc_text = "\n\n".join(parts)[:_SMALL_PDF_CHAR_LIMIT]
            doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
            return doc_text, doc_hash, "doc"

    if fb:
        body = _format_selected_body(fb, "attached", user_prompt)
        doc_text = (body if body.startswith("DOCUMENT:") else f"DOCUMENT: attached\n{body}")[:_SMALL_PDF_CHAR_LIMIT]
        doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
        cat = "image" if is_image_doc("", doc_text) else "doc"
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
