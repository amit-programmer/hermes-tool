"""
File: services/doc_context.py
Unified Document Context layer for ALL routes (Non-tech, Coding, Image, PDF).
Extracts pinned session document context + deterministic PDF project lists + SHA256 doc_hash.
"""
import hashlib
import re
from typing import List, Optional, Tuple

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

from big_file_handler import extract_chunks, find_relevant_chunks
from session_memory import session_memory_store

_ATTACHED_WRAPPER_RE = re.compile(
    r"\[ATTACHED FILE:\s*(?P<fname>[^\]]+?)\s*\([^\)]*\)\]\s*--- BEGIN FILE CONTENT ---\s*(?P<body>.*?)\s*--- END FILE CONTENT ---\s*(?:User Question:\s*(?P<q>.*))?$",
    re.DOTALL,
)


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


def get_doc_context(
    session_id: Optional[str],
    user_prompt: str,
    fallback_doc_text: str = "",
) -> Tuple[str, str]:
    """
    Fetch active document context from PinnedDocs (or inline attachment) without truncating PDFs blindly.
    Returns (formatted_doc_text, sha256_doc_hash). Empty ("", "") if no document attached.
    """
    parts: List[str] = []

    if session_id:
        sess = session_memory_store.get_session(session_id)
        pinned = getattr(sess, "pinned_documents", None) if sess else None
        if pinned:
            doc_items = list(pinned.values()) if isinstance(pinned, dict) else list(pinned)
            for doc in doc_items[-2:]:
                raw_doc = (doc.extracted_text or "").strip()
                if not raw_doc:
                    continue
                if len(raw_doc) > 3500:
                    chunks = extract_chunks(raw_doc, doc.filename)
                    top_chunks = find_relevant_chunks(user_prompt, chunks, top_k=3)
                    selected = "\n\n".join(c.get("text", "") for c in top_chunks if c.get("text"))
                    body = (selected or raw_doc)[:3800]
                else:
                    body = raw_doc
                parts.append(f"DOCUMENT: {doc.filename}\n{body}")

    fb = (fallback_doc_text or "").strip()
    if fb and not parts:
        if len(fb) > 3500:
            chunks = extract_chunks(fb, "attached")
            top_chunks = find_relevant_chunks(user_prompt, chunks, top_k=3)
            selected = "\n\n".join(c.get("text", "") for c in top_chunks if c.get("text"))
            fb = (selected or fb)[:3800]
        parts.append(fb if fb.startswith("DOCUMENT:") else f"DOCUMENT: attached\n{fb}")

    if not parts:
        return "", ""

    doc_text = "\n\n".join(parts)[:4200]
    doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
    return doc_text, doc_hash
