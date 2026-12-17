"""
File: services/vision_pipeline.py
Universal Multi-Type Image Classification, OCR-First Extraction, Type-Specific Prompting,
Mismatch Guard, Quoted-Text Output Validation, and Text-Heavy Chunk Summarization.

Supported Image Types:
- character / photo: appearance, hairstyle, mark, clothing, accessories
- diagram: ONLY OCR labels + arrows/flow, never invent labels
- text_heavy / document: >80 words or >1500 chars -> 1000-char chunk summarization
- screenshot: UI panels, active controls, visible text
- logo_banner: colors, text, layout, shape
- meme: visual template + top/bottom caption text
"""
import hashlib
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps

try:
    import pytesseract
except Exception:
    pytesseract = None


def image_hash(data: bytes) -> str:
    """Return 16-char SHA-256 content hash for an uploaded image."""
    return hashlib.sha256(data or b"").hexdigest()[:16]


def ocr_image(path_or_bytes: Any) -> Tuple[str, List[str]]:
    """
    OCR-first extraction with EXIF transpose + 2x upscale for small images (<1200px)
    and confidence filtering (conf > 40). Returns (joined_text, word_list).
    """
    if pytesseract is None:
        return "", []
    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            img = Image.open(io.BytesIO(path_or_bytes))
        elif isinstance(path_or_bytes, Image.Image):
            img = path_or_bytes
        else:
            img = Image.open(str(path_or_bytes))
        img = ImageOps.exif_transpose(img.convert("RGB"))
        if max(img.size) < 1200:
            img = img.resize((img.width * 2, img.height * 2), Image.Resampling.BICUBIC)
        words: List[str] = []
        seen = set()
        for view in (img, ImageOps.invert(img)):
            try:
                data = pytesseract.image_to_data(
                    view, config="--psm 6", output_type=pytesseract.Output.DICT
                )
                n = len(data.get("text", []))
                for i in range(n):
                    txt = (data["text"][i] or "").strip()
                    try:
                        conf = int(float(data["conf"][i]))
                    except Exception:
                        conf = -1
                    if txt and conf > 40:
                        words.append(txt)
                        seen.add(txt.lower())
            except Exception:
                pass
        return " ".join(words).strip(), words
    except Exception:
        return "", []


def classify_image_type(
    prompt: str = "", ocr_text: str = "", facts_json: Optional[Dict[str, Any]] = None
) -> str:
    """
    Classify image + intent into one of:
    'character' | 'text_heavy' | 'diagram' | 'screenshot' | 'logo_banner' | 'meme' | 'photo'
    """
    p = (prompt or "").lower()
    ocr = (ocr_text or "").lower()
    fj = facts_json or {}
    arrows = fj.get("arrows") or []
    box_count = int(fj.get("box_count") or 0)
    shape = str(fj.get("shape") or "").lower()

    # Check visual structure clues first for diagram / text_heavy / logo
    is_diagram_img = bool(arrows) or box_count >= 3 or (
        any(k in ocr for k in ("server", "database", "client", "backend", "api", "gateway"))
        and len(ocr.split()) < 80
    )
    if len(ocr_text.split()) > 80 or len(ocr_text) > 1500:
        return "text_heavy"
    if any(k in p for k in ("diagram", "architecture", "flow", "boxes", "arrow", "flowchart")):
        return "diagram"
    if is_diagram_img and not any(k in p for k in ("character", "hairstyle", "face", "kapde")):
        return "diagram"
    if any(k in p for k in ("screenshot", "screen", "window", "browser ui", "tab")):
        return "screenshot"
    if any(k in p for k in ("meme", "troll", "funny caption")):
        return "meme"
    if any(k in p for k in ("logo", "banner", "brand", "circle", "icon")) or "circle" in shape:
        return "logo_banner"
    if any(k in p for k in ("character", "appearance", "hairstyle", "clothing", "kapde", "outfit", "accessories", "face mark")):
        return "character"
    return "photo"


def build_vision_prompt_for_type(
    img_type: str, user_prompt: str = "", ocr_text: str = ""
) -> str:
    """Build strict grounded vision prompt tailored to detected image type."""
    ocr_snippet = (ocr_text or "").strip()[:1200] or "NONE"
    common_rule = (
        "STRICT RULE: Describe ONLY what is visually present. NEVER invent or guess text not in OCR.\n"
        f"Verified OCR Text: {ocr_snippet}\n"
    )
    if img_type == "diagram":
        return (
            common_rule
            + "Image Type: DIAGRAM.\n"
            "Describe ONLY visible diagram nodes, arrows, spatial positions (top/left/center/right), and colors using ONLY the OCR labels above. "
            "Do NOT invent any database/cloud/library names.\n"
            f"Question: {user_prompt or 'Describe this diagram concisely.'}"
        )
    if img_type == "text_heavy":
        return (
            common_rule
            + "Image Type: DOCUMENT / TEXT-HEAVY.\n"
            "Describe the document visual layout (columns, headings, highlighted blocks) without inventing text outside OCR.\n"
            f"Question: {user_prompt or 'Describe layout and key points from OCR.'}"
        )
    if img_type in ("character", "photo"):
        return (
            common_rule
            + "Image Type: PHOTO / CHARACTER.\n"
            "Describe visible appearance, hairstyle, facial features/marks, clothing, colors, accessories, and background setting concisely.\n"
            f"Question: {user_prompt or 'Describe the appearance and scene.'}"
        )
    if img_type == "logo_banner":
        return (
            common_rule
            + "Image Type: LOGO / BANNER.\n"
            "Describe exact colors, geometric shape, text alignment, and contrast cleanly.\n"
            f"Question: {user_prompt or 'Describe logo design, colors, shape, and text.'}"
        )
    return (
        common_rule
        + f"Image Type: {img_type.upper()}.\n"
        f"Answer concisely based strictly on visual facts.\nQuestion: {user_prompt or 'Describe this image concisely.'}"
    )


def validate_vision_output(text: str, ocr_words: List[str]) -> str:
    """
    Step 4 Merge + Validate: if vision output quotes text ("..." or '...') that does NOT
    appear in verified OCR words, strip/replace invented quoted phrases cleanly.
    """
    out = (text or "").strip()
    if not out or not ocr_words:
        return out
    ocr_norm = " ".join(w.lower() for w in ocr_words if w)

    def _check_quote(match: re.Match) -> str:
        quoted = match.group(1).strip()
        if len(quoted) <= 2:
            return match.group(0)
        q_tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9]+", quoted) if len(t) > 1]
        if not q_tokens:
            return match.group(0)
        if all(t in ocr_norm for t in q_tokens):
            return match.group(0)
        return "[unverified text removed]"

    cleaned = re.sub(r'"([^"\n]{2,60})"', _check_quote, out)
    cleaned = re.sub(r"'([^'\n]{2,60})'", _check_quote, cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def check_image_mismatch(
    prompt: str, doc_text: str = "", facts_json: Optional[Dict[str, Any]] = None
) -> Optional[str]:
    """
    Step 6 Mismatch Guard:
    - If user asks about a character/person/hairstyle/outfit on a Diagram or Text-Heavy Document -> refuse clearly without hallucinating.
    - If user asks about diagram arrows/DB flow on a pure Photo/Character -> clarify cleanly.
    """
    p = (prompt or "").lower()
    fj = facts_json or {}
    arrows = fj.get("arrows") or []
    box_count = int(fj.get("box_count") or 0)
    labels_txt = " ".join(str(x) for x in (fj.get("labels") or fj.get("texts") or [])).lower()
    objects_txt = " ".join(str(x) for x in (fj.get("objects") or [])).lower()

    asks_character = any(
        k in p for k in ("character", "hairstyle", "kapde", "clothing", "outfit", "accessories", "ladka", "ladki", "face mark")
    )
    has_diagram_evidence = bool(arrows) or box_count >= 3 or any(
        k in labels_txt for k in ("server", "database", "mobile app", "web app", "backend", "api gateway")
    )
    has_person_evidence = any(
        k in objects_txt for k in ("person", "face", "character", "man", "woman", "boy", "girl", "human", "hair")
    )

    if asks_character and has_diagram_evidence and not has_person_evidence:
        return "Is image me koi character/person nahi hai, ye technical architecture diagram hai."

    if asks_character and (len((doc_text or "").split()) > 180) and not has_person_evidence:
        return "Is image me character nahi hai, ye text-heavy document hai."

    return None


def chunk_ocr_text(ocr_text: str, chunk_size: int = 1000) -> List[str]:
    """Split text-heavy OCR (>1500 chars) cleanly on word boundaries into <=1000 char chunks."""
    txt = re.sub(r"\s+", " ", (ocr_text or "")).strip()
    if len(txt) <= chunk_size:
        return [txt] if txt else []
    chunks: List[str] = []
    start = 0
    n = len(txt)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            sp = txt.rfind(" ", start + int(chunk_size * 0.6), end)
            if sp > start:
                end = sp
        part = txt[start:end].strip()
        if part:
            chunks.append(part)
        start = end
    return chunks


def summarize_text_heavy_ocr(ocr_text: str, max_chunks: int = 6) -> str:
    """
    Fix 3: When OCR text > 1500 chars, summarize in 1000-char chunks deterministically
    without overwhelming n_ctx=2048/4096 context windows.
    """
    txt = (ocr_text or "").strip()
    if len(txt) <= 1500:
        return txt
    chunks = chunk_ocr_text(txt, chunk_size=1000)[:max_chunks]
    summarized_parts: List[str] = []
    for idx, ch in enumerate(chunks, start=1):
        # Extract top informative sentences or crisp head from each 1000-char chunk
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ch) if len(s.strip()) > 15]
        if sents:
            pick = " ".join(sents[:2])[:260]
        else:
            pick = ch[:240]
        summarized_parts.append(f"[Chunk {idx}/{len(chunks)}] {pick}")
    return "\n".join(summarized_parts)
