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


_ALLOWED_SINGLE_OCR = {"l", "c", "x", "a", "i", "s", "r"}


def is_clean_ocr_token(txt: str, conf: float, min_conf: float = 65.0) -> bool:
    """Strict OCR quality gate: drop low-confidence or illustration/hair-line noise tokens."""
    t = (txt or "").strip()
    if not t or conf < min_conf:
        return False
    alnum = [c for c in t if c.isalnum()]
    if not alnum:
        return False
    if len(t) == 1:
        return t.lower() in _ALLOWED_SINGLE_OCR and conf >= 80.0
    if len(alnum) / float(len(t)) < 0.6:
        return False
    # Reject edge/shading noise like 'iii', 'lll', '---'
    if len(set(t.lower())) == 1 and len(t) >= 3:
        return False
    return True


def image_hash(data: bytes) -> str:
    """Return 16-char SHA-256 content hash for an uploaded image."""
    return hashlib.sha256(data or b"").hexdigest()[:16]


def ocr_image(path_or_bytes: Any, min_conf: float = 65.0) -> Tuple[str, List[str]]:
    """
    OCR-first extraction with EXIF transpose + 2x upscale for small images (<1200px)
    and strict confidence/noise gate (conf >= 65). Returns ("", []) when no readable text exists.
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
                    if is_clean_ocr_token(txt, conf, min_conf=min_conf) and txt.lower() not in seen:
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
    stored_type = str(fj.get("subject_type") or fj.get("image_type") or "").lower()
    if stored_type in ("character", "photo", "illustration", "anime") and not any(
        k in p for k in ("diagram", "architecture", "flow", "arrow")
    ):
        return "character" if stored_type in ("character", "anime", "illustration") else "photo"

    arrows = fj.get("arrows") or []
    shape = str(fj.get("shape") or "").lower()
    persons = fj.get("persons") or []

    # Real diagram indicators (arrows OR explicit architecture terms — NOT raw Canny edge box count!)
    is_diagram_img = bool(arrows) or (
        any(k in ocr for k in ("server", "database", "client", "backend", "api", "gateway"))
        and len(ocr.split()) < 80
    )
    if len(ocr_text.split()) > 80 or len(ocr_text) > 1500:
        return "text_heavy"
    if any(k in p for k in ("diagram", "architecture", "flow", "boxes", "arrow", "flowchart")):
        return "diagram"
    if is_diagram_img and not persons and not any(k in p for k in ("character", "hairstyle", "face", "kapde")):
        return "diagram"
    if any(k in p for k in ("screenshot", "screen", "window", "browser ui", "tab")):
        return "screenshot"
    if any(k in p for k in ("meme", "troll", "funny caption")):
        return "meme"
    if (any(k in p for k in ("logo", "banner", "brand", "circle", "icon")) or "circle" in shape) and not persons:
        return "logo_banner"
    if persons or any(k in p for k in ("character", "appearance", "hairstyle", "clothing", "kapde", "outfit", "accessories", "face mark", "anime")):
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
    - Never blocks character questions when subject_type is character/photo/illustration or persons[] is populated.
    - Refuses cleanly ONLY when user asks character/appearance details on a confirmed technical diagram or pure text doc.
    """
    p = (prompt or "").lower()
    fj = facts_json or {}
    subj = str(fj.get("subject_type") or fj.get("image_type") or "").lower()
    persons = fj.get("persons") or []
    arrows = fj.get("arrows") or []
    labels_txt = " ".join(str(x) for x in (fj.get("labels") or fj.get("texts") or [])).lower()
    objects_txt = " ".join(str(x) for x in (fj.get("objects") or [])).lower()

    if persons or subj in ("character", "photo", "illustration", "anime", "meme"):
        return None

    asks_character = any(
        k in p for k in ("character", "hairstyle", "kapde", "clothing", "outfit", "accessories", "ladka", "ladki", "face mark")
    )
    has_diagram_evidence = (subj == "diagram") or bool(arrows) or any(
        k in labels_txt for k in ("server", "database", "mobile app", "web app", "backend", "api gateway")
    )
    has_person_evidence = any(
        k in objects_txt for k in ("person", "face", "character", "man", "woman", "boy", "girl", "human", "hair")
    )

    if asks_character and has_diagram_evidence and not has_person_evidence:
        return "Is image me koi character/person nahi hai, ye technical architecture diagram hai."

    ocr_words = fj.get("texts") or []
    if asks_character and (subj == "document" or len(ocr_words) > 40) and not has_person_evidence:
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
