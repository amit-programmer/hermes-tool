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
_DIAGRAM_SHORT_TOKENS = {"dj", "js", "db", "ui", "os", "io"}


def is_clean_ocr_token(txt: str, conf: float, min_conf: float = 55.0) -> bool:
    """Strict OCR quality gate: conf > 50, reject illustration/hair-line & noisy 2-char scribbles like 'vw'."""
    t = (txt or "").strip()
    if not t or conf < min_conf:
        return False
    alnum = [c for c in t if c.isalnum()]
    if not alnum:
        return False
    if len(t) == 1:
        return t.lower() in _ALLOWED_SINGLE_OCR and conf >= 80.0
    if len(alnum) <= 2 and t.lower() not in _DIAGRAM_SHORT_TOKENS:
        return False
    if len(alnum) / float(len(t)) < 0.65:
        return False
    if len(set(t.lower())) == 1 and len(t) >= 3:
        return False
    return True


def image_hash(data: bytes) -> str:
    """Return full or 16-char SHA-256 content hash for an uploaded image."""
    return hashlib.sha256(data or b"").hexdigest()[:16]


def ocr_image(
    path_or_bytes: Any,
    min_conf: float = 55.0,
    invert: Optional[bool] = None,
    psm: int = 6,
) -> Tuple[str, List[str]]:
    """
    OCR extraction with EXIF transpose + 2x upscale (<1200px) + strict >2 readable chars gate.
    When `invert` is bool, runs only that single pass with the chosen `--psm` mode.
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
        views = (ImageOps.invert(img) if invert else img,) if invert is not None else (img, ImageOps.invert(img))
        words: List[str] = []
        seen = set()
        for view in views:
            try:
                data = pytesseract.image_to_data(
                    view, config=f"--psm {int(psm)}", output_type=pytesseract.Output.DICT
                )
                n = len(data.get("text", []))
                for i in range(n):
                    txt = (data["text"][i] or "").strip()
                    try:
                        conf = float(data["conf"][i])
                    except Exception:
                        conf = -1.0
                    if is_clean_ocr_token(txt, conf, min_conf=min_conf) and txt.lower() not in seen:
                        words.append(txt)
                        seen.add(txt.lower())
            except Exception:
                pass
        joined = " ".join(words).strip()
        readable_chars = sum(1 for c in joined if c.isalnum())
        if readable_chars <= 2 and joined.lower() not in _DIAGRAM_SHORT_TOKENS:
            return "", []
        return joined, words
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
    ts = fj.get("type_style") if isinstance(fj.get("type_style"), dict) else {}
    subj = str(fj.get("subject_type") or ts.get("subject_type") or fj.get("image_type") or "").lower()
    persons = fj.get("persons") or []
    arrows = fj.get("arrows") or []
    labels_txt = " ".join(
        str(x.get("text") if isinstance(x, dict) else x)
        for x in (fj.get("labels") or fj.get("texts") or [])
    ).lower()
    objects_txt = " ".join(
        str(x.get("name") if isinstance(x, dict) else x)
        for x in (fj.get("objects") or [])
    ).lower()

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


def detect_faces_and_style(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Layer 1 Fast Facts: Detect faces (Haar Cascade), monochrome/black-white color scheme,
    and candidate speech-bubble region on left/top without calling any LLM.
    """
    import numpy as np

    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    w, h = rgb.size
    sat = (arr.max(axis=2).astype(np.int16) - arr.min(axis=2).astype(np.int16)).mean()
    is_monochrome = float(sat) < 14.0

    face_boxes: List[List[int]] = []
    bubble_box: Optional[List[int]] = None
    try:
        import cv2

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        for xml_name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            xml_path = os.path.join(getattr(cv2.data, "haarcascades", ""), xml_name)
            if xml_path and os.path.exists(xml_path):
                cascade = cv2.CascadeClassifier(xml_path)
                rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(28, 28))
                if len(rects) > 0:
                    face_boxes = [[int(x), int(y), int(bw), int(bh)] for (x, y, bw, bh) in rects]
                    break

        # Bright enclosed white oval contour on left side (manga speech bubble heuristic)
        _, white_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if (h * w) * 0.01 <= area <= (h * w) * 0.25:
                bx, by, bw, bh = cv2.boundingRect(c)
                if bx < w * 0.45 and bw > 18 and bh > 18:
                    bubble_box = [int(bx), int(by), int(bw), int(bh)]
                    break
    except Exception:
        pass

    return {
        "has_face": len(face_boxes) > 0,
        "face_count": len(face_boxes),
        "face_boxes": face_boxes,
        "bubble_box": bubble_box,
        "is_monochrome": is_monochrome,
        "color_scheme": "black-white" if is_monochrome else "color",
    }


def _open_pil_from_any(img_or_data_uri: Any) -> Optional[Image.Image]:
    import base64

    try:
        if isinstance(img_or_data_uri, Image.Image):
            return img_or_data_uri.convert("RGB")
        if isinstance(img_or_data_uri, (bytes, bytearray)):
            return Image.open(io.BytesIO(img_or_data_uri)).convert("RGB")
        if isinstance(img_or_data_uri, str):
            if img_or_data_uri.startswith("data:image/") and "," in img_or_data_uri:
                b64 = img_or_data_uri.split(",", 1)[1]
                return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            if os.path.exists(img_or_data_uri):
                return Image.open(img_or_data_uri).convert("RGB")
    except Exception:
        pass
    return None


def crop_image_for_field(
    img_or_data_uri: Any,
    field_name: str,
    face_boxes: Optional[List[List[int]]] = None,
    bubble_box: Optional[List[int]] = None,
    upscale_2x: bool = True,
) -> Tuple[str, Optional[Image.Image]]:
    """
    Layer 3 / Rule 4: Crop ONLY the region relevant to the requested missing/low-conf field
    (e.g. speech bubble 2x upscale, upper/face crop for hair, lower/torso for jacket/weapon).
    Returns (jpeg_data_uri, cropped_pil_image).
    """
    import base64

    pil = _open_pil_from_any(img_or_data_uri)
    if pil is None:
        return "", None
    w, h = pil.size
    fn = (field_name or "").lower()

    if fn in ("bubble_text", "texts") and bubble_box:
        x, y, bw, bh = bubble_box
        pad_x, pad_y = max(8, int(bw * 0.25)), max(8, int(bh * 0.25))
        crop = pil.crop((max(0, x - pad_x), max(0, y - pad_y), min(w, x + bw + pad_x), min(h, y + bh + pad_y)))
    elif fn in ("bubble_text", "texts"):
        crop = pil.crop((0, 0, max(1, int(w * 0.55)), max(1, int(h * 0.65))))
    elif fn in ("hair", "face", "mark", "character_name") and face_boxes:
        x, y, bw, bh = face_boxes[0]
        crop = pil.crop((max(0, x - bw // 2), max(0, y - bh), min(w, x + bw * 2), min(h, y + bh * 2)))
    elif fn in ("hair", "face", "mark", "character_name"):
        crop = pil.crop((int(w * 0.1), 0, int(w * 0.9), max(1, int(h * 0.72))))
    elif fn in ("clothing", "jacket", "jacket_color", "weapon", "action", "accessories"):
        crop = pil.crop((0, max(0, int(h * 0.3)), w, h))
    else:
        crop = pil

    if upscale_2x and max(crop.size) < 512:
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
    elif max(crop.size) > 512:
        ratio = 512.0 / float(max(crop.size))
        crop = crop.resize((max(1, int(crop.width * ratio)), max(1, int(crop.height * ratio))), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=85)
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return uri, crop


def sanitize_vision_text(text: str) -> str:
    """Strip prompt/HTML/codegen leakage markers from raw vision completions."""
    t = (text or "").strip()
    for bad in ("A chat between a curious user", "<|im_start|>", "<|im_end|>", "</head>", "<html>", "File: app.py", "**File:**"):
        if bad in t:
            t = t.split(bad)[0].strip()
    # Collapse repeated runs of dots/slashes (e.g., '......' -> '.')
    t = re.sub(r"[./]{4,}", ".", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def validate_depth_schema(
    data: Dict[str, Any], has_face: bool = False
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Rule 5 Validation Gate: reject/repair collapsed or contradictory extractions before saving.
    Checks:
      1) >10% '.' or '/' in summary (dot-collapse like '.... Sullivan / Lou ...')
      2) Prompt/HTML leaks (</head>, A chat between, File: app.py)
      3) persons == [] while has_face == True
      4) subject_type == 'logo' while persons/face/character present
    """
    cleaned = dict(data or {})
    reasons: List[str] = []
    summary = str(cleaned.get("summary") or "")
    s_len = max(len(summary), 1)
    punct_ratio = (summary.count(".") + summary.count("/")) / float(s_len)
    if summary and punct_ratio > 0.10:
        reasons.append("dot_slash_collapse")

    low_sum = summary.lower()
    if any(lk in low_sum for lk in ("</head>", "<html", "a chat between", "file: app", "<|im_")):
        reasons.append("prompt_or_html_leak")

    persons = cleaned.get("persons") if isinstance(cleaned.get("persons"), list) else []
    eff_has_face = bool(has_face or cleaned.get("has_face"))
    if eff_has_face and not persons:
        reasons.append("missing_person_with_face")
        cleaned["persons"] = [{
            "id": 1,
            "position": "center",
            "face": {"expression": "not clearly visible", "emotion": "neutral"},
            "hair": {"color": "unknown", "style": "unknown"},
            "clothing": {"description": "not clearly visible", "color": "unknown"},
            "mark": "none visible",
            "action": "unknown",
            "accessories": "none visible",
        }]

    ts_obj = cleaned.get("type_style") if isinstance(cleaned.get("type_style"), dict) else {}
    subj = str(cleaned.get("subject_type") or ts_obj.get("subject_type") or "").lower()
    char_words_in_sum = any(
        w in low_sum for w in ("boy", "girl", "man", "woman", "male", "female", "character", "anime", "manga", "person", "face", "hair")
    )
    if subj in ("logo", "logo_banner") and (eff_has_face or persons or char_words_in_sum):
        reasons.append("logo_vs_person_contradiction")
        cleaned["subject_type"] = "illustration"
        if isinstance(cleaned.get("type_style"), dict):
            cleaned["type_style"]["subject_type"] = "illustration"

    return len(reasons) == 0, reasons, cleaned
