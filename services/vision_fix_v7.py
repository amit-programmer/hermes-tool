"""
File: services/vision_fix_v7.py
Poisoned JSON aur swap-thrashing ka fix:
1. Routing: route=vision hai to jawab bhi VISION dega (never unload Vision for nontech).
2. DepthUpdate: ek field ke liye cropped re-extract band; ya live direct jawab, ya background poora caption.
3. Upload: rigid 20-key JSON ki jagah 3-4 sentence caption + TRAITS pass via caption_prompt().
4. DB save se pehle: clean_poisoned_json() lazmi chalao (drops 'Ves', false 'speech bubble', resolution in layout, model confidence).
5. Region colors: center colors vs background corners alag rakho (`region_colors`).
6. Follow-up: route_v7() decide karega live_vision / caption_answer / identity_search / json_answer.
"""
import json
import re
from collections import Counter

VISUAL_WORDS = [
    "color", "rang", "background", "expression", "mood", "lighting",
    "contrast", "angle", "framing", "pose", "holding", "weapon",
    "hathiyaar", "eyes", "aankh", "blindfold", "corner", "top",
    "bottom", "left", "right", "upar", "neeche", "peeche", "zoom",
    "exact", "chhota", "layout", "position", "kaha hai", "where",
]
IDENTITY_WORDS = [
    "kaun", "who", "which character", "kaunsa character", "character name",
    "character ka naam", "character hai", "series", "anime ka naam",
    "identify", "naam kya",
]


def caption_prompt():
    """Rigid 20-key JSON mat bharwao. 2B model wahi hallucinate karta hai.
    Caption + traits nikalo, sawal ke jawab isi se banege."""
    return (
        "Describe this image in 3-4 sentences. Cover: main subject, "
        "hair, face covering, expression, outfit, background, lighting, "
        "any visible text. Jo nahi dikh raha wo mat likho. "
        "Naam guess mat karo.\n"
        "Then on a new line write: TRAITS: 8-12 keywords, comma separated."
    )


def parse_caption(raw):
    raw = raw or ""
    traits = []
    m = re.search(r"TRAITS:\s*(.+)", raw, re.I)
    if m:
        traits = [t.strip() for t in m.group(1).split(",") if t.strip()][:12]
        raw = raw[:m.start()].strip()
    return {"caption": raw, "traits": traits}


def clean_poisoned_json(facts, ocr_text=""):
    """DB me zeher jaane se pehle roko.
    Confidence threshold kaam nahi karega, galat cheez ka confidence
    bhi 0.85 aata hai. Cross-check hi chalega."""
    facts = dict(facts or {})
    stype = str(facts.get("subject_type", "")).lower()
    ocr = (ocr_text or "").strip()

    # OCR khali hai to text hai hi nahi. 'Ves' jaisa kachra delete.
    if not ocr:
        facts["texts"] = []
        facts["text_present"] = False
    else:
        kept_texts = []
        for t in facts.get("texts") or []:
            t_str = str(t.get("text", "") if isinstance(t, dict) else t).strip()
            if t_str and t_str.lower() in ocr.lower():
                kept_texts.append(t)
        facts["texts"] = kept_texts
        facts["text_present"] = bool(facts["texts"])

    # Manga nahi hai to speech bubble nahi hoga
    if stype != "manga":
        kept_objs = []
        for o in facts.get("objects") or []:
            oname = str(o.get("name", "") if isinstance(o, dict) else o).lower()
            if "speech bubble" not in oname:
                kept_objs.append(o)
        facts["objects"] = kept_objs

    # Layout me resolution ghus gaya hai to saaf karo
    layout = facts.get("layout") or {}
    if isinstance(layout, dict):
        facts["layout"] = {
            k: ("" if re.fullmatch(r"\d+x\d+", str(v).strip()) else v)
            for k, v in layout.items()
        }

    # Generic summary ko sach mat mano
    if re.fullmatch(r"[\w\s-]+ image \(\d+x\d+px\)", str(facts.get("summary", "")).strip(), re.I):
        facts["summary"] = ""
        facts["extract_pending"] = True

    # Global color list ko object ka color mat bano; region_colors() use karo
    facts.pop("confidence", None)
    facts.pop("overall_confidence", None)
    return facts


def _color_name(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 40:
        return "black"
    if mn > 215:
        return "white"
    if mx - mn < 25:
        return "gray"
    if r >= g and r >= b:
        return "orange" if g > 90 else "red"
    if g >= r and g >= b:
        return "yellow" if r > 150 else "green"
    return "cyan" if g > 130 else ("purple" if r > 90 else "blue")


def region_colors(path):
    """Center ka color alag, background corners ka alag.
    Isi se 'jacket orange or green' wali galti rukegi."""
    from PIL import Image
    im = path.convert("RGB") if isinstance(path, Image.Image) else Image.open(path).convert("RGB")
    w, h = im.size

    def top_colors(box):
        x1, y1, x2, y2 = box
        box_clean = (min(w - 1, max(0, x1)), min(h - 1, max(0, y1)), max(1, min(w, x2)), max(1, min(h, y2)))
        crop = im.crop(box_clean).resize((64, 64))
        names = Counter(_color_name(r, g, b) for r, g, b in crop.getdata())
        return [c for c, _ in names.most_common(3)]

    bg_top_l = top_colors((0, 0, max(1, w // 5), max(1, h // 5)))
    bg_top_r = top_colors((max(0, 4 * w // 5), 0, w, max(1, h // 5)))
    bg_dedup = list(dict.fromkeys(bg_top_l + bg_top_r))
    return {
        "center": top_colors((w // 3, h // 3, max(w // 3 + 1, 2 * w // 3), max(h // 3 + 1, 2 * h // 3))),
        "background": bg_dedup,
    }


def route_v7(question, has_caption):
    """Return: live_vision / caption_answer / identity_search / json_answer
    Format lock: JSON sirf tab jab user ne JSON manga ho."""
    if wants_json(question):
        return "json_answer"
    q = (question or "").lower()
    if any(k in q for k in IDENTITY_WORDS):
        return "identity_search"
    if any(k in q for k in VISUAL_WORDS):
        return "live_vision"      # DB JSON bypass, image seedha dekho
    if not has_caption:
        return "live_vision"
    return "caption_answer"       # fast, model swap nahi


_NO_JSON_PAT = re.compile(
    r"\b(?:json\s+(?:mat|nahi|na|band|hatao|remove|skip|avoid)|"
    r"(?:mat|nahi|no|without|not|bina|never|avoid|dont|don't)\s+(?:do\s+)?json|"
    r"text\s+(?:form|format|mode)\s+(?:me|mein|do|chahiye)|"
    r"plain\s+text(?:\s+me)?)\b",
    re.I,
)


def wants_json(question):
    q = (question or "").lower()
    if "json" not in q:
        return False
    if _NO_JSON_PAT.search(q):
        return False
    return True


def _format_value_text(val):
    if val is None:
        return ""
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        s = val.strip()
        return "" if s.upper() == "NOT MENTIONED" else s
    if isinstance(val, list):
        items = [_format_value_text(x) for x in val]
        items = [x for x in items if x]
        return ", ".join(items)
    if isinstance(val, dict):
        parts = []
        for k, v in val.items():
            fv = _format_value_text(v)
            if fv:
                label = str(k).replace("_", " ").strip().capitalize()
                parts.append(f"{label}: {fv}")
        return "; ".join(parts)
    return str(val).strip()


def facts_to_readable_text(facts_or_text):
    """Convert image/media facts dict or raw JSON block into clean readable text (no raw {} JSON)."""
    if isinstance(facts_or_text, dict):
        data = facts_or_text
    else:
        raw = str(facts_or_text or "").strip()
        if not raw:
            return ""
        m = re.search(r"\[UNIVERSAL MEDIA JSON\]\s*(\{.*?\})\s*\[/UNIVERSAL MEDIA JSON\]", raw, re.DOTALL)
        if not m:
            m = re.search(r"\[IMAGE FACTS JSON\]\s*(\{.*?\})\s*\[/IMAGE FACTS JSON\]", raw, re.DOTALL)
        json_candidate = m.group(1) if m else raw
        data = None
        if json_candidate.lstrip().startswith("{"):
            try:
                parsed = json.loads(json_candidate)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None
        if data is None:
            # Strip raw JSON wrapper blocks if present so model doesn't copy them
            cleaned = re.sub(r"\[UNIVERSAL MEDIA JSON\].*?\[/UNIVERSAL MEDIA JSON\]", "", raw, flags=re.DOTALL)
            cleaned = re.sub(r"\[IMAGE FACTS JSON\].*?\[/IMAGE FACTS JSON\]", "", cleaned, flags=re.DOTALL)
            return cleaned.strip()

    lines = []
    cap = _format_value_text(data.get("caption") or data.get("summary") or data.get("summary_detail"))
    if cap:
        lines.append(f"Summary: {cap}")
    stype = _format_value_text(data.get("subject_type"))
    if stype:
        lines.append(f"Type: {stype}")
    traits = _format_value_text(data.get("traits"))
    if traits:
        lines.append(f"Key details: {traits}")
    texts = _format_value_text(data.get("texts") or data.get("ocr_text"))
    if texts:
        lines.append(f"Visible text: {texts}")
    persons = _format_value_text(data.get("persons"))
    if persons:
        lines.append(f"People/Character: {persons}")
    objs = _format_value_text(data.get("objects"))
    if objs:
        lines.append(f"Objects: {objs}")
    center_c = _format_value_text(data.get("center_colors"))
    bg_c = _format_value_text(data.get("background_colors"))
    cols = _format_value_text(data.get("colors"))
    if center_c or bg_c:
        c_parts = []
        if center_c:
            c_parts.append(f"center: {center_c}")
        if bg_c:
            c_parts.append(f"background: {bg_c}")
        lines.append(f"Colors: {', '.join(c_parts)}")
    elif cols:
        lines.append(f"Colors: {cols}")
    layout = _format_value_text(data.get("layout"))
    if layout:
        lines.append(f"Layout: {layout}")
    if str(stype).lower() == "diagram":
        for dk, lbl in (("clients", "Clients"), ("server", "Server"), ("frameworks", "Frameworks"), ("storage", "Storage"), ("arrows", "Flow/Arrows")):
            dv = _format_value_text(data.get(dk))
            if dv:
                lines.append(f"{lbl}: {dv}")
    tspec = _format_value_text(data.get("type_specific"))
    if tspec:
        lines.append(f"Details: {tspec}")
    nums = _format_value_text(data.get("numbers_in_image"))
    if nums:
        lines.append(f"Numbers visible: {nums}")
    ident = data.get("identity") or data.get("identity_guess")
    if isinstance(ident, dict):
        res_info = ident.get("result") if isinstance(ident.get("result"), dict) else {}
        id_name = _format_value_text(ident.get("name") or res_info.get("title"))
        if id_name:
            lines.append(f"Identity: {id_name}")
    missing = _format_value_text(data.get("missing_fields"))
    if missing:
        lines.append(f"Not clearly visible: {missing}")
    return "\n".join(lines).strip()


def ensure_text_response(text, allow_json=False):
    """If JSON was NOT requested, convert accidental raw JSON / fenced JSON into clear readable text."""
    raw = (text or "").strip()
    if not raw or allow_json:
        return raw

    fenced = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", raw, re.DOTALL | re.I)
    candidate = fenced.group(1).strip() if fenced else raw
    if not (candidate.startswith("{") or candidate.startswith("[")):
        return raw
    try:
        parsed = json.loads(candidate)
    except Exception:
        return raw

    if isinstance(parsed, dict):
        # Put direct answer/summary first, then clean bullet points for remaining fields
        skip_internal = {
            "schema_version", "version", "image_hash", "image_path", "file_type",
            "meta", "face_boxes", "bubble_box", "field_meta", "compressed_facts",
            "extract_pending", "vision_model", "has_face", "source", "missing",
            "confidence", "overall_confidence",
        }
        out_lines = []
        lead = ""
        for primary_k in ("answer", "response", "text", "summary", "caption"):
            v = _format_value_text(parsed.get(primary_k))
            if v:
                lead = v
                break
        if lead:
            out_lines.append(lead)
        for k, v in parsed.items():
            if k in skip_internal or k in ("answer", "response", "text", "summary", "caption"):
                continue
            fv = _format_value_text(v)
            if fv:
                label = str(k).replace("_", " ").strip().capitalize()
                out_lines.append(f"- {label}: {fv}")
        formatted = "\n".join(out_lines).strip()
        return formatted or facts_to_readable_text(parsed) or raw

    if isinstance(parsed, list):
        items = [f"- {_format_value_text(x)}" for x in parsed if _format_value_text(x)]
        return "\n".join(items).strip() or raw

    return raw


def identity_query(traits):
    return " ".join(traits or []).strip()


def verify_identity(search_text, traits):
    """Search result me naam ke saath traits match ho tabhi confirmed.
    Warna possible bolo, pakka mat bolo."""
    text = (search_text or "").lower()
    hits = sum(
        1 for t in (traits or [])
        if t.strip() and t.lower().split()[0] in text
    )
    return {"trait_hits": hits, "confirmed": hits >= 3}
