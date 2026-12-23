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


def wants_json(question):
    return "json" in (question or "").lower()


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
