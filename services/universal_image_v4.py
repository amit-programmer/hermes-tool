"""
File: services/universal_image_v4.py
Universal image pipeline - kisi bhi image type ke liye.
Screenshot / diagram / document / chart / photo / anime-manga /
logo / meme / code screenshot / table-invoice - sab pe same flow.

3 jagah lagao:
1. Upload par:  stats = pixel_stats(path); hint = guess_type_hint(ocr, stats)
                vision ko build_vision_prompt(hint, ocr) bhejo
                facts = validate_and_fix(parse_json_safe(vision_out), ocr, stats)
                save karo: compress_facts(facts)   # 2597 token nahi, ~400 token
2. Chat par:    route = route_decision(has_image, user_prompt)
                # vision = vision hi jawab de, coding/nontech swap nahi
                # vision_then_coding = pehle extract, phir compressed facts coding ko
3. Jawab par:   prompt = build_answer_prompt(user_prompt, compressed_facts)
                flags = check_answer(answer, facts, ocr)  # invent hua to max 1 retry
"""
import json
import re
from collections import Counter

IMAGE_TYPES = [
    "screenshot", "diagram", "document", "chart", "photo",
    "anime", "manga", "illustration", "logo", "meme",
    "code_screenshot", "table", "product", "other",
]

# Type ke hisab se sirf ye extra hissa extract karo. Baki force mat karo.
TYPE_SPECIFIC = {
    "screenshot": ["ui_elements", "stats", "cards", "buttons", "inputs"],
    "diagram": ["nodes", "arrows", "clients", "server", "storage", "frameworks"],
    "document": ["headings", "paragraphs", "tables", "dates", "names"],
    "chart": ["chart_type", "axes", "series", "values", "legend"],
    "photo": ["persons", "objects", "place", "action"],
    "anime": ["characters", "outfit", "expression", "background"],
    "manga": ["characters", "panels", "bubble_text", "expression", "outfit"],
    "illustration": ["characters", "objects", "style", "background"],
    "logo": ["brand_text", "symbol", "tagline"],
    "meme": ["top_text", "bottom_text", "character", "emotion"],
    "code_screenshot": ["language", "code_text", "functions", "errors"],
    "table": ["columns", "rows", "totals", "dates"],
    "product": ["product_name", "price", "features", "brand"],
    "other": ["objects", "persons"],
}

CODE_GEN_WORDS = [
    "code likho", "code banao", "function banao", "implement karo",
    "script banao", "program banao", "write code", "create a function",
    "build this", "iska code do", "same bana do",
]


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


def pixel_stats(path):
    """Code se sach nikalo. Color/size model se mat pucho."""
    try:
        from PIL import Image
        im = path.convert("RGB") if isinstance(path, Image.Image) else Image.open(path).convert("RGB")
    except Exception:
        return {"width": 0, "height": 0, "is_colored": None,
                "colors": [], "background": "unknown", "send_width": 1024}
    w, h = im.size
    small = im.resize((128, 128))
    px = list(small.getdata())
    colored = sum(1 for r, g, b in px if max(r, g, b) - min(r, g, b) > 35)
    ratio = colored / max(len(px), 1)
    names = Counter(_color_name(r, g, b) for r, g, b in px)
    colors = [c for c, _ in names.most_common(6)]
    corners = [im.getpixel((min(2, max(0, w - 1)), min(2, max(0, h - 1)))),
               im.getpixel((max(0, w - 3), min(2, max(0, h - 1)))),
               im.getpixel((min(2, max(0, w - 1)), max(0, h - 3))),
               im.getpixel((max(0, w - 3), max(0, h - 3)))]
    avg = sum(sum(c) for c in corners) / 12
    return {
        "width": w, "height": h,
        "is_colored": ratio > 0.03,
        "color_ratio": round(ratio, 3),
        "colors": colors,
        "background": "dark" if avg < 90 else ("light" if avg > 180 else "mixed"),
        # Text-heavy image ko bada bhejo, photo ko chhota. Speed + sahi OCR.
        "send_width": 1280 if w > h else 1024,
    }


def guess_type_hint(ocr_text, stats):
    """Sirf hint hai, final type vision decide karega. Force kabhi mat karo."""
    t = (ocr_text or "").lower()
    words = len(t.split())
    if any(k in t for k in ["def ", "function ", "import ", "class ", "console.log"]):
        return "code_screenshot"
    if any(k in t for k in ["invoice", "qty", "amount", "total:", "gst"]):
        return "table"
    if any(k in t for k in ["client", "server", "api gateway", "load balancer",
                             "database", "architecture", "microservice"]):
        return "diagram"
    if any(k in t for k in ["followers", "dashboard", "settings", "login",
                             "search", "profile", "enter ", "sign in", "contributions"]):
        return "screenshot"
    if words > 120:
        return "document"
    if words <= 3:
        return "logo_or_photo_or_art"
    return "unknown"


def build_vision_prompt(hint, ocr_text):
    """Ek hi prompt har type ke liye. Example image ka data mat do, bias hota hai."""
    ocr = (ocr_text or "").strip()[:1500]
    return (
        "Look at the image and return ONLY valid JSON. No prose, no HTML.\n"
        "First decide subject_type from: " + ", ".join(IMAGE_TYPES) + ".\n"
        "Hint (may be wrong, verify yourself): " + str(hint) + "\n"
        "Keys: subject_type, summary, summary_detail, texts, persons, objects,\n"
        "colors, layout {top,left,center,right,bottom}, type_specific,\n"
        "identity_guess {name,series,brand,confidence}, missing_fields.\n"
        "type_specific me sirf apne type ke fields bharo: "
        + json.dumps(TYPE_SPECIFIC) + "\n"
        "Rules:\n"
        "- texts me raw text likho. Position/color jodna mana hai.\n"
        "- Numbers exact copy karo. 10.5k ko 105 mat banao.\n"
        "- Jo saaf nahi dikh raha, missing_fields me dalo. Invent mat karo.\n"
        "- Diagram nahi hai to arrows/clients/server mat banao.\n"
        "- Person nahi hai to persons=[] rakho.\n"
        "OCR text (madad ke liye, galat bhi ho sakta hai): " + ocr
    )


def parse_json_safe(text):
    if not text:
        return {}
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_SUFFIX = re.compile(
    r"\s*-\s*(top|left|center|right|bottom)\s*\([^)]*\)\s*$", re.I)


def _clean_texts(texts):
    out, seen = [], set()
    for item in texts or []:
        raw = item.get("text", "") if isinstance(item, dict) else str(item)
        raw = _SUFFIX.sub("", raw).strip()
        key = re.sub(r"[^a-z0-9@%]", "", raw.lower())
        if raw and key not in seen:
            seen.add(key)
            out.append(raw)
    return out[:40]


def validate_and_fix(facts, ocr_text, stats):
    """Model ki galti code se pakdo. Ye har type pe chalega."""
    facts = dict(facts or {})
    ocr = (ocr_text or "").lower()
    stype = str(facts.get("subject_type") or "other").strip().lower()
    if stype not in IMAGE_TYPES:
        stype = "other"
    # Vision galat type bole to OCR ke strong signal se sudharo.
    # Diagram tabhi rakho jab architecture wale shabd sach me ho.
    hint = guess_type_hint(ocr_text, stats)
    arch_words = ("client", "server", "api gateway", "load balancer",
                  "microservice", "architecture")
    if stype == "diagram" and not any(k in ocr for k in arch_words):
        if hint in ("screenshot", "document", "table", "code_screenshot"):
            stype = hint
    if stype == "other" and hint in IMAGE_TYPES:
        stype = hint
    facts["subject_type"] = stype

    # 1. Color ka sach pixel se, model se nahi
    facts["is_colored"] = stats.get("is_colored")
    if stats.get("is_colored") and set(c.lower() for c in (facts.get("colors") or []) if isinstance(c, str)) <= {"black", "white"}:
        facts["colors"] = stats.get("colors", [])
    elif facts.get("is_colored") is False and not facts.get("colors"):
        facts["colors"] = ["black", "white"]
    summary = str(facts.get("summary") or "")
    if stats.get("is_colored") and re.search(
            r"black[- ]white|monochrome|ink hatching", summary, re.I):
        summary = ""
    if not summary:
        summary = "%s image (%sx%spx)" % (
            stype, stats.get("width", "?"), stats.get("height", "?"))
        facts.setdefault("missing_fields", []).append("summary")
    facts["summary"] = summary

    # 2. Texts saaf karo, duplicate hatao
    facts["texts"] = _clean_texts(facts.get("texts"))
    if ocr and not facts["texts"]:
        facts["texts"] = _clean_texts((ocr_text or "").splitlines())

    # 3. Galat type ke fields hatao (screenshot me arrows nahi hote)
    spec = facts.get("type_specific") or {}
    if not isinstance(spec, dict):
        spec = {}
    if stype != "diagram":
        for k in ("arrows", "clients", "server", "storage"):
            spec.pop(k, None)
            facts.pop(k, None)
    # OCR me hai hi nahi to framework/entity par bharosa mat karo
    if ocr and isinstance(spec.get("frameworks"), list):
        spec["frameworks"] = [
            f for f in spec["frameworks"]
            if str(f).split("/")[0].strip().lower() in ocr]
    facts["type_specific"] = spec

    # 4. Numbers OCR se exact uthao, model ke number se cross-check ke liye
    facts["numbers_in_image"] = list(dict.fromkeys(
        m.strip() for m in re.findall(r"\d+(?:\.\d+)?(?:[ \t]*[kKmM%])?", ocr_text or "") if m.strip()
    ))[:30]

    # 5. Percentage validation
    pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", ocr_text or "")]
    facts["percentages"] = pcts

    # 6. Missing sach me likho
    missing = list(facts.get("missing_fields") or [])
    if not facts.get("persons") and stype in ("photo", "anime", "manga"):
        missing.append("persons")
    if not facts["texts"] and stype in ("screenshot", "document", "table"):
        missing.append("texts")
    facts["missing_fields"] = sorted(set(missing))
    facts["meta"] = {k: stats.get(k) for k in
                     ("width", "height", "background", "colors")}
    return facts


def compress_facts(facts, max_chars=1600):
    """Har turn me yahi bhejo. Poora JSON pin karne se context overflow hota hai."""
    keep = {k: facts.get(k) for k in (
        "subject_type", "is_colored", "summary", "summary_detail",
        "texts", "persons", "objects", "colors", "layout",
        "type_specific", "numbers_in_image", "percentages",
        "missing_fields") if facts.get(k) not in (None, "", [], {})}
    text = json.dumps(keep, ensure_ascii=False)
    while len(text) > max_chars and keep.get("texts"):
        keep["texts"] = keep["texts"][:-5]
        text = json.dumps(keep, ensure_ascii=False)
    return text[:max_chars]


def route_decision(has_image, user_prompt):
    """Image hai to vision lock. Swap hi sabse badi speed/context problem hai."""
    p = (user_prompt or "").lower()
    if has_image and any(k in p for k in CODE_GEN_WORDS):
        return "vision_then_coding"
    if has_image:
        return "vision"
    return "normal"


def build_answer_prompt(user_prompt, compressed_facts):
    """Format user jaisa rakho. Har jawab me JSON mat thopo — clear readable text do."""
    from services.vision_fix_v7 import facts_to_readable_text, wants_json

    facts_text = facts_to_readable_text(compressed_facts) if not wants_json(user_prompt) else str(compressed_facts)
    if not facts_text:
        facts_text = str(compressed_facts)
    return (
        "Image facts (sirf yahi sach hai):\n" + facts_text + "\n"
        "Question: " + str(user_prompt) + "\n"
        "Rules: Jawab sirf facts se clear, readable plain text (short sentences ya bullet points) me do. "
        "Raw JSON format kabhi mat do jab tak user explicitly JSON na maange. "
        "List mangi hai to list do, calculation manga hai to calculation dikhao. "
        "Fact nahi hai to bolo: image me nahi dikh raha. Number/name invent mat karo."
    )


def check_answer(answer, facts, ocr_text):
    """Invent pakdo. Sahi entity ko hallucination mat bolo - OCR+facts dono dekho."""
    source = (json.dumps(facts, ensure_ascii=False) + " " + (ocr_text or "")).lower()
    flags = []
    for raw_num in re.findall(r"\d+(?:\.\d+)?(?:[ \t]*[kKmM%])?", answer or ""):
        num = raw_num.strip()
        n = num.lower()
        try:
            value = float(re.sub(r"[^0-9.]", "", n) or 0)
        except ValueError:
            continue
        if value <= 10 or n in ("100", "100%"):  # list number / percentage sum
            continue
        if n.replace(" ", "") not in source.replace(" ", ""):
            flags.append("invented_number:" + num)
    if re.search(r"not clearly visible|mention nahi|nahi dikh", answer or "", re.I):
        if facts.get("texts") or facts.get("type_specific"):
            flags.append("refused_but_facts_exist")
    return flags  # flags hai to max 1 baar strict retry, loop nahi


def crop_boxes(width, height):
    """Missing field ke liye poori image dobara mat bhejo, sirf hissa bhejo."""
    w, h = int(width or 0), int(height or 0)
    return {
        "top": (0, 0, w, h // 3),
        "center": (0, h // 3, w, 2 * h // 3),
        "bottom": (0, 2 * h // 3, w, h),
        "left": (0, 0, w // 2, h),
        "right": (w // 2, 0, w, h),
    }


def second_pass_prompt(missing_fields, user_question):
    return (
        "Is crop ko dekho. Sirf ye missing cheezein dhundo: "
        + ", ".join(missing_fields or ["user ke sawal ka jawab"])
        + ". Sawal: " + str(user_question)
        + ". Saaf dikhe to exact value do, warna bolo: not clearly visible. "
          "Guess mat karo."
    )
