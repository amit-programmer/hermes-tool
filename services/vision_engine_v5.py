"""
File: services/vision_engine_v5.py
Universal depth vision, ek hi jagah sab fix.

Purana vision flow hata ke ye lagao. UI / coding / nontech ko haath mat lagao.

Upload par (depth, ek baar):
    result = analyze_image(path, user_question, ocr_text=ocr, mode="depth",
                           search_fn=web_search)   # search_fn optional
    save: result["facts_compact"]                  # DB me yahi, poora JSON nahi
    jawab: result["answer"]

Follow-up par (fast):
    result = answer_followup(path, question, saved_facts, search_fn=web_search)

Env:
    VISION_MODEL_PATH    default Qwen2-VL-2B-Instruct-Q6_K_L.gguf
    VISION_MMPROJ_PATH   default mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf (falls back to f16 in bartowski repo if Q8_0 absent)
    VISION_N_CTX         default 4096
    VISION_THREADS       default 4
"""
import base64
import hashlib
import importlib
import io
import json
import math
import os
import re
import threading
import time
from collections import Counter

IMAGE_TYPES = [
    "screenshot", "diagram", "document", "chart", "photo", "anime",
    "manga", "illustration", "logo", "meme", "code_screenshot",
    "table", "product", "other",
]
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
# Har kaam ki alag setting. Ek setting sab pe = invent ya tuta JSON.
SAMPLING = {
    "direct":   dict(temperature=0.1, top_p=0.9, repeat_penalty=1.0, max_tokens=384),
    "describe": dict(temperature=0.3, top_p=0.9, repeat_penalty=1.0, max_tokens=512),
    "extract":  dict(temperature=0.0, top_p=0.9, repeat_penalty=1.0, max_tokens=640),
    "clues":    dict(temperature=0.1, top_p=0.9, repeat_penalty=1.0, max_tokens=320),
    "compose":  dict(temperature=0.1, top_p=0.9, repeat_penalty=1.0, max_tokens=384),
}
CODE_GEN_WORDS = [
    "code likho", "code banao", "function banao", "implement karo",
    "script banao", "write code", "iska code do", "same bana do",
]
IDENTITY_WORDS = ["kaun", "who", "character", "identify", "naam kya", "which anime"]

_MODEL_DIR = "/data/models" if os.path.exists("/data") else os.path.abspath("./models")
_VISION_REPO = os.getenv("QWEN2VL_REPO", "bartowski/Qwen2-VL-2B-Instruct-GGUF")

_LLM = None
_LOCK = threading.Lock()  # llama ek time par ek hi call. Queue yahi sambhalega.


def is_vision_loaded() -> bool:
    """True when v5 Vision LLM is currently resident in RAM."""
    return _LLM is not None


def unload_model() -> None:
    """Safely close C++ vision handle before releasing RAM for explicit coding swaps."""
    global _LLM
    with _LOCK:
        if _LLM is None:
            return
        close_fn = getattr(_LLM, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        _LLM = None


def _resolve_model_file(path_or_name: str, fallback_name: str = "") -> str:
    """Resolve local path, MODEL_DIR cache, or download from HF repo (with mmproj fallback)."""
    if os.path.exists(path_or_name):
        return path_or_name
    base = os.path.basename(path_or_name)
    in_dir = os.path.join(_MODEL_DIR, base)
    if os.path.exists(in_dir):
        return in_dir
    if fallback_name:
        fb_in_dir = os.path.join(_MODEL_DIR, os.path.basename(fallback_name))
        if os.path.exists(fb_in_dir):
            return fb_in_dir
    try:
        from huggingface_hub import hf_hub_download

        os.makedirs(_MODEL_DIR, exist_ok=True)
        try:
            hf_hub_download(repo_id=_VISION_REPO, filename=base, local_dir=_MODEL_DIR)
            if os.path.exists(in_dir):
                return in_dir
        except Exception:
            if fallback_name:
                fb_base = os.path.basename(fallback_name)
                hf_hub_download(repo_id=_VISION_REPO, filename=fb_base, local_dir=_MODEL_DIR)
                fb_path = os.path.join(_MODEL_DIR, fb_base)
                if os.path.exists(fb_path):
                    return fb_path
            raise
    except Exception as exc:
        raise FileNotFoundError("Vision file nahi mili: " + path_or_name) from exc
    raise FileNotFoundError("Vision file nahi mili: " + path_or_name)


# ---------- Model setup ----------
def load_model():
    """Lazy load, ek baar. Keepwarm ke liye dusra model load karke ise unload mat karo."""
    global _LLM
    if _LLM is not None:
        return _LLM
    with _LOCK:
        if _LLM is not None:
            return _LLM
        # Ensure any text model in safe_dual_manager is released cleanly before loading VL
        try:
            from services.dual_model_manager_safe import safe_dual_manager

            if safe_dual_manager.current is not None and safe_dual_manager.current_type != "vision":
                safe_dual_manager._unload_current_sync()
        except Exception:
            pass

        model_req = os.getenv("VISION_MODEL_PATH", "Qwen2-VL-2B-Instruct-Q6_K_L.gguf")
        mmproj_req = os.getenv("VISION_MMPROJ_PATH", "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf")
        model = _resolve_model_file(model_req)
        mmproj = _resolve_model_file(mmproj_req, fallback_name="mmproj-Qwen2-VL-2B-Instruct-f16.gguf")

        from llama_cpp import Llama

        lcf = importlib.import_module("llama_cpp.llama_chat_format")
        handler_cls = (
            getattr(lcf, "MTMDChatHandler", None)
            or getattr(lcf, "Qwen25VLChatHandler", None)
            or getattr(lcf, "Qwen2VLChatHandler", None)
        )
        if handler_cls is None:
            raise RuntimeError(
                "llama-cpp-python purana hai, MTMDChatHandler/Qwen2VL handler nahi mila. "
                "Naya version lagao."
            )
        try:
            handler = handler_cls(clip_model_path=mmproj, verbose=False)
        except TypeError:
            handler = handler_cls(mmproj_path=mmproj, verbose=False)

        _LLM = Llama(
            model_path=model,
            chat_handler=handler,
            n_ctx=int(os.getenv("VISION_N_CTX", "4096")),
            n_threads=int(os.getenv("VISION_THREADS", "4")),
            n_batch=512,
            flash_attn=False,
            verbose=False,
        )
        return _LLM


def route_decision(has_image, user_prompt):
    p = (user_prompt or "").lower()
    if has_image and any(k in p for k in CODE_GEN_WORDS):
        return "vision_then_coding"  # pehle extract, phir sirf facts coding ko
    if has_image:
        return "vision"              # swap nahi, vision hi jawab dega
    return "normal"


def image_hash(path):
    h = hashlib.sha256()
    if isinstance(path, (bytes, bytearray)):
        h.update(path)
        return h.hexdigest()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- Image taiyaar karo ----------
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


def pixel_stats(im):
    """Color ka sach code se. Model se mat pucho."""
    w, h = im.size
    px = list(im.resize((128, 128)).getdata())
    ratio = sum(1 for r, g, b in px
                if max(r, g, b) - min(r, g, b) > 35) / max(len(px), 1)
    colors = [c for c, _ in Counter(
        _color_name(r, g, b) for r, g, b in px).most_common(6)]
    return {"width": w, "height": h, "is_colored": ratio > 0.03,
            "colors": colors}


def visual_tokens(w, h):
    return math.ceil(w / 28) * math.ceil(h / 28)


def _resize_budget(im, max_side, max_tokens):
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    while scale > 0.25:
        nw, nh = max(28, int(w * scale)), max(28, int(h * scale))
        if visual_tokens(nw, nh) <= max_tokens:
            return im.resize((nw, nh))
        scale *= 0.9
    return im.resize((max(28, int(w * scale)), max(28, int(h * scale))))


def _to_data_uri(im, text_heavy=False):
    buf = io.BytesIO()
    if text_heavy:
        im.save(buf, format="PNG")
        mime = "image/png"
    else:
        im.save(buf, format="JPEG", quality=88)
        mime = "image/jpeg"
    return "data:%s;base64,%s" % (
        mime, base64.b64encode(buf.getvalue()).decode())


def _open_pil(source):
    from PIL import Image, ImageOps
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    if isinstance(source, (bytes, bytearray)):
        return ImageOps.exif_transpose(Image.open(io.BytesIO(source))).convert("RGB")
    if isinstance(source, str) and source.startswith("data:image/") and "," in source:
        b64 = source.split(",", 1)[1]
        return ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(b64)))).convert("RGB")
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")


def prepare_image(path, mode="direct", text_heavy=False):
    """Size type ke hisab se. Badi image = zyada token = aadha jawab."""
    im = _open_pil(path)
    stats = pixel_stats(im)
    if mode in ("character", "crop"):
        out = _resize_budget(im, 672, 576)
    else:
        out = _resize_budget(im, 896, 900)
    return {
        "data_uri": _to_data_uri(out, text_heavy=text_heavy),
        "stats": stats,
        "sent_size": out.size,
        "visual_tokens": visual_tokens(*out.size),
    }


def crop_data_uri(path, region="center", text_heavy=False):
    """Missing detail ke liye poori image nahi, sirf hissa."""
    im = _open_pil(path)
    w, h = im.size
    boxes = {
        "top": (0, 0, w, max(1, h // 3)),
        "center": (w // 6, h // 6, max(w // 6 + 1, 5 * w // 6), max(h // 6 + 1, 5 * h // 6)),
        "bottom": (0, 2 * h // 3, w, h),
        "left": (0, 0, max(1, w // 2), h),
        "right": (w // 2, 0, w, h),
    }
    crop = _resize_budget(im.crop(boxes.get(region, boxes["center"])), 672, 576)
    return _to_data_uri(crop, text_heavy=text_heavy)


# ---------- Vision call ----------
def call_vision(llm, prompt, task="direct", data_uri=None):
    """Saaf prompt: 2 line system, image, ek sawal. OCR/schema/history nahi."""
    if data_uri:
        content = [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": prompt},
        ]
    else:
        content = prompt
    messages = [
        {"role": "system", "content":
         "Answer only from the image. If not visible, say: not clearly visible."},
        {"role": "user", "content": content},
    ]
    with _LOCK:
        out = llm.create_chat_completion(messages, **SAMPLING[task])
    return (out["choices"][0]["message"]["content"] or "").strip()


def parse_json_safe(text):
    if not text:
        return {}
    text = re.sub(r"```(?:json)?", "", text).strip()
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return {}
    try:
        d = json.loads(text[s:e + 1])
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


# ---------- Validate ----------
def guess_type_hint(ocr_text):
    t = (ocr_text or "").lower()
    if any(k in t for k in ["def ", "function ", "import ", "class "]):
        return "code_screenshot"
    if any(k in t for k in ["invoice", "qty", "amount", "total:"]):
        return "table"
    if any(k in t for k in ["client", "server", "api gateway",
                             "load balancer", "microservice"]):
        return "diagram"
    if any(k in t for k in ["followers", "dashboard", "settings",
                             "login", "search", "profile", "contributions"]):
        return "screenshot"
    if len(t.split()) > 120:
        return "document"
    return "unknown"


_SUFFIX = re.compile(r"\s*-\s*(top|left|center|right|bottom)\s*\([^)]*\)\s*$", re.I)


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
    facts = dict(facts or {})
    ocr = (ocr_text or "").lower()
    stype = str(facts.get("subject_type") or "other").strip().lower()
    if stype not in IMAGE_TYPES:
        stype = "other"
    hint = guess_type_hint(ocr_text)
    arch = ("client", "server", "api gateway", "load balancer", "microservice")
    if stype == "diagram" and not any(k in ocr for k in arch):
        if hint in ("screenshot", "document", "table", "code_screenshot"):
            stype = hint
    if stype == "other" and hint in IMAGE_TYPES:
        stype = hint
    facts["subject_type"] = stype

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

    facts["texts"] = _clean_texts(facts.get("texts"))
    if ocr and not facts["texts"]:
        facts["texts"] = _clean_texts((ocr_text or "").splitlines())

    spec = facts.get("type_specific") or {}
    if not isinstance(spec, dict):
        spec = {}
    if stype != "diagram":
        for k in ("arrows", "clients", "server", "storage"):
            spec.pop(k, None)
            facts.pop(k, None)
    if ocr and isinstance(spec.get("frameworks"), list):
        spec["frameworks"] = [f for f in spec["frameworks"]
                              if str(f).split("/")[0].strip().lower() in ocr]
    facts["type_specific"] = spec
    facts["numbers_in_image"] = list(dict.fromkeys(
        m.strip() for m in re.findall(r"\d+(?:\.\d+)?(?:[ \t]*[kKmM%])?", ocr_text or "") if m.strip()
    ))[:30]
    facts["percentages"] = [float(x) for x in
                             re.findall(r"(\d+(?:\.\d+)?)\s*%", ocr_text or "")]

    missing = list(facts.get("missing_fields") or [])
    if not facts.get("persons") and stype in ("photo", "anime", "manga"):
        missing.append("persons")
    if not facts["texts"] and stype in ("screenshot", "document", "table"):
        missing.append("texts")
    facts["missing_fields"] = sorted(set(missing))
    return facts


def compress_facts(facts, max_chars=1600):
    keep = {k: facts.get(k) for k in (
        "subject_type", "is_colored", "summary", "summary_detail", "texts",
        "persons", "objects", "colors", "layout", "type_specific",
        "numbers_in_image", "percentages", "missing_fields", "identity",
    ) if facts.get(k) not in (None, "", [], {})}
    text = json.dumps(keep, ensure_ascii=False)
    while len(text) > max_chars and keep.get("texts"):
        keep["texts"] = keep["texts"][:-5]
        text = json.dumps(keep, ensure_ascii=False)
    return text[:max_chars]


def check_answer(answer, facts, ocr_text):
    source = (json.dumps(facts, ensure_ascii=False) + " " +
              (ocr_text or "")).lower().replace(" ", "")
    flags = []
    for raw_num in re.findall(r"\d+(?:\.\d+)?(?:[ \t]*[kKmM%])?", answer or ""):
        num = raw_num.strip()
        n = num.lower()
        try:
            value = float(re.sub(r"[^0-9.]", "", n) or 0)
        except ValueError:
            continue
        if value <= 10 or n in ("100", "100%"):
            continue
        if n.replace(" ", "") not in source:
            flags.append("invented_number:" + num)
    if re.search(r"not clearly visible|mention nahi|nahi dikh", answer or "", re.I):
        if facts.get("texts") or facts.get("type_specific"):
            flags.append("refused_but_facts_exist")
    return flags


# ---------- 3 pass ----------
def extract_facts(llm, prep, ocr_text):
    """Pass B: sirf data. OCR yahi milega, direct jawab me nahi."""
    hint = guess_type_hint(ocr_text)
    prompt = (
        "Return ONLY valid JSON. First decide subject_type from: "
        + ", ".join(IMAGE_TYPES) + ". Hint, may be wrong: " + hint + "\n"
        "Keys: subject_type, summary, summary_detail, texts, persons, "
        "objects, colors, layout, type_specific, missing_fields.\n"
        "type_specific me sirf apne type ke field: "
        + json.dumps(TYPE_SPECIFIC) + "\n"
        "texts me raw text, position/color mat jodo. Numbers exact copy karo. "
        "Jo saaf nahi, missing_fields me dalo. Diagram nahi hai to arrows mat banao.\n"
        "OCR, galat ho sakta hai, image hi sach hai: "
        + (ocr_text or "").strip()[:1200]
    )
    raw = call_vision(llm, prompt, "extract", prep["data_uri"])
    facts = parse_json_safe(raw)
    if not facts:  # ek retry, chhota schema. Loop nahi.
        raw = call_vision(
            llm,
            "Return ONLY JSON with keys: subject_type, summary, texts, "
            "persons, objects, colors, missing_fields.",
            "extract", prep["data_uri"])
        facts = parse_json_safe(raw)
    return validate_and_fix(facts, ocr_text, prep["stats"])


def identity_clues(llm, path, search_fn=None):
    """Character: pehle clues, phir search verify. Guess ko sach mat bolo."""
    uri = crop_data_uri(path, "center")
    raw = call_vision(
        llm,
        "Return ONLY JSON clues: hair, eyes, outfit, accessories, "
        "art_style, background_text, possible_name, confidence. "
        "Name pakka nahi hai to possible_name khali rakho, confidence low rakho.",
        "clues", uri)
    clues = parse_json_safe(raw)
    name = str(clues.get("possible_name") or "").strip()
    verified = False
    if name and search_fn:
        query = " ".join(str(clues.get(k) or "") for k in
                         ("hair", "outfit", "art_style")).strip()
        try:
            results = str(search_fn((name + " " + query).strip()) or "")
            verified = name.lower() in results.lower()
        except Exception:
            verified = False
    clues["verified_by_search"] = verified
    if not verified:
        clues["confidence"] = "low"
    return clues


def compose_answer(llm, question, facts):
    """Facts se jawab, wahi vision model, text mode. Dusra model nahi ayega."""
    prompt = (
        "Image facts, sirf yahi sach hai: " + compress_facts(facts) + "\n"
        "Question: " + str(question) + "\n"
        "Format question jaisa rakho. JSON manga hai to sirf user wali keys do. "
        "Calculation manga hai to calculation dikhao. "
        "Fact nahi hai to bolo: image me nahi dikh raha."
    )
    return call_vision(llm, prompt, "compose", data_uri=None)


def analyze_image(path, user_question, ocr_text="", mode="depth",
                  search_fn=None, llm=None):
    """
    mode=fast  : sirf direct jawab, sabse tez
    mode=depth : extract + validate + direct + cross-check + clues
    """
    llm = llm or load_model()
    timings = {}
    text_heavy = guess_type_hint(ocr_text) in (
        "screenshot", "document", "table", "code_screenshot")
    prep = prepare_image(path, "direct", text_heavy=text_heavy)
    facts, clues = {}, {}

    if mode == "depth":
        t = time.time()
        facts = extract_facts(llm, prep, ocr_text)
        timings["extract_s"] = round(time.time() - t, 1)

    # Pass A: user ka sawal seedha vision ko, bina OCR/schema/history
    task = "describe" if any(k in (user_question or "").lower() for k in
                             ["explain", "detail", "describe", "batao kya hai"]) else "direct"
    t = time.time()
    answer = call_vision(llm, str(user_question), task, prep["data_uri"])
    timings["direct_s"] = round(time.time() - t, 1)

    q = (user_question or "").lower()
    want_identity = any(k in q for k in IDENTITY_WORDS)
    if mode == "depth" and (want_identity or
                            facts.get("subject_type") in ("anime", "manga")):
        t = time.time()
        clues = identity_clues(llm, path, search_fn=search_fn)
        timings["clues_s"] = round(time.time() - t, 1)
        if clues:
            facts["identity"] = clues

    if want_identity and clues:
        name = clues.get("possible_name") or "pakka nahi ho raha"
        answer = (
            "Possible character: %s (confidence: %s, search verify: %s).\n"
            "Clues: baal %s, outfit %s, style %s." % (
                name, clues.get("confidence", "low"),
                "haan" if clues.get("verified_by_search") else "nahi",
                clues.get("hair", "?"), clues.get("outfit", "?"),
                clues.get("art_style", "?")))

    flags = check_answer(answer, facts, ocr_text) if facts else []
    if flags and facts and not want_identity:
        fixed = compose_answer(llm, user_question, facts)  # max 1 sudhar
        if not check_answer(fixed, facts, ocr_text):
            answer, flags = fixed, []
        else:
            flags = check_answer(fixed, facts, ocr_text)

    return {
        "answer": answer,
        "facts": facts,
        "facts_compact": compress_facts(facts) if facts else "",
        "identity": clues,
        "flags": flags,
        "route": route_decision(True, user_question),
        "visual_tokens": prep["visual_tokens"],
        "sent_size": prep["sent_size"],
        "timings": timings,
    }


def answer_followup(path, question, facts, ocr_text="",
                    search_fn=None, llm=None):
    """Pehle saved facts, detail missing ho tabhi vision crop. Har baar full run nahi."""
    llm = llm or load_model()
    if isinstance(facts, str):
        facts = parse_json_safe(facts)
    q = (question or "").lower()
    if any(k in q for k in IDENTITY_WORDS):
        return analyze_image(path, question, ocr_text, "depth",
                             search_fn=search_fn, llm=llm)
    answer = compose_answer(llm, question, facts or {})
    if re.search(r"nahi dikh|not clearly visible", answer, re.I):
        prep = prepare_image(path, "direct")
        direct = call_vision(llm, str(question), "direct", prep["data_uri"])
        if not re.search(r"nahi dikh|not clearly visible", direct, re.I):
            answer = direct
    return {"answer": answer, "facts": facts,
            "facts_compact": compress_facts(facts or {}),
            "flags": check_answer(answer, facts or {}, ocr_text),
            "route": "vision"}
