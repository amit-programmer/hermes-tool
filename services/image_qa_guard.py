"""
File: services/image_qa_guard.py
Deterministic Routing, Missing-Fact Guard, and Post-Generation Validation
for all 10 Image Question Types (Diagrams + Logos).
Prevents off-facts hallucinations (e.g. AWS, MongoDB, Amit, Deter, Font names)
and stops Python/HTML code from leaking into JSON or Diagram Q&A queries.
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

_UNIVERSAL_JSON_RE = re.compile(
    r"\[UNIVERSAL MEDIA JSON\]\s*(.*?)\s*\[/UNIVERSAL MEDIA JSON\]", re.DOTALL
)
_JSON_BLOCK_RE = re.compile(
    r"\[IMAGE FACTS JSON\]\s*(.*?)\s*\[/IMAGE FACTS JSON\]", re.DOTALL
)

_EXTERNAL_HALLUCINATION_TERMS = (
    "aws", "amazon web services", "azure", "gcp", "google cloud",
    "heroku", "vercel", "netlify", "digitalocean",
    "mongodb", "postgresql", "postgres", "mysql", "sqlite",
    "dynamodb", "cassandra", "oracle", "mariadb", "firebase", "supabase", "redis",
    "kafka", "kubernetes", "docker", "nginx", "graphql",
    "angular", "vue", "typescript", "spring boot",
    "amit", "deter", "arial", "roboto", "helvetica", "times new roman",
)

# Common English/Hinglish prose words that naturally appear capitalized in answers
_SAFE_PROSE_WORDS = {
    "image", "facts", "json", "background", "text", "color", "colors", "shape",
    "font", "bold", "thin", "regular", "left", "right", "center", "top", "bottom",
    "middle", "side", "gap", "circle", "arc", "gol", "kata", "hua", "hissa",
    "black", "white", "gray", "grey", "beige", "orange", "green", "red", "blue",
    "yellow", "purple", "cyan", "server", "database", "storage", "media", "mobile",
    "web", "app", "backend", "frontend", "client", "clients", "credit", "author",
    "framework", "frameworks", "arrow", "arrows", "diagram", "logo", "icon",
    "mention", "mentioned", "nahi", "haan", "yes", "not", "none", "only", "sirf",
    "somi", "main", "ye", "yeh", "iska", "isme", "upar", "neeche", "beech",
    "pehle", "baad", "aur", "hai", "hain", "tha", "the", "this", "that", "here",
    "note", "hex", "rgb", "px", "css", "html", "svg", "code", "file", "answer",
    "summary", "total", "title", "labels", "label", "design", "style", "clean",
    "simple", "clear", "complete", "closed", "open", "specific", "generic",
    "unknown", "data", "flow", "node", "nodes", "box", "boxes",
    "objects", "icons", "layout", "timeline", "transcript", "segments",
    "django", "laravel", "fastapi", "flask", "python", "react", "javascript",
    # Common English sentence-openers, verbs & transitions (never flag as proper nouns!)
    "observe", "determine", "based", "there", "they", "these", "those", "first",
    "second", "third", "next", "look", "looking", "shows", "showing", "contains",
    "displays", "features", "notice", "according", "overall", "however", "although",
    "since", "when", "while", "where", "with", "from", "into", "each", "both",
    "some", "many", "most", "also", "even", "thus", "therefore", "furthermore",
    "moreover", "additionally", "conclusion", "appearance", "hairstyle", "clothing",
    "accessories", "wearing", "character", "person", "photo", "document",
    "screenshot", "meme", "banner", "step", "part", "point", "points", "item",
    "items", "above", "below", "please", "sorry", "cannot", "unable", "sure",
    "answer", "question", "given", "provided", "visible", "visual", "seen",
    "ocr", "ui", "ux", "ai", "url", "db", "api", "png", "jpg", "jpeg", "webp",
    "manga", "anime", "illustration", "hatching", "ink", "monochrome", "sketch",
    "grayscale", "panel", "closeup", "topknot", "bun", "jacket", "coat", "weapon",
    "sword", "bubble", "speech", "action", "pose", "style", "medium", "shading",
    "unclear", "blurry", "clearly", "visibly", "covering", "mouth", "hand",
}


def extract_facts_json_from_doc(doc_text: str) -> Optional[Dict[str, Any]]:
    """Parse canonical [UNIVERSAL MEDIA JSON] or [IMAGE FACTS JSON] block out of active doc_text."""
    if not doc_text:
        return None
    for pat in (_UNIVERSAL_JSON_RE, _JSON_BLOCK_RE):
        m = pat.search(doc_text)
        if m:
            try:
                parsed = json.loads(m.group(1).strip())
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return None


def is_stale_media_cache(ext_txt: str, doc_type: str = "") -> bool:
    """Fix 5 & Rule P1: Invalidate cached/Neon image entries built with baseline or pre-v6 schema so poisoned v5 rows are ignored."""
    txt = ext_txt or ""
    dt = (doc_type or "").lower()
    if dt == "image" or "[IMAGE FACTS]" in txt or "Image Document:" in txt[:250]:
        if '"vision_model":"baseline"' in txt or '"vision_model": "baseline"' in txt:
            return True
        if '"schema_version":"v6"' not in txt and '"schema_version": "v6"' not in txt:
            return True
    return False


def classify_question_type(prompt: str) -> str:
    """Classify image question type for f'{image_hash}:{question_type}' cache scoping."""
    p = (prompt or "").lower()
    if "json" in p:
        return "json_schema"
    if any(k in p for k in ("bubble", "likha", "speech", "text", "read")):
        return "bubble_text"
    if any(k in p for k in ("character", "series", "naam", "name", "kaun hai")):
        return "character"
    if any(k in p for k in ("hair", "mark", "action", "pose", "hand", "mouth")):
        return "hair_action"
    if any(k in p for k in ("medium", "color", "colour", "shading", "style", "manga")):
        return "style_medium"
    if any(k in p for k in ("jacket", "cloth", "kapde", "shirt", "coat", "weapon", "sword")):
        return "clothing_weapon"
    if is_image_code_build_request(p):
        return "code_build"
    return "general"


def detect_triggered_update_field(
    prompt: str, depth_json: Optional[Dict[str, Any]]
) -> Optional[str]:
    """
    Rule 4 Update Trigger: Return the single field name to re-extract ONLY when:
    - requested field is in missing_fields
    - depth confidence < 0.6 or field_meta[field].missing / confidence < 0.6
    - user explicitly says answer was wrong ('galat', 'wrong', 'dobara check')
    """
    if not isinstance(depth_json, dict):
        return None
    p = (prompt or "").lower()
    field_map = (
        ("bubble_text", ("bubble", "likha", "speech text", "text kya")),
        ("hair", ("hair", "hairstyle", "baal")),
        ("mark", ("mark", "scar", "stitches", "nishan", "forehead", "til")),
        ("jacket_color", ("jacket color", "jacket ka color", "shirt color", "coat color", "kapde ka color")),
        ("clothing", ("jacket", "cloth", "kapde", "shirt", "coat", "outfit", "pehna")),
        ("weapon", ("weapon", "sword", "gun", "hathiyar")),
        ("action", ("action", "pose", "kya kar raha", "hand")),
        ("style", ("medium", "shading", "style")),
        ("character_name", ("character name", "character ka naam", "series", "kaun hai", "who is", "naam", "name")),
    )
    detected_field: Optional[str] = None
    for fname, kws in field_map:
        if any(k in p for k in kws):
            detected_field = fname
            break

    ts = depth_json.get("type_style") if isinstance(depth_json.get("type_style"), dict) else {}
    if detected_field == "jacket_color" and ts.get("is_colored") is False:
        return None

    missing_set = {str(x).lower() for x in (depth_json.get("missing_fields") or [])}
    conf_raw = depth_json.get("confidence")
    if isinstance(conf_raw, dict):
        field_conf = conf_raw.get(detected_field or "")
        overall_conf = float(depth_json.get("overall_confidence") or conf_raw.get("overall") or 0.75)
    else:
        field_conf = None
        overall_conf = float(conf_raw) if conf_raw is not None else float(depth_json.get("overall_confidence") or 0.75)
    fmeta = (depth_json.get("field_meta") or {}).get(detected_field or "") or {}
    miss_map = depth_json.get("missing") if isinstance(depth_json.get("missing"), dict) else {}
    explicit_wrong = any(k in p for k in ("galat", "wrong", "dobara check", "recheck"))

    if detected_field and (
        detected_field in missing_set
        or miss_map.get(detected_field) is True
        or (field_conf is not None and float(field_conf) < 0.6)
        or overall_conf < 0.6
        or fmeta.get("missing") is True
        or (isinstance(fmeta, dict) and fmeta and float(fmeta.get("confidence", 1.0)) < 0.6)
        or explicit_wrong
    ):
        return detected_field
    if overall_conf < 0.6 or explicit_wrong:
        return "summary"
    return None


def extract_requested_json_keys(prompt: str) -> List[str]:
    """
    Fix 6: Detect explicit JSON keys requested by the user across inline JSON,
    'keys: a, b, c, d, e, f', backticks, or numbered/bulleted lists. Returns [] if generic JSON requested.
    """
    raw = prompt or ""
    # 1. Inline JSON object example in prompt
    m_obj = re.search(r"\{([^{}]{3,400})\}", raw)
    if m_obj:
        keys = re.findall(r'"([a-zA-Z0-9_]+)"\s*:', m_obj.group(1))
        if keys:
            return list(dict.fromkeys(keys))

    # 2. Explicit 'keys: a, b, c...' or 'fields (...)' or '6 keys me: ...'
    m_list = re.search(
        r"(?:\d+\s+)?(?:keys|fields)(?:[^:\n.?!\(\[]{0,35})\s*[:=\-\(\[]\s*([^\n.?!\)\]]{2,260})",
        raw,
        re.IGNORECASE,
    )
    if m_list:
        part = re.sub(r"\b(?:only|sirf|and|aur|in|me|json|chahiye|format)\b", ",", m_list.group(1), flags=re.IGNORECASE)
        tokens = [t.strip(" \"'`()[]{}") for t in re.split(r"[,;/|\n]+", part)]
        keys = [re.sub(r"\s+", "_", t.lower()) for t in tokens if re.match(r"^[a-zA-Z][a-zA-Z0-9_\s]{0,30}$", t)]
        if keys:
            return list(dict.fromkeys(keys))

    # 3. Backticked key list when user asks for JSON with keys
    if "json" in raw.lower() and "key" in raw.lower():
        bt_keys = [
            re.sub(r"\s+", "_", k.strip().lower())
            for k in re.findall(r"`([a-zA-Z][a-zA-Z0-9_\s]{0,30})`", raw)
        ]
        if len(bt_keys) >= 2:
            return list(dict.fromkeys(bt_keys))

    # 4. Numbered items like '1. character 2. series ...'
    if "json" in raw.lower():
        num_keys = [
            re.sub(r"\s+", "_", k.strip().lower())
            for k in re.findall(r"(?:^|\s)\d+\.\s*([a-zA-Z][a-zA-Z0-9_]{1,30})\b", raw)
        ]
        if len(num_keys) >= 2:
            return list(dict.fromkeys(num_keys))

    return []


def validate_json_keys_strict(
    raw_output: str, requested_keys: List[str]
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Fix 6: Enforce exact requested JSON keys; reject extra or missing keys."""
    txt = (raw_output or "").strip()
    if not txt or not requested_keys:
        return False, None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    candidate = fenced.group(1) if fenced else txt
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    try:
        parsed = json.loads(candidate)
    except Exception:
        return False, None
    if not isinstance(parsed, dict):
        return False, None
    req_set = {k.strip() for k in requested_keys if k.strip()}
    got_set = set(parsed.keys())
    return got_set == req_set, parsed


def format_strict_json_answer(
    parsed: Optional[Dict[str, Any]],
    requested_keys: List[str],
    fallback_json: Optional[Dict[str, Any]] = None,
) -> str:
    """Render clean ```json output strictly limited to requested_keys."""
    src = parsed if isinstance(parsed, dict) else (fallback_json or {})
    out = {}
    for k in requested_keys:
        if k in src:
            out[k] = src[k]
        elif fallback_json and k in fallback_json:
            out[k] = fallback_json[k]
        else:
            out[k] = "not clearly visible"
    return "```json\n" + json.dumps(out, ensure_ascii=False, indent=2) + "\n```"


def is_image_json_request(prompt: str, doc_text: str = "") -> bool:
    """
    Type 6: User asks for JSON representation of the image/media ('JSON banao', 'JSON do').
    Must return pure Facts JSON, NOT Python/Flask code, and must stay False when user says 'json mat do' / 'text form me do'.
    """
    from services.vision_fix_v7 import wants_json

    p = (prompt or "").lower()
    if not wants_json(p):
        return False
    if any(k in p for k in ("express", "fastapi", "flask", "api endpoint", "route banao", "python script")):
        return False
    return bool(
        any(
            marker in (doc_text or "")
            for marker in (
                "[UNIVERSAL MEDIA JSON]",
                "[IMAGE FACTS]",
                "IMAGE ANALYSIS",
                "[IMAGE FACTS JSON]",
                "Image Document:",
                "[VIDEO FACTS]",
                "[AUDIO FACTS]",
            )
        )
    )


def is_image_code_build_request(prompt: str) -> bool:
    """
    Type 7: True ONLY when user explicitly asks to write code/HTML/CSS/SVG matching the image.
    Diagram questions mentioning 'database', 'server', 'json', 'backend' MUST stay False -> Qwen Q&A.
    """
    p = (prompt or "").lower()
    explicit_build_terms = (
        "html",
        "css",
        "svg",
        "code banao",
        "code do",
        "code likho",
        "give code",
        "write code",
        "build component",
        "react component",
        "is jaisa",
        "replicate",
        "webpage banao",
        "page banao",
        "python code",
        "js code",
    )
    if any(t in p for t in explicit_build_terms):
        return True
    if ("code" in p or "html" in p or "script" in p) and any(
        verb in p for verb in ("banao", "likho", "create", "generate", "make", "build", "write")
    ):
        return True
    return False


def format_image_json_response(facts_json: Optional[Dict[str, Any]], doc_text: str) -> str:
    """Type 6 deterministic answer: return ONLY clean generic v3 JSON (hide internal coords & non-diagram fields)."""
    if facts_json:
        cleaned = dict(facts_json)
        for internal_k in ("face_boxes", "bubble_box", "field_meta"):
            cleaned.pop(internal_k, None)
        if str(cleaned.get("subject_type") or cleaned.get("image_type") or "").lower() != "diagram":
            for diag_k in ("clients", "server", "frameworks", "storage", "arrows", "specific_db", "specific_cloud", "box_count", "labels", "positioned_labels"):
                cleaned.pop(diag_k, None)
            if isinstance(cleaned.get("type_specific"), dict):
                tspec = dict(cleaned["type_specific"])
                for dk in ("arrows", "clients", "server", "storage"):
                    tspec.pop(dk, None)
                cleaned["type_specific"] = tspec
        return "```json\n" + json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n```"
    fallback = {"raw_facts": (doc_text or "")[:1200]}
    return "```json\n" + json.dumps(fallback, ensure_ascii=False, indent=2) + "\n```"


def check_missing_fact_question(
    prompt: str, facts_json: Optional[Dict[str, Any]], doc_text: str = ""
) -> Optional[str]:
    """
    Type 8: Deterministically refuse to hallucinate unmentioned details
    (specific DB, specific cloud, font name) when absent from extracted image facts.
    """
    p = (prompt or "").lower()
    if is_image_code_build_request(p) or is_image_json_request(p, doc_text):
        return None
    fj = facts_json or {}
    doc_low = (doc_text or "").lower()

    if any(k in p for k in ("kaunsa db", "kaunsa database", "which db", "which database", "specific db", "database ka naam", "db name")):
        spec_db = fj.get("specific_db", "NOT MENTIONED")
        if spec_db == "NOT MENTIONED":
            return "Image me specific database ka naam mention nahi hai (sirf generic 'Database' likha hai)."

    if any(k in p for k in ("kaunsa cloud", "which cloud", "cloud provider", "aws", "azure", "gcp")):
        spec_cloud = fj.get("specific_cloud", "NOT MENTIONED")
        if spec_cloud == "NOT MENTIONED" and not any(c in doc_low for c in ("aws", "azure", "gcp")):
            return "Image me koi cloud provider (AWS/Azure/GCP) mention nahi hai."

    if any(k in p for k in ("font ka naam", "font name", "which font", "kaunsa font")):
        font_name = fj.get("font_name", "NOT MENTIONED")
        if font_name == "NOT MENTIONED":
            weight = fj.get("font", "unknown")
            return f"Image me exact font family ka naam mention nahi hai (visual weight: {weight})."

    ts = fj.get("type_style") if isinstance(fj.get("type_style"), dict) else {}
    colored_flag = fj.get("is_colored") if fj.get("is_colored") is not None else ts.get("is_colored")
    is_mono = (colored_flag is False) or (isinstance(fj.get("style"), dict) and fj["style"].get("color_scheme") == "black-white")
    asks_garment_color = any(k in p for k in ("jacket", "shirt", "coat", "kapde", "outfit", "dress")) and any(c in p for c in ("color", "colour", "rang"))
    asks_other_details = any(k in p for k in ("weapon", "sword", "gun", "hand", "action", "bubble", "hair", "mark", "series", "kaun hai"))
    if is_mono and asks_garment_color and not asks_other_details:
        return "Ye black-and-white (monochrome) image hai (is_colored: false), isliye jacket/kapdo ka asli color image se pata nahi chal sakta."

    return None


def validate_image_answer(
    answer: str, doc_text: str, user_prompt: str
) -> Tuple[bool, List[str]]:
    """
    Section E Validation: check that entity/tech/proper nouns in answer actually appear
    in extracted image facts or user prompt. Returns (is_valid, bad_words).
    """
    ans = (answer or "").strip()
    if not ans:
        return True, []

    grounded_corpus = f"{doc_text or ''}\n{user_prompt or ''}".lower()
    ans_low = ans.lower()
    bad_words: List[str] = []

    # 1. Catch known hallucinated external tech/cloud/DB/person terms absent from facts
    for term in _EXTERNAL_HALLUCINATION_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", ans_low):
            if not re.search(rf"\b{re.escape(term)}\b", grounded_corpus):
                # Allow clean explicit negation ("AWS mention nahi hai")
                neg_pat = rf"{re.escape(term)}[^.\n]{{0,35}}(?:nahi hai|not mentioned|missing|nahi diya)"
                if not re.search(neg_pat, ans_low):
                    bad_words.append(term.upper() if len(term) <= 4 else term.title())

    # 2. Catch unfamiliar proper nouns / ALL-CAPS acronyms absent from facts & prose whitelist.
    #    Skip sentence-initial Title-case words (commonly verbs/determiners like "Observe", "Based").
    for m_tok in re.finditer(r"\b(?:[A-Z][a-zA-Z]{2,}|[A-Z]{2,})\b", ans):
        tok = m_tok.group(0)
        low = tok.lower()
        if low in _SAFE_PROSE_WORDS or low in grounded_corpus:
            continue
        is_all_caps = tok.isupper() and len(tok) >= 2
        if not is_all_caps:
            prefix = ans[: m_tok.start()]
            # Sentence start or bullet/newline start -> ignore non-acronym capitalized words
            if not prefix or re.search(r"(?:^|[.!?\n:-]\s*)$", prefix):
                continue
        if tok not in bad_words:
            bad_words.append(tok)

    return len(bad_words) == 0, bad_words


def build_strict_image_regen_prompt(
    user_prompt: str, doc_text: str, bad_words: List[str]
) -> str:
    """Build strict anti-hallucination retry prompt when Section E validation flags ungrounded words."""
    banned = ", ".join(bad_words[:8])
    return (
        f"{user_prompt}\n\n"
        f"[STRICT FACTS RULE: Answer ONLY using [IMAGE FACTS] / [IMAGE FACTS JSON]. "
        f"NEVER mention or guess outside words like: {banned}. "
        f"If the asked detail is missing from facts, reply concisely: 'Image me mention nahi hai'.]"
    )


def build_grounded_fallback_answer(
    facts_json: Optional[Dict[str, Any]], doc_text: str, user_prompt: str
) -> str:
    """Deterministic facts-only answer used if LLM still hallucinates after retry."""
    fj = facts_json or extract_facts_json_from_doc(doc_text)
    if not fj:
        return "Image me sirf yehi extracted facts available hain:\n" + (doc_text or "")[:600]

    p = (user_prompt or "").lower()
    if any(k in p for k in ("color", "colour", "rang", "background")):
        return f"Background: {fj.get('background', 'unknown')}, Text color: {fj.get('text_color', 'unknown')}."
    if any(k in p for k in ("shape", "circle", "gol", "kata", "left", "right")):
        pos = ", ".join(fj.get("positioned_labels") or [])
        return f"Shape: {fj.get('shape', 'unknown')}" + (f" | Positions: {pos}" if pos else "")
    if any(k in p for k in ("arrow", "flow", "connect", "juda")):
        arrows = fj.get("arrows") or []
        return ("Arrows / relations: " + ", ".join(arrows)) if arrows else "Image me clear arrows mention nahi hain."
    if any(k in p for k in ("framework", "logo", "brand")):
        fws = fj.get("frameworks") or []
        return ("Frameworks / logos: " + ", ".join(fws)) if fws else "Image me koi specific framework logo mention nahi hai."

    labels = ", ".join(fj.get("labels") or []) or "koi text nahi"
    parts = [
        f"Labels: {labels}",
        f"Background: {fj.get('background', 'unknown')}, Text color: {fj.get('text_color', 'unknown')}",
        f"Shape: {fj.get('shape', 'unknown')}",
    ]
    if fj.get("arrows"):
        parts.append("Relations: " + ", ".join(fj["arrows"]))
    return " | ".join(parts)
