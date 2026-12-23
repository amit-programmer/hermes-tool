"""
File: services/universal_ingest.py
Universal Deep Ingest Pipeline (Image + Audio + Video):
Flow: Upload -> Hash check -> Normalize (<=1024px img / <=384px 6 frames) -> Deep Ingest ONCE
      -> Canonical Universal Rich JSON -> Save to Neon -> Unload Vision -> Qwen 1.5B answers all follow-ups in 1-3s!

Models used (strict single-slot CPU swap):
- Vision Ingest: Qwen2-VL-2B-Instruct GGUF (n_ctx=4096, n_threads=2, n_gpu_layers=0, 90s timeout, Semaphore=1)
- Audio Ingest: Whisper-Tiny INT8 CPU
"""
import io
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from services.dual_model_manager_safe import (
    VISION_CHAT_MAX_TOKENS,
    VISION_INGEST_TIMEOUT_SEC,
    VISION_MAX_TOKENS,
    VISION_TEMPERATURE,
    VISION_TIMEOUT_SEC,
    safe_dual_manager,
)
from services.image_analyzer import (
    _cap_image_size,
    analyze_image_pil_and_bgr,
    make_media_thumbnail_b64,
)
from services.universal_image_v4 import (
    build_vision_prompt,
    compress_facts,
    guess_type_hint,
    parse_json_safe,
    pixel_stats,
    second_pass_prompt,
    validate_and_fix,
)
from services.vision_engine_v5 import (
    analyze_image as v5_analyze_image,
    prepare_image as v5_prepare_image,
)
from services.vision_fix_v7 import clean_poisoned_json, region_colors as v7_region_colors
from services.patches_v6 import ocr_once
from services.video_analyzer import analyze_audio_bytes, analyze_video_bytes
from services.vision_pipeline import (
    classify_image_type,
    crop_image_for_field,
    detect_faces_and_style,
    image_hash,
    ocr_image,
    sanitize_vision_text,
    summarize_text_heavy_ocr,
    validate_depth_schema,
    validate_vision_output,
)

UNIVERSAL_VISION_PROMPT = """Inspect this image and return ONLY valid JSON with these keys:
{
  "type_style": {"subject_type": "character|illustration|photo|diagram|document|screenshot|logo|meme", "medium": "manga|anime|photo|diagram|digital", "shading": "ink hatching|flat|realistic"},
  "summary": "1 concise factual sentence (no repeated dots)",
  "summary_detail": "2-3 factual sentences covering scene, characters, objects, and composition",
  "persons": [{"id": 1, "position": "center", "face": {"expression": "calm", "emotion": "neutral"}, "hair": {"color": "black", "style": "topknot bun or short"}, "clothing": {"description": "not clearly visible", "color": "unknown"}, "mark": "none visible", "action": "pose or hand gesture", "accessories": "none visible"}],
  "objects": [{"name": "speech bubble", "position": "left", "count": 1}],
  "colors": ["black", "white"],
  "text_present": false,
  "texts": [],
  "layout": {"top": "", "left": "", "center": "", "right": "", "bottom": ""},
  "identity_guess": {"name": "", "series": "", "brand": "", "confidence": 0.0},
  "missing_fields": ["fields not clearly visible e.g. bubble_text, jacket_color"]
}
Rules: NEVER invent text, HTML, or dots. If text is blurry/illegible, set text_present=false and texts=[]."""


def needs_update(data: Optional[Dict[str, Any]], field: str) -> bool:
    """Return True if `field` is in missing_fields or its per-field confidence is < 0.6."""
    if not isinstance(data, dict) or not field:
        return False
    fn = str(field).lower()
    missing_set = {str(x).lower() for x in (data.get("missing_fields") or [])}
    if fn in missing_set:
        return True
    conf_map = data.get("confidence")
    if isinstance(conf_map, dict):
        if fn in conf_map:
            return float(conf_map.get(fn) or 0.0) < 0.6
        if isinstance(data.get("missing"), dict) and data["missing"].get(fn) is True:
            return True
    if isinstance(data.get("missing"), dict) and fn in data["missing"]:
        return bool(data["missing"][fn])
    fmeta = (data.get("field_meta") or {}).get(fn) or {}
    if isinstance(fmeta, dict) and fmeta:
        return bool(fmeta.get("missing")) or float(fmeta.get("confidence") or 0.0) < 0.6
    if "overall_confidence" in data:
        return float(data.get("overall_confidence") or 0.0) < 0.6
    return False


def add_new_data(
    data: Dict[str, Any], field: str, value: Any, confidence: float, source: str
) -> Dict[str, Any]:
    """Incrementally merge newly extracted field value/confidence/source and bump version."""
    fn = str(field)
    if fn == "hair" or fn == "mark" or fn == "action" or fn == "clothing" or fn == "accessories":
        persons = list(data.get("persons") or [])
        if not persons:
            persons = [{"id": 1, "position": "center"}]
        p0 = dict(persons[0]) if isinstance(persons[0], dict) else {"id": 1, "description": str(persons[0])}
        p0[fn] = value
        persons[0] = p0
        data["persons"] = persons
    elif fn == "weapon":
        objs = list(data.get("objects") or [])
        objs.append({"name": str(value)[:120], "position": "center", "count": 1})
        data["objects"] = objs
    elif fn == "character_name":
        ig = dict(data.get("identity_guess") or {})
        ig["name"] = str(value)[:120]
        ig["confidence"] = round(float(confidence), 2)
        data["identity_guess"] = ig
    else:
        data[fn] = value

    conf_dict = data.setdefault("confidence", {}) if isinstance(data.get("confidence"), dict) else {}
    conf_dict[fn] = round(float(confidence), 2)
    data["confidence"] = conf_dict

    src_dict = data.setdefault("source", {}) if isinstance(data.get("source"), dict) else {}
    src_dict[fn] = source
    data["source"] = src_dict

    miss_dict = data.setdefault("missing", {}) if isinstance(data.get("missing"), dict) else {}
    is_missing = float(confidence) < 0.6 or str(value).lower() in ("not visible", "not clearly visible", "none", "")
    miss_dict[fn] = is_missing
    data["missing"] = miss_dict

    missing_fields = list(data.get("missing_fields") or [])
    if not is_missing:
        missing_fields = [m for m in missing_fields if str(m).lower() != fn.lower()]
    elif fn not in missing_fields:
        missing_fields.append(fn)
    data["missing_fields"] = missing_fields

    fmeta = data.setdefault("field_meta", {})
    fmeta[fn] = {"value": value, "confidence": round(float(confidence), 2), "source": source, "missing": is_missing}

    new_ver = int(data.get("version") or 1) + 1
    data["version"] = new_ver
    if isinstance(data.get("meta"), dict):
        data["meta"]["version"] = new_ver
    return data


def _parse_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Safely extract JSON object from model output even if wrapped in code fences."""
    txt = (raw_text or "").strip()
    if not txt:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    candidate = fenced.group(1) if fenced else txt
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _dedup_str_list(*lists: List[Any], limit: int = 25) -> List[str]:
    out: List[str] = []
    seen = set()
    for lst in lists:
        for item in lst or []:
            s = str(item).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
                if len(out) >= limit:
                    return out
    return out


def render_universal_media_doc(
    universal_json: Dict[str, Any], header_lines: Optional[List[str]] = None
) -> str:
    """Format compact [UNIVERSAL MEDIA JSON] block (~370 chars / ~200-400 tokens, no bloated dump)."""
    lines = list(header_lines or [])
    compact_payload = dict(universal_json or {})
    for bulky in (
        "face_boxes", "bubble_box", "field_meta", "compressed_facts",
        "color_breakdown", "summary_detail", "source", "missing",
        "chunk_summary", "has_face", "meta",
    ):
        compact_payload.pop(bulky, None)
    lines.append("[UNIVERSAL MEDIA JSON]")
    lines.append(json.dumps(compact_payload, ensure_ascii=False, separators=(",", ":")))
    lines.append("[/UNIVERSAL MEDIA JSON]")
    return "\n".join(lines)


def _format_text_entry(t: Any) -> str:
    return str(t.get("text", "")) if isinstance(t, dict) else str(t)


def _format_obj_entry(o: Any) -> str:
    if isinstance(o, dict):
        pos = o.get("position") or ""
        cnt = o.get("count", 1)
        return f"{o.get('name', 'object')} ({pos}, x{cnt})".strip(" (,)")
    return str(o)


def render_image_facts_header(
    universal_json: Dict[str, Any],
    filename: str = "image",
    dims: str = "",
    size_kb: float = 0.0,
) -> List[str]:
    """Render clean human-readable [IMAGE FACTS] header aligned with v3 10-Section Depth JSON."""
    ts = universal_json.get("type_style") if isinstance(universal_json.get("type_style"), dict) else {}
    subj_type = universal_json.get("subject_type") or ts.get("subject_type") or "illustration"
    texts = [_format_text_entry(t) for t in (universal_json.get("texts") or []) if _format_text_entry(t)]
    persons = universal_json.get("persons") or []
    objects = [_format_obj_entry(o) for o in (universal_json.get("objects") or []) if _format_obj_entry(o)]
    colors = universal_json.get("colors") or []
    style = ts or universal_json.get("style") or {}
    missing = universal_json.get("missing_fields") or []
    vm = universal_json.get("vision_model", "baseline")
    ig = universal_json.get("identity_guess") or {}
    ov_conf = universal_json.get("overall_confidence")
    if ov_conf is None and isinstance(universal_json.get("confidence"), (int, float)):
        ov_conf = universal_json["confidence"]
    lines = [
        f"Image Document: `{filename}` ({dims or 'normalized'}, {size_kb:,} KB, v{universal_json.get('version', 1)}, engine={vm})",
        "[IMAGE FACTS]",
        "IMAGE ANALYSIS (v5 Vision Engine):",
    ]
    return lines


def _normalize_persons(raw_persons: Any, has_face: bool = False) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if isinstance(raw_persons, list):
        for idx, p in enumerate(raw_persons, start=1):
            if not isinstance(p, dict):
                out.append({
                    "id": idx, "position": "center",
                    "face": {"expression": str(p), "emotion": "neutral"},
                    "hair": {"color": "unknown", "style": "unknown"},
                    "clothing": {"description": "not clearly visible", "color": "unknown"},
                    "mark": "none visible", "action": "unknown", "accessories": "none visible",
                })
                continue
            out.append({
                "id": p.get("id", idx),
                "position": p.get("position", "center"),
                "face": p.get("face") if isinstance(p.get("face"), dict) else {"expression": str(p.get("face") or p.get("description") or "visible"), "emotion": "neutral"},
                "hair": p.get("hair", "unknown"),
                "clothing": p.get("clothing", "not clearly visible"),
                "mark": p.get("mark", "none visible"),
                "action": p.get("action", "unknown"),
                "accessories": p.get("accessories", "none visible"),
            })
    if not out and has_face:
        out.append({
            "id": 1, "position": "center",
            "face": {"expression": "visible", "emotion": "neutral"},
            "hair": {"color": "unknown", "style": "unknown"},
            "clothing": {"description": "not clearly visible", "color": "unknown"},
            "mark": "none visible", "action": "unknown", "accessories": "none visible",
        })
    return out


def _normalize_objects(raw_objs: List[Any], has_bubble: bool = False, extra_shape: str = "") -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in (raw_objs or []):
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            pos = str(item.get("position") or "center").strip()
            cnt = int(item.get("count") or 1)
        else:
            name = str(item).strip()
            pos = "left" if "bubble" in name.lower() else "center"
            cnt = 1
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append({"name": name, "position": pos, "count": cnt})
    if has_bubble and not any("bubble" in o["name"].lower() for o in out):
        out.append({"name": "speech bubble", "position": "left", "count": 1})
    if extra_shape and extra_shape not in ("", "no circle detected") and extra_shape.lower() not in seen:
        out.append({"name": extra_shape, "position": "center", "count": 1})
    return out


async def ingest_image_bytes(
    filename: str, file_bytes: bytes, size_kb: float = 0.0, defer_vl: bool = False
) -> Dict[str, Any]:
    """
    Universal Image Deep Ingest (3-Pass 10-Section Depth Pipeline + Validation Gate):
    - Pass 1 (Code): image_hash, dims/format, monochrome/is_colored + color %, Haar face_boxes, >2 char OCR gate
    - Pass 2 (Vision): type_style, summary (1-line + detail), persons, objects, identity_guess, missing_fields
    - Pass 3 (Cropped Vision/OCR): face crop (hair/mark/expression/action) & left bubble crop (2x OCR)
    """
    img_h = image_hash(file_bytes)
    pil_orig = Image.open(io.BytesIO(file_bytes))
    orig_w, orig_h = pil_orig.size
    img_format = pil_orig.format or "IMAGE"
    img_mode = pil_orig.mode

    # Save normalized image file path so v5 vision engine can crop/read cleanly without huge base64 prompts
    import asyncio as _asyncio
    import tempfile as _tf
    saved_img_path = ""
    try:
        thumb_dir = "/data/media_thumbs" if os.path.exists("/data") else os.path.join(".", "media_cache", "thumbs")
        os.makedirs(thumb_dir, exist_ok=True)
        saved_img_path = os.path.join(thumb_dir, f"{img_h}.jpg")
        if not os.path.exists(saved_img_path):
            pil_orig.convert("RGB").save(saved_img_path, format="JPEG", quality=92)
    except Exception:
        try:
            with _tf.NamedTemporaryFile(delete=False, suffix=".jpg") as tf_im:
                pil_orig.convert("RGB").save(tf_im.name, format="JPEG", quality=92)
                saved_img_path = tf_im.name
        except Exception:
            saved_img_path = ""

    # Pass 1: Code-only pixel truth + token-budget resize (<=736 screenshot / <=512 normal)
    stats = dict(pixel_stats(pil_orig))
    prelim_hint = guess_type_hint("", stats)
    text_heavy_hint = prelim_hint in ("screenshot", "document", "table", "code_screenshot") or float(stats.get("edge_density", 0)) > 0.08
    prep = v5_prepare_image(saved_img_path or pil_orig, mode="direct", text_heavy=text_heavy_hint)
    stats = dict(prep.get("stats") or stats)
    capped = _cap_image_size(pil_orig, stats.get("send_width", 896))
    face_info = detect_faces_and_style(capped)
    is_colored = stats["is_colored"] if stats.get("is_colored") is not None else (not bool(face_info["is_monochrome"]))
    is_monochrome = not is_colored
    has_face = bool(face_info["has_face"])

    # P0: Never run OCR twice or unconditionally on photos/anime/logos; use hash-cached ocr_once + dark-only invert
    ocr_words: List[str] = []
    def _run_ocr_view(invert_flag: bool, psm_val: int) -> str:
        s_txt, s_words = ocr_image(pil_orig, min_conf=55.0, invert=invert_flag, psm=psm_val)
        if s_words:
            ocr_words.extend(w for w in s_words if w not in ocr_words)
        return s_txt

    ocr_str = ocr_once(img_h, _run_ocr_view, stats, hint="screenshot" if text_heavy_hint else prelim_hint)
    base_facts = analyze_image_pil_and_bgr(capped, run_ocr=False)
    fj = base_facts.get("facts_json") or {}
    combined_ocr = ocr_str
    chunk_summary = summarize_text_heavy_ocr(combined_ocr) if len(combined_ocr) > 1500 else ""

    vl_thumb_uri = prep["data_uri"] or make_media_thumbnail_b64(capped, max_dim=896)
    chat_thumb_uri = vl_thumb_uri

    # Pass 2: Try Vision Engine v5 (MTMDChatHandler Q6_K_L + n_ctx=4096) unless ingest_vision_once was mocked
    hint = guess_type_hint(combined_ocr, stats)
    vl_prompt = build_vision_prompt(hint, chunk_summary or combined_ocr)
    vjson = None
    raw_vision_text = ""
    vision_ok = False
    vision_res: Dict[str, Any] = {"ok": False, "timed_out": False, "text": ""}

    # Respect mocked safe_dual_manager.ingest_vision_once in tests; defer slow VL on HTTP upload so first chat streams instantly like Gemini
    is_default_mgr_method = getattr(safe_dual_manager.ingest_vision_once, "__qualname__", "") == "DualModelManagerSafe.ingest_vision_once"
    if not defer_vl:
        if is_default_mgr_method and saved_img_path:
            try:
                def _v5_search(q: str) -> str:
                    try:
                        from services.web_both import search_both
                        return str((search_both(q) or {}).get("answer") or "")
                    except Exception:
                        return ""

                v5_res = await _asyncio.to_thread(
                    v5_analyze_image,
                    saved_img_path,
                    "Identify subject_type, visible elements, text, and colors.",
                    chunk_summary or combined_ocr,
                    "depth",
                    _v5_search,
                )
                if isinstance(v5_res, dict) and v5_res.get("facts"):
                    vjson = v5_res["facts"]
                    raw_vision_text = v5_res.get("answer") or v5_res.get("facts_compact") or ""
                    vision_ok = True
            except Exception:
                raw_vision_text = ""
                vjson = None
                vision_ok = False

        if not vision_ok:
            vision_res = await safe_dual_manager.ingest_vision_once(
                [vl_thumb_uri],
                vl_prompt,
                max_tokens=VISION_MAX_TOKENS,
                timeout_sec=VISION_INGEST_TIMEOUT_SEC,
                temperature=0.0,
            )
            raw_vision_text = sanitize_vision_text(validate_vision_output(vision_res.get("text", ""), ocr_words)) if vision_res.get("ok") else ""
            vjson = parse_json_safe(raw_vision_text) or None
            vision_ok = bool(vision_res.get("ok") and raw_vision_text)

    if vision_ok:
        v_ts = (vjson or {}).get("type_style") if isinstance((vjson or {}).get("type_style"), dict) else {}
        probe_check = {
            "summary": (vjson or {}).get("summary") or raw_vision_text,
            "persons": (vjson or {}).get("persons") or [],
            "subject_type": (vjson or {}).get("subject_type") or v_ts.get("subject_type") or "",
        }
        ok_probe, probe_reasons, _ = validate_depth_schema(probe_check, has_face=has_face)
        if any(r in probe_reasons for r in ("dot_slash_collapse", "prompt_or_html_leak")):
            vision_res2 = await safe_dual_manager.ingest_vision_once(
                [vl_thumb_uri],
                "Describe subject_type, summary, objects, colors, and visible text cleanly in 1 JSON object.",
                max_tokens=VISION_CHAT_MAX_TOKENS,
                timeout_sec=VISION_TIMEOUT_SEC,
                temperature=0.0,
            )
            rt2 = sanitize_vision_text(vision_res2.get("text", "")) if vision_res2.get("ok") else ""
            vj2 = parse_json_safe(rt2) or None
            if rt2 and validate_depth_schema({"summary": (vj2 or {}).get("summary") or rt2}, has_face=False)[0]:
                raw_vision_text, vjson, vision_ok = rt2, vj2, True
            else:
                raw_vision_text, vjson, vision_ok = "", None, False

    prelim_type = classify_image_type("", combined_ocr, fj)
    v_ts = (vjson or {}).get("type_style") if isinstance((vjson or {}).get("type_style"), dict) else {}
    raw_subj = str((vjson or {}).get("subject_type") or v_ts.get("subject_type") or "").strip().lower()
    if raw_subj in ("character", "photo", "illustration", "diagram", "document", "screenshot", "logo", "meme", "anime", "manga", "chart", "code_screenshot", "table", "product"):
        subj_type = raw_subj
    elif has_face:
        subj_type = "illustration" if is_monochrome else "photo"
    elif hint in ("screenshot", "diagram", "document", "table", "code_screenshot"):
        subj_type = hint
    elif prelim_type == "diagram":
        subj_type = "diagram"
    elif prelim_type == "text_heavy":
        subj_type = "document"
    elif prelim_type == "logo_banner" and not face_info["bubble_box"]:
        subj_type = "logo"
    elif face_info["bubble_box"]:
        subj_type = "illustration"
    else:
        subj_type = prelim_type

    # Code validation gate (fixes wrong diagram->screenshot, color lies, dup texts, numbers)
    pre_v4 = dict(vjson or {})
    pre_v4.setdefault("subject_type", subj_type)
    pre_v4.setdefault("type_specific", (vjson or {}).get("type_specific") or {})
    facts_v4 = validate_and_fix(pre_v4, combined_ocr, stats)
    subj_type = facts_v4["subject_type"] if facts_v4.get("subject_type") != "other" else subj_type

    persons = _normalize_persons(facts_v4.get("persons") or (vjson or {}).get("persons"), has_face=has_face)

    # Pass 3: Cropped detail passes (left bubble 2x OCR + face/hair/mark crop when face/person detected)
    bubble_words: List[str] = []
    if face_info["bubble_box"]:
        _, bubble_pil = crop_image_for_field(capped, "bubble_text", bubble_box=face_info["bubble_box"], upscale_2x=True)
        if bubble_pil is not None:
            _, bubble_words = ocr_image(bubble_pil, min_conf=55.0)
    if vision_ok and (has_face or persons):
        face_crop_uri, _ = crop_image_for_field(capped, "face", face_boxes=face_info["face_boxes"], upscale_2x=True)
        if face_crop_uri:
            f_res = await safe_dual_manager.ingest_vision_once(
                [face_crop_uri],
                'Inspect this face crop carefully. Return ONLY JSON: {"hair":"...","mark":"scar/stitches/glasses or none visible","expression":"...","action":"hand/pose"}',
                max_tokens=VISION_CHAT_MAX_TOKENS,
                timeout_sec=VISION_TIMEOUT_SEC,
                temperature=0.0,
            )
            if f_res.get("ok"):
                fjson = parse_json_safe(sanitize_vision_text(f_res.get("text", "")))
                if fjson and persons:
                    if fjson.get("hair"):
                        persons[0]["hair"] = fjson["hair"]
                    if fjson.get("mark"):
                        persons[0]["mark"] = fjson["mark"]
                    if fjson.get("action"):
                        persons[0]["action"] = fjson["action"]
                    if fjson.get("expression"):
                        persons[0]["face"] = {"expression": fjson["expression"], "emotion": fjson["expression"]}

    if subj_type == "diagram":
        ocr_raw_texts = fj.get("positioned_labels") or fj.get("labels") or ([] if not combined_ocr else [combined_ocr])
    else:
        ocr_raw_texts = facts_v4.get("texts") or ocr_words or bubble_words or ([] if not combined_ocr else [combined_ocr])
    final_str_texts = _dedup_str_list(ocr_raw_texts)
    structured_texts = [
        {"text": t, "position": ("left" if face_info["bubble_box"] else "center"), "confidence": 0.78}
        for t in final_str_texts
    ]
    text_present = bool(structured_texts)

    objects = _normalize_objects(
        facts_v4.get("objects") or (vjson or {}).get("objects") or [],
        has_bubble=bool(face_info["bubble_box"]),
        extra_shape=base_facts.get("shape", "") if subj_type == "logo" else "",
    )
    colors = (
        ["black", "white"]
        if is_monochrome
        else (facts_v4.get("colors") or stats.get("colors") or [])
    )
    vl_style = v_ts or ((vjson or {}).get("style") if isinstance((vjson or {}).get("style"), dict) else {})
    medium_val = vl_style.get("medium") or ("manga" if (subj_type in ("illustration", "character", "manga") and is_monochrome) else subj_type)
    shading_val = vl_style.get("shading") or ("ink hatching" if is_monochrome else "natural")
    type_style_obj = {
        "subject_type": subj_type,
        "medium": medium_val,
        "is_colored": bool(is_colored),
        "shading": shading_val,
        "background": stats.get("background") or base_facts.get("background", "unknown"),
    }

    missing_fields = list(dict.fromkeys(facts_v4.get("missing_fields") or (vjson or {}).get("missing_fields") or []))
    if not text_present and face_info["bubble_box"] and "bubble_text" not in missing_fields:
        missing_fields.append("bubble_text")
    if is_monochrome and persons and "jacket_color" not in missing_fields:
        missing_fields.append("jacket_color")
    ig_raw = (vjson or {}).get("identity_guess") if isinstance((vjson or {}).get("identity_guess"), dict) else {}
    identity_guess = {
        "name": str(ig_raw.get("name") or ""),
        "series": str(ig_raw.get("series") or ""),
        "brand": str(ig_raw.get("brand") or ""),
        "confidence": round(float(ig_raw.get("confidence") or 0.0), 2),
    }
    if subj_type in ("illustration", "character", "anime", "manga") and float(identity_guess["confidence"]) < 0.6 and "character_name" not in missing_fields:
        missing_fields.append("character_name")

    safe_fallback_summary = (
        f"{'Black-white ' if is_monochrome else ''}{subj_type} ({capped.width}x{capped.height}px)"
        + (", person/face visible" if has_face else "")
        + (", left speech bubble visible" if face_info["bubble_box"] else "")
    )
    summary_val = facts_v4.get("summary") or (
        raw_vision_text[:200]
        if (vision_ok and not vjson)
        else (chunk_summary[:220] if chunk_summary else safe_fallback_summary)
    )
    summary_detail = (vjson or {}).get("summary_detail") or f"{summary_val}. Medium: {medium_val} ({'black-white monochrome' if is_monochrome else 'colored'}). Shading: {shading_val}."

    raw_layout = (vjson or {}).get("layout")
    if isinstance(raw_layout, dict):
        layout_obj = {k: str(raw_layout.get(k) or "") for k in ("top", "left", "center", "right", "bottom")}
    else:
        layout_obj = {
            "top": "",
            "left": "speech bubble" if face_info["bubble_box"] else (", ".join(fj.get("clients") or []) if subj_type == "diagram" else ""),
            "center": str(raw_layout or ("character face/upper body" if has_face else (fj.get("server") if subj_type == "diagram" else f"{capped.width}x{capped.height}"))),
            "right": ", ".join(fj.get("storage") or []) if subj_type == "diagram" else "",
            "bottom": "",
        }

    overall_conf = round(0.84 if vjson else (0.70 if vision_ok else (0.58 if has_face else 0.52)), 2)
    pers_conf = 0.85 if (vision_ok and persons) else (0.62 if persons else 0.35)
    txt_conf = 0.85 if text_present else 0.30
    conf_map = {
        "overall": overall_conf,
        "summary": overall_conf,
        "persons": pers_conf,
        "objects": 0.80 if objects else 0.50,
        "texts": txt_conf,
        "bubble_text": txt_conf if face_info["bubble_box"] else 0.80,
        "style": 0.88 if is_monochrome else 0.72,
        "character_name": identity_guess["confidence"] or (0.75 if "character_name" not in missing_fields else 0.35),
        "jacket_color": 0.25 if is_monochrome else 0.70,
    }
    src_map = {
        "summary": "vision" if vision_ok else "ocr",
        "persons": "crop" if (vision_ok and has_face) else ("vision" if vision_ok else "code"),
        "objects": "vision" if vision_ok else "code",
        "texts": "ocr",
        "colors": "code",
        "style": "code" if is_monochrome else "vision",
    }
    miss_map = {k: (k in missing_fields or conf_map.get(k, 1.0) < 0.6) for k in ("summary", "persons", "texts", "bubble_text", "character_name", "jacket_color")}
    field_meta = {
        k: {"value": (summary_val if k == "summary" else (persons if k == "persons" else structured_texts)), "confidence": conf_map[k], "source": src_map.get(k, "code"), "missing": miss_map[k]}
        for k in ("summary", "persons", "texts")
    }

    reg_cols = v7_region_colors(capped)
    cached_id = None
    try:
        from services.neon_db import get_image_identity
        cached_id = get_image_identity(img_h)
    except Exception:
        cached_id = None

    meta_obj = {"filename": filename, "image_hash": img_h, "width": orig_w, "height": orig_h, "format": img_format, "version": 1, "background": stats.get("background", "unknown"), "visual_tokens": prep["visual_tokens"]}
    universal_json: Dict[str, Any] = {
        "schema_version": "v6",
        "image_hash": img_h,
        "image_path": saved_img_path,
        "version": 1,
        "file_type": "image",
        "meta": meta_obj,
        "subject_type": subj_type,
        "is_colored": bool(is_colored),
        "type_style": type_style_obj,
        "type_specific": facts_v4.get("type_specific") or {},
        "caption": str((vjson or {}).get("caption") or (summary_val if vision_ok else "")),
        "traits": list((vjson or {}).get("traits") or []),
        "ocr_text": combined_ocr,
        "center_colors": reg_cols["center"],
        "background_colors": reg_cols["background"],
        "identity": cached_id,
        "summary": summary_val,
        "summary_detail": summary_detail,
        "persons": persons,
        "objects": objects,
        "texts": structured_texts,
        "text_present": text_present,
        "colors": colors,
        "color_breakdown": {"background": type_style_obj["background"], "main_colors": colors, "center_colors": reg_cols["center"], "background_colors": reg_cols["background"]},
        "layout": layout_obj,
        "identity_guess": identity_guess,
        "numbers_in_image": facts_v4.get("numbers_in_image") or [],
        "percentages": facts_v4.get("percentages") or [],
        "missing_fields": missing_fields,
        "confidence": conf_map,
        "source": src_map,
        "missing": miss_map,
        "overall_confidence": overall_conf,
        "has_face": has_face,
        "face_boxes": face_info["face_boxes"],
        "bubble_box": face_info["bubble_box"],
        "field_meta": field_meta,
        "extract_pending": bool(defer_vl and not vision_ok),
        "vision_model": "Qwen2-VL-2B" if (vision_ok or defer_vl) else "baseline",
    }
    if chunk_summary:
        universal_json["chunk_summary"] = chunk_summary

    # Rule 2: Diagram fields ONLY when subject_type == 'diagram'
    if subj_type == "diagram":
        universal_json.update(
            {
                "clients": fj.get("clients") or [],
                "server": fj.get("server", "NOT MENTIONED"),
                "frameworks": fj.get("frameworks") or [],
                "storage": fj.get("storage") or [],
                "arrows": fj.get("arrows") or [],
                "specific_db": fj.get("specific_db", "NOT MENTIONED"),
                "specific_cloud": fj.get("specific_cloud", "NOT MENTIONED"),
                "labels": fj.get("labels") or [],
                "positioned_labels": fj.get("positioned_labels") or [],
            }
        )

    # Rule 5 Validation Gate + P1 Poison Cleanup before storing!
    ok_val, _val_reasons, universal_json = validate_depth_schema(universal_json, has_face=has_face)
    if not ok_val:
        if any(r in _val_reasons for r in ("dot_slash_collapse", "prompt_or_html_leak")):
            universal_json["summary"] = safe_fallback_summary
    universal_json = clean_poisoned_json(universal_json, ocr_text=combined_ocr)

    universal_json["compressed_facts"] = compress_facts(universal_json, max_chars=1600)

    header_lines = render_image_facts_header(
        universal_json,
        filename=filename,
        dims=f"{orig_w:,}x{orig_h:,}px (VL={min(896, max(capped.size))}px, {img_format}/{img_mode})",
        size_kb=size_kb,
    )
    extracted_text = render_universal_media_doc(universal_json, header_lines)
    return {
        "extracted_text": extracted_text,
        "summary": f"Image ({orig_w}x{orig_h}px, {img_format}, {universal_json['subject_type']})",
        "universal_json": universal_json,
        "metadata": {
            "width": orig_w,
            "height": orig_h,
            "normalized_width": capped.width,
            "normalized_height": capped.height,
            "format": img_format,
            "subject_type": universal_json["subject_type"],
            "vision_model": universal_json["vision_model"],
            "schema_version": "v6",
            "version": universal_json["version"],
            "visual_tokens": prep["visual_tokens"],
            "timed_out": bool(vision_res.get("timed_out")),
        },
        "_thumbnail_b64": chat_thumb_uri,
        "error": None,
    }


async def re_extract_only(
    field_name: str,
    img_source: Any,
    depth_json: Dict[str, Any],
    user_prompt: str = "",
) -> Tuple[Dict[str, Any], str]:
    """
    Rule 4 Targeted Update-on-Demand:
    Crops ONLY the region needed for `field_name`, runs targeted OCR/VL (max_tokens=120, temp=0),
    merges via add_new_data() with version += 1, and returns (updated_json, rendered_doc).
    """
    updated = json.loads(json.dumps(depth_json or {}))
    fn = (field_name or "summary").lower()
    ts = updated.get("type_style") if isinstance(updated.get("type_style"), dict) else {}

    # Short-circuit without model if monochrome image and user asks garment/jacket color
    if fn == "jacket_color" and ts.get("is_colored") is False:
        updated = add_new_data(updated, "jacket_color", "not visible (black-white monochrome image)", 0.3, "code")
        rendered = render_universal_media_doc(updated, render_image_facts_header(updated, filename="updated_image"))
        return updated, rendered

    crop_uri, crop_pil = crop_image_for_field(
        img_source,
        fn,
        face_boxes=updated.get("face_boxes"),
        bubble_box=updated.get("bubble_box"),
        upscale_2x=True,
    )

    if fn in ("bubble_text", "texts") and crop_pil is not None:
        c_ocr, c_words = ocr_image(crop_pil, min_conf=50.0)
        if c_ocr:
            existing_txts = [t.get("text") if isinstance(t, dict) else str(t) for t in (updated.get("texts") or [])]
            merged_strs = _dedup_str_list(existing_txts, c_words)
            updated["text_present"] = True
            updated["texts"] = [{"text": t, "position": "left", "confidence": 0.78} for t in merged_strs]
            updated = add_new_data(updated, "bubble_text", merged_strs, 0.78, "crop")
        elif crop_uri:
            vl_r = await safe_dual_manager.ingest_vision_once(
                [crop_uri],
                "Read ONLY clearly legible words inside this speech bubble crop. If too blurry or stylized, reply UNCLEAR.",
                max_tokens=VISION_CHAT_MAX_TOKENS,
                timeout_sec=VISION_TIMEOUT_SEC,
                temperature=0.0,
            )
            txt_ans = sanitize_vision_text(vl_r.get("text", "")) if vl_r.get("ok") else ""
            if txt_ans and "unclear" not in txt_ans.lower() and sum(1 for c in txt_ans if c.isalnum()) > 2:
                existing_txts = [t.get("text") if isinstance(t, dict) else str(t) for t in (updated.get("texts") or [])]
                merged_strs = _dedup_str_list(existing_txts, [txt_ans[:80]])
                updated["text_present"] = True
                updated["texts"] = [{"text": t, "position": "left", "confidence": 0.68} for t in merged_strs]
                updated = add_new_data(updated, "bubble_text", merged_strs, 0.68, "crop")
            else:
                updated["text_present"] = False
                updated = add_new_data(updated, "bubble_text", "not visible", 0.35, "crop")
    elif crop_uri:
        focused_q = second_pass_prompt([fn], user_prompt or fn)
        vl_r = await safe_dual_manager.ingest_vision_once(
            [crop_uri],
            focused_q,
            max_tokens=VISION_CHAT_MAX_TOKENS,
            timeout_sec=VISION_TIMEOUT_SEC,
            temperature=0.0,
        )
        ans = sanitize_vision_text(vl_r.get("text", "")) if vl_r.get("ok") else ""
        if ans and validate_depth_schema({"summary": ans}, has_face=False)[0]:
            updated["vision_model"] = "Qwen2-VL-2B"
            is_missing_ans = any(m in ans.lower() for m in ("not clearly visible", "not visible"))
            updated = add_new_data(updated, fn, ans[:160], 0.35 if is_missing_ans else 0.78, "crop")

    _, _, updated = validate_depth_schema(updated, has_face=bool(updated.get("has_face")))
    rendered = render_universal_media_doc(
        updated, render_image_facts_header(updated, filename=(updated.get("meta") or {}).get("filename") or "updated_image")
    )
    return updated, rendered


async def ingest_audio_bytes(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    """Universal Audio Deep Ingest using existing Whisper-Tiny CPU."""
    aud = analyze_audio_bytes(file_bytes, filename)
    transcript = aud.get("transcript", "")
    lang = aud.get("language", "unknown")
    segs = aud.get("segments") or []

    timeline_parts = [f"{s['start']}-{s['end']}s: {s['text']}" for s in segs[:12]]
    universal_json: Dict[str, Any] = {
        "file_type": "audio",
        "summary": f"Audio ({filename}, language={lang}): {(transcript[:120] + '...') if len(transcript) > 120 else (transcript or 'no speech detected')}",
        "texts": [transcript] if transcript else [],
        "objects": [],
        "icons": [],
        "colors": [],
        "layout": f"audio track (language={lang})",
        "transcript": transcript,
        "language": lang,
        "segments": segs,
        "timeline": " | ".join(timeline_parts),
        "not_visible": ["visual frames (audio-only upload)"],
    }
    extracted_text = render_universal_media_doc(universal_json, [aud.get("extracted_text", "")])
    return {
        "extracted_text": extracted_text,
        "summary": aud.get("summary", f"Audio ({filename})"),
        "universal_json": universal_json,
        "metadata": aud.get("metadata", {"media_type": "Audio"}),
        "error": None,
    }


async def ingest_video_bytes(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    """
    Universal Video Deep Ingest:
    Step 1: Sample 1 frame per 2s (max 6 frames, 384px) + OCR/Color/Shape
    Step 2: Deep visual pass on sampled frames with Qwen2-VL-2B once (90s timeout -> immediate unload)
    Step 3: Whisper-Tiny audio transcription + timestamp segments
    Step 4: Merge into single canonical Universal JSON for Qwen 1.5B chat answers
    """
    vid = analyze_video_bytes(file_bytes, filename)
    frame_records = vid.pop("frame_records", [])
    thumb_b64 = vid.pop("thumbnail_b64", "")
    transcript = vid.pop("transcript", "")
    lang = vid.pop("audio_language", "unknown")
    segs = vid.pop("segments", [])

    frame_urls = [r.get("thumb_b64", "") for r in frame_records if r.get("thumb_b64")][:6]
    vjson: Optional[Dict[str, Any]] = None
    vision_timed_out = False
    if frame_urls:
        v_prompt = (
            "These are sequential video frames (2 sec apart, up to 6 frames). Return ONLY valid JSON with:\n"
            '{"summary":"1 line overall video visual summary","texts":["texts seen across frames"],'
            '"objects":["objects seen"],"icons":["logos/icons"],"colors":["dominant colors"],'
            '"layout":"visual sequence changes","timeline":"frame-by-frame chronological change","not_visible":[]}'
        )
        vres = await safe_dual_manager.ingest_vision_once(
            frame_urls, v_prompt, max_tokens=512, timeout_sec=VISION_TIMEOUT_SEC
        )
        vision_timed_out = bool(vres.get("timed_out"))
        if vres.get("ok"):
            vjson = _parse_json_object(vres.get("text", ""))

    frame_texts: List[str] = []
    frame_colors: List[str] = []
    frame_shapes: List[str] = []
    timeline_parts: List[str] = []
    for rec in frame_records:
        f = rec.get("facts") or {}
        ts = rec.get("time_s", 0.0)
        txt_val = f.get("text") or ""
        if txt_val:
            frame_texts.append(f"@{ts}s: {txt_val}")
        if f.get("background"):
            frame_colors.append(f"@{ts}s bg: {f['background']}")
        if f.get("shape") and f["shape"] != "no circle detected":
            frame_shapes.append(f"@{ts}s shape: {f['shape']}")
        timeline_parts.append(
            f"{ts}s: text={txt_val or 'none'}, bg={f.get('background', 'unknown')}, shape={f.get('shape', 'none')}"
        )

    audio_tl = [f"{s['start']}-{s['end']}s audio: {s['text']}" for s in segs[:8]]
    merged_timeline = " | ".join(
        ([vjson["timeline"]] if vjson and vjson.get("timeline") else [])
        + timeline_parts
        + audio_tl
    )

    universal_json: Dict[str, Any] = {
        "file_type": "video",
        "summary": (vjson or {}).get("summary") or vid.get("summary", f"Video ({filename})"),
        "texts": _dedup_str_list(frame_texts, (vjson or {}).get("texts") or []),
        "objects": _dedup_str_list((vjson or {}).get("objects") or [], frame_shapes),
        "icons": _dedup_str_list((vjson or {}).get("icons") or []),
        "colors": _dedup_str_list(frame_colors, (vjson or {}).get("colors") or []),
        "layout": (vjson or {}).get("layout") or f"{len(frame_records)} frames sampled every 2s",
        "transcript": transcript,
        "language": lang,
        "timeline": merged_timeline,
        "not_visible": _dedup_str_list(
            (vjson or {}).get("not_visible") or [],
            ["vision timed out (>90s)"] if vision_timed_out else [],
        ),
    }

    extracted_text = render_universal_media_doc(
        universal_json, [vid.get("extracted_text", "")]
    )
    out: Dict[str, Any] = {
        "extracted_text": extracted_text,
        "summary": vid.get("summary", f"Video ({filename})"),
        "universal_json": universal_json,
        "metadata": vid.get("metadata", {"media_type": "Video"}),
        "error": None,
    }
    if thumb_b64:
        out["_thumbnail_b64"] = thumb_b64
    return out
