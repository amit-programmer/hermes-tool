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
from typing import Any, Dict, List, Optional

from PIL import Image

from services.dual_model_manager_safe import (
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
from services.video_analyzer import analyze_audio_bytes, analyze_video_bytes
from services.vision_pipeline import (
    classify_image_type,
    ocr_image,
    summarize_text_heavy_ocr,
    validate_vision_output,
)

UNIVERSAL_VISION_PROMPT = """Look carefully at this image. Return ONLY valid JSON with these exact keys:
{
  "subject_type": "character|photo|illustration|diagram|document|screenshot|logo|meme",
  "summary": "1-2 concise sentences describing what is visually shown",
  "persons": [{"description": "appearance/face/expression", "hair": "hair color & style", "clothing": "outfit details", "accessories": "weapon/glasses/bag/etc."}],
  "objects": ["visible physical objects, items, or weapons"],
  "colors": ["background color", "main visible foreground/outfit colors"],
  "text_present": true,
  "texts": ["ONLY clearly readable text strings with position, or [] if no readable text"],
  "layout": "where elements appear across top, left, center, right, bottom"
}
Rules: If no readable text exists, set "text_present": false and "texts": []. Never invent text, servers, or databases unless literally drawn."""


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
    """Format canonical [UNIVERSAL MEDIA JSON] block alongside human-readable lines."""
    lines = list(header_lines or [])
    lines.append("[UNIVERSAL MEDIA JSON]")
    lines.append(json.dumps(universal_json, ensure_ascii=False, indent=2))
    lines.append("[/UNIVERSAL MEDIA JSON]")
    return "\n".join(lines)


async def ingest_image_bytes(
    filename: str, file_bytes: bytes, size_kb: float = 0.0
) -> Dict[str, Any]:
    """
    Universal Image Deep Ingest (v2):
    1. Normalize image (<=512px for fast Qwen2-VL-2B encode + <=1024px for crisp OCR gate)
    2. VL-FIRST: Qwen2-VL-2B generates generic visual JSON (subject_type, persons, objects, colors, layout)
    3. OCR Gate: drop low-confidence (<65) / noise; if no readable text -> text_present=False, texts=[]
    4. Diagram fields (clients/server/frameworks/storage/arrows/db) attached ONLY if subject_type == 'diagram'
    """
    pil_orig = Image.open(io.BytesIO(file_bytes))
    orig_w, orig_h = pil_orig.size
    img_format = pil_orig.format or "IMAGE"
    img_mode = pil_orig.mode

    capped = _cap_image_size(pil_orig, 1024)
    # Strict OCR confidence gate (>=65) runs first as text ground truth
    ocr_str, ocr_words = ocr_image(pil_orig, min_conf=65.0)
    base_facts = analyze_image_pil_and_bgr(capped)
    combined_ocr = ocr_str or base_facts.get("text", "")
    fj = base_facts.get("facts_json") or {}
    chunk_summary = summarize_text_heavy_ocr(combined_ocr) if len(combined_ocr) > 1500 else ""

    # 512px VL image cuts CLIP encode time ~3x on CPU (avoids 44s+ timeout!)
    vl_thumb_uri = make_media_thumbnail_b64(capped, max_dim=512)
    chat_thumb_uri = make_media_thumbnail_b64(capped, max_dim=512)

    ocr_hint = chunk_summary or combined_ocr or "NONE (set text_present=false, texts=[])"
    vl_prompt = f"{UNIVERSAL_VISION_PROMPT}\nVerified OCR hint: {ocr_hint[:900]}"
    vision_res = await safe_dual_manager.ingest_vision_once(
        [vl_thumb_uri],
        vl_prompt,
        max_tokens=VISION_MAX_TOKENS,
        timeout_sec=VISION_INGEST_TIMEOUT_SEC,
        temperature=VISION_TEMPERATURE,
    )
    raw_vision_text = validate_vision_output(vision_res.get("text", ""), ocr_words) if vision_res.get("ok") else ""
    vjson = _parse_json_object(raw_vision_text) if raw_vision_text else None
    vision_ok = bool(vision_res.get("ok") and raw_vision_text)

    prelim_type = classify_image_type("", combined_ocr, fj)
    raw_subj = str((vjson or {}).get("subject_type") or "").strip().lower()
    if raw_subj in ("character", "photo", "illustration", "diagram", "document", "screenshot", "logo", "meme", "anime"):
        subj_type = "character" if raw_subj == "anime" else raw_subj
    elif prelim_type == "diagram":
        subj_type = "diagram"
    elif prelim_type == "text_heavy":
        subj_type = "document"
    elif prelim_type == "logo_banner":
        subj_type = "logo"
    else:
        subj_type = prelim_type

    # OCR-gated texts list: NEVER inject garbage lines into non-text illustrations
    if subj_type == "diagram":
        ocr_texts = fj.get("positioned_labels") or fj.get("labels") or ([] if not combined_ocr else [combined_ocr])
    else:
        ocr_texts = ocr_words or ([] if not combined_ocr else [combined_ocr])
    vl_texts = (vjson or {}).get("texts") or []
    # Keep VL texts only if OCR also passed text gate, or VL explicitly saw clear sign text while text_present is True
    final_texts = _dedup_str_list(ocr_texts, vl_texts if (ocr_texts or (vjson or {}).get("text_present") is True) else [])
    text_present = bool(final_texts)

    persons = (vjson or {}).get("persons") if isinstance((vjson or {}).get("persons"), list) else []
    objects = _dedup_str_list(
        (vjson or {}).get("objects") or [],
        [base_facts.get("shape", "")] if (subj_type == "logo" and base_facts.get("shape") not in ("", "no circle detected")) else [],
    )
    colors = _dedup_str_list(
        [
            f"background: {base_facts.get('background', 'unknown')}",
            f"text/foreground contrast: {base_facts.get('text_color', 'unknown')}",
        ],
        fj.get("top3_colors") or [],
        (vjson or {}).get("colors") or [],
    )

    fallback_summary = (
        raw_vision_text[:280]
        if (vision_ok and not vjson)
        else (chunk_summary[:260] if chunk_summary else f"Image ({capped.width}x{capped.height}px, {img_format}, type={subj_type})")
    )
    layout_default = " | ".join(
        part
        for part in (
            f"Left: {', '.join(fj.get('clients') or [])}" if (subj_type == "diagram" and fj.get("clients")) else "",
            f"Center: {fj.get('server')}" if (subj_type == "diagram" and fj.get("server") not in ("", "NOT MENTIONED", None)) else "",
            f"Right: {', '.join(fj.get('storage') or [])}" if (subj_type == "diagram" and fj.get("storage")) else "",
            f"Shape: {base_facts.get('shape', '')}" if (subj_type == "logo" and base_facts.get("shape")) else "",
        )
        if part
    ) or f"{capped.width}x{capped.height} visual layout"

    universal_json: Dict[str, Any] = {
        "schema_version": "v2",
        "file_type": "image",
        "subject_type": subj_type,
        "summary": (vjson or {}).get("summary") or fallback_summary,
        "persons": persons,
        "objects": objects,
        "colors": colors,
        "text_present": text_present,
        "texts": final_texts,
        "layout": (vjson or {}).get("layout") or layout_default,
        "vision_model": "Qwen2-VL-2B" if vision_ok else "baseline",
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

    header_lines = [
        f"### Image Document: `{filename}`",
        f"- **Dimensions:** {orig_w:,} x {orig_h:,} px (VL={min(512, max(capped.size))}px) | **Format:** {img_format} ({img_mode}) | **File Size:** {size_kb:,} KB",
        f"- **Vision Engine:** {'Qwen2-VL-2B' if vision_ok else ('Timeout - Baseline Fallback' if vision_res.get('timed_out') else 'OCR+Color Baseline Fallback')} | **Subject Type:** {subj_type}",
        "",
        "[IMAGE FACTS]",
        "IMAGE ANALYSIS (v2 VL + Strict OCR Gate):",
        f"subject_type: {subj_type}",
        f"summary: {universal_json['summary']}",
        f"text_present: {str(text_present).lower()}",
        f"texts: {', '.join(final_texts) if final_texts else 'NONE'}",
        f"colors: {', '.join(colors)}",
        f"objects: {', '.join(objects) if objects else 'see VL caption'}",
        f"persons: {json.dumps(persons, ensure_ascii=False) if persons else 'NONE'}",
        f"layout: {universal_json['layout']}",
    ]
    if subj_type == "diagram":
        header_lines.extend(
            [
                f"frameworks: {', '.join(universal_json.get('frameworks') or []) or 'NONE'}",
                f"arrows: {', '.join(universal_json.get('arrows') or []) or 'NONE'}",
            ]
        )

    extracted_text = render_universal_media_doc(universal_json, header_lines)
    return {
        "extracted_text": extracted_text,
        "summary": f"Image ({orig_w}x{orig_h}px, {img_format}, {subj_type})",
        "universal_json": universal_json,
        "metadata": {
            "width": orig_w,
            "height": orig_h,
            "normalized_width": capped.width,
            "normalized_height": capped.height,
            "format": img_format,
            "subject_type": subj_type,
            "vision_model": universal_json["vision_model"],
            "schema_version": "v2",
            "timed_out": bool(vision_res.get("timed_out")),
        },
        "_thumbnail_b64": chat_thumb_uri,
        "error": None,
    }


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
