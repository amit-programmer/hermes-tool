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
    VISION_MAX_TOKENS,
    VISION_TEMPERATURE,
    VISION_TIMEOUT_SEC,
    safe_dual_manager,
)
from services.image_analyzer import (
    _cap_image_size,
    analyze_image_pil_and_bgr,
    format_image_facts,
    make_media_thumbnail_b64,
)
from services.video_analyzer import analyze_audio_bytes, analyze_video_bytes
from services.vision_pipeline import (
    build_vision_prompt_for_type,
    classify_image_type,
    ocr_image,
    summarize_text_heavy_ocr,
    validate_vision_output,
)

UNIVERSAL_VISION_PROMPT = """Analyze this visual input deeply and accurately. Return ONLY valid JSON with these keys:
{
  "summary": "1 concise sentence describing what is shown",
  "texts": ["every visible text string with its position e.g. Title - top"],
  "objects": ["visible physical objects or diagram boxes"],
  "icons": ["logos, icons, shapes, symbols visible"],
  "colors": ["background color", "main text/foreground colors"],
  "layout": "spatial layout across top, left, center, right, bottom",
  "not_visible": ["specific DB, cloud provider, font name, or details NOT shown"]
}
Never guess text, names, or brands that are not clearly visible."""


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
    Universal Image Deep Ingest:
    1. Resize <= 1024px
    2. Run deterministic 4-layer baseline (OCR + Color + Circle/Gap + Logos)
    3. Run Qwen2-VL-2B once (90s timeout, Semaphore=1, immediate unload)
    4. Merge into canonical Universal JSON for 1-3s follow-ups via Qwen 1.5B
    """
    pil_orig = Image.open(io.BytesIO(file_bytes))
    orig_w, orig_h = pil_orig.size
    img_format = pil_orig.format or "IMAGE"
    img_mode = pil_orig.mode

    capped = _cap_image_size(pil_orig, 1024)
    base_facts = analyze_image_pil_and_bgr(capped)
    ocr_str, ocr_words = ocr_image(pil_orig)
    combined_ocr = ocr_str or base_facts.get("text", "")
    fj = base_facts.get("facts_json") or {}
    img_type = classify_image_type("", combined_ocr, fj)
    chunk_summary = summarize_text_heavy_ocr(combined_ocr) if len(combined_ocr) > 1500 else ""

    thumb_uri = make_media_thumbnail_b64(capped, max_dim=1024)
    small_thumb_uri = make_media_thumbnail_b64(capped, max_dim=384)

    typed_prompt = build_vision_prompt_for_type(
        img_type,
        user_prompt="Return ONLY valid JSON with summary, texts, objects, icons, colors, layout, not_visible.",
        ocr_text=chunk_summary or combined_ocr,
    )
    vision_res = await safe_dual_manager.ingest_vision_once(
        [thumb_uri],
        typed_prompt,
        max_tokens=VISION_MAX_TOKENS,
        timeout_sec=VISION_TIMEOUT_SEC,
        temperature=VISION_TEMPERATURE,
    )
    raw_vision_text = validate_vision_output(vision_res.get("text", ""), ocr_words) if vision_res.get("ok") else ""
    vjson = _parse_json_object(raw_vision_text) if raw_vision_text else None

    not_vis: List[str] = []
    if fj.get("specific_db") == "NOT MENTIONED":
        not_vis.append("specific database name (NOT MENTIONED)")
    if fj.get("specific_cloud") == "NOT MENTIONED":
        not_vis.append("specific cloud provider (NOT MENTIONED)")
    if fj.get("font_name") == "NOT MENTIONED":
        not_vis.append("exact font family name (NOT MENTIONED)")

    layout_str = " | ".join(
        part
        for part in (
            f"Left: {', '.join(fj.get('clients') or [])}" if fj.get("clients") else "",
            f"Center: {fj.get('server')}" if fj.get("server") and fj.get("server") != "NOT MENTIONED" else "",
            f"Right: {', '.join(fj.get('storage') or [])}" if fj.get("storage") else "",
            f"Shape: {base_facts.get('shape', '')}" if base_facts.get("shape") else "",
        )
        if part
    ) or base_facts.get("shape", "single graphic")

    universal_json: Dict[str, Any] = {
        "file_type": "image",
        "image_type": img_type,
        "summary": (vjson or {}).get("summary") or (chunk_summary[:260] if chunk_summary else f"Image ({capped.width}x{capped.height}px, {img_format}): {combined_ocr[:140] or base_facts.get('shape')}"),
        "texts": _dedup_str_list(fj.get("positioned_labels") or fj.get("labels") or [], (vjson or {}).get("texts") or []),
        "objects": _dedup_str_list(
            (vjson or {}).get("objects") or [],
            [base_facts.get("shape", "")] if base_facts.get("shape") not in ("", "no circle detected") else [],
        ),
        "icons": _dedup_str_list(
            base_facts.get("frameworks") or [],
            (vjson or {}).get("icons") or [],
        ),
        "colors": _dedup_str_list(
            [
                f"background: {base_facts.get('background', 'unknown')}",
                f"text color: {base_facts.get('text_color', 'unknown')}",
            ],
            fj.get("top3_colors") or [],
            (vjson or {}).get("colors") or [],
        ),
        "layout": (vjson or {}).get("layout") or layout_str,
        "transcript": "",
        "timeline": "",
        "chunk_summary": chunk_summary,
        "vision_model": "Qwen2-VL-2B" if vjson else "baseline",
        "not_visible": _dedup_str_list(not_vis, (vjson or {}).get("not_visible") or []),
        # Compatibility metadata for deterministic guards & code replication
        "title": fj.get("title", "NOT MENTIONED"),
        "labels": fj.get("labels") or [],
        "positioned_labels": fj.get("positioned_labels") or [],
        "arrows": fj.get("arrows") or [],
        "frameworks": fj.get("frameworks") or [],
        "background": base_facts.get("background", "unknown"),
        "text_color": base_facts.get("text_color", "unknown"),
        "shape": base_facts.get("shape", "unknown"),
        "font": base_facts.get("font", "unknown"),
        "specific_db": fj.get("specific_db", "NOT MENTIONED"),
        "specific_cloud": fj.get("specific_cloud", "NOT MENTIONED"),
        "font_name": fj.get("font_name", "NOT MENTIONED"),
    }

    facts_block = format_image_facts(base_facts)
    header_lines = [
        f"### Image Document: `{filename}`",
        f"- **Dimensions:** {orig_w:,} x {orig_h:,} px (normalized {capped.width}x{capped.height}px) | **Format:** {img_format} ({img_mode}) | **File Size:** {size_kb:,} KB",
        f"- **Vision Engine:** {'Qwen2-VL-2B + 4-Layer Facts' if vjson else ('Timeout (>90s) - 4-Layer Baseline' if vision_res.get('timed_out') else '4-Layer OCR+Color+Shape Baseline')}",
        "",
        facts_block,
    ]
    extracted_text = render_universal_media_doc(universal_json, header_lines)
    return {
        "extracted_text": extracted_text,
        "summary": f"Image ({orig_w}x{orig_h}px, {img_format})",
        "universal_json": universal_json,
        "metadata": {
            "width": orig_w,
            "height": orig_h,
            "normalized_width": capped.width,
            "normalized_height": capped.height,
            "format": img_format,
            "vision_model": "Qwen2-VL-2B" if vjson else "baseline",
            "timed_out": bool(vision_res.get("timed_out")),
        },
        "_thumbnail_b64": small_thumb_uri,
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
