"""
File: services/image_analyzer.py
Deterministic OCR + Top-3 Color + Circle/Arc Gap + Font Weight Analyzer.
Used for both still images (<= 5MB) and sampled video frames (<= 384px).
Produces structured [IMAGE FACTS] so Qwen answers factually without hallucinating.
"""
import base64
import io
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except Exception:
    cv2 = None

try:
    import pytesseract
except Exception:
    pytesseract = None


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _rgb_label(rgb: Tuple[int, int, int]) -> str:
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 28:
        if lum < 45:
            return "black"
        if lum > 210:
            return "white"
        return "gray"
    if r >= g and r >= b:
        return "orange" if g > 110 and b < 90 else ("yellow" if g > 170 else "red")
    if g >= r and g >= b:
        return "cyan" if b > 150 else "green"
    return "purple" if r > 120 else "blue"


def _extract_colors_from_pil(pil_img: Image.Image) -> Dict[str, Any]:
    """Return background color, contrasting foreground/text color, and top 3 quantized colors."""
    small = pil_img.convert("RGB").resize((120, 120), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)

    # Border ring gives the most reliable background estimate
    top_edge = arr[0, :, :]
    bot_edge = arr[-1, :, :]
    left_edge = arr[:, 0, :]
    right_edge = arr[:, -1, :]
    border = np.concatenate([top_edge, bot_edge, left_edge, right_edge], axis=0)
    quant_border = ((border // 32) * 32 + 16).clip(0, 255)
    bg_bucket = Counter(map(tuple, quant_border.tolist())).most_common(1)[0][0]
    bg_mask = np.all(np.abs(border.astype(np.int16) - np.array(bg_bucket, dtype=np.int16)) <= 40, axis=1)
    if np.any(bg_mask):
        bg_rgb = tuple(int(v) for v in border[bg_mask].mean(axis=0))
    else:
        bg_rgb = tuple(int(v) for v in bg_bucket)
    # Snap near-pure black/white cleanly
    if max(bg_rgb) < 28:
        bg_rgb = (0, 0, 0)
    elif min(bg_rgb) > 228:
        bg_rgb = (255, 255, 255)

    # Top 3 quantized colors overall
    flat = arr.reshape(-1, 3)
    quant_flat = ((flat // 32) * 32 + 16).clip(0, 255)
    total_px = len(quant_flat) or 1
    top3_formatted: List[str] = []
    clusters: List[Tuple[Tuple[int, int, int], float]] = []
    for bucket, count in Counter(map(tuple, quant_flat.tolist())).most_common(3):
        mask = np.all(quant_flat == bucket, axis=1)
        mean_rgb = tuple(int(v) for v in flat[mask].mean(axis=0)) if np.any(mask) else bucket
        if max(mean_rgb) < 28:
            mean_rgb = (0, 0, 0)
        elif min(mean_rgb) > 228:
            mean_rgb = (255, 255, 255)
        pct = round((count / total_px) * 100)
        clusters.append((mean_rgb, pct))
        top3_formatted.append(f"{_rgb_label(mean_rgb)} {_rgb_to_hex(mean_rgb)} ({pct}%)")

    # Foreground color: cluster furthest in Euclidean RGB distance from bg_rgb
    bg_vec = np.array(bg_rgb, dtype=np.float32)
    fg_rgb = None
    best_dist = -1.0
    for rgb, _ in clusters:
        dist = float(np.linalg.norm(np.array(rgb, dtype=np.float32) - bg_vec))
        if dist > best_dist:
            best_dist = dist
            fg_rgb = rgb
    if fg_rgb is None or best_dist < 45:
        fg_rgb = (255, 255, 255) if sum(bg_rgb) < 380 else (0, 0, 0)

    return {
        "bg_rgb": bg_rgb,
        "bg_label": f"{_rgb_label(bg_rgb)} ({_rgb_to_hex(bg_rgb)})",
        "fg_rgb": fg_rgb,
        "fg_label": f"{_rgb_label(fg_rgb)} ({_rgb_to_hex(fg_rgb)})",
        "top3_str": ", ".join(top3_formatted),
        "is_dark_bg": (0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) < 115,
    }


def _extract_ocr_text_pil(pil_img: Image.Image) -> str:
    """Run Tesseract OCR across normal, inverted, and upscaled contrast views."""
    if pytesseract is None:
        return ""
    texts: List[str] = []
    try:
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        if max(w, h) < 420:
            scale = 2
            rgb_ocr = rgb.resize((w * scale, h * scale), Image.Resampling.BICUBIC)
        else:
            rgb_ocr = rgb

        views = [rgb_ocr, ImageOps.invert(rgb_ocr)]
        if cv2 is not None:
            gray = cv2.cvtColor(np.asarray(rgb_ocr), cv2.COLOR_RGB2GRAY)
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            views.append(Image.fromarray(otsu))
            views.append(Image.fromarray(255 - otsu))

        for view in views:
            try:
                raw = pytesseract.image_to_string(view, config="--psm 6") or ""
                cleaned = " ".join(raw.split()).strip()
                if cleaned and cleaned not in texts:
                    texts.append(cleaned)
            except Exception:
                pass
    except Exception:
        pass
    # Deduplicate substrings while preserving richest non-empty token
    joined = " | ".join(texts)
    return joined[:400]


def _detect_circle_gap_and_font(pil_img: Image.Image, is_dark_bg: bool) -> Tuple[str, str]:
    """
    Detect circular contour / open arc gap direction (left/right/top/bottom) and font stroke weight.
    Works cleanly via OpenCV contours + annular angular coverage analysis.
    """
    gray_pil = pil_img.convert("L")
    gray = np.asarray(gray_pil, dtype=np.uint8)
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return "image too small", "unknown"

    fg_mask = (gray > 140) if is_dark_bg else (gray < 115)
    fg_u8 = (fg_mask.astype(np.uint8)) * 255

    if cv2 is None:
        fg_ratio = float(fg_mask.mean())
        return ("foreground object present" if fg_ratio > 0.02 else "no clear shape"), "unknown"

    contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(30, (h * w) * 0.008)
    large_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    shape_desc = "no circle detected"
    center_xy: Optional[Tuple[float, float]] = None
    outer_r: float = 0.0

    # Try HoughCircles first for clean closed circles
    blurred = cv2.medianBlur(gray, 5)
    min_r = max(16, min(h, w) // 6)
    max_r = max(min_r + 12, int(min(h, w) * 0.49))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(30, min(h, w) // 3),
        param1=100,
        param2=40,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if large_contours:
        # Largest enclosing span often corresponds to the outer ring/arc even when cut
        ring_cnt = max(large_contours, key=lambda c: cv2.minEnclosingCircle(c)[1])
        (ecx, ecy), er = cv2.minEnclosingCircle(ring_cnt)
        # Verify annular density vs filled rectangle so we don't call plain text boxes a circle
        if er >= min_r:
            ys, xs = np.ogrid[:h, :w]
            dist = np.sqrt((xs - ecx) ** 2 + (ys - ecy) ** 2)
            annulus = (dist >= er * 0.72) & (dist <= er * 1.04)
            ann_cov = float(fg_mask[annulus].mean()) if np.any(annulus) else 0.0

            # Angular coverage across 4 cardinal quadrants (0 deg=right, 90=bottom, 180=left, 270=top)
            ang = (np.degrees(np.arctan2(ys - ecy, xs - ecx)) + 360.0) % 360.0
            sector_means = {}
            for name, cond in (
                ("right", (ang <= 40.0) | (ang >= 320.0)),
                ("bottom", (ang >= 50.0) & (ang <= 130.0)),
                ("left", (ang >= 140.0) & (ang <= 220.0)),
                ("top", (ang >= 230.0) & (ang <= 310.0)),
            ):
                sec_mask = annulus & cond
                sector_means[name] = float(fg_mask[sec_mask].mean()) if np.any(sec_mask) else 0.0

            present_sides = [k for k, v in sector_means.items() if v >= 0.20]
            missing_sides = [k for k, v in sector_means.items() if v < 0.14]

            if len(present_sides) == 4 and ann_cov >= 0.25:
                center_xy = (ecx, ecy)
                outer_r = er
                shape_desc = "1 complete gol circle (closed)"
            elif len(present_sides) >= 2 and len(missing_sides) >= 1 and ann_cov >= 0.14:
                center_xy = (ecx, ecy)
                outer_r = er
                gap_str = "/".join(missing_sides)
                shape_desc = f"1 circle, kata hua arc, gap {gap_str} side"
            elif circles is not None:
                c0 = circles[0][0]
                center_xy = (float(c0[0]), float(c0[1]))
                outer_r = float(c0[2])
                shape_desc = "1 gol circle / ring"

    if shape_desc == "no circle detected" and circles is not None:
        c0 = circles[0][0]
        center_xy = (float(c0[0]), float(c0[1]))
        outer_r = float(c0[2])
        shape_desc = "1 gol circle / ring"

    # Font weight estimation inside inner text region
    text_mask = fg_u8.copy()
    if center_xy is not None and outer_r > 0:
        ys, xs = np.ogrid[:h, :w]
        inner = ((xs - center_xy[0]) ** 2 + (ys - center_xy[1]) ** 2) <= (outer_r * 0.68) ** 2
        text_mask = np.where(inner, fg_u8, 0).astype(np.uint8)

    font_desc = "unknown"
    t_contours, _ = cv2.findContours(text_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    glyphs = [c for c in t_contours if cv2.contourArea(c) >= 12]
    if glyphs:
        heights = [cv2.boundingRect(c)[3] for c in glyphs]
        avg_h = max(1.0, float(np.median(heights)))
        dt = cv2.distanceTransform(text_mask, cv2.DIST_L2, 3)
        pos_dt = dt[dt > 0]
        if pos_dt.size > 0:
            stroke_w = float(np.percentile(pos_dt, 85)) * 2.0
            stroke_ratio = stroke_w / avg_h
            font_desc = "bold" if stroke_ratio >= 0.14 else "regular / thin"

    return shape_desc, font_desc


def analyze_image_pil_and_bgr(pil_img: Image.Image, bgr_img: Optional[Any] = None) -> Dict[str, Any]:
    """Shared factual extractor for still images and sampled video frames."""
    colors = _extract_colors_from_pil(pil_img)
    ocr_text = _extract_ocr_text_pil(pil_img)
    shape_desc, font_desc = _detect_circle_gap_and_font(pil_img, colors["is_dark_bg"])
    return {
        "text": ocr_text,
        "background": colors["bg_label"],
        "text_color": colors["fg_label"],
        "top3_colors": colors["top3_str"],
        "shape": shape_desc,
        "font": font_desc,
    }


def make_media_thumbnail_b64(img_or_bytes: Any, max_dim: int = 384) -> str:
    """Create compact JPEG base64 data URI (max 384px) for lazy vision fallback."""
    try:
        if isinstance(img_or_bytes, (bytes, bytearray)):
            pil = Image.open(io.BytesIO(img_or_bytes))
        elif isinstance(img_or_bytes, Image.Image):
            pil = img_or_bytes
        else:
            return ""
        rgb = pil.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            ratio = max_dim / float(max(w, h))
            rgb = rgb.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


def format_image_facts(facts: Dict[str, Any]) -> str:
    """Render structured [IMAGE FACTS] prompt block for Qwen."""
    text_val = facts.get("text") or "koi text nahi mila"
    return (
        "[IMAGE FACTS]\n"
        "IMAGE ANALYSIS (OCR + Pillow + OpenCV se, guess nahi):\n"
        f"text: {text_val}\n"
        f"background: {facts.get('background', 'unknown')}\n"
        f"text color: {facts.get('text_color', 'unknown')}\n"
        f"top 3 colors: {facts.get('top3_colors', 'unknown')}\n"
        f"shape: {facts.get('shape', 'unknown')}\n"
        f"font: {facts.get('font', 'unknown')}"
    )


def analyze_image(path: str) -> str:
    """Inspect an image file via Tesseract OCR + Pillow colors + OpenCV arc/font detection."""
    if not path or not os.path.exists(path):
        return "IMAGE ANALYSIS: file path not found."
    pil_img = Image.open(path)
    facts = analyze_image_pil_and_bgr(pil_img)
    return format_image_facts(facts)
