"""
File: services/image_analyzer.py
4-Layer Deterministic Image Understanding Engine (CPU-Only):
- Preprocessing: resize max 1024px (Rule F), 2x upscale + grayscale + Otsu threshold for OCR (psm=6)
- Layer 1: OCR Text + Normalized Position (x, y, region: left/center/right/top/bottom)
- Layer 2: Global + Local Patch Colors (hex + names) & Shapes (circles/cut arc gap/boxes/arrows)
- Layer 3: Logo / Framework / Icon Mapping (text + local color + shape -> Django, Node.js, Laravel, etc.)
- Layer 4: Spatial Relations & Diagram Arrows (e.g., Server -> Mobile app, Server -> Database)
Outputs both human-readable [IMAGE FACTS] and structured [IMAGE FACTS JSON] so LLMs stay 100% grounded.
"""
import base64
import io
import json
import os
import re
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

_MAX_IMAGE_DIM = 1024  # Rule F: cap full-size uploads to <= 1024px

_KNOWN_SPECIFIC_DBS = (
    "postgresql", "postgres", "mysql", "mongodb", "mongo", "sqlite",
    "redis", "dynamodb", "cassandra", "oracle", "mariadb", "firebase", "supabase",
)
_KNOWN_CLOUDS = ("aws", "amazon web services", "azure", "gcp", "google cloud", "vercel", "heroku", "digitalocean", "cloudflare")


def _cap_image_size(pil_img: Image.Image, max_dim: int = _MAX_IMAGE_DIM) -> Image.Image:
    """Resize large images proportionally so max(width, height) <= 1024px."""
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    if max(w, h) <= max_dim:
        return rgb
    ratio = max_dim / float(max(w, h))
    return rgb.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.LANCZOS)


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _rgb_label(rgb: Tuple[int, int, int]) -> str:
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 26:
        if lum < 45:
            return "black"
        if lum > 220:
            return "white"
        return "gray"
    # Warm cream / beige detection
    if r > 205 and g > 190 and b > 165 and (r - b) >= 18:
        return "beige"
    if r >= g and r >= b:
        if g > 110 and b < 110:
            return "orange"
        if g > 175 and b < 130:
            return "yellow"
        return "red"
    if g >= r and g >= b:
        return "cyan" if b > 150 else "green"
    return "purple" if r > 120 else "blue"


def _extract_colors_from_pil(pil_img: Image.Image) -> Dict[str, Any]:
    """Layer 2: Background color, contrasting text color, and top 3 quantized colors."""
    small = pil_img.convert("RGB").resize((120, 120), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)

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
    if max(bg_rgb) < 28:
        bg_rgb = (0, 0, 0)
    elif min(bg_rgb) > 228:
        bg_rgb = (255, 255, 255)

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
        "top3_list": top3_formatted,
        "top3_str": ", ".join(top3_formatted),
        "is_dark_bg": (0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]) < 115,
    }


def _position_bucket(cx: float, cy: float) -> str:
    """Convert normalized (0..1, 0..1) coordinates to human-readable spatial region."""
    horiz = "left" if cx < 0.34 else ("right" if cx > 0.66 else "center")
    vert = "top" if cy < 0.24 else ("bottom" if cy > 0.76 else "middle")
    if vert == "middle":
        return horiz
    if horiz == "center":
        return vert
    return f"{vert}-{horiz}"


def _sample_local_accent_color(pil_img: Image.Image, bbox_norm: Tuple[float, float, float, float], bg_rgb: Tuple[int, int, int]) -> str:
    """Inspect dominant non-background accent color in and around a label bbox (Layer 2+3)."""
    try:
        w, h = pil_img.size
        x0 = max(0, int((bbox_norm[0] - 0.05) * w))
        y0 = max(0, int((bbox_norm[1] - 0.08) * h))
        x1 = min(w, int((bbox_norm[2] + 0.05) * w))
        y1 = min(h, int((bbox_norm[3] + 0.08) * h))
        if x1 <= x0 or y1 <= y0:
            return ""
        patch = np.asarray(pil_img.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.uint8).reshape(-1, 3)
        bg_vec = np.array(bg_rgb, dtype=np.int16)
        diff = np.linalg.norm(patch.astype(np.int16) - bg_vec, axis=1)
        fg_pts = patch[diff > 45]
        if len(fg_pts) == 0:
            return ""
        # Prefer chromatic pixels when picking icon badge color (green/orange/red/blue)
        chroma = fg_pts.max(axis=1).astype(np.int16) - fg_pts.min(axis=1).astype(np.int16)
        colored = fg_pts[chroma > 28]
        chosen_pts = colored if len(colored) >= 10 else fg_pts
        quant = ((chosen_pts // 32) * 32 + 16).clip(0, 255)
        dom = Counter(map(tuple, quant.tolist())).most_common(1)[0][0]
        return _rgb_label(dom)
    except Exception:
        return ""


def _preprocess_for_ocr(pil_img: Image.Image) -> List[Tuple[Image.Image, float]]:
    """Preprocess image for OCR: 2x upscale, grayscale, and Otsu thresholding."""
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    scale = 2 if max(w, h) < 900 else 1
    up = rgb.resize((w * scale, h * scale), Image.Resampling.BICUBIC) if scale > 1 else rgb

    views: List[Tuple[Image.Image, float]] = [(up, float(up.width), )]
    # Keep normalized size clean via exact view dimensions inside data extraction
    out: List[Image.Image] = [up, ImageOps.invert(up)]
    if cv2 is not None:
        gray = cv2.cvtColor(np.asarray(up), cv2.COLOR_RGB2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append(Image.fromarray(otsu))
        out.append(Image.fromarray(255 - otsu))
    return [(v, float(v.width)) for v in out]


def _extract_ocr_layer1(pil_img: Image.Image, bg_rgb: Tuple[int, int, int]) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Layer 1: Run preprocessed OCR (2x resize + grayscale + Otsu threshold, psm=6)
    with strict confidence/noise gating (conf >= 65) so drawings/hair lines become empty [].
    """
    if pytesseract is None:
        return "", []

    from services.vision_pipeline import is_clean_ocr_token

    views = _preprocess_for_ocr(pil_img)
    phrase_map: Dict[str, Dict[str, Any]] = {}

    for view_img, _ in views:
        vw, vh = view_img.size
        try:
            data = pytesseract.image_to_data(
                view_img, config="--psm 6", output_type=pytesseract.Output.DICT
            )
            n = len(data.get("text", []))
            line_groups: Dict[Tuple[int, int, int], List[Tuple[int, int, int, int, str]]] = {}
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                try:
                    conf = float(data["conf"][i])
                except Exception:
                    conf = -1.0
                if not is_clean_ocr_token(txt, conf, min_conf=65.0):
                    continue
                key = (
                    int(data.get("block_num", [0] * n)[i]),
                    int(data.get("par_num", [0] * n)[i]),
                    int(data.get("line_num", [0] * n)[i]),
                )
                x = int(data["left"][i])
                y = int(data["top"][i])
                w_box = int(data["width"][i])
                h_box = int(data["height"][i])
                line_groups.setdefault(key, []).append((x, y, w_box, h_box, txt))

            for tokens in line_groups.values():
                tokens.sort(key=lambda t: t[0])
                phrase = " ".join(t[4] for t in tokens).strip()
                phrase = re.sub(r"\s+", " ", phrase)
                if not phrase:
                    continue
                x0 = min(t[0] for t in tokens) / max(vw, 1)
                y0 = min(t[1] for t in tokens) / max(vh, 1)
                x1 = max(t[0] + t[2] for t in tokens) / max(vw, 1)
                y1 = max(t[1] + t[3] for t in tokens) / max(vh, 1)
                cx = round((x0 + x1) / 2.0, 3)
                cy = round((y0 + y1) / 2.0, 3)
                norm_key = phrase.lower()
                if norm_key not in phrase_map:
                    pos = _position_bucket(cx, cy)
                    local_col = _sample_local_accent_color(pil_img, (x0, y0, x1, y1), bg_rgb)
                    phrase_map[norm_key] = {
                        "text": phrase,
                        "pos": pos,
                        "cx": cx,
                        "cy": cy,
                        "bbox": (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)),
                        "color": local_col,
                    }
        except Exception:
            pass

    items = sorted(phrase_map.values(), key=lambda it: (it["cy"], it["cx"]))
    combined_text = " | ".join(it["text"] for it in items)[:500] if items else ""
    return combined_text, items


def _detect_circle_gap_font_and_boxes(
    pil_img: Image.Image, is_dark_bg: bool
) -> Tuple[str, str, int]:
    """
    Layer 2: Detect circle/arc cut gap (left/right/top/bottom), font weight (bold vs regular),
    and rectangular/diagram box count.
    """
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return "image too small", "unknown", 0

    fg_mask = (gray > 140) if is_dark_bg else (gray < 115)
    fg_u8 = (fg_mask.astype(np.uint8)) * 255

    if cv2 is None:
        fg_ratio = float(fg_mask.mean())
        return ("foreground object present" if fg_ratio > 0.02 else "no clear shape"), "unknown", 0

    contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(30, (h * w) * 0.008)
    large_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    # Count distinct rectangular / hexagon diagram nodes
    edges = cv2.Canny(gray, 50, 150)
    edge_cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box_count = 0
    for c in edge_cnts:
        area = cv2.contourArea(c)
        if area < (h * w) * 0.004:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        if 4 <= len(approx) <= 8:
            box_count += 1

    shape_desc = "no circle detected"
    center_xy: Optional[Tuple[float, float]] = None
    outer_r: float = 0.0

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
        ring_cnt = max(large_contours, key=lambda c: cv2.minEnclosingCircle(c)[1])
        (ecx, ecy), er = cv2.minEnclosingCircle(ring_cnt)
        if er >= min_r:
            ys, xs = np.ogrid[:h, :w]
            dist = np.sqrt((xs - ecx) ** 2 + (ys - ecy) ** 2)
            annulus = (dist >= er * 0.72) & (dist <= er * 1.04)
            ann_cov = float(fg_mask[annulus].mean()) if np.any(annulus) else 0.0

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

    if shape_desc == "no circle detected" and box_count >= 2:
        shape_desc = f"{box_count} diagram boxes / nodes detected"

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

    return shape_desc, font_desc, box_count


def _map_frameworks_layer3(ocr_text: str, positioned_items: List[Dict[str, Any]]) -> List[str]:
    """
    Layer 3: Combine OCR token + local color/shape context to map framework logos cleanly.
    Example: 'dj' + green -> Django, 'JS' + green -> Node.js, 'L' + red -> Laravel.
    """
    frameworks: List[str] = []
    seen = set()

    def _add(fw: str):
        if fw not in seen:
            seen.add(fw)
            frameworks.append(fw)

    for item in positioned_items:
        tok = (item.get("text") or "").strip()
        low = tok.lower()
        col = (item.get("color") or "").lower()
        words = re.findall(r"[a-zA-Z0-9.+]+", low)
        if "dj" in words or "django" in words:
            _add("Django - dj green" if col == "green" else "Django")
        if ("js" in words and col in ("green", "yellow", "")) or "node.js" in low or "nodejs" in words:
            if "node" in low or col == "green" or "express" in low:
                _add("Node.js - JS green hexagon" if col == "green" else "Node.js / JavaScript")
        if ("l" in words and col in ("red", "orange")) or "laravel" in words:
            _add("Laravel - red L" if col in ("red", "orange") else "Laravel")
        if "react" in words:
            _add("React")
        if "python" in words or "fastapi" in words or "flask" in words:
            for candidate in ("FastAPI", "Flask", "Python"):
                if candidate.lower() in words:
                    _add(candidate)

    # Whole-text fallback when positioned_items came from plain string
    full_low = (ocr_text or "").lower()
    full_words = set(re.findall(r"[a-zA-Z0-9.+]+", full_low))
    if "dj" in full_words or "django" in full_words:
        _add("Django")
    if "laravel" in full_words:
        _add("Laravel")
    if "nodejs" in full_words or "node.js" in full_low:
        _add("Node.js")
    if "fastapi" in full_words:
        _add("FastAPI")
    return frameworks


def _infer_relations_layer4(positioned_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Layer 4: Infer structured diagram roles & spatial arrows (left/clients <-> center/server <-> right/storage).
    Returns dict with title, clients, server, storage, credit, arrows.
    """
    clients: List[str] = []
    server_val = ""
    storage: List[str] = []
    credit_val = ""
    title_val = ""
    arrows: List[str] = []

    if not positioned_items:
        return {
            "title": "",
            "clients": [],
            "server": "",
            "storage": [],
            "credit": "",
            "arrows": [],
        }

    # Detect center hub (usually labeled Server or centered non-credit node)
    center_nodes = [it for it in positioned_items if it["pos"] == "center"]
    left_nodes = [it for it in positioned_items if "left" in it["pos"] and "bottom" not in it["pos"]]
    right_nodes = [it for it in positioned_items if "right" in it["pos"] and "bottom" not in it["pos"]]
    top_nodes = [it for it in positioned_items if it["pos"].startswith("top")]
    bot_left_nodes = [it for it in positioned_items if it["pos"] == "bottom-left"]

    if top_nodes:
        title_val = top_nodes[0]["text"]
    elif positioned_items:
        title_val = positioned_items[0]["text"]

    for it in left_nodes:
        clients.append(f"{it['text']} - {it['pos']}")
    for it in right_nodes:
        storage.append(f"{it['text']} - {it['pos']}")
    if bot_left_nodes:
        b = bot_left_nodes[-1]
        col_note = f" {b['color']} badge" if b.get("color") else ""
        credit_val = f"{b['text']} - {b['pos']}{col_note}"

    server_item = next(
        (it for it in positioned_items if "server" in it["text"].lower()),
        center_nodes[0] if center_nodes else None,
    )
    if server_item:
        server_val = f"{server_item['text']} - {server_item['pos']}"
        # Only build hub->spoke arrows when architecture diagram has >=2 peripheral nodes
        if len(left_nodes) + len(right_nodes) >= 2:
            src = server_item["text"]
            for it in left_nodes:
                arrows.append(f"{src} -> {it['text']}")
            for it in right_nodes:
                arrows.append(f"{src} -> {it['text']}")

    return {
        "title": title_val,
        "clients": clients,
        "server": server_val,
        "storage": storage,
        "credit": credit_val,
        "arrows": arrows,
    }


def _detect_absent_flags(ocr_text: str) -> Tuple[str, str]:
    low = (ocr_text or "").lower()
    found_dbs = [db for db in _KNOWN_SPECIFIC_DBS if re.search(rf"\b{re.escape(db)}\b", low)]
    found_clouds = [cl for cl in _KNOWN_CLOUDS if re.search(rf"\b{re.escape(cl)}\b", low)]
    specific_db = ", ".join(dict.fromkeys(found_dbs)) if found_dbs else "NOT MENTIONED"
    specific_cloud = ", ".join(dict.fromkeys(found_clouds)) if found_clouds else "NOT MENTIONED"
    return specific_db, specific_cloud


def analyze_image_pil_and_bgr(pil_img: Image.Image, bgr_img: Optional[Any] = None, run_ocr: bool = True) -> Dict[str, Any]:
    """
    Run deterministic pixel/color/shape analysis (plus 4-layer OCR when run_ocr=True).
    Universal ingest passes run_ocr=False so Tesseract never runs twice on uploads.
    """
    capped = _cap_image_size(pil_img, _MAX_IMAGE_DIM)
    colors = _extract_colors_from_pil(capped)
    ocr_text, positioned_items = _extract_ocr_layer1(capped, colors["bg_rgb"]) if run_ocr else ("", [])
    shape_desc, font_desc, box_count = _detect_circle_gap_font_and_boxes(capped, colors["is_dark_bg"])
    frameworks = _map_frameworks_layer3(ocr_text, positioned_items)
    relations = _infer_relations_layer4(positioned_items)
    specific_db, specific_cloud = _detect_absent_flags(ocr_text)

    positioned_labels = [
        f"{it['text']} - {it['pos']}" + (f" ({it['color']})" if it.get("color") else "")
        for it in positioned_items
    ]
    labels = [it["text"] for it in positioned_items] if positioned_items else (
        [t.strip() for t in ocr_text.split("|") if t.strip()] if ocr_text else []
    )

    is_diagram = bool(relations["arrows"]) or any(
        k in ocr_text.lower() for k in ("server", "database", "client", "backend", "api gateway")
    )
    facts_json: Dict[str, Any] = {
        "title": relations["title"] or (labels[0] if labels else "NOT MENTIONED"),
        "labels": labels,
        "positioned_labels": positioned_labels,
        "background": colors["bg_label"],
        "text_color": colors["fg_label"],
        "top3_colors": colors["top3_list"],
        "shape": shape_desc,
        "font": font_desc,
        "text_present": bool(labels),
        "font_name": "NOT MENTIONED",
    }
    if is_diagram:
        facts_json.update(
            {
                "subject_type": "diagram",
                "clients": relations["clients"],
                "server": relations["server"] or "NOT MENTIONED",
                "frameworks": frameworks,
                "storage": relations["storage"],
                "credit": relations["credit"] or "NOT MENTIONED",
                "arrows": relations["arrows"],
                "box_count": box_count,
                "specific_db": specific_db,
                "specific_cloud": specific_cloud,
            }
        )

    return {
        "text": ocr_text,
        "background": colors["bg_label"],
        "text_color": colors["fg_label"],
        "top3_colors": colors["top3_str"],
        "shape": shape_desc,
        "font": font_desc,
        "positioned_labels": positioned_labels,
        "frameworks": frameworks,
        "arrows": relations["arrows"],
        "facts_json": facts_json,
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
        rgb = _cap_image_size(pil, max_dim)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


def format_image_facts(facts: Dict[str, Any]) -> str:
    """Render both concise [IMAGE FACTS] lines and canonical [IMAGE FACTS JSON] block."""
    text_val = facts.get("text") or "koi text nahi mila"
    lines = [
        "[IMAGE FACTS]",
        "IMAGE ANALYSIS (4-Layer OCR + Color + Shape + Relations, guess nahi):",
        f"text: {text_val}",
        f"background: {facts.get('background', 'unknown')}",
        f"text color: {facts.get('text_color', 'unknown')}",
        f"top 3 colors: {facts.get('top3_colors', 'unknown')}",
        f"shape: {facts.get('shape', 'unknown')}",
        f"font: {facts.get('font', 'unknown')}",
    ]
    if facts.get("positioned_labels"):
        lines.append("positions: " + "; ".join(facts["positioned_labels"]))
    if facts.get("frameworks"):
        lines.append("frameworks/logos: " + ", ".join(facts["frameworks"]))
    if facts.get("arrows"):
        lines.append("arrows: " + ", ".join(facts["arrows"]))

    fj = facts.get("facts_json")
    if isinstance(fj, dict):
        lines.append("[IMAGE FACTS JSON]")
        lines.append(json.dumps(fj, ensure_ascii=False, indent=2))
        lines.append("[/IMAGE FACTS JSON]")

    return "\n".join(lines)


def analyze_image(path: str) -> str:
    """Inspect an image file via 4-layer deterministic analyzer (max 1024px)."""
    if not path or not os.path.exists(path):
        return "IMAGE ANALYSIS: file path not found."
    pil_img = Image.open(path)
    facts = analyze_image_pil_and_bgr(pil_img)
    return format_image_facts(facts)
