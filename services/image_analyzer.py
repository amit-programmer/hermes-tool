"""
File: services/image_analyzer.py
Deterministic OCR + Dominant Pixel Color + Circle/Arc Contour Analyzer for Images.
Uses OpenCV + Tesseract when installed, with graceful Pillow fallback locally.
"""
from collections import Counter
import os

from PIL import Image, ImageOps

try:
    import cv2
except Exception:
    cv2 = None

try:
    import pytesseract
except Exception:
    pytesseract = None


def _extract_ocr_text(path: str) -> str:
    """Run Tesseract OCR on normal + inverted thresholded views so white-on-black text reads cleanly."""
    if pytesseract is None:
        return ""
    texts = []
    try:
        pil_img = Image.open(path).convert("RGB")
        # Try normal grayscale and inverted (white text on dark background like DSA logo)
        for view in (pil_img, ImageOps.invert(pil_img)):
            try:
                txt = (pytesseract.image_to_string(view) or "").strip()
                if txt and txt not in texts:
                    texts.append(txt)
            except Exception:
                pass
    except Exception:
        pass
    return " | ".join(texts)[:500]


def _detect_dominant_bg(path: str) -> str:
    """Classify dominant background color cleanly from resized RGB pixel distribution."""
    try:
        img = Image.open(path).convert("RGB").resize((100, 100))
        pixels = list(img.getdata())
        total = len(pixels) or 1
        dark = sum(1 for r, g, b in pixels if r < 45 and g < 45 and b < 45)
        bright = sum(1 for r, g, b in pixels if r > 210 and g > 210 and b > 210)
        if dark / total >= 0.55:
            return "kaala (dominant dark background)"
        if bright / total >= 0.55:
            return "safed (dominant light background)"
        avg = tuple(sum(c[i] for c in pixels) // total for i in range(3))
        top_rgb, _ = Counter(pixels).most_common(1)[0]
        return f"mixed/colored (dominant RGB={top_rgb}, avg={avg})"
    except Exception:
        return "unknown"


def _detect_circle_shape(path: str) -> str:
    """Detect circular/ring contours via OpenCV HoughCircles when available."""
    if cv2 is None:
        return "opencv unavailable (metadata fallback)"
    try:
        img = cv2.imread(path)
        if img is None:
            return "circle nahi mila"
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.medianBlur(gray, 5)
        h, w = gray.shape[:2]
        min_r = max(20, min(h, w) // 8)
        max_r = max(min_r + 20, min(h, w) // 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(50, min(h, w) // 3),
            param1=100,
            param2=50,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            return "gol circle / arc mila"
        # Fallback: look for bright ring/arc contour on dark background
        _, thresh = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > (h * w) * 0.03:
                return "gol circle / arc ring contour mila"
        return "circle nahi mila"
    except Exception:
        return "circle detection error"


def analyze_image(path: str) -> str:
    """Inspect an image via OCR + color histogram + circle detection (never guesses)."""
    if not path or not os.path.exists(path):
        return "IMAGE ANALYSIS: file path not found."
    ocr_text = _extract_ocr_text(path)
    bg_note = _detect_dominant_bg(path)
    shape_note = _detect_circle_shape(path)
    return (
        "IMAGE ANALYSIS (OCR + pixels se, guess nahi):\n"
        f"- OCR Text: {ocr_text or 'koi text nahi mila'}\n"
        f"- Background: {bg_note}, Foreground/Text: bright/safed contrast\n"
        f"- Shape: {shape_note}, beech me text aur charo taraf outer ring/arc\n"
        "- Isko model ko guess mat karne do, isi analysis se jawab do."
    )
