"""
File: services/patches_v6.py
Existing project ke bottleneck fix, drop-in helpers:
1. ingest_image_bytes()      -> should_run_ocr() + ocr_once() (no duplicate OCR on photos/anime/logos)
2. _bg_v5_extract_and_save() -> BgExtractManager (streaming + cancel_event + 3s debounce)
3. _resolve_model_file()     -> pinned_model_files() (no guessing 404 filenames)
4. cache & UI payload        -> cache_key(image_hash, question, mode), no inline extracted_text bloat
5. routing & recheck         -> route_message() (spatial crop bypass, small code in vision, strict nontech)
6. multi-image               -> SessionImages (last 2 images, compare via facts_compact)
"""
import hashlib
import os
import re
import threading
import time

# ---------- 1. Duplicate OCR fix ----------
def should_run_ocr(stats, hint="unknown"):
    """Photo/anime/logo par OCR chalana time waste hai. Sirf text-heavy lage tab chalao."""
    if hint in ("screenshot", "document", "table", "code_screenshot"):
        return True
    return float((stats or {}).get("edge_density", 0)) > 0.08


def choose_psm(hint, region=False):
    if region:
        return 7    # ek line / chhota crop
    if hint in ("screenshot",):
        return 11   # sparse text, UI
    return 6        # document block


_OCR_CACHE = {}


def ocr_once(image_hash, run_ocr_fn, stats, hint="unknown"):
    """OCR ek hi baar, hash se cache. Inverted pass sirf dark + khali result par.
    run_ocr_fn(invert: bool, psm: int) -> str."""
    if image_hash in _OCR_CACHE:
        return _OCR_CACHE[image_hash]
    if not should_run_ocr(stats, hint):
        _OCR_CACHE[image_hash] = ""
        return ""
    psm = choose_psm(hint)
    text = run_ocr_fn(False, psm) or ""
    if len(text.strip()) < 20 and (stats or {}).get("background") == "dark":
        text2 = run_ocr_fn(True, psm) or ""
        if len(text2.strip()) > len(text.strip()):
            text = text2
    _OCR_CACHE[image_hash] = text
    return text


# ---------- 2. Background lock fix ----------
class BgExtractManager:
    """Live user hamesha pehle. Background streaming me chalega,
    har token par cancel check hoga. Cancel hua to partial JSON feko,
    idle time par extract dobara start hoga (resume matlab restart)."""

    def __init__(self, stream_extract_fn, save_fn, debounce_s=3.0):
        self.stream_extract_fn = stream_extract_fn
        self.save_fn = save_fn
        self.debounce_s = debounce_s
        self.cancel_event = threading.Event()
        self.thread = None
        self.pending = False

    def schedule(self):
        self.pending = True
        self.cancel_event.clear()
        if self.thread and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def cancel_for_live_user(self):
        """Live follow-up aate hi ye bulao. Background ruk jayega."""
        if self.thread and self.thread.is_alive():
            self.cancel_event.set()
            self.pending = True

    def _run(self):
        # Interruptible debounce wait so cancel wakes up fast instead of sleeping blindly
        self.cancel_event.wait(self.debounce_s)
        if self.cancel_event.is_set():
            return
        parts = []
        for token in self.stream_extract_fn():
            if self.cancel_event.is_set():
                return  # partial discard; pending remains True for clean restart on idle
            if token:
                parts.append(token)
        self.pending = False
        self.save_fn("".join(parts))


# ---------- 3. mmproj 404 fix ----------
def pinned_model_files(model_dir=None):
    """Guess list mat chalao. Jo file repo me hai, wahi env me pin karo.
    Q8 mmproj chahiye to pehle repo me upload karo, phir env me naam badlo."""
    model_req = os.getenv("VISION_MODEL_PATH", "Qwen2-VL-2B-Instruct-Q6_K_L.gguf")
    mmproj_req = os.getenv("VISION_MMPROJ_PATH", "mmproj-Qwen2-VL-2B-Instruct-f16.gguf")
    resolved = []
    for req in (model_req, mmproj_req):
        cand = req
        if not os.path.exists(cand) and model_dir:
            in_dir = os.path.join(model_dir, os.path.basename(req))
            if os.path.exists(in_dir):
                cand = in_dir
        if not os.path.exists(cand):
            raise FileNotFoundError(
                "File repo me nahi hai, env me sahi naam pin karo: " + req
            )
        resolved.append(cand)
    return resolved[0], resolved[1]


# ---------- 4. Cache fix ----------
def cache_key(image_hash, question, mode="direct"):
    q = re.sub(r"\s+", " ", (question or "").strip().lower())
    raw = "%s|%s|%s" % (image_hash, q, mode)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------- 5. Routing: spatial bypass + swap avoidance + unrelated chat ----------
SPATIAL_WORDS = [
    "top", "bottom", "left", "right", "corner", "upar", "neeche",
    "background", "peeche", "color", "rang", "exact", "zoom",
    "chhota text", "small text", "padho", "read", "kaha hai", "where",
]
IMAGE_REF_WORDS = [
    "image", "photo", "tasveer", "isme", "is me", "button", "screen",
    "diagram", "chart", "character", "upar wala", "ye wala",
    "bubble", "manga", "anime", "jacket", "shirt", "hair", "face",
    "mark", "weapon", "json", "keys", "logo", "contributions", "followers",
    "describe", "explain", "likha", "dikha", "dikh", "compare", "dono",
]
SMALL_CODE_WORDS = [
    "button bana", "html bana", "css", "chhota code",
    "snippet", "ek function", "replicate", "is jaisa",
]
BIG_CODE_WORDS = [
    "poora project", "full app", "api bana", "deploy",
    "code likho", "code banao", "function banao", "script banao",
    "write code", "create a function", "build this", "iska code do",
    "same bana do", "implement",
]


def route_message(question, has_image, facts=None):
    """Return: vision_crop / vision_direct / compose_facts /
               vision_small_code / coding_big / nontech"""
    q = (question or "").lower()
    if any(k in q for k in BIG_CODE_WORDS):
        return "coding_big"          # tabhi Granite swap karo
    if not has_image and any(k in q for k in ("backend", "database", "express", "fastapi", "flask")):
        return "coding_big"
    if has_image and any(k in q for k in ("backend", "database")) and any(v in q for v in ("banao", "likho", "create", "build", "write", "code")):
        return "coding_big"
    if has_image and any(k in q for k in SMALL_CODE_WORDS):
        return "vision_small_code"   # chhota code vision khud likhega, swap nahi
    if has_image and any(k in q for k in SPATIAL_WORDS):
        return "vision_crop"         # facts par bharosa mat karo, image dekho
    number_q = bool(re.search(r"kitne|kitna|how many|total|percent", q))
    if has_image and (number_q or any(k in q for k in IMAGE_REF_WORDS)):
        if number_q:
            if facts and facts.get("numbers_in_image"):
                return "compose_facts"
            return "vision_direct"
        return "compose_facts" if facts else "vision_direct"
    return "nontech"                 # unrelated chat, image context inject mat karo


def answer_needs_recheck(answer, facts):
    """Sirf 'not visible' par depend mat karo. Jawab ka number facts me
    nahi hai to vision re-check trigger karo, hallucination yahi pakda jayega."""
    if re.search(r"not clearly visible|nahi dikh", answer or "", re.I):
        return bool(facts and (facts.get("texts") or facts.get("type_specific")))
    source = str(facts or "").lower().replace(" ", "")
    for raw_num in re.findall(r"\d+(?:\.\d+)?(?:[ \t]*[kKmM%])?", answer or ""):
        n = raw_num.strip().lower()
        try:
            if float(re.sub(r"[^0-9.]", "", n) or 0) <= 10:
                continue
        except ValueError:
            continue
        if n.replace(" ", "") not in source:
            return True
    return False


# ---------- 6. Multi-image ----------
class SessionImages:
    """Last 2 image rakho. Comparison facts se karo, dono image ek saath
    CPU par bhejna sabse slow rasta hai."""

    def __init__(self, max_images=2):
        self.items = []  # [{"path":..., "hash":..., "facts_compact":...}]
        self.max_images = max_images

    def add(self, path, image_hash, facts_compact=""):
        self.items = [i for i in self.items if i["hash"] != image_hash]
        self.items.append({"path": path, "hash": image_hash, "facts_compact": facts_compact})
        self.items = self.items[-self.max_images:]

    def comparison_prompt(self, question):
        if len(self.items) < 2:
            return None  # caller saaf message de: dusri image bhejo
        a, b = self.items[-2], self.items[-1]
        return (
            "Image A facts: %s\nImage B facts: %s\nQuestion: %s\n"
            "Sirf fark batao. Jo facts me nahi hai wo invent mat karo."
            % (a["facts_compact"], b["facts_compact"], question)
        )
