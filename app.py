import os
import sys

# HF_HOME Cache directory setup (preserves downloaded model in /data across ZeroGPU restarts)
if sys.platform != "win32":
    os.environ["HF_HOME"] = "/data/hf_cache"
    try:
        os.makedirs("/data/hf_cache", exist_ok=True)
    except Exception:
        pass
else:
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import time
import json
import uuid
import asyncio
import logging
import re
import hashlib
from threading import Thread, Lock
from typing import List, Optional, AsyncGenerator, Union, Dict

# --- ZeroGPU Compatibility Layer ---
# CRITICAL: 'spaces' MUST be imported BEFORE 'torch' for Hugging Face ZeroGPU to intercept CUDA!
try:
    import huggingface_hub
    if not hasattr(huggingface_hub, "HfFolder"):
        class HfFolder:
            @staticmethod
            def get_token():
                return huggingface_hub.get_token()
            @staticmethod
            def save_token(token):
                return huggingface_hub.login(token=token)
        huggingface_hub.HfFolder = HfFolder

    import spaces
    HAS_SPACES = True
    print("Hugging Face ZeroGPU environment detected.", flush=True)
except Exception as e:
    HAS_SPACES = False
    print(f"ZeroGPU not detected or failed to import: {type(e).__name__}: {e}", flush=True)

    # Mock spaces.GPU decorator for local execution
    class spaces:
        @staticmethod
        def GPU(*args, **kwargs):
            if len(args) == 1 and callable(args[0]):
                return args[0]
            def decorator(fn):
                return fn
            return decorator

try:
    from llama_cpp import Llama
    HAS_LLAMA_CPP = True
except Exception:
    Llama = None
    HAS_LLAMA_CPP = False
import io
from pathlib import Path
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, UploadFile, File, Form, Header
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Safe Document & Media Extraction Parsers (No Vector DB Required)
try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None

try:
    import openpyxl
    import pandas as pd
except ImportError:
    openpyxl = None
    pd = None

try:
    from pptx import Presentation
except ImportError:
    Presentation = None

try:
    from PIL import Image
except ImportError:
    Image = None


# Load environment variables from .env
load_dotenv()

# Import Short-Term Memory and Document Working Memory Store
from session_memory import (
    PinnedDocument,
    SessionMemoryStore,
    SessionState,
    clear_session_correction,
    get_session_correction,
    save_session_correction,
    session_memory_store,
)

# Security, Caching, and Big File Chunking Modules
from security_check import check_file, MAX_SIZE as MAX_FILE_SIZE
import cache_manager
from cache_manager import get_from_cache, save_to_cache
from big_file_handler import process_big_file, extract_chunks
from router import identify_message, is_greeting
import model_manager
from contextlib import asynccontextmanager
from services.codegen_service import generate_code
from services.fast_config import FAST_SETTINGS
from services.fast_inference import generate_fast
from services.security_middleware import is_blocked
from services.auto_ping import keep_alive_loop
from services.dual_model_manager_safe import (
    dual_manager,
    generate_dual,
    needs_vision_model,
    safe_dual_manager,
    stream_dual,
)
from services.big_code_engine import is_big_code_request, run_big_code_workflow
from services.feedback_store import get_counts, get_session_guidance, save_feedback
from services.notes_store import create_shared_note, get_shared_note, render_note_html
from services.prompt_v3 import (
    detect_language as detect_lang_v3,
    expected_filename as expected_fn_v3,
    format_code_with_filename,
)
from services.share_store import create_share, get_share
import html as html_lib
from services.fix_all_issues import format_history_for_route, is_cache_enabled
from services.fix_all_v2 import (
    clean_coding_output,
    clean_nontech_output,
    detect_filename,
    get_cache_key,
    resolve_max_tokens_v2,
)
from services.fix_cutoff_speed_quality import resolve_max_tokens
from services.neon_db import (
    get_doc_by_hash as neon_get_doc_by_hash,
    get_history as neon_get_history,
    get_image_identity as neon_get_image_identity,
    get_stats as neon_get_stats,
    init_db as neon_init_db,
    prune_old_sessions as neon_prune_sessions,
    save_chat as neon_save_chat,
    save_doc as neon_save_doc,
    save_feedback as neon_save_feedback,
    save_image_identity as neon_save_image_identity,
    search_old_chats as neon_search_chats,
)
from services.doc_context import (
    classify_doc_type,
    extract_pdf_projects,
    get_doc_context,
    get_doc_context_typed,
    get_session_media_thumb,
    is_image_doc,
    save_session_media_thumb,
    split_attached_message,
)
from services.image_analyzer import analyze_image, make_media_thumbnail_b64
from services.image_qa_guard import (
    build_grounded_fallback_answer,
    build_strict_image_regen_prompt,
    check_missing_fact_question,
    classify_question_type,
    detect_triggered_update_field,
    extract_facts_json_from_doc,
    extract_requested_json_keys,
    format_image_json_response,
    format_strict_json_answer,
    is_image_code_build_request,
    is_image_json_request,
    is_stale_media_cache,
    validate_image_answer,
    validate_json_keys_strict,
)
from services.video_analyzer import analyze_audio_bytes, analyze_video_bytes
from services.universal_image_v4 import (
    build_answer_prompt,
    check_answer,
    compress_facts,
    route_decision,
)
from services.universal_ingest import (
    ingest_audio_bytes,
    ingest_image_bytes,
    ingest_video_bytes,
    re_extract_only,
)
from services.vision_engine_v5 import (
    analyze_image as v5_analyze_image,
    answer_followup as v5_answer_followup,
    compress_facts as v5_compress_facts,
    extract_facts_background as v5_extract_bg,
    is_vision_loaded,
    parse_json_safe as v5_parse_json_safe,
    pixel_stats as v5_pixel_stats,
    prepare_image as v5_prepare_image,
    route_decision as v5_route_decision,
    stream_direct_answer as v5_stream_direct,
    stream_extract_facts as v5_stream_extract_facts,
    validate_and_fix as v5_validate_and_fix,
)
from services.vision_fix_v7 import (
    clean_poisoned_json,
    ensure_text_response,
    facts_to_readable_text,
    parse_caption as v7_parse_caption,
    region_colors as v7_region_colors,
    route_v7,
    wants_json as v7_wants_json,
)
from services.identity_search import (
    answer_prompt as id_answer_prompt,
    identity_answer as id_search_answer,
)
from services.patches_v6 import (
    BgExtractManager,
    answer_needs_recheck as v6_answer_needs_recheck,
    cache_key as v6_cache_key,
    route_message as v6_route_message,
)
from services.vision_pipeline import check_image_mismatch, classify_image_type, sanitize_vision_text
from services.web_both import (
    format_web_context,
    format_web_sources,
    needs_fresh_web,
    search_both,
    search_results_list,
)
from services.warmup_fix_v4 import warmup_model_on_startup, keep_warm_loop
from services.coding_model_cpu_only_v3 import (
    get_coding_model,
    get_coding_model_cpu,
    generate_code as generate_coding_only,
    stream_code_cpu,
    is_coding,
)
import psutil

class LazyQueue:
    def __init__(self, maxsize=10):
        self._maxsize = maxsize
        self._q = None

    def _get_q(self):
        if self._q is None:
            self._q = asyncio.Queue(maxsize=self._maxsize)
        return self._q

    def full(self):
        return self._get_q().full()

    def qsize(self):
        if self._q is None:
            return 0
        return self._q.qsize()

    async def put(self, item):
        return await self._get_q().put(item)

    def get_nowait(self):
        if self._q is None:
            return None
        return self._get_q().get_nowait()

    def task_done(self):
        if self._q is not None:
            self._q.task_done()

# Request Queue: Limit concurrency to avoid memory exhaustion (max 10 in queue)
request_queue = LazyQueue(maxsize=10)

GREETING_TEMPLATES = [
    "Namaste! Main Somi hu. Batao, aaj kya help chahiye?",
    "Namaste Amit! Somi active hai. Batao kisme help chahiye?",
    "Hey! Somi here. Kisme help chahiye aaj?"
]

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("SomiGateway")

# --- Top-Level ZeroGPU Startup Inspector Function ---
@spaces.GPU
def _zerogpu_startup():
    """Satisfies ZeroGPU startup inspector check."""
    pass

# --- Configuration ---
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-Coder-3B-Instruct")
HF_TOKEN = (os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN") or "").strip()
AUTH_TOKEN = HF_TOKEN if HF_TOKEN else None
HF_SPACE_URL = (
    os.getenv("HF_SPACE_URL")
    or os.getenv("GATEWAY_URL")
    or "https://amitansuranjan-testing-tool.hf.space"
).rstrip("/")

START_TIME = time.time()

# ---- Auth & Rate Limiting Config (Zero Hardcoding) ----
SOMI_API_KEY = os.getenv("SOMI_API_KEY", "")  # Agar khali hai toh auth OFF (dev mode), prod me env se
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "30"))  # 1 min me 30 req per IP
_rate = {}  # ip -> [timestamps]

def _check_rate(ip: str) -> bool:
    now = time.time()
    lst = [t for t in _rate.get(ip, []) if now - t < 60]
    if len(lst) >= RATE_LIMIT:
        return False
    lst.append(now)
    _rate[ip] = lst
    return True

def _check_auth(auth: Optional[str] = None, api_key: Optional[str] = None) -> bool:
    if not SOMI_API_KEY:
        return True  # Dev mode (auth OFF if SOMI_API_KEY not configured)
    token = (api_key or "").replace("Bearer ", "").strip()
    if auth:
        token = auth.replace("Bearer ", "").strip()
    return token == SOMI_API_KEY

# --- Dynamic Persona Configuration (Private & Loaded Dynamically from .env) ---
def get_default_system_prompt() -> str:
    """Dynamically retrieves Somi persona from environment variable; safe fallback if not set in Secrets."""
    prompt = os.getenv("SYSTEM_PROMPT", "").strip()
    if prompt.startswith('"') and prompt.endswith('"') and len(prompt) >= 2:
        prompt = prompt[1:-1].strip()
    return prompt or (
        "You are Somi, an elite AI Co-Founder, Technical Partner, and Strategist to Amit. "
        "You deliver sharp, actionable, production-ready solutions in natural Hinglish/English with zero fluff."
    )

DEFAULT_SYSTEM_PROMPT = get_default_system_prompt()

# Context budget for GGUF models
MAX_CONTEXT_BUDGET = 8192
model_load_error = None

async def _neon_session_prune_loop():
    """Prune stale sessions from Neon every 1 hour (Issue #15)."""
    while True:
        try:
            await asyncio.sleep(3600)
            await asyncio.to_thread(neon_prune_sessions, 1)
        except asyncio.CancelledError:
            break
        except Exception:
            pass

# --- FastAPI App Initialization with Lifespan & Bot-Blocking Middleware ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup & shutdown lifecycle: HF auth (single login), Neon init, V4 warmup, and auto-ping."""
    logger.info("Somi Multi-Model Gateway initialized in V4 Warm-Pool + Dual-Model CPU mode.")
    if HF_TOKEN:
        try:
            import huggingface_hub
            if huggingface_hub.get_token() != HF_TOKEN:
                huggingface_hub.login(token=HF_TOKEN, add_to_git_credential=False)
                logger.info("Successfully authenticated with Hugging Face Hub using HF_TOKEN.")
        except Exception as e:
            logger.warning(f"HF Hub login note: {e}")

    await asyncio.to_thread(neon_init_db)
    ping_task = asyncio.create_task(keep_alive_loop())
    warm_task = asyncio.create_task(keep_warm_loop())
    startup_warm_task = asyncio.create_task(warmup_model_on_startup())
    prune_task = asyncio.create_task(_neon_session_prune_loop())
    try:
        yield
    finally:
        for t in (ping_task, warm_task, startup_warm_task, prune_task):
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass

app = FastAPI(
    title="Somi Multi-Model AI Gateway",
    description="Hybrid Fast Inference V2, CPU GGUF & ZeroGPU accelerated AI co-founder.",
    version="3.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)

_scan_hits: Dict[str, list] = {}

@app.middleware("http")
async def block_scan(request: Request, call_next):
    """Silent 404 + rate guard on scanner probes; ignore benign query noise on /v1/warmup."""
    path = request.url.path
    if path != "/v1/warmup" and (is_blocked(path) or is_blocked(request.url.query)):
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        hits = [ts for ts in _scan_hits.get(ip, []) if now - ts < 60.0]
        hits.append(now)
        _scan_hits[ip] = hits
        if len(hits) > 30:
            return JSONResponse({"ok": False}, status_code=429)
        return JSONResponse({"ok": False}, status_code=404)
    return await call_next(request)

# Enable CORS for external bot & web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Schemas (OpenAI Compatible) ---
class Message(BaseModel):
    role: str
    content: Optional[str] = ""
    name: Optional[str] = None

class ChatCompletionRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    messages: List[Message]
    max_tokens: Optional[int] = Field(default=300, ge=1, le=8192)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.95, ge=0.0, le=1.0)
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    session_id: Optional[str] = None
    retry: Optional[bool] = False
    feedback_reason: Optional[str] = None
    previous_response: Optional[str] = None



# --- Helper Functions ---
def construct_chatml_prompt(messages: List[Message], default_system: Optional[str] = None) -> str:
    """
    Constructs strict Hermes-3 compliant ChatML prompt:
    <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n
    Supports system, user, assistant, and tool roles with optional names.
    Dynamically falls back to get_default_system_prompt() to load Somi persona.
    """
    has_system = any(m.role.strip().lower() == "system" for m in messages if m.role)
    parts = []

    if not has_system:
        system_text = default_system or get_default_system_prompt()
        parts.append(f"<|im_start|>system\n{system_text.strip()}<|im_end|>\n")

    for msg in messages:
        role = (msg.role or "user").strip().lower()
        content = (msg.content or "").strip()
        name_attr = f" name={msg.name.strip()}" if msg.name and msg.name.strip() else ""
        parts.append(f"<|im_start|>{role}{name_attr}\n{content}<|im_end|>\n")

    # If messages do not conclude with an assistant prefill, prompt the assistant
    if not messages or (messages[-1].role or "").strip().lower() != "assistant":
        parts.append("<|im_start|>assistant\n")

    return "".join(parts)

def sanitize_assistant_output(raw_text: str, custom_stops: Optional[List[str]] = None) -> str:
    """
    Cleans Hermes stop tokens (<|im_end|>, <|eot_id|>, <|end_of_text|>) while preserving
    any tool calling tags (<tool_call>, </tool_call>) and agentic structure.
    Strictly truncates output at the earliest occurrence of any stop token.
    """
    stop_markers = ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|im_start|>"]
    if custom_stops:
        for cs in custom_stops:
            if cs and cs not in stop_markers:
                stop_markers.append(cs)

    earliest_pos = len(raw_text)
    for marker in stop_markers:
        pos = raw_text.find(marker)
        if pos != -1 and pos < earliest_pos:
            earliest_pos = pos

    return raw_text[:earliest_pos].rstrip()

def enforce_context_budget(prompt_text: str, max_tokens: int = 300) -> str:
    """Ensures prompt fits within 8192 context window using heuristic character estimation."""
    max_chars = (MAX_CONTEXT_BUDGET - max_tokens - 100) * 4
    if len(prompt_text) > max_chars:
        logger.warning(f"[ContextBudget] Input prompt ({len(prompt_text)} chars) exceeds budget. Truncating middle...")
        head = prompt_text[:int(max_chars * 0.65)]
        tail = prompt_text[-int(max_chars * 0.35):]
        return head + "\n\n[... Truncated to fit context window ...]\n\n" + tail
    return prompt_text

# --- CPU & ZeroGPU Generation Functions (Zero Torch / Zero Transformers) ---

def generate_on_cpu(prompt_text: str, model_type: str = "normal", max_tokens: int = 300) -> str:
    """CPU generation using dynamic single-model GGUF manager."""
    prompt_text = enforce_context_budget(prompt_text, max_tokens)
    return model_manager.manager.generate(
        prompt=prompt_text,
        model_type=model_type,
        max_tokens=max_tokens
    )

@spaces.GPU(duration=60)
def generate_on_gpu_heavy(prompt_text: str, max_tokens: int = 500) -> str:
    """
    ZeroGPU-accelerated generation for heavy tasks using the exact same Qwen Coder 3B GGUF.
    - n_gpu_layers=-1 offloads all layers to ZeroGPU A100 VRAM
    - n_ctx=8192 accommodates up to 1000+ lines of code
    """
    prompt_text = enforce_context_budget(prompt_text, max_tokens)
    coder_path = model_manager.manager.get_model_path("coding")
    if not HAS_LLAMA_CPP:
        return generate_on_cpu(prompt_text, "coding", max_tokens=max_tokens)

    threads = min(4, os.cpu_count() or 4)
    gpu_model = Llama(
        model_path=coder_path,
        n_ctx=2048,
        n_gpu_layers=-1,
        n_threads=threads,
        n_batch=128,
        verbose=False
    )
    result = gpu_model(prompt_text, max_tokens=max_tokens, stop=["<|im_end|>", "<|endoftext|>"])
    return result["choices"][0]["text"].strip()

def stream_on_cpu(prompt_text: str, model_type: str = "normal", max_tokens: int = 300):
    """Streams generated tokens chunk-by-chunk on CPU."""
    prompt_text = enforce_context_budget(prompt_text, max_tokens)
    model = model_manager.get_model(model_type)
    for chunk in model(prompt_text, max_tokens=max_tokens, stream=True):
        delta = chunk["choices"][0]["text"]
        if delta:
            yield delta

# --- API Routes ---

@app.get("/health")
async def health_check():
    """Uptime, CPU/RAM, Queue, and Model status check (CPU safe: does not trigger early CUDA initialization)."""
    uptime = time.time() - START_TIME
    vm = psutil.virtual_memory()
    cpu_p = psutil.cpu_percent(interval=None)
    active_cpu_model = dual_manager.current_type or (model_manager.manager.current_model_type if hasattr(model_manager, "manager") else None)
    device_name = "cpu_gguf_warm_pool" if active_cpu_model else "cpu_lazy_unloaded"

    return {
        "status": "healthy",
        "service": "Somi Multi-Model Gateway",
        "active_cpu_model": active_cpu_model or "none",
        "device": device_name,
        "ram_used_mb": round((vm.total - vm.available) / (1024 * 1024), 1),
        "ram_percent": vm.percent,
        "cpu_percent": cpu_p,
        "queue_size": request_queue.qsize(),
        "has_zerogpu": HAS_SPACES,
        "uptime_seconds": round(uptime, 2),
        "model_load_error": model_load_error
    }

@app.get("/v1/models")
async def list_models():
    """OpenAI-compatible models catalog endpoint."""
    return {
        "object": "list",
        "data": [
            {"id": MODEL_ID, "object": "model", "created": int(START_TIME), "owned_by": "Qwen"},
            {"id": "Qwen2.5-Coder-3B-Instruct", "object": "model", "created": int(START_TIME), "owned_by": "Qwen"},
            {"id": "Qwen2.5-1.5B-Instruct", "object": "model", "created": int(START_TIME), "owned_by": "Qwen"},
            {"id": "DeepSeek-R1-Distill-Qwen-1.5B", "object": "model", "created": int(START_TIME), "owned_by": "DeepSeek"}
        ]
    }

async def _run_warmup():
    """Shared handler to load active model and run 1-token KV/CPU warmup when idle."""
    start = time.time()
    try:
        warm_type = "vision" if is_vision_loaded() else (dual_manager.current_type or "coding")
        if warm_type == "vision" or is_vision_loaded():
            return {
                "status": "warm",
                "latency_ms": round((time.time() - start) * 1000.0, 2),
                "model": "bartowski/Qwen2-VL-2B-Instruct-GGUF",
                "active_model_type": "vision",
                "n_ctx": 4096,
                "n_batch": 512,
                "backend": "Vision Engine v5 (resident)",
                "message": "Vision model is active in RAM; skipped model swap.",
            }
        if dual_manager.is_busy or request_queue.qsize() > 0:
            return {
                "status": "busy_skipped",
                "active_model_type": warm_type,
                "n_ctx": 2048,
                "n_batch": 256,
                "message": "Skipped warmup because user request is currently active.",
            }
        await dual_manager.warm(warm_type)
        latency = (time.time() - start) * 1000.0
        return {
            "status": "warm",
            "latency_ms": round(latency, 2),
            "model": "SanctumAI/granite-3b-code-instruct-GGUF" if warm_type == "coding" else "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "active_model_type": warm_type,
            "n_ctx": 2048,
            "n_batch": 256,
            "backend": "Dual-Model V4 Warm Pool (CPU)",
            "message": f"Model '{warm_type}' (n_ctx=2048, n_batch=256) is loaded and KV-warmed."
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "detail": str(e)})

@app.get("/v1/warmup")
async def warmup_get(request: Request):
    """Ignore arbitrary bot query strings (?&&&&...) and warm active model."""
    return await _run_warmup()

@app.post("/v1/warmup")
async def warmup_post(request: Request):
    """Ignore arbitrary bot query strings (?&&&&...) and warm active model."""
    return await _run_warmup()

# --- Unified Chat Pipeline (In-Flight Promise, DiskCache, Hysteresis Routing) ---

_inflight: Dict[str, asyncio.Future] = {}
_bg_extract_managers: Dict[str, BgExtractManager] = {}


def _cancel_bg_extract_for_session(session_id: Optional[str]) -> None:
    """Cancel any active streaming background extraction when a live user request arrives."""
    mgr = _bg_extract_managers.get(session_id or "default")
    if mgr is not None:
        mgr.cancel_for_live_user()


def _schedule_v5_bg_extract(img_s: str, base_fj: dict, sess_id: Optional[str]) -> None:
    """P0: Stream-cancelable background extract with 3s debounce (resume = restart on idle)."""
    key = sess_id or "default"
    old_mgr = _bg_extract_managers.get(key)
    if old_mgr is not None:
        old_mgr.cancel_for_live_user()

    def _stream_fn():
        return v5_stream_extract_facts(img_s, "")

    def _save_fn(full_text: str):
        cap_info = v7_parse_caption(full_text)
        parsed = v5_parse_json_safe(full_text) if not cap_info["caption"] else {}
        if not cap_info["caption"] and not parsed:
            return
        merged_u = dict(base_fj or {})
        try:
            prep = v5_prepare_image(img_s, mode="direct")
            if cap_info["caption"]:
                merged_u["caption"] = cap_info["caption"]
                merged_u["summary"] = cap_info["caption"]
                merged_u["traits"] = cap_info["traits"]
            elif parsed:
                merged_u.update(v5_validate_and_fix(parsed, str(merged_u.get("ocr_text") or ""), prep.get("stats") or {}))
            reg = v7_region_colors(img_s)
            merged_u["center_colors"] = reg["center"]
            merged_u["background_colors"] = reg["background"]
        except Exception:
            if cap_info["caption"]:
                merged_u["caption"] = cap_info["caption"]
                merged_u["traits"] = cap_info["traits"]
        merged_u = clean_poisoned_json(merged_u, ocr_text=str(merged_u.get("ocr_text") or ""))
        merged_u["schema_version"] = "v6"
        merged_u["extract_pending"] = False
        merged_u["compressed_facts"] = v5_compress_facts(merged_u, max_chars=1600)
        from services.universal_ingest import render_image_facts_header, render_universal_media_doc
        upd_doc = render_universal_media_doc(
            merged_u,
            render_image_facts_header(merged_u, filename=str((merged_u.get("meta") or {}).get("filename") or "image")),
        )
        if sess_id:
            su = session_memory_store.get_or_create(sess_id)
            su.pin_document(filename="image_v6", extracted_text=upd_doc, summary=str(merged_u.get("caption") or merged_u.get("summary") or "")[:200], size_kb=0.0)
        ih = str(merged_u.get("image_hash") or "")
        if ih:
            neon_save_doc(sess_id or "default", ih, "image_v6", upd_doc, "image")

    mgr = BgExtractManager(stream_extract_fn=_stream_fn, save_fn=_save_fn, debounce_s=3.0)
    _bg_extract_managers[key] = mgr
    mgr.schedule()

async def generate_on_zerogpu(prompt_text: str, max_tokens: int = 500) -> str:
    """Async wrapper executing ZeroGPU heavy generation."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, generate_on_gpu_heavy, prompt_text, max_tokens)

def _resolve_chat_intent(msg: str, cache_cat: str, facts: Optional[dict] = None) -> str:
    """Use v6 route_message: small UI code stays in Vision; only big apps/APIs swap to Granite coding."""
    if cache_cat == "image":
        r = v6_route_message(msg, has_image=True, facts=facts)
        return "coding" if r == "coding_big" else "nontech"
    if cache_cat == "video":
        if is_image_code_build_request(msg):
            return "coding"
        return "nontech"
    return "coding" if is_coding(msg) else "nontech"


async def handle_chat(
    message: str,
    max_tokens: int = 128,
    history_text: str = "",
    doc_text: str = "",
    history_list: Optional[list] = None,
    retry: bool = False,
    session_id: Optional[str] = None,
    feedback_reason: Optional[str] = None,
    previous_response: Optional[str] = None,
) -> str:
    """
    Unified Central Brain Pipeline (V4 Warm Pool + Dual-Model CPU + Fix V2 + Neon):
    1. Greeting? -> <1ms Short Greeting (intro only once per session)
    2. Identity? -> <1ms Short Identity
    3. Router -> 'coding' (Granite 3B) vs 'nontech' (Qwen 1.5B) + Live Web Grounding
    4. Full-Prompt Cache -> Controlled by CACHE_ENABLED (bypassed on retry or live web)
    5. History Limit -> Strict 2 (coding/browser) or 4 (nontech), backed by Neon when enabled
    6. Persist chat to Neon asynchronously at end
    """
    raw_msg = (message or "").strip()
    if not raw_msg:
        return ""

    t_chat_start = time.time()
    _cancel_bg_extract_for_session(session_id)
    msg, inline_doc = split_attached_message(raw_msg)
    if not msg:
        msg = raw_msg

    # P3: Multi-image comparison uses SessionImages (last 2 images, facts_compact only)
    p_cmp = msg.lower()
    if session_id and any(k in p_cmp for k in ("compare", "dono image", "donon", "difference", "fark", "both image", "pehle wali image")):
        sess_cmp = session_memory_store.get_session(session_id)
        if sess_cmp and sess_cmp.images.items:
            cmp_prompt = sess_cmp.images.comparison_prompt(msg)
            if cmp_prompt is None:
                return "Abhi session me sirf 1 image hai. Dono ko compare karne ke liye dusri image bhi upload karo."
            return await safe_dual_manager.generate_nontech_v2(
                cmp_prompt, max_tokens=300, history=[], history_text="", doc_text="", allow_continue=False
            )

    # Resolve doc_text + doc_hash + category (chat/doc/image/video) BEFORE routing; media NEVER mixes old PDFs
    doc_text, doc_hash, cache_cat = get_doc_context_typed(
        session_id, msg, fallback_doc_text=inline_doc or doc_text
    )
    has_doc = bool(doc_text)
    is_media_ctx = cache_cat in ("image", "video")
    facts_json_early = extract_facts_json_from_doc(doc_text) if has_doc else None
    v6_route = v6_route_message(msg, has_image=(cache_cat == "image"), facts=facts_json_early) if cache_cat == "image" else ""
    # P2: Unrelated chat after image upload stays pure nontech with NO image context injected
    if cache_cat == "image" and v6_route == "nontech" and not is_image_json_request(msg, doc_text):
        doc_text, doc_hash, cache_cat, has_doc, is_media_ctx = "", "", "chat", False, False
    # Fix 2: Check image BEFORE text checks; route='vision' when image active
    route = "vision" if cache_cat == "image" else identify_message(msg, has_doc=has_doc)
    want = _resolve_chat_intent(msg, cache_cat, facts=facts_json_early)
    skip_greeting = (want == "coding") or has_doc

    # 1. Fast-Path: Greeting (<1ms, intro only on first turn of a session; NEVER when coding or doc active)
    if route == "greeting" and not skip_greeting:
        existing_hist = []
        if session_id:
            existing_hist = await asyncio.to_thread(neon_get_history, session_id, 1)
            if not existing_hist:
                sess_obj = session_memory_store.get_or_create(session_id)
                if len(sess_obj.messages) > 1:
                    existing_hist = [1]
        if existing_hist:
            return "Haan bolo! Aaj kya kaam karna hai?"
        return GREETING_TEMPLATES[0]

    # 2. Fast-Path: Identity (<1ms, short non-repeating answer; NEVER when coding or doc active)
    if route == "identity" and not skip_greeting:
        return "Main Somi hu. Tumhari coding aur AI assistant. Batao aaj kya banana hai?"

    # 2B. Deterministic PDF project shortcut (only for non-image/non-video PDFs)
    if has_doc and not is_media_ctx and ("pdf" in doc_text.lower() or "1." in doc_text):
        p_low = msg.lower()
        projects = extract_pdf_projects(doc_text)
        if projects:
            if any(k in p_low for k in ("kitne project", "how many project", "total project", "project ideas", "saare project", "list project")):
                lines = [f"Total {len(projects)} project ideas hain:"]
                lines.extend(f"{i + 1}. {p}" for i, p in enumerate(projects))
                return "\n".join(lines)
            m_num = re.search(r"\b(\d+)\s*(?:number|no\.?|wala|nd|rd|th)?\b", p_low)
            if m_num and ("project" in p_low or "number" in p_low or "wala" in p_low):
                idx = int(m_num.group(1))
                if 1 <= idx <= len(projects):
                    return f"{idx} number wala project: {projects[idx - 1]}"
            if "voice" in p_low and ("feature" in p_low or "project" in p_low or "pdf" in p_low or "kya hai" in p_low):
                voice_hits = [p for p in projects if any(w in p.lower() for w in ("voice", "whisper", "audio", "speech"))]
                if voice_hits:
                    return "Voice wala feature / project PDF me:\n" + "\n".join(f"- {v}" for v in voice_hits)

    # 2C. Deterministic Media / Image Facts JSON (Type 6), Absent-Fact Guard (Type 8), & Mismatch Guard
    facts_json = extract_facts_json_from_doc(doc_text) if has_doc else None
    img_type = classify_image_type(msg, doc_text, facts_json) if cache_cat == "image" else ""
    requested_json_keys = extract_requested_json_keys(msg) if (has_doc and is_image_json_request(msg, doc_text)) else []
    if has_doc and is_image_json_request(msg, doc_text) and not requested_json_keys:
        return format_image_json_response(facts_json, doc_text)
    if cache_cat == "image" and not requested_json_keys:
        mismatch_reply = check_image_mismatch(msg, doc_text, facts_json)
        if mismatch_reply:
            return mismatch_reply
        missing_reply = check_missing_fact_question(msg, facts_json, doc_text)
        if missing_reply:
            return missing_reply

    # 3. Dual Router + Hash-Scoped Cache (never hit cache without image_hash/doc_hash)
    reason_txt = (feedback_reason or "").strip()
    if not reason_txt and session_id:
        pending_corr = get_session_correction(session_id)
        if pending_corr:
            reason_txt = pending_corr
            clear_session_correction(session_id)
    if reason_txt:
        retry = True
    guidance_lines = []
    sess_guidance = get_session_guidance(session_id or "")
    if sess_guidance:
        guidance_lines.append(sess_guidance)
    if reason_txt:
        guidance_lines.append(f"USER CORRECTION FOR THIS RETRY (MUST FOLLOW): {reason_txt}")
    gen_msg = f"{msg}\n\n[Apply User Feedback Fix: {reason_txt}]" if reason_txt else msg
    gen_doc_base = doc_text
    compressed_v4 = ""
    if cache_cat == "image" and isinstance(facts_json, dict):
        compressed_v4 = str(facts_json.get("compressed_facts") or compress_facts(facts_json, max_chars=1600))
        if want == "coding":
            # v4 vision_then_coding: send compressed facts (~400 tokens) instead of bloated raw JSON
            gen_doc_base = f"[COMPRESSED IMAGE FACTS]\n{compressed_v4}"
        elif not requested_json_keys and not v7_wants_json(msg):
            readable_ctx = facts_to_readable_text(facts_json)
            if readable_ctx:
                gen_doc_base = readable_ctx
                compressed_v4 = readable_ctx
        ts_meta = facts_json.get("type_style") if isinstance(facts_json.get("type_style"), dict) else {}
        is_col_flag = facts_json.get("is_colored") if facts_json.get("is_colored") is not None else ts_meta.get("is_colored")
        if is_col_flag is False:
            gen_doc_base = f"{gen_doc_base}\n[COLOR FACT: is_colored=false (black-white monochrome image), exact clothing/jacket color cannot be known.]".strip()
    if guidance_lines:
        g_block = "USER STYLE & FEEDBACK RULES:\n" + "\n".join(guidance_lines)
        gen_doc_base = f"{gen_doc_base}\n\n{g_block}".strip() if gen_doc_base else g_block

    live_web = (want == "nontech") and (not has_doc) and needs_fresh_web(msg)
    effective_max = 800 if want == "coding" else (256 if cache_cat == "image" else 300)
    if cache_cat == "image" and (doc_hash or (facts_json or {}).get("image_hash")):
        scoped_img_h = (facts_json or {}).get("image_hash") or doc_hash
        scoped_msg = v6_cache_key(scoped_img_h, msg, mode=v6_route or "direct")
    else:
        scoped_msg = get_cache_key(
            want, msg, effective_max, doc_hash=doc_hash, category=cache_cat
        )
    cache_allowed = is_cache_enabled() and not retry and not live_web and not reason_txt and (not has_doc or bool(doc_hash))

    if cache_allowed:
        cached = cache_manager.get(scoped_msg)
        if cached:
            logger.info(f"[Cache Hit:{want}] Immediate return for query: {msg[:30]}...")
            return cached

    # 4. In-Flight Promise Deduplication
    cache_key = f"{scoped_msg}:live:{time.time()}" if (retry or live_web or not cache_allowed) else scoped_msg
    if cache_allowed and cache_key in _inflight:
        logger.info(f"[In-Flight Dedup] Awaiting active generation for: {msg[:30]}...")
        try:
            return await _inflight[cache_key]
        except Exception:
            pass

    loop = asyncio.get_running_loop()
    future = loop.create_future()
    _inflight[cache_key] = future

    # Load bounded history from Neon if connected (2 coding/browser, 4 nontech)
    bounded_history = format_history_for_route(history_list or [], want, is_browser=live_web)
    if session_id:
        neon_limit = 2 if (want == "coding" or live_web) else 4
        neon_rows = await asyncio.to_thread(neon_get_history, session_id, neon_limit)
        if neon_rows:
            bounded_history = format_history_for_route(neon_rows, want, is_browser=live_web)

    web_source_used = ""
    used_vision_model = False
    try:
        effective_max = max(effective_max, resolve_max_tokens(want, max_tokens))

        # 5A. Optional HF Router only when cpu_only is explicitly False
        if not FAST_SETTINGS.get("cpu_only", True):
            prompt = f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"
            fast_res = await generate_fast(prompt, max_tokens=effective_max, request_id=cache_key[:8])
            if fast_res.get("ok") and fast_res.get("text"):
                ans = sanitize_assistant_output(fast_res["text"])
                if ans:
                    if cache_allowed:
                        cache_manager.set(scoped_msg, ans)
                    if not future.done():
                        future.set_result(ans)
                    return ans

        # 5B. Dual-Model CPU V4 (Granite 3B for coding, Qwen 1.5B for nontech, swap on demand)
        if request_queue.full():
            raise HTTPException(status_code=429, detail="Line full hai, 5 second baad try karo.")
        await request_queue.put(1)

        try:
            if route == "heavy":
                try:
                    logger.info("Routing heavy request to ZeroGPU...")
                    ans = await generate_on_zerogpu(msg, max_tokens=max(effective_max, 256))
                except Exception as e:
                    logger.warning(f"ZeroGPU fallback to DualModel coding CPU: {e}")
                    ans = await safe_dual_manager.generate_verified_coding(
                        gen_msg,
                        max_tokens=effective_max,
                        history_text=history_text,
                        doc_text=gen_doc_base,
                    )
            else:
                logger.info(f"Routing request to DualModel CPU (want={want}, route={route}, max_tokens={effective_max})...")
                if want == "coding":
                    if is_big_code_request(msg):
                        logger.info("Routing Big Code multi-file project request through 5-Step Big Code Engine...")
                        proj = await run_big_code_workflow(gen_msg, safe_dual_manager)
                        ans = proj["markdown"]
                    else:
                        ans = await safe_dual_manager.generate_verified_coding(
                            gen_msg,
                            max_tokens=effective_max,
                            history_text=history_text,
                            doc_text=gen_doc_base,
                        )
                else:
                    web_res = None
                    merged_doc = gen_doc_base
                    if live_web:
                        logger.info(f"[WebBoth] Fetching live data for: {msg[:40]}...")
                        web_res = await asyncio.to_thread(search_both, msg)
                        if not web_res.get("used"):
                            ans = "Fresh data nahi mila."
                            if not future.done():
                                future.set_result(ans)
                            return ans
                        web_source_used = web_res.get("source", "")
                        web_ctx = format_web_context(web_res)
                        merged_doc = f"{web_ctx}\n\n{gen_doc_base}".strip() if gen_doc_base else web_ctx

                    try:
                        if requested_json_keys:
                            # Fix 6: Enforce ONLY user-requested keys without injecting conflicting system schemas or File: app.py
                            schema_prompt = (
                                f"{gen_msg}\n\n"
                                f"[STRICT JSON SCHEMA: Return ONLY valid JSON with EXACTLY these keys: {', '.join(requested_json_keys)}. "
                                "If any key is unclear or uncolored, set value to 'not clearly visible'. No extra keys, no prose outside JSON.]"
                            )
                            thumb_b64 = get_session_media_thumb(session_id, doc_hash=doc_hash) if cache_cat == "image" else ""
                            is_v3_depth = isinstance(facts_json, dict) and facts_json.get("schema_version") in ("v3", "v4", "v5", "v6")
                            if thumb_b64 and not is_v3_depth:
                                used_vision_model = True
                                raw_j = await safe_dual_manager.generate_vision_safe(
                                    schema_prompt, image_data_url=thumb_b64, doc_facts=merged_doc, max_tokens=180
                                )
                            else:
                                raw_j = await safe_dual_manager.generate_nontech_v2(
                                    schema_prompt, max_tokens=180, history=[], history_text="", doc_text=merged_doc, allow_continue=False
                                )
                            ok_schema, parsed_j = validate_json_keys_strict(raw_j, requested_json_keys)
                            if not ok_schema:
                                retry_schema_p = (
                                    f"REJECTED: extra or missing keys. Return ONLY a JSON object with EXACTLY these keys: {requested_json_keys}.\n"
                                    f"Original task: {msg}"
                                )
                                raw_j2 = await safe_dual_manager.generate_vision_safe(
                                    retry_schema_p, image_data_url=thumb_b64, doc_facts=merged_doc, max_tokens=180
                                ) if (thumb_b64 and not is_v3_depth) else await safe_dual_manager.generate_nontech_v2(
                                    retry_schema_p, max_tokens=180, history=[], history_text="", doc_text=merged_doc, allow_continue=False
                                )
                                ok_schema2, parsed_j2 = validate_json_keys_strict(raw_j2, requested_json_keys)
                                parsed_final = parsed_j2 if ok_schema2 else (parsed_j2 or parsed_j)
                            else:
                                parsed_final = parsed_j
                            ans = format_strict_json_answer(parsed_final, requested_json_keys, fallback_json=facts_json)
                        elif cache_cat == "image" and isinstance(facts_json, dict) and facts_json.get("schema_version") in ("v5", "v6"):
                            img_path_cand = str(facts_json.get("image_path") or "")
                            img_src = img_path_cand if (img_path_cand and os.path.exists(img_path_cand)) else get_session_media_thumb(session_id, doc_hash=doc_hash)
                            v7_r = route_v7(msg, has_caption=bool(facts_json.get("caption") or facts_json.get("summary")))
                            v5_tried = False

                            # P2: Trait-based web search + >=3 trait confirmation ONLY when user asks character identity
                            if v7_r == "identity_search":
                                traits = list(facts_json.get("traits") or [])
                                if not traits and img_src and getattr(safe_dual_manager.ingest_vision_once, "__qualname__", "") == "DualModelManagerSafe.ingest_vision_once":
                                    try:
                                        bg_cap = await asyncio.to_thread(v5_extract_bg, img_src, str(facts_json.get("ocr_text") or ""))
                                        if isinstance(bg_cap, dict) and bg_cap.get("facts"):
                                            facts_json.update(bg_cap["facts"])
                                            traits = list(facts_json.get("traits") or [])
                                    except Exception:
                                        pass
                                img_h_id = str(facts_json.get("image_hash") or doc_hash)
                                cached_id = facts_json.get("identity") or (await asyncio.to_thread(neon_get_image_identity, img_h_id) if img_h_id else None)
                                verdict = await asyncio.to_thread(id_search_answer, traits, search_results_list, cached_id)
                                if img_h_id and verdict.get("status") in ("confirmed", "possible") and verdict.get("source") != "cache":
                                    await asyncio.to_thread(neon_save_image_identity, img_h_id, verdict)
                                id_prompt = id_answer_prompt(traits, verdict)
                                ans = await safe_dual_manager.generate_nontech_v2(
                                    id_prompt, max_tokens=256, history=[], history_text="", doc_text="", allow_continue=False
                                )
                                v5_tried = bool(ans)
                            elif img_src and getattr(safe_dual_manager.ingest_vision_once, "__qualname__", "") == "DualModelManagerSafe.ingest_vision_once":
                                try:
                                    def _v5_chat_search(q: str) -> str:
                                        try:
                                            return str((search_both(q) or {}).get("answer") or "")
                                        except Exception:
                                            return ""
                                    use_direct_vision = (
                                        v7_r == "live_vision"
                                        or bool(facts_json.get("extract_pending"))
                                        or v6_route in ("vision_crop", "vision_small_code", "vision_direct")
                                    )
                                    v5_fn = v5_analyze_image if use_direct_vision else v5_answer_followup
                                    v5_args = (
                                        (img_src, gen_msg, "", "fast", _v5_chat_search)
                                        if v5_fn is v5_analyze_image
                                        else (img_src, gen_msg, facts_json, "", _v5_chat_search)
                                    )
                                    v5_out = await asyncio.to_thread(v5_fn, *v5_args)
                                    if isinstance(v5_out, dict) and v5_out.get("answer"):
                                        ans = v5_out["answer"]
                                        used_vision_model = True
                                        v5_tried = True
                                        if not use_direct_vision and v6_answer_needs_recheck(ans, facts_json):
                                            recheck_out = await asyncio.to_thread(v5_analyze_image, img_src, gen_msg, "", "fast", _v5_chat_search)
                                            if isinstance(recheck_out, dict) and recheck_out.get("answer"):
                                                ans = recheck_out["answer"]
                                except Exception as v5_chat_err:
                                    logger.debug(f"[VisionV7] Fallback to caption Q&A ({v5_chat_err})")

                            if not v5_tried:
                                # P0: Use clean human-readable caption/traits/region_colors (no raw JSON dump to model)
                                readable_v6 = facts_to_readable_text(facts_json)
                                compact_ctx = (
                                    readable_v6
                                    if (readable_v6 and not v7_wants_json(gen_msg))
                                    else v5_compress_facts(facts_json, max_chars=1600)
                                )
                                prompt_for_ans = build_answer_prompt(gen_msg, compact_ctx)
                                ans = await safe_dual_manager.generate_nontech_v2(
                                    prompt_for_ans,
                                    max_tokens=effective_max,
                                    history=bounded_history,
                                    history_text=history_text,
                                    doc_text=compact_ctx,
                                    allow_continue=False,
                                )
                        elif is_media_ctx and (
                            route_v7(gen_msg, has_caption=bool((facts_json or {}).get("caption"))) == "live_vision"
                            or needs_vision_model(gen_msg, doc_text)
                        ):
                            thumb_b64 = get_session_media_thumb(session_id, doc_hash=doc_hash)
                            if thumb_b64:
                                logger.info("Routing visual chat query directly to Qwen2-VL-2B Vision with image...")
                                used_vision_model = True
                                ans = await safe_dual_manager.generate_vision_safe(
                                    gen_msg,
                                    image_data_url=thumb_b64,
                                    doc_facts=merged_doc,
                                    max_tokens=256,
                                )
                            else:
                                ans = await safe_dual_manager.generate_nontech_v2(
                                    gen_msg,
                                    max_tokens=effective_max,
                                    history=bounded_history,
                                    history_text=history_text,
                                    doc_text=merged_doc,
                                    allow_continue=False,
                                )
                        else:
                            nt_kwargs = {"allow_continue": False} if cache_cat == "image" else {}
                            prompt_for_ans = build_answer_prompt(gen_msg, compressed_v4) if (cache_cat == "image" and compressed_v4) else gen_msg
                            ans = await safe_dual_manager.generate_nontech_v2(
                                prompt_for_ans,
                                max_tokens=effective_max,
                                history=bounded_history,
                                history_text=history_text,
                                doc_text=merged_doc,
                                **nt_kwargs,
                            )
                            if cache_cat == "image" and ans and not used_vision_model:
                                ok_facts, bad_words = validate_image_answer(ans, doc_text, msg)
                                v4_flags = check_answer(ans, facts_json or {}, doc_text)
                                if (not ok_facts) or v4_flags:
                                    logger.warning(f"[ImageGuard v4] Issues detected (bad_words={bad_words}, flags={v4_flags}); regenerating strictly (max 1)...")
                                    strict_p = build_strict_image_regen_prompt(gen_msg, compressed_v4 or doc_text, bad_words + v4_flags)
                                    retry_ans = await safe_dual_manager.generate_nontech_v2(
                                        strict_p,
                                        max_tokens=effective_max,
                                        history=[],
                                        history_text="",
                                        doc_text=merged_doc,
                                        allow_continue=False,
                                    )
                                    ok_retry, _ = validate_image_answer(retry_ans, doc_text, msg)
                                    retry_flags = check_answer(retry_ans, facts_json or {}, doc_text)
                                    bad_retry_num = any(f.startswith("invented_number:") for f in retry_flags)
                                    ans = retry_ans if (ok_retry and not bad_retry_num and retry_ans) else build_grounded_fallback_answer(facts_json, doc_text, msg)
                    except Exception:
                        if web_res and web_res.get("answer"):
                            ans = web_res["answer"][:600]
                        else:
                            raise

                    if web_res and web_res.get("used"):
                        ans = (ans or "") + format_web_sources(web_res)
        except Exception as gen_err:
            logger.exception(f"Generation error: {gen_err}")
            ans = f"Model timeout / error ho gaya ({type(gen_err).__name__}: {str(gen_err)}). Dobara try karo ya chhota prompt bhejo."
        finally:
            try:
                request_queue.get_nowait()
                request_queue.task_done()
            except Exception:
                pass

        ans = sanitize_assistant_output(ans)
        if cache_cat == "image" and ans:
            ans = sanitize_vision_text(ans)
        if ans and want != "coding" and not requested_json_keys and not v7_wants_json(msg):
            ans = ensure_text_response(ans, allow_json=False)
        if ans and want == "coding" and "**File:**" not in ans and not is_big_code_request(msg):
            ans = format_code_with_filename(ans, msg)
        if cache_allowed and ans:
            cache_manager.set(scoped_msg, ans)

        history_ans = (ans or "").split("\nSources")[0].strip()
        elapsed_ms = int((time.time() - t_chat_start) * 1000)
        model_label = "Qwen2-VL-2B" if used_vision_model else ("Granite-3B" if want == "coding" else "Qwen-1.5B")
        # P2: Non-blocking DB write so Neon latency/failure never slows or breaks chat
        asyncio.create_task(
            asyncio.to_thread(
                neon_save_chat,
                session_id or "default",
                want,
                msg,
                history_ans,
                model_label,
                web_source_used,
                len((ans or "").split()),
                elapsed_ms,
            )
        )

        if not future.done():
            future.set_result(ans)
        return ans
    except Exception as exc:
        logger.exception(f"Pipeline error: {exc}")
        ans = f"Model timeout / error ho gaya ({type(exc).__name__}: {str(exc)}). Dobara try karo ya chhota prompt bhejo."
        if not future.done():
            future.set_result(ans)
        return ans
    finally:
        _inflight.pop(cache_key, None)

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, background_tasks: BackgroundTasks):
    """
    OpenAI-compatible Chat Completion endpoint wired directly to handle_chat():
    - Streaming (SSE) and Non-Streaming supported
    - Preserves session rolling buffer when session_id is supplied
    """
    if not req.messages:
        raise HTTPException(status_code=400, detail="The 'messages' array must not be empty.")

    # Extract latest user message for routing and processing
    last_user_msg = ""
    for m in reversed(req.messages):
        if (m.role or "").strip().lower() == "user" and m.content:
            last_user_msg = m.content.strip()
            break

    if not last_user_msg:
        last_user_msg = "Hello"

    _cancel_bg_extract_for_session(req.session_id)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created_ts = int(time.time())
    target_model = req.model or MODEL_ID

    # Session Memory recording & compact history/doc extraction (max 600 / 1200 chars)
    clean_last_msg, inline_doc = split_attached_message(last_user_msg)
    if not clean_last_msg:
        clean_last_msg = last_user_msg

    session = None
    if req.session_id:
        session = session_memory_store.get_or_create(req.session_id)
        session.add_message("user", clean_last_msg)

    doc_text, doc_hash, cache_cat = get_doc_context_typed(
        req.session_id, clean_last_msg, fallback_doc_text=inline_doc
    )
    has_doc = bool(doc_text)

    facts_peek_stream = extract_facts_json_from_doc(doc_text) if has_doc else None
    v6_route_peek = v6_route_message(clean_last_msg, has_image=(cache_cat == "image"), facts=facts_peek_stream) if cache_cat == "image" else ""
    if cache_cat == "image" and v6_route_peek == "nontech" and not is_image_json_request(clean_last_msg, doc_text):
        doc_text, doc_hash, cache_cat, has_doc = "", "", "chat", False

    want_peek = _resolve_chat_intent(clean_last_msg, cache_cat, facts=facts_peek_stream)
    live_peek = (want_peek == "nontech") and (not has_doc) and needs_fresh_web(clean_last_msg)
    hist_list = format_history_for_route(
        [{"role": m.role, "content": m.content.strip().split("\nSources")[0].strip()} for m in req.messages[:-1] if m.content],
        want_peek,
        is_browser=live_peek,
    )
    hist_turns = [f"{h['role']}:{h['content']}" for h in hist_list[-2:]]
    history_text = "\n".join(hist_turns)[-600:]
    eff_max = 800 if want_peek == "coding" else 300

    # 1. Real-time Streaming (SSE): Instant on fast-path/cache, true token-by-token on Dual CPU
    reason_req = (req.feedback_reason or "").strip()
    scoped_peek = get_cache_key(
        want_peek, clean_last_msg, eff_max, doc_hash=doc_hash, category=cache_cat
    )
    is_retry = bool(req.retry) or bool(reason_req)
    if req.stream:
        facts_json_peek = extract_facts_json_from_doc(doc_text) if has_doc else None
        img_src_peek = ""
        if cache_cat == "image" and isinstance(facts_json_peek, dict):
            _ip = str(facts_json_peek.get("image_path") or "")
            img_src_peek = _ip if (_ip and os.path.exists(_ip)) else get_session_media_thumb(req.session_id, doc_hash=doc_hash)
        v7_r_peek = route_v7(clean_last_msg, has_caption=bool(facts_json_peek and (facts_json_peek.get("caption") or facts_json_peek.get("summary")))) if (cache_cat == "image" and isinstance(facts_json_peek, dict)) else ""
        can_stream_v5_vision = bool(
            cache_cat == "image"
            and want_peek != "coding"
            and img_src_peek
            and isinstance(facts_json_peek, dict)
            and facts_json_peek.get("schema_version") in ("v5", "v6")
            and v7_r_peek != "identity_search"
            and (v7_r_peek == "live_vision" or facts_json_peek.get("extract_pending") or needs_vision_model(clean_last_msg, doc_text))
            and not v7_wants_json(clean_last_msg)
            and not check_missing_fact_question(clean_last_msg, facts_json_peek, doc_text)
            and getattr(safe_dual_manager.ingest_vision_once, "__qualname__", "") == "DualModelManagerSafe.ingest_vision_once"
        )
        route_peek = identify_message(clean_last_msg, has_doc=has_doc)
        is_fast_path = (
            (route_peek in ("greeting", "identity") and want_peek != "coding" and not has_doc and not reason_req)
            or (is_cache_enabled() and not is_retry and not live_peek and not has_doc and not reason_req and cache_manager.has(scoped_peek))
            or (want_peek == "coding" and is_big_code_request(clean_last_msg))
            or live_peek
            or (has_doc and not can_stream_v5_vision)
        )

        async def _bg_v5_extract_and_save(img_s: str, base_fj: dict, sess_id: Optional[str]):
            try:
                def _bg_s(q: str) -> str:
                    try:
                        return str((search_both(q) or {}).get("answer") or "")
                    except Exception:
                        return ""
                ex_res = await asyncio.to_thread(v5_extract_bg, img_s, "", _bg_s)
                if isinstance(ex_res, dict) and ex_res.get("facts"):
                    merged_u = dict(base_fj or {})
                    merged_u.update(ex_res["facts"])
                    merged_u["extract_pending"] = False
                    merged_u["compressed_facts"] = ex_res.get("facts_compact") or ""
                    from services.universal_ingest import render_image_facts_header, render_universal_media_doc
                    upd_doc = render_universal_media_doc(
                        merged_u,
                        render_image_facts_header(merged_u, filename=str((merged_u.get("meta") or {}).get("filename") or "image")),
                    )
                    if sess_id:
                        su = session_memory_store.get_or_create(sess_id)
                        su.pin_document(filename="image_v5", extracted_text=upd_doc, summary=str(merged_u.get("summary") or "")[:200], size_kb=0.0)
                    ih = str(merged_u.get("image_hash") or "")
                    if ih:
                        await asyncio.to_thread(neon_save_doc, sess_id or "default", ih, "image_v5", upd_doc, "image")
            except Exception as bg_e:
                logger.debug(f"[VisionV5 BG Extract] {bg_e}")

        async def event_generator():
            try:
                initial_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": target_model,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None
                    }]
                }
                yield f"data: {json.dumps(initial_chunk)}\n\n"

                if can_stream_v5_vision:
                    v5_stream_ok = False
                    acc_v5 = []
                    try:
                        loop = asyncio.get_running_loop()
                        q_tok: asyncio.Queue = asyncio.Queue()

                        def _producer():
                            try:
                                for d_tok in v5_stream_direct(img_src_peek, clean_last_msg):
                                    loop.call_soon_threadsafe(q_tok.put_nowait, ("tok", d_tok))
                            except Exception as pr_err:
                                loop.call_soon_threadsafe(q_tok.put_nowait, ("err", pr_err))
                            finally:
                                loop.call_soon_threadsafe(q_tok.put_nowait, ("done", None))

                        asyncio.create_task(asyncio.to_thread(_producer))
                        prefix_buf = []
                        buffering_json = None  # None=undecided, True=buffer JSON to text, False=stream immediately
                        while True:
                            kind, payload = await q_tok.get()
                            if kind == "err":
                                raise payload
                            if kind == "done":
                                break
                            if payload:
                                acc_v5.append(payload)
                                v5_stream_ok = True
                                if buffering_json is None:
                                    prefix_buf.append(payload)
                                    joined_pre = "".join(prefix_buf).lstrip()
                                    if not joined_pre:
                                        continue
                                    if joined_pre.startswith("{") or joined_pre.startswith("[") or joined_pre.startswith("```json"):
                                        buffering_json = True
                                        continue
                                    if len(joined_pre) < 7 and ("```json".startswith(joined_pre) or joined_pre.startswith("```")):
                                        continue
                                    buffering_json = False
                                    for p_tok in prefix_buf:
                                        chunk = {
                                            "id": completion_id,
                                            "object": "chat.completion.chunk",
                                            "created": created_ts,
                                            "model": target_model,
                                            "choices": [{"index": 0, "delta": {"content": p_tok}, "finish_reason": None}],
                                        }
                                        yield f"data: {json.dumps(chunk)}\n\n"
                                    prefix_buf.clear()
                                    continue
                                if buffering_json:
                                    continue
                                chunk = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": target_model,
                                    "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk)}\n\n"
                        if v5_stream_ok:
                            full_v5_ans = ensure_text_response("".join(acc_v5).strip(), allow_json=False)
                            if buffering_json or prefix_buf:
                                emit_txt = full_v5_ans if buffering_json else "".join(prefix_buf)
                                if emit_txt:
                                    chunk = {
                                        "id": completion_id,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": target_model,
                                        "choices": [{"index": 0, "delta": {"content": emit_txt}, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(chunk)}\n\n"
                            if session and full_v5_ans:
                                session.add_message("assistant", full_v5_ans)
                            _schedule_v5_bg_extract(img_src_peek, facts_json_peek, req.session_id)
                    except Exception as vs_err:
                        logger.debug(f"[VisionV5 StreamFallback] {vs_err}")
                        v5_stream_ok = False

                    if not v5_stream_ok:
                        ans = await handle_chat(
                            last_user_msg,
                            max_tokens=eff_max,
                            history_text=history_text,
                            doc_text=doc_text,
                            history_list=hist_list,
                            retry=is_retry,
                            session_id=req.session_id,
                            feedback_reason=reason_req,
                            previous_response=req.previous_response,
                        )
                        if session and ans:
                            session.add_message("assistant", ans.split("\nSources")[0].strip())
                        words = ans.split(" ")
                        for i, word in enumerate(words):
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": target_model,
                                "choices": [{"index": 0, "delta": {"content": (word + (" " if i < len(words) - 1 else ""))}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                            await asyncio.sleep(0.005)
                elif is_fast_path:
                    ans = await handle_chat(
                        last_user_msg,
                        max_tokens=eff_max,
                        history_text=history_text,
                        doc_text=doc_text,
                        history_list=hist_list,
                        retry=is_retry,
                        session_id=req.session_id,
                        feedback_reason=reason_req,
                        previous_response=req.previous_response,
                    )
                    if session and ans:
                        session.add_message("assistant", ans.split("\nSources")[0].strip())
                    words = ans.split(" ")
                    for i, word in enumerate(words):
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": target_model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": (word + (" " if i < len(words) - 1 else ""))},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                        await asyncio.sleep(0.005)
                else:
                    # True token-by-token Dual CPU streaming serialized under _gen_lock (with V2 stops + continue)
                    acc = []
                    stream_prompt = f"{clean_last_msg}\n\n[Apply User Feedback Fix: {reason_req}]" if reason_req else clean_last_msg
                    sess_g = get_session_guidance(req.session_id or "")
                    g_lines = ([sess_g] if sess_g else []) + ([f"USER CORRECTION FOR THIS RETRY (MUST FOLLOW): {reason_req}"] if reason_req else [])
                    stream_doc = doc_text
                    if g_lines:
                        gb = "USER STYLE & FEEDBACK RULES:\n" + "\n".join(g_lines)
                        stream_doc = f"{doc_text}\n\n{gb}".strip() if doc_text else gb
                    async for tok in safe_dual_manager.stream_verified_safe(
                        want_peek,
                        stream_prompt,
                        max_tokens=eff_max,
                        history_text=history_text,
                        doc_text=stream_doc,
                        history=hist_list,
                    ):
                        acc.append(tok)
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": target_model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": tok},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"

                    raw_joined = sanitize_assistant_output("".join(acc))
                    if want_peek == "nontech":
                        full_text = clean_nontech_output(raw_joined, allow_json=v7_wants_json(clean_last_msg))
                    else:
                        fn_v3 = expected_fn_v3(clean_last_msg, detect_lang_v3(clean_last_msg))
                        full_text = format_code_with_filename(clean_coding_output(raw_joined, fn_v3), clean_last_msg)
                    if full_text:
                        if is_cache_enabled() and not live_peek and not has_doc:
                            cache_manager.set(scoped_peek, full_text)
                        clean_hist_text = full_text.split("\nSources")[0].strip()
                        if session:
                            session.add_message("assistant", clean_hist_text)
                        background_tasks.add_task(
                            neon_save_chat,
                            req.session_id or "default",
                            want_peek,
                            clean_last_msg,
                            clean_hist_text,
                            "Granite-3B" if want_peek == "coding" else "Qwen-1.5B",
                            "",
                            len(full_text.split()),
                            0,
                        )

                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": target_model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Streaming error: {e}")
                err_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": target_model,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": f"\n[Generation Error: {str(e)}]"},
                        "finish_reason": "error"
                    }]
                }
                yield f"data: {json.dumps(err_chunk)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Content-Type": "text/event-stream; charset=utf-8"
            }
        )

    # 2. Non-Streaming execution via unified brain
    start_t = time.time()
    ans = await handle_chat(
        last_user_msg,
        max_tokens=eff_max,
        history_text=history_text,
        doc_text=doc_text,
        history_list=hist_list,
        retry=is_retry,
        session_id=req.session_id,
        feedback_reason=reason_req,
        previous_response=req.previous_response,
    )
    duration = time.time() - start_t

    if session and ans:
        session.add_message("assistant", ans.split("\nSources")[0].strip())

    # 2. Non-Streaming JSON Response
    prompt_tokens = max(len(last_user_msg.split()), 1)
    completion_tokens = max(len(ans.split()), 1)

    res_payload = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": target_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": ans
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        },
        "_gateway_metadata": {
            "execution_time_seconds": round(duration, 3),
            "route": str(identify_message(last_user_msg)),
            "model_used": want_peek,
            "cached": is_cache_enabled() and (not is_retry) and (not live_peek) and cache_manager.has(scoped_peek)
        }
    }
    if req.session_id:
        res_payload["session_id"] = req.session_id
    return res_payload

class DirectChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    max_tokens: Optional[int] = 300
    retry: Optional[bool] = False

@app.post("/chat")
async def direct_chat_endpoint(req: DirectChatRequest):
    """
    Direct Chat Endpoint wired directly to handle_chat()
    """
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    t0 = time.time()
    answer = await handle_chat(
        msg,
        max_tokens=req.max_tokens or 300,
        retry=bool(req.retry),
        session_id=req.session_id,
    )
    latency_ms = (time.time() - t0) * 1000.0

    want_msg = "coding" if is_coding(msg) else "nontech"
    v2_key = get_cache_key(want_msg, msg, 800 if want_msg == "coding" else 300)
    return {
        "answer": answer,
        "route": str(identify_message(msg)),
        "model_used": want_msg,
        "cached": is_cache_enabled() and (not bool(req.retry)) and cache_manager.has(v2_key),
        "latency_ms": round(latency_ms, 2)
    }

# --- Code Generation Endpoint (Validation + Cache + Promise + Timeout + Guardrail) ---

class CodeGenRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=8000)
    language: str = Field(default='python')
    idempotency_key: Optional[str] = None
    limit: int = Field(default=1, ge=1, le=5)
    offset: int = Field(default=0, ge=0)

@app.post('/generate_code')
async def generate_code_endpoint(req: Request, body: CodeGenRequest, authorization: Optional[str] = Header(None)):
    request_id = f"req_{uuid.uuid4().hex[:8]}"
    if not _check_auth(authorization, None):
        return JSONResponse({'ok': False, 'error_code': 'UNAUTHORIZED', 'message': 'Login chahiye', 'request_id': request_id}, status_code=401)
    ip = req.client.host if req.client else 'unknown'
    if not _check_rate(ip):
        return JSONResponse({'ok': False, 'error_code': 'RATE_LIMIT', 'message': 'Thoda slow karo', 'request_id': request_id}, status_code=429)
    active_mgr = getattr(model_manager, "model_manager", model_manager)
    result = await generate_code(body.model_dump(), request_id, active_mgr)
    result['pagination'] = {'limit': body.limit, 'offset': body.offset}
    return JSONResponse(result, status_code=200 if result.get('ok') else 400)


class BigCodeRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=8000)
    max_files: int = Field(default=7, ge=2, le=10)


@app.post('/v1/big-code')
async def big_code_endpoint(req: Request, body: BigCodeRequest, authorization: Optional[str] = Header(None)):
    """5-Step Big Code + Universal Engine endpoint: Plan -> Per-file + 1-line summaries -> Verify & Wire."""
    request_id = f"big_{uuid.uuid4().hex[:8]}"
    if not _check_auth(authorization, None):
        return JSONResponse({'ok': False, 'error_code': 'UNAUTHORIZED', 'message': 'Login chahiye', 'request_id': request_id}, status_code=401)
    ip = req.client.host if req.client else 'unknown'
    if not _check_rate(ip):
        return JSONResponse({'ok': False, 'error_code': 'RATE_LIMIT', 'message': 'Thoda slow karo', 'request_id': request_id}, status_code=429)
    proj = await run_big_code_workflow(body.prompt, safe_dual_manager, max_files=body.max_files)
    proj['request_id'] = request_id
    return JSONResponse(proj, status_code=200)

@app.get('/example-human-page', response_class=HTMLResponse)
async def serve_example_human_page():
    """Human Frontend example page adhering to FRONTEND_HUMAN_RULES.md"""
    p = Path(__file__).parent / "templates_new" / "example-human-page.html"
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Page not found")


@app.get('/chat-v2', response_class=HTMLResponse)
async def serve_chat_v2_page():
    """Somi Chat V2 UI (templates_new/chat.html) leaving templates/index.html untouched."""
    p = Path(__file__).parent / "templates_new" / "chat.html"
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Chat V2 page not found")


@app.post('/v1/feedback')
async def feedback_endpoint(req: Request):
    """Save Good/Bad/Retry feedback + optional bad reason to JSONL, session style memory, and Neon Postgres."""
    body = await req.json()
    sid = body.get("session_id", "default")
    reason = body.get("reason", "")
    rating = (body.get("rating") or "").strip().lower()
    prompt_val = body.get("prompt_text") or body.get("prompt") or ""
    resp_val = body.get("response_text") or body.get("response") or ""
    prompt_id = body.get("prompt_id") or f"fb_{int(time.time() * 1000)}"
    res = save_feedback(
        prompt_id,
        prompt_val,
        resp_val,
        rating,
        body.get("retry", False),
        reason=reason,
        session_id=sid,
    )
    if res.get("ok"):
        if rating == "bad" and reason and sid:
            save_session_correction(sid, reason)
        await asyncio.to_thread(
            neon_save_feedback,
            sid,
            body.get("message_id"),
            rating,
            prompt_val,
            resp_val,
            reason=reason,
        )
        res["guidance"] = get_session_guidance(sid)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post('/v1/notes')
async def create_note_endpoint(req: Request):
    """Create a persistent shareable & exportable Notes link for any assistant response."""
    body = await req.json()
    res = create_shared_note(
        prompt_text=body.get("prompt_text", ""),
        response_text=body.get("response_text", ""),
        title=body.get("title", ""),
        session_id=body.get("session_id", "default"),
    )
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    base_url = str(req.base_url).rstrip("/")
    res["full_url"] = f"{base_url}{res['url']}"
    return JSONResponse(res, status_code=200)


@app.get('/notes/{note_id}', response_class=HTMLResponse)
async def view_shared_note(note_id: str):
    """Open shared response link formatted like clean printable/exportable Notes."""
    note = get_shared_note(note_id)
    if not note:
        return HTMLResponse(
            "<html><body style='font-family:sans-serif;padding:40px'><h2>Note not found</h2><p>Yeh note link expire ho gaya ya galat hai.</p><a href='/'>Back to Chat</a></body></html>",
            status_code=404,
        )
    return HTMLResponse(content=render_note_html(note), status_code=200)


@app.post("/v1/share")
async def share_endpoint(request: Request):
    """Create a persistent shareable note link (/share/<share_id>) for Gradio Send/Export."""
    data = await request.json()
    prompt = data.get("prompt") or data.get("prompt_text") or ""
    response = data.get("response") or data.get("response_text") or ""
    sid = create_share(prompt, response, session_id=data.get("session_id", "default"))
    return {"share_id": sid, "share_url": f"/share/{sid}"}


@app.get("/share/{share_id}", response_class=HTMLResponse)
async def share_page(share_id: str):
    """Render shared response as a public read-only Somi Notes page (no login required)."""
    data = get_share(share_id)
    if not data:
        return HTMLResponse("<h2>Link nahi mila</h2>", status_code=404)
    created_esc = html_lib.escape(str(data.get("created_at") or ""))
    prompt_esc = html_lib.escape(str(data.get("prompt") or ""))
    resp_esc = html_lib.escape(str(data.get("response") or ""))
    html_page = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Somi Notes</title>
<style>body{{font-family:system-ui,-apple-system,sans-serif;max-width:740px;margin:40px auto;padding:0 16px;line-height:1.65;color:#141413}}
.box{{background:#f6f6f4;border:1px solid #e5e4de;padding:16px;border-radius:12px;white-space:pre-wrap;word-break:break-word}}
button{{padding:8px 14px;border-radius:8px;border:1px solid #d1d5db;background:#fff;cursor:pointer;font-weight:500}}</style>
</head><body>
<p style="color:#666">{created_esc} &bull; Somi Notes</p>
<h3>Prompt</h3><div class="box">{prompt_esc}</div>
<h3>Response</h3><div class="box" id="resp">{resp_esc}</div>
<br><button onclick="navigator.clipboard.writeText(document.getElementById('resp').innerText);this.innerText='Copied!'">Copy Response</button>
<button onclick="window.print()">Print / PDF</button>
</body></html>"""
    return HTMLResponse(html_page)


@app.get('/v1/feedback')
async def feedback_counts():
    """Return aggregate Good/Bad/Retry feedback counts."""
    return get_counts()


@app.get('/v1/stats')
async def stats_endpoint():
    """Return Neon Postgres analytics and local feedback counts."""
    neon_stats = await asyncio.to_thread(neon_get_stats)
    return {"neon": neon_stats, "feedback": get_counts(), "cache_enabled": is_cache_enabled()}


@app.get('/v1/chats/search')
async def search_chats_endpoint(q: str, limit: int = 5):
    """Search past persisted chats in Neon Postgres."""
    query = (q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query 'q' is required.")
    rows = await asyncio.to_thread(neon_search_chats, query, min(max(limit, 1), 20))
    return {"query": query, "results": rows}


@app.get('/v1/web-search')
async def web_search_get(q: str):
    """Run Tavily (main) -> DuckDuckGo (backup) live web search."""
    query = (q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query 'q' is required.")
    return await asyncio.to_thread(search_both, query)


@app.post('/v1/web-search')
async def web_search_post(req: Request):
    """Run Tavily (main) -> DuckDuckGo (backup) live web search."""
    body = await req.json()
    query = (body.get("query") or body.get("q") or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required.")
    return await asyncio.to_thread(search_both, query)

# --- File Extraction & Multipart Chat Endpoints (Zero Vector DB) ---

MAX_EXTRACT_CHARS = 120_000   # Global context budget cap for extracted text (~25k-30k tokens)
MAX_PDF_PAGES_SCAN = 100      # Max pages to scan/sample from a PDF
MAX_PDF_PAGE_CHARS = 3_500    # Max chars per individual PDF page
MAX_TABLE_ROWS_PREVIEW = 80   # Max rows previewed for tabular datasets (head + tail)
MAX_TABLE_COLS_PREVIEW = 25   # Max columns to render in markdown table
MAX_TEXT_LINES = 2_000        # Max lines for source code / plain text files
MAX_DOCX_PARAS = 1_500        # Max paragraphs in Word document
MAX_PPTX_SLIDES = 60          # Max slides in PowerPoint presentation
MAX_EXCEL_SHEETS = 10         # Max sheets to inspect in a workbook

# Safe PIL Decompression Bomb Guard
if Image is not None:
    try:
        Image.MAX_IMAGE_PIXELS = 60_000_000
    except Exception:
        pass

CODE_LANG_MAP = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".sass": "sass", ".less": "less",
    ".json": "json", ".jsonl": "json", ".ndjson": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".xml": "xml", ".sql": "sql", ".sh": "bash", ".bash": "bash", ".zsh": "bash",
    ".bat": "bat", ".cmd": "bat", ".ps1": "powershell", ".env": "ini", ".ini": "ini", ".conf": "ini",
    ".cfg": "ini", ".c": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".h": "c", ".hpp": "cpp",
    ".cs": "csharp", ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".scala": "scala",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php", ".swift": "swift", ".m": "objectivec",
    ".mm": "objectivec", ".r": "r", ".dart": "dart", ".lua": "lua", ".pl": "perl",
    ".vue": "vue", ".svelte": "svelte", ".graphql": "graphql", ".gql": "graphql",
    ".proto": "protobuf", ".txt": "text", ".text": "text", ".md": "markdown",
    ".markdown": "markdown", ".rst": "rst", ".log": "text"
}

def decode_text_bytes(file_bytes: bytes) -> str:
    """Safely decodes raw bytes across standard character encodings with fallback."""
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            decoded = file_bytes.decode(enc)
            return decoded.replace("\x00", "")
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace").replace("\x00", "")

def truncate_text_content(text: str, filename: str, max_lines: int = MAX_TEXT_LINES, max_chars: int = MAX_EXTRACT_CHARS) -> tuple[str, bool]:
    """
    Truncates large text or code files smartly (first N lines + last M lines).
    Returns (processed_text, is_truncated).
    """
    lines = text.splitlines()
    total_lines = len(lines)
    total_chars = len(text)

    if total_lines <= max_lines and total_chars <= max_chars:
        return text, False

    head_lines = min(1500, max_lines - 300)
    tail_lines = min(300, total_lines - head_lines)
    
    first_part = "\n".join(lines[:head_lines])
    last_part = "\n".join(lines[-tail_lines:]) if tail_lines > 0 else ""
    omitted = total_lines - (head_lines + tail_lines)
    
    trunc_msg = f"\n\n// --- [Smart Truncation: Omitted {omitted:,} lines ({total_chars - len(first_part) - len(last_part):,} chars) to preserve context budget. Showing lines 1-{head_lines} and {total_lines - tail_lines + 1}-{total_lines}] ---\n\n"
    truncated_result = first_part + trunc_msg + last_part
    return truncated_result, True

def format_dataframe_to_markdown(df, max_rows: int = MAX_TABLE_ROWS_PREVIEW, max_cols: int = MAX_TABLE_COLS_PREVIEW) -> str:
    """
    Renders any pandas DataFrame into clean, resilient GitHub-Flavored Markdown.
    Zero external dependencies: does NOT require `tabulate`.
    Handles large tables with column truncation, head/tail row sampling, and pipe escaping.
    """
    if df is None or df.empty:
        return "*(Empty table)*"

    total_rows, total_cols = df.shape
    cols = [str(c) if c is not None else f"Col_{i}" for i, c in enumerate(df.columns)]

    # Determine column slicing
    is_cols_truncated = False
    if total_cols > max_cols:
        is_cols_truncated = True
        head_cols_count = max_cols - 5
        head_indices = list(range(head_cols_count))
        tail_indices = list(range(total_cols - 5, total_cols))
        selected_col_indices = head_indices + tail_indices
        display_col_names = [cols[i] for i in head_indices] + [f"... (+{total_cols - max_cols} cols)"] + [cols[i] for i in tail_indices]
    else:
        selected_col_indices = list(range(total_cols))
        display_col_names = cols

    # Determine row slicing
    is_rows_truncated = False
    if total_rows > max_rows:
        is_rows_truncated = True
        head_n = max(max_rows - 20, 10)
        tail_n = min(20, max_rows - head_n)
        head_indices = list(range(head_n))
        tail_indices = list(range(total_rows - tail_n, total_rows))
        row_indices = head_indices + [-1] + tail_indices  # -1 represents divider row
    else:
        row_indices = list(range(total_rows))

    def clean_cell(val) -> str:
        if val is None:
            return ""
        if pd is not None:
            try:
                if pd.isna(val):
                    return ""
            except Exception:
                pass
        s = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")
        if len(s) > 120:
            s = s[:117] + "..."
        return s.strip()

    header_line = "| " + " | ".join(clean_cell(c) for c in display_col_names) + " |"
    separator_line = "| " + " | ".join(["---"] * len(display_col_names)) + " |"
    lines = [header_line, separator_line]

    for r_idx in row_indices:
        if r_idx == -1:
            lines.append("| " + " | ".join(["..."] * len(display_col_names)) + " |")
            continue
        
        row_series = df.iloc[r_idx]
        if is_cols_truncated:
            head_vals = [clean_cell(row_series.iloc[i]) for i in head_indices]
            tail_vals = [clean_cell(row_series.iloc[i]) for i in tail_indices]
            row_cells = head_vals + ["..."] + tail_vals
        else:
            row_cells = [clean_cell(row_series.iloc[i]) for i in selected_col_indices]

        lines.append("| " + " | ".join(row_cells) + " |")

    notice = []
    if is_rows_truncated:
        notice.append(f"Showing {max_rows} of {total_rows:,} total rows (Head + Tail preview)")
    if is_cols_truncated:
        notice.append(f"Showing {max_cols} of {total_cols:,} total columns")
    
    table_md = "\n".join(lines)
    if notice:
        table_md += f"\n\n*({'; '.join(notice)})*"

    return table_md

def summarize_dataframe_schema(df, sheet_name: str) -> str:
    """
    Produces high-density schema and statistical metadata for LLM tabular reasoning.
    Enables Hermes-3 to understand massive datasets (50,000+ rows) without needing
    every row in prompt context.
    """
    total_rows, total_cols = df.shape
    parts = [
        f"### Tabular Sheet: `{sheet_name}`",
        f"- **Total Rows:** {total_rows:,} | **Total Columns:** {total_cols:,}",
    ]

    col_details = []
    for i, c in enumerate(df.columns[:35]):
        col_series = df.iloc[:, i]
        dtype_str = str(col_series.dtype)
        null_count = int(col_series.isna().sum()) if pd is not None else 0
        null_info = f", {null_count} nulls" if null_count > 0 else ", 0 nulls"

        stat_info = ""
        try:
            if pd is not None and pd.api.types.is_numeric_dtype(col_series) and not col_series.dropna().empty:
                s_min = col_series.min()
                s_max = col_series.max()
                s_mean = col_series.mean()
                if isinstance(s_mean, (float, int)):
                    stat_info = f" [min: {s_min}, mean: {s_mean:.2f}, max: {s_max}]"
                else:
                    stat_info = f" [min: {s_min}, max: {s_max}]"
            elif pd is not None and (pd.api.types.is_object_dtype(col_series) or pd.api.types.is_string_dtype(col_series)):
                unique_cnt = col_series.nunique(dropna=True)
                if unique_cnt <= 5 and unique_cnt > 0:
                    sample_vals = [str(x) for x in col_series.dropna().unique()[:5]]
                    stat_info = f" [values: {', '.join(sample_vals)}]"
                else:
                    stat_info = f" [{unique_cnt:,} unique values]"
        except Exception:
            pass

        col_details.append(f"  - `{str(c)}` ({dtype_str}{null_info}){stat_info}")

    if total_cols > 35:
        col_details.append(f"  - *(+ {total_cols - 35} additional columns omitted from schema list)*")

    if col_details:
        parts.append("- **Column Schema & Statistics:**\n" + "\n".join(col_details))

    return "\n".join(parts)

def extract_text_code(filename: str, file_bytes: bytes, size_kb: float) -> dict:
    ext = os.path.splitext(filename)[1].lower()
    lang = CODE_LANG_MAP.get(ext, "text")
    raw_text = decode_text_bytes(file_bytes)
    
    total_lines = len(raw_text.splitlines())
    total_chars = len(raw_text)
    
    trunc_text, is_truncated = truncate_text_content(raw_text, filename)
    
    header = f"### File: `{filename}` ({lang.capitalize()})\n- **Lines:** {total_lines:,} | **Characters:** {total_chars:,} | **Size:** {size_kb:,} KB\n"
    if is_truncated:
        header += f"- **Notice:** *Smart Truncation active (large file condensed to fit LLM context).* \n"
    
    full_doc = f"{header}\n```{lang}\n{trunc_text}\n```"
    summary = f"{lang.capitalize()} file ({total_lines:,} lines, {total_chars:,} chars)"
    if is_truncated:
        summary += " [condensed]"

    return {
        "extracted_text": full_doc,
        "summary": summary,
        "metadata": {
            "language": lang,
            "lines": total_lines,
            "characters": total_chars,
            "is_truncated": is_truncated
        },
        "error": None
    }

def extract_pdf(filename: str, file_bytes: bytes, size_kb: float) -> dict:
    if pypdf is None:
        return {
            "extracted_text": f"[PDF file: {filename} uploaded, but 'pypdf' parser is pending install in environment]",
            "summary": "PDF document (pypdf unavailable)",
            "metadata": {"pages": 0, "status": "pypdf_missing"},
            "error": "pypdf library not found"
        }

    try:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        num_pages = len(reader.pages)
        if num_pages == 0:
            return {
                "extracted_text": f"### PDF Document: `{filename}`\n*(Empty PDF document with 0 pages)*",
                "summary": "Empty PDF document (0 pages)",
                "metadata": {"pages": 0, "status": "empty"},
                "error": None
            }

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return {
                    "extracted_text": f"### PDF Document: `{filename}`\n*(This PDF is password-protected/encrypted and cannot be parsed without decryption credentials)*",
                    "summary": f"Encrypted PDF ({num_pages} pages)",
                    "metadata": {"pages": num_pages, "encrypted": True},
                    "error": "PDF is password protected"
                }

        pdf_meta = {}
        try:
            if reader.metadata:
                for k, v in reader.metadata.items():
                    clean_k = str(k).lstrip("/").strip()
                    if clean_k and v:
                        pdf_meta[clean_k] = str(v).strip()
        except Exception:
            pass

        selected_pages = []
        is_truncated = False
        if num_pages <= 50:
            selected_pages = list(range(num_pages))
        else:
            is_truncated = True
            head_pages = list(range(30))
            tail_pages = list(range(max(num_pages - 15, 30), num_pages))
            step = max((num_pages - 45) // 9, 1)
            mid_pages = [p for p in range(30, num_pages - 15, step)[:8] if p not in head_pages and p not in tail_pages]
            selected_pages = sorted(list(set(head_pages + mid_pages + tail_pages)))

        header_lines = [
            f"### PDF Document: `{filename}`",
            f"- **Total Pages:** {num_pages:,} | **File Size:** {size_kb:,} KB",
        ]
        if "Title" in pdf_meta:
            header_lines.append(f"- **Title:** {pdf_meta['Title']}")
        if "Author" in pdf_meta:
            header_lines.append(f"- **Author:** {pdf_meta['Author']}")
        if "Subject" in pdf_meta:
            header_lines.append(f"- **Subject:** {pdf_meta['Subject']}")

        if is_truncated:
            header_lines.append(f"- **Notice:** *Smart Truncation active. Showing {len(selected_pages)} key representative pages out of {num_pages:,} total pages (Pages 1-30, sampled middle sections, and concluding pages).*")

        pages_content = []
        total_extracted_chars = 0
        char_budget_exceeded = False

        for idx, p_num in enumerate(selected_pages):
            if total_extracted_chars >= MAX_EXTRACT_CHARS:
                char_budget_exceeded = True
                pages_content.append(f"\n*(Context character budget reached. Remaining {len(selected_pages) - idx} sampled pages omitted.)*")
                break

            try:
                page = reader.pages[p_num]
                p_text = (page.extract_text() or "").strip()
            except Exception as pe:
                p_text = f"*(Error extracting page {p_num + 1}: {str(pe)})*"

            if p_text:
                if len(p_text) > MAX_PDF_PAGE_CHARS:
                    p_text = p_text[:MAX_PDF_PAGE_CHARS] + "\n*(Page text truncated to preserve context budget)*"
                pages_content.append(f"#### [Page {p_num + 1} of {num_pages}]\n{p_text}")
                total_extracted_chars += len(p_text)

        is_scanned = (total_extracted_chars < 150 and num_pages > 1)
        if is_scanned:
            header_lines.append("- **Scan Advisory:** *⚠️ This document appears to be scanned or contains raster images with minimal selectable text.*")

        full_doc = "\n".join(header_lines) + "\n\n---\n\n" + "\n\n".join(pages_content)
        summary = f"PDF document with {num_pages} page(s)"
        if is_truncated or char_budget_exceeded:
            summary += f" ({len(selected_pages)} sampled pages extracted)"
        if is_scanned:
            summary += " [scanned/image-based]"

        return {
            "extracted_text": full_doc,
            "summary": summary,
            "metadata": {
                "total_pages": num_pages,
                "extracted_pages": len(selected_pages),
                "is_truncated": is_truncated or char_budget_exceeded,
                "is_scanned": is_scanned,
                **pdf_meta
            },
            "error": None
        }
    except Exception as e:
        return {
            "extracted_text": f"### PDF Document: `{filename}`\n*(Error reading PDF: {str(e)})*",
            "summary": f"PDF parse error: {str(e)}",
            "metadata": {"error": str(e)},
            "error": str(e)
        }

def extract_word(filename: str, file_bytes: bytes, size_kb: float) -> dict:
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == ".doc" or file_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raw_text = decode_text_bytes(file_bytes)
        words = re.findall(r"[\x20-\x7E\t\n\r]{4,}", raw_text)
        cleaned = "\n".join(w.strip() for w in words if w.strip())
        if len(cleaned) > MAX_EXTRACT_CHARS:
            cleaned = cleaned[:MAX_EXTRACT_CHARS] + "\n\n*(Truncated legacy .doc content)*"
        
        md_text = (
            f"### Word Document (Legacy .doc): `{filename}`\n"
            f"- **File Size:** {size_kb:,} KB\n"
            f"> ℹ️ **Notice:** This file uses the legacy binary Word 97-2003 (.doc) format. "
            f"Extracted plain text stream is provided below. For full tables and styled headings, please convert to .docx.\n\n"
            f"```text\n{cleaned if cleaned else '*(No readable text stream detected)*'}\n```"
        )
        return {
            "extracted_text": md_text,
            "summary": f"Legacy Word .doc document ({size_kb} KB)",
            "metadata": {"format": "legacy_doc", "char_count": len(cleaned)},
            "error": None
        }

    if docx is None:
        return {
            "extracted_text": f"[Word document: {filename} uploaded, but 'python-docx' is not installed]",
            "summary": "Word document (python-docx unavailable)",
            "metadata": {"status": "docx_missing"},
            "error": "python-docx library not found"
        }

    try:
        doc = docx.Document(io.BytesIO(file_bytes))
        doc_parts = []
        para_count = len(doc.paragraphs)
        table_count = len(doc.tables)
        
        doc_parts.append(f"### Word Document: `{filename}`")
        doc_parts.append(f"- **Paragraphs:** {para_count:,} | **Tables:** {table_count:,} | **Size:** {size_kb:,} KB\n---")

        para_rendered = 0
        is_truncated = False
        for p in doc.paragraphs:
            text = p.text.strip()
            if not text:
                continue
            
            style_name = (p.style.name if p.style else "").lower()
            if "title" in style_name:
                doc_parts.append(f"# {text}")
            elif "heading 1" in style_name:
                doc_parts.append(f"## {text}")
            elif "heading 2" in style_name:
                doc_parts.append(f"### {text}")
            elif "heading 3" in style_name:
                doc_parts.append(f"#### {text}")
            elif "heading" in style_name:
                doc_parts.append(f"##### {text}")
            elif "bullet" in style_name:
                doc_parts.append(f"- {text}")
            elif "number" in style_name:
                doc_parts.append(f"1. {text}")
            else:
                doc_parts.append(text)

            para_rendered += 1
            if para_rendered >= MAX_DOCX_PARAS:
                is_truncated = True
                doc_parts.append(f"\n*(Smart Truncation: Reached {MAX_DOCX_PARAS:,} paragraphs limit. Remaining paragraphs omitted to protect LLM context.)*")
                break

        for t_idx, table in enumerate(doc.tables):
            if len(doc_parts) > 2000 or sum(len(p) for p in doc_parts) >= MAX_EXTRACT_CHARS:
                doc_parts.append(f"\n*(Omitted remaining {table_count - t_idx} tables due to document size budget)*")
                break

            table_rows = []
            row_count = len(table.rows)
            sample_rows = table.rows if row_count <= 60 else (table.rows[:45] + table.rows[-10:])
            col_count = len(table.columns) if table.columns else 0

            for r_idx, row in enumerate(sample_rows):
                cells_text = []
                for cell in row.cells:
                    ctext = cell.text.strip().replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
                    if len(ctext) > 100:
                        ctext = ctext[:97] + "..."
                    cells_text.append(ctext)
                
                table_rows.append("| " + " | ".join(cells_text) + " |")

            if table_rows:
                if len(table_rows) > 1:
                    actual_cols = len(table.rows[0].cells)
                    table_rows.insert(1, "| " + " | ".join(["---"] * actual_cols) + " |")
                
                t_label = f"\n#### Table {t_idx + 1} ({row_count:,} rows × {col_count} columns)"
                if row_count > 60:
                    t_label += f" *(Preview showing first 45 and last 10 rows)*"
                doc_parts.append(t_label + "\n" + "\n".join(table_rows))

        full_doc = "\n\n".join(doc_parts)
        summary = f"Word document ({para_count} paragraphs, {table_count} tables)"
        if is_truncated:
            summary += " [condensed]"

        return {
            "extracted_text": full_doc,
            "summary": summary,
            "metadata": {
                "paragraphs": para_count,
                "tables": table_count,
                "is_truncated": is_truncated
            },
            "error": None
        }
    except Exception as e:
        return {
            "extracted_text": f"### Word Document: `{filename}`\n*(Error reading Word document: {str(e)})*",
            "summary": f"Word parse error: {str(e)}",
            "metadata": {"error": str(e)},
            "error": str(e)
        }

def extract_spreadsheet(filename: str, file_bytes: bytes, size_kb: float) -> dict:
    ext = os.path.splitext(filename)[1].lower()
    
    if pd is None:
        if ext in (".csv", ".tsv"):
            raw_text = decode_text_bytes(file_bytes)
            trunc_text, is_trunc = truncate_text_content(raw_text, filename)
            return {
                "extracted_text": f"### CSV/TSV Document: `{filename}`\n\n```csv\n{trunc_text}\n```",
                "summary": f"CSV/TSV table ({len(raw_text.splitlines()):,} lines)",
                "metadata": {"format": ext, "is_truncated": is_trunc},
                "error": None
            }
        return {
            "extracted_text": f"[Spreadsheet file: {filename} uploaded, but 'pandas/openpyxl' is not installed]",
            "summary": "Spreadsheet (parsers unavailable)",
            "metadata": {"status": "pandas_missing"},
            "error": "pandas library not found"
        }

    try:
        sheets = {}
        if ext == ".csv":
            df = None
            for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                try:
                    df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, on_bad_lines="skip")
                    break
                except Exception:
                    continue
            if df is None:
                df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", on_bad_lines="skip", encoding_errors="replace")
            sheets = {"CSV_Data": df}
        elif ext == ".tsv":
            df = None
            for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                try:
                    df = pd.read_csv(io.BytesIO(file_bytes), sep="\t", encoding=enc, on_bad_lines="skip")
                    break
                except Exception:
                    continue
            if df is None:
                df = pd.read_csv(io.BytesIO(file_bytes), sep="\t", on_bad_lines="skip", encoding_errors="replace")
            sheets = {"TSV_Data": df}
        else:
            try:
                sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
            except Exception:
                sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, engine="openpyxl")

        sheet_names = list(sheets.keys())
        total_sheets = len(sheet_names)
        
        doc_sections = [
            f"### Spreadsheet Workbook: `{filename}`",
            f"- **Total Sheets:** {total_sheets} ({', '.join(sheet_names[:10])}) | **File Size:** {size_kb:,} KB\n---"
        ]

        total_rows_all_sheets = sum(len(df) for df in sheets.values())
        is_massive = total_rows_all_sheets > 5000

        active_sheets = sheet_names[:MAX_EXCEL_SHEETS]
        for s_idx, s_name in enumerate(active_sheets):
            sheet_df = sheets[s_name]
            if sheet_df is None or sheet_df.empty:
                doc_sections.append(f"### Sheet: `{s_name}`\n*(Sheet contains no data)*")
                continue

            schema_summary = summarize_dataframe_schema(sheet_df, s_name)
            md_table = format_dataframe_to_markdown(
                sheet_df,
                max_rows=MAX_TABLE_ROWS_PREVIEW,
                max_cols=MAX_TABLE_COLS_PREVIEW
            )

            section = f"{schema_summary}\n\n#### Data Preview:\n{md_table}"
            doc_sections.append(section)

        if total_sheets > MAX_EXCEL_SHEETS:
            doc_sections.append(f"\n*(Notice: Showing first {MAX_EXCEL_SHEETS} of {total_sheets} total sheets. Remaining sheets omitted to respect context limits.)*")

        full_doc = "\n\n---\n\n".join(doc_sections)
        summary = f"Spreadsheet with {total_sheets} sheet(s), {total_rows_all_sheets:,} total rows"
        if is_massive:
            summary += " [smart truncated preview + schema]"

        return {
            "extracted_text": full_doc,
            "summary": summary,
            "metadata": {
                "sheets": total_sheets,
                "total_rows": total_rows_all_sheets,
                "sheet_names": sheet_names,
                "is_massive": is_massive
            },
            "error": None
        }
    except Exception as e:
        return {
            "extracted_text": f"### Spreadsheet: `{filename}`\n*(Error parsing spreadsheet: {str(e)})*",
            "summary": f"Spreadsheet parse error: {str(e)}",
            "metadata": {"error": str(e)},
            "error": str(e)
        }

def extract_powerpoint(filename: str, file_bytes: bytes, size_kb: float) -> dict:
    if Presentation is None:
        return {
            "extracted_text": f"[PowerPoint presentation: {filename} uploaded, but 'python-pptx' is not installed]",
            "summary": "PowerPoint (python-pptx unavailable)",
            "metadata": {"status": "pptx_missing"},
            "error": "python-pptx library not found"
        }

    try:
        prs = Presentation(io.BytesIO(file_bytes))
        num_slides = len(prs.slides)
        if num_slides == 0:
            return {
                "extracted_text": f"### Presentation: `{filename}`\n*(Presentation has 0 slides)*",
                "summary": "Empty PowerPoint presentation",
                "metadata": {"slides": 0},
                "error": None
            }

        is_truncated = False
        selected_slides = []
        if num_slides <= MAX_PPTX_SLIDES:
            selected_slides = list(range(num_slides))
        else:
            is_truncated = True
            head_slides = list(range(25))
            tail_slides = list(range(max(num_slides - 10, 25), num_slides))
            step = max((num_slides - 35) // 8, 1)
            mid_slides = [s for s in range(25, num_slides - 10, step)[:8] if s not in head_slides and s not in tail_slides]
            selected_slides = sorted(list(set(head_slides + mid_slides + tail_slides)))

        doc_parts = [
            f"### PowerPoint Presentation: `{filename}`",
            f"- **Total Slides:** {num_slides:,} | **File Size:** {size_kb:,} KB\n---"
        ]

        if is_truncated:
            doc_parts.append(f"> ℹ️ *Smart Truncation active: Showing {len(selected_slides)} key slides out of {num_slides:,} total slides.*")

        for s_idx in selected_slides:
            slide = prs.slides[s_idx]
            
            slide_title = ""
            try:
                if slide.shapes.title and slide.shapes.title.text.strip():
                    slide_title = f": {slide.shapes.title.text.strip()}"
            except Exception:
                pass

            slide_elements = [f"#### [Slide {s_idx + 1}{slide_title}]"]

            for shape in slide.shapes:
                if shape.has_text_frame:
                    if shape == getattr(slide.shapes, "title", None):
                        continue
                    shape_paras = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                    if shape_paras:
                        slide_elements.append("\n".join(f"- {p}" for p in shape_paras))

            for shape in slide.shapes:
                if shape.has_table:
                    tbl = shape.table
                    tbl_rows = []
                    for row in tbl.rows:
                        row_cells = [cell.text.strip().replace("\r\n", " ").replace("\n", " ").replace("|", "\\|") for cell in row.cells]
                        tbl_rows.append("| " + " | ".join(row_cells) + " |")
                    if tbl_rows:
                        if len(tbl_rows) > 1:
                            col_count = len(tbl.columns)
                            tbl_rows.insert(1, "| " + " | ".join(["---"] * col_count) + " |")
                        slide_elements.append("\n" + "\n".join(tbl_rows))

            try:
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    notes = slide.notes_slide.notes_text_frame.text.strip()
                    if notes:
                        slide_elements.append(f"\n> **Speaker Notes:** {notes}")
            except Exception:
                pass

            doc_parts.append("\n".join(slide_elements))

        full_doc = "\n\n---\n\n".join(doc_parts)
        summary = f"PowerPoint presentation with {num_slides} slide(s)"
        if is_truncated:
            summary += f" ({len(selected_slides)} sampled slides extracted)"

        return {
            "extracted_text": full_doc,
            "summary": summary,
            "metadata": {
                "slides": num_slides,
                "extracted_slides": len(selected_slides),
                "is_truncated": is_truncated
            },
            "error": None
        }
    except Exception as e:
        return {
            "extracted_text": f"### PowerPoint: `{filename}`\n*(Error reading PowerPoint: {str(e)})*",
            "summary": f"PowerPoint parse error: {str(e)}",
            "metadata": {"error": str(e)},
            "error": str(e)
        }

def extract_image(filename: str, file_bytes: bytes, size_kb: float) -> dict:
    if Image is None:
        return {
            "extracted_text": f"[Image file: {filename} ({size_kb:,} KB) uploaded, but 'Pillow' is not installed]",
            "summary": f"Image file ({size_kb} KB)",
            "metadata": {"status": "pillow_missing"},
            "error": "Pillow library not found"
        }

    try:
        img = Image.open(io.BytesIO(file_bytes))
        width, height = img.width, img.height
        img_format = img.format or "IMAGE"
        img_mode = img.mode

        meta_lines = [
            f"### Image Document: `{filename}`",
            f"- **Dimensions:** {width:,} × {height:,} px | **Aspect Ratio:** {round(width / max(height, 1), 2)}:1",
            f"- **Format:** {img_format} | **Color Mode:** {img_mode} | **File Size:** {size_kb:,} KB",
        ]

        exif_details = []
        try:
            exif = img.getexif()
            if exif:
                from PIL.ExifTags import TAGS
                for tag_id, value in exif.items():
                    tag_name = TAGS.get(tag_id, str(tag_id))
                    if tag_name in ("Make", "Model", "DateTime", "Software", "Orientation"):
                        exif_details.append(f"  - `{tag_name}`: {value}")
        except Exception:
            pass

        if exif_details:
            meta_lines.append("- **EXIF Metadata:**\n" + "\n".join(exif_details))

        import tempfile
        suffix = os.path.splitext(filename)[1] or ".png"
        tmp_img_path = None
        ocr_analysis = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(file_bytes)
                tmp_img_path = tf.name
            ocr_analysis = analyze_image(tmp_img_path)
        except Exception as img_err:
            ocr_analysis = f"IMAGE ANALYSIS fallback (error: {img_err})"
        finally:
            if tmp_img_path and os.path.exists(tmp_img_path):
                try:
                    os.unlink(tmp_img_path)
                except OSError:
                    pass

        summary = f"Image ({width}×{height}px, {img_format})"
        if ocr_analysis:
            meta_lines.append("")
            meta_lines.append(ocr_analysis)

        thumb_b64 = make_media_thumbnail_b64(img, max_dim=384)
        full_doc = "\n".join(meta_lines)
        return {
            "extracted_text": full_doc,
            "summary": summary,
            "metadata": {
                "width": width,
                "height": height,
                "format": img_format,
                "color_mode": img_mode,
                "ocr_status": "enabled" if ocr_analysis else "disabled",
                "word_count": len(ocr_analysis.split()),
            },
            "_thumbnail_b64": thumb_b64,
            "error": None
        }
    except Exception as e:
        return {
            "extracted_text": f"### Image: `{filename}`\n*(Error analyzing image: {str(e)})*",
            "summary": f"Image parse error: {str(e)}",
            "metadata": {"error": str(e)},
            "error": str(e)
        }

def extract_content_from_file(filename: str, file_bytes: bytes) -> dict:
    """
    Extracts structured Markdown, data tables, or OCR content from uploaded files without Vector DB.
    Directly extracts and formats PDF, Word, Excel, PPTX, CSV, TXT, Code, and Images.
    Implements smart truncation to handle massive 500+ page docs or 50,000+ row spreadsheets safely.
    """
    ext = os.path.splitext(filename)[1].lower()
    size_kb = round(len(file_bytes) / 1024, 2)
    result = {
        "filename": filename,
        "extension": ext,
        "size_kb": size_kb,
        "success": True,
        "extracted_text": "",
        "summary": "",
        "metadata": {},
        "error": None
    }

    try:
        # 1. Plain text & Code files
        if ext in CODE_LANG_MAP or filename.lower() in ("dockerfile", "makefile", "license", "readme", ".gitignore", ".env"):
            res = extract_text_code(filename, file_bytes, size_kb)
            result.update(res)
            return result

        # 2. PDF Documents (.pdf)
        if ext == ".pdf":
            res = extract_pdf(filename, file_bytes, size_kb)
            result.update(res)
            return result

        # 3. Word Documents (.docx, .doc)
        if ext in (".docx", ".doc"):
            res = extract_word(filename, file_bytes, size_kb)
            result.update(res)
            return result

        # 4. Spreadsheets (.xlsx, .xls, .csv, .tsv)
        if ext in (".xlsx", ".xls", ".csv", ".tsv"):
            res = extract_spreadsheet(filename, file_bytes, size_kb)
            result.update(res)
            return result

        # 5. PowerPoint Presentations (.pptx)
        if ext == ".pptx":
            res = extract_powerpoint(filename, file_bytes, size_kb)
            result.update(res)
            return result

        # 6. Images (.png, .jpg, .jpeg, .webp, .bmp, .gif, .tiff, .tif, .ico, .svg)
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif", ".ico", ".svg"):
            if ext == ".svg":
                res = extract_text_code(filename, file_bytes, size_kb)
                result.update(res)
                return result
            res = extract_image(filename, file_bytes, size_kb)
            result.update(res)
            return result

        # 7. Audio / Video files (Whisper-Tiny audio + 2s interval max 6 frames 384px OCR/Color/Shape)
        if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".mkv", ".webm", ".avi", ".mov"):
            if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac"):
                aud = analyze_audio_bytes(file_bytes, filename)
                result.update(aud)
                return result
            vid = analyze_video_bytes(file_bytes, filename)
            thumb = vid.pop("thumbnail_b64", "")
            result.update(vid)
            if thumb:
                result["_thumbnail_b64"] = thumb
            return result

        # 8. Generic binary / unknown fallback
        raw_text = decode_text_bytes(file_bytes)
        if len(raw_text.strip()) > 30:
            trunc_text, is_trunc = truncate_text_content(raw_text, filename)
            result["extracted_text"] = f"### File: `{filename}` (Decoded Text)\n- **Size:** {size_kb:,} KB\n\n```text\n{trunc_text}\n```"
            result["summary"] = f"Decoded file content ({len(raw_text):,} chars)"
            result["metadata"] = {"is_truncated": is_trunc}
            return result

        result["extracted_text"] = f"### Attached Binary File: `{filename}`\n- **Size:** {size_kb:,} KB | **Type:** `{ext}`"
        result["summary"] = f"Attached file ({size_kb:,} KB)"
        result["metadata"] = {"binary": True}
        return result

    except Exception as e:
        logger.error(f"Error parsing file {filename}: {e}", exc_info=True)
        result["success"] = False
        result["error"] = str(e)
        result["extracted_text"] = f"### File Error: `{filename}`\n*(Error extracting file content: {str(e)})*"
        result["summary"] = f"File error: {str(e)}"
        return result

async def extract_content_from_file_async(filename: str, file_bytes: bytes, defer_vl: bool = False) -> dict:
    """
    Async Deep Ingest wrapper:
    - Images -> <=1024px + Qwen2-VL-2B single-slot deep ingest (unloads immediately) + 4-layer baseline
    - Audio -> Whisper-Tiny transcript + segments -> Universal JSON
    - Video -> 1 frame/2s (max 6, 384px) + Qwen2-VL-2B + Whisper-Tiny -> Universal JSON
    - Docs (PDF/DOCX/etc.) -> deterministic synchronous extract_content_from_file
    """
    ext = os.path.splitext(filename or "")[1].lower()
    size_kb = round(len(file_bytes) / 1024, 2)
    base = {
        "filename": filename,
        "extension": ext,
        "size_kb": size_kb,
        "success": True,
        "extracted_text": "",
        "summary": "",
        "metadata": {},
        "error": None,
    }
    try:
        if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif", ".ico"):
            ing = await ingest_image_bytes(filename, file_bytes, size_kb=size_kb, defer_vl=defer_vl)
            base.update(ing)
            return base
        if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac"):
            ing = await ingest_audio_bytes(filename, file_bytes)
            base.update(ing)
            return base
        if ext in (".mp4", ".mkv", ".webm", ".avi", ".mov"):
            ing = await ingest_video_bytes(filename, file_bytes)
            base.update(ing)
            return base
    except Exception as media_err:
        logger.warning(f"Universal deep ingest fallback for '{filename}': {media_err}")
    return await asyncio.to_thread(extract_content_from_file, filename, file_bytes)


@app.post("/v1/files/extract")
async def extract_file_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None)
):
    """
    Extracts Universal Rich JSON (Qwen2-VL-2B + Whisper-Tiny + 4-layer OCR/Color/Shape) or Doc text.
    Enforces: Upload -> Hash check (Disk + Neon) -> Normalize -> Deep Ingest ONCE -> Save Neon -> Unload Vision.
    """
    temp_path = None
    try:
        content_bytes = await file.read()
        filename = file.filename or "unknown_file"
        content_hash = hashlib.sha256(content_bytes).hexdigest()[:16]
        cache_name_key = f"{filename}_{content_hash}"

        # 1. Save to temporary file for security & chunk inspection
        import tempfile
        ext = os.path.splitext(filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
            tf.write(content_bytes)
            temp_path = tf.name

        # 2. STEP 1: Security Check (5MB images, 50MB videos, 10MB docs)
        is_safe, sec_msg = check_file(temp_path, filename)
        if not is_safe:
            logger.warning(f"Security check rejected file '{filename}': {sec_msg}")
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass
            return JSONResponse(status_code=400, content={"success": False, "error": f"Security Block: {sec_msg}", "extracted_text": ""})

        # 3. STEP 2A: Content-Hash Scoped Disk Cache Check (v6 caption+traits schema; ignore poisoned pre-v6 entries)
        cached_res = get_from_cache(cache_name_key, "extract_v6")
        if cached_res and isinstance(cached_res, dict):
            ext_txt_c = cached_res.get("extracted_text", "")
            d_type_c = classify_doc_type(filename, ext_txt_c)
            if not is_stale_media_cache(ext_txt_c, d_type_c):
                resp_cached = {k: v for k, v in cached_res.items() if k != "_thumbnail_b64"}
                if session_id and cached_res.get("success", True):
                    sess = session_memory_store.get_or_create(session_id)
                    pinned_doc = sess.pin_document(
                        filename=cached_res.get("filename", filename),
                        extracted_text=ext_txt_c,
                        summary=cached_res.get("summary", ""),
                        size_kb=cached_res.get("size_kb", 0.0)
                    )
                    if cached_res.get("_thumbnail_b64"):
                        d_txt_hash = hashlib.sha256(f"DOCUMENT: {filename}\n{ext_txt_c[:8000]}".encode("utf-8")).hexdigest()[:16]
                        save_session_media_thumb(session_id, cached_res["_thumbnail_b64"], doc_hash=d_txt_hash)
                    background_tasks.add_task(neon_save_doc, session_id, content_hash, filename, ext_txt_c, d_type_c)
                    resp_cached["session_id"] = session_id
                    resp_cached["pinned_to_session"] = True
                    resp_cached["doc_id"] = pinned_doc.doc_id
                resp_cached["from_cache"] = True
                return JSONResponse(status_code=200, content=resp_cached)
            logger.info(f"[CacheVersioning] Ignoring stale/baseline disk cache entry for '{filename}'; re-ingesting with VL...")

        # 3B. Rule 5: Cross-Session Neon Hash Cache Check (invalidate baseline / pre-v2 so anime.jpg auto re-ingests!)
        neon_hit = await asyncio.to_thread(neon_get_doc_by_hash, content_hash)
        if neon_hit and neon_hit.get("extracted_text"):
            ext_txt = neon_hit["extracted_text"]
            n_dtype = neon_hit.get("doc_type", "doc")
            if not is_stale_media_cache(ext_txt, n_dtype):
                neon_res = {
                    "filename": filename,
                    "extension": ext.lower(),
                    "size_kb": round(len(content_bytes) / 1024, 2),
                    "success": True,
                    "extracted_text": ext_txt,
                    "summary": f"Restored from Neon hash cache ({n_dtype})",
                    "metadata": {"cache_source": "neon", "file_hash": content_hash},
                    "from_cache": True,
                    "error": None,
                }
                if session_id:
                    sess = session_memory_store.get_or_create(session_id)
                    pinned_doc = sess.pin_document(
                        filename=filename,
                        extracted_text=ext_txt,
                        summary=neon_res["summary"],
                        size_kb=neon_res["size_kb"],
                    )
                    neon_res["session_id"] = session_id
                    neon_res["pinned_to_session"] = True
                    neon_res["doc_id"] = pinned_doc.doc_id
                save_to_cache(cache_name_key, "extract_v6", neon_res)
                return JSONResponse(status_code=200, content=neon_res)
            logger.info(f"[CacheVersioning] Ignoring stale/baseline Neon entry for '{filename}' ({content_hash}); auto re-ingesting...")

        # 4. STEP 3: Universal Deep Ingest (defer blocking VL on HTTP upload so first prompt streams immediately like Gemini)
        res = await extract_content_from_file_async(filename, content_bytes, defer_vl=True)

        # Pin extracted Universal JSON / document to session STM & Neon docs table
        if session_id and res.get("success", True):
            sess = session_memory_store.get_or_create(session_id)
            ext_txt = res.get("extracted_text", "")
            pinned_doc = sess.pin_document(
                filename=res.get("filename", filename),
                extracted_text=ext_txt,
                summary=res.get("summary", ""),
                size_kb=res.get("size_kb", 0.0)
            )
            if res.get("_thumbnail_b64"):
                d_txt_hash = hashlib.sha256(f"DOCUMENT: {filename}\n{ext_txt[:8000]}".encode("utf-8")).hexdigest()[:16]
                save_session_media_thumb(session_id, res["_thumbnail_b64"], doc_hash=d_txt_hash)
            d_type = classify_doc_type(filename, ext_txt)
            background_tasks.add_task(neon_save_doc, session_id, content_hash, filename, ext_txt, d_type)
            res["session_id"] = session_id
            res["pinned_to_session"] = True
            res["doc_id"] = pinned_doc.doc_id

        # 5. STEP 4: Cache the extraction scoped by content hash (v6 namespace)
        if res.get("success", True):
            save_to_cache(cache_name_key, "extract_v6", res)

        resp_payload = {k: v for k, v in res.items() if k != "_thumbnail_b64"}
        return JSONResponse(status_code=200, content=resp_payload)
    except Exception as e:
        logger.error(f"Error in /v1/files/extract: {e}")
        return JSONResponse(status_code=500, content={"success": False, "error": str(e), "extracted_text": ""})
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

@app.post("/v1/chat/upload-and-complete")
async def chat_upload_and_complete(
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    max_tokens: Optional[int] = Form(300),
    temperature: Optional[float] = Form(0.7),
    session_id: Optional[str] = Form(None)
):
    """
    Convenience multipart endpoint to upload a file + question together in one request.
    Protected by security check, cache lookup, and big-file chunking.
    """
    content_bytes = await file.read()
    filename = file.filename or "file"
    user_prompt = (prompt or "Please analyze and summarize this attached file.").strip()

    # 1. Security Check
    import tempfile
    ext = os.path.splitext(filename)[1]
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
            tf.write(content_bytes)
            temp_path = tf.name

        is_safe, sec_msg = check_file(temp_path, filename)
        if not is_safe:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass
            raise HTTPException(status_code=400, detail=f"Security check failed: {sec_msg}")

        # 2. Cache Check (if exact question on this file was answered before)
        cached_answer = get_from_cache(filename, user_prompt)
        if cached_answer and isinstance(cached_answer, str):
            target_session_id = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
            sess = session_memory_store.get_or_create(target_session_id)
            sess.add_message("user", user_prompt)
            sess.add_message("assistant", cached_answer)
            return {
                "status": "success",
                "session_id": target_session_id,
                "file": {"filename": filename, "size_kb": round(len(content_bytes) / 1024, 2)},
                "query": user_prompt,
                "completion": cached_answer,
                "from_cache": True
            }

        # 3. Extraction & Big File Handling
        extracted = extract_content_from_file(filename, content_bytes)
        file_context = extracted.get("extracted_text", "")
        doc_cap = int(FAST_SETTINGS.get("doc_max_chars", 3000))
        if len(file_context) > doc_cap:
            file_context = file_context[:doc_cap] + "\n\n[... Truncated to FAST_MODE doc_max_chars ...]"

        # Session Short-Term Working Memory persistence
        target_session_id = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
        sess = session_memory_store.get_or_create(target_session_id)
        if extracted.get("success", True):
            sess.pin_document(
                filename=extracted["filename"],
                extracted_text=file_context,
                summary=extracted.get("summary", ""),
                size_kb=extracted.get("size_kb", 0.0)
            )
        sess.add_message("user", user_prompt)

        # Check if file has many chunks (> 5 chunks)
        clean_ext = ext.lstrip(".").lower()
        chunks = extract_chunks(temp_path, clean_ext)
        fast_model_type = FAST_SETTINGS.get("single_model", "coding")
        fast_max_tokens = min(max_tokens or FAST_SETTINGS["max_tokens_chat"], FAST_SETTINGS["max_tokens_chat"])
        if len(chunks) > 5:
            # Use big file handler to select only relevant chunks for crisp context
            def _local_caller(p):
                return generate_on_cpu(p, fast_model_type, max_tokens=fast_max_tokens)
            generated = process_big_file(temp_path, clean_ext, user_prompt, model_func=_local_caller)
        else:
            combined_user_content = (
                f"[ATTACHED FILE: {extracted['filename']} ({extracted['summary']})]\n"
                f"--- BEGIN FILE CONTENT ---\n{file_context}\n--- END FILE CONTENT ---\n\n"
                f"User Query:\n{user_prompt}"
            )
            messages = [
                Message(role="system", content=DEFAULT_SYSTEM_PROMPT),
                Message(role="user", content=combined_user_content)
            ]
            prompt_text = construct_chatml_prompt(messages)
            generated = generate_on_cpu(
                prompt_text=prompt_text,
                model_type=fast_model_type,
                max_tokens=fast_max_tokens
            )

        sess.add_message("assistant", generated)
        save_to_cache(filename, user_prompt, generated)

        return {
            "status": "success",
            "session_id": target_session_id,
            "file": {
                "filename": extracted["filename"],
                "size_kb": extracted["size_kb"],
                "summary": extracted["summary"]
            },
            "query": user_prompt,
            "completion": generated
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

# --- Short-Term Working Memory Management Endpoints ---

@app.get("/v1/sessions")
async def list_active_sessions():
    """Returns a list of all active sessions in the Short-Term Memory store."""
    sessions = session_memory_store.list_sessions()
    return {
        "status": "success",
        "active_session_count": len(sessions),
        "sessions": sessions
    }

@app.get("/v1/sessions/{session_id}/memory")
async def get_session_memory(session_id: str, include_doc_text: Optional[bool] = False):
    """
    Retrieves the short-term memory state for a session, including rolling buffer
    turns and pinned document working memory.
    """
    sess = session_memory_store.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found or expired.")
    return JSONResponse(status_code=200, content=sess.to_dict(include_doc_text=include_doc_text))

@app.delete("/v1/sessions/{session_id}/memory")
async def delete_session_memory(session_id: str):
    """
    Clears the short-term memory (rolling buffer and pinned documents) for a session.
    """
    deleted = session_memory_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found or already deleted.")
    return {
        "status": "deleted",
        "session_id": session_id,
        "message": f"Short-term working memory for session '{session_id}' successfully cleared."
    }

# --- Global Exception Handler (Prints traceback to terminal/logs and returns clean JSON) ---
@app.exception_handler(Exception)
async def all_exception_handler(request: Request, exc: Exception):
    import traceback
    traceback.print_exc()
    error_tb = traceback.format_exc()
    logger.error(f"[500_ERROR] {request.method} {request.url.path}: {exc}\n{error_tb}")
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "type": type(exc).__name__, "path": str(request.url.path), "traceback": error_tb}
    )

# --- Fully Responsive GenAI Chatbot with Dark & Light Theme Switcher ---
HTML_PLAYGROUND = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
  <title>Somi • AI Co-Founder</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <!-- Markdown & Syntax Highlighting -->
  <script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
  <style>
    /* Light Theme (Default Existing UI) */
    :root {
      --bg-page: #e8ecf4;
      --bg-app: #f1f4fa;
      --sidebar-bg: #ffffff;
      --card-bg: #ffffff;
      --card-border: rgba(226, 232, 240, 0.85);
      --card-shadow: rgba(9, 18, 42, 0.03);
      --card-shadow-hover: rgba(9, 18, 42, 0.08);
      --primary-navy: #09122a;
      --primary-btn: #fee75c;
      --primary-btn-hover: #fcd734;
      --border-soft: #e2e8f0;
      --text-heading: #1e293b;
      --text-sub: #64748b;
      --text-muted: #94a3b8;
      --user-bubble-bg: #09122a;
      --user-bubble-text: #ffffff;
      --asst-bubble-bg: #ffffff;
      --asst-bubble-text: #1e293b;
      --asst-bubble-border: #e2e8f0;
      --asst-code-inline: #f1f5f9;
      --pill-bg: #ffffff;
      --pill-border: #09122a;
      --pill-text: #1e293b;
      --pill-btn-bg: #09122a;
      --pill-btn-hover: #1e293b;
      --hero-title-color: #92a4c4;
      --history-active-bg: #e9eff8;
      --history-hover-bg: #f1f5f9;
      --history-icon-bg: #edf2f9;
      --theme-toggle-bg: #f1f5f9;
      --theme-toggle-border: #e2e8f0;
      --theme-toggle-text: #64748b;
      --window-border: rgba(255, 255, 255, 0.8);
      --window-shadow: rgba(9, 18, 42, 0.08);
    }

    /* Premium Dark Theme */
    body.dark-theme {
      --bg-page: #060911;
      --bg-app: #0c1220;
      --sidebar-bg: #101728;
      --card-bg: #152238;
      --card-border: #1e2e4a;
      --card-shadow: rgba(0, 0, 0, 0.25);
      --card-shadow-hover: rgba(0, 0, 0, 0.45);
      --primary-navy: #3b82f6;
      --primary-btn: #fee75c;
      --primary-btn-hover: #fcd734;
      --border-soft: #1c2b46;
      --text-heading: #f1f5f9;
      --text-sub: #94a3b8;
      --text-muted: #64748b;
      --user-bubble-bg: #2563eb;
      --user-bubble-text: #ffffff;
      --asst-bubble-bg: #152238;
      --asst-bubble-text: #f1f5f9;
      --asst-bubble-border: #1e2e4a;
      --asst-code-inline: #0d1527;
      --pill-bg: #152238;
      --pill-border: #3b82f6;
      --pill-text: #f8fafc;
      --pill-btn-bg: #3b82f6;
      --pill-btn-hover: #2563eb;
      --hero-title-color: #8da2c7;
      --history-active-bg: #192742;
      --history-hover-bg: #16223a;
      --history-icon-bg: #192742;
      --theme-toggle-bg: #16223a;
      --theme-toggle-border: #1c2b46;
      --theme-toggle-text: #94a3b8;
      --window-border: #1a2740;
      --window-shadow: rgba(0, 0, 0, 0.5);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body {
      height: 100%;
      width: 100%;
      overflow: hidden;
    }
    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg-page);
      color: var(--text-heading);
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 16px;
      transition: background 0.25s ease, color 0.25s ease;
    }

    /* Outer Application Container Card (Desktop default) */
    .app-window {
      width: 100%;
      max-width: 1360px;
      height: 94vh;
      background: var(--bg-app);
      border-radius: 28px;
      box-shadow: 0 20px 50px var(--window-shadow);
      display: flex;
      position: relative;
      overflow: hidden;
      border: 1px solid var(--window-border);
      transition: background 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }

    /* Backdrop for Mobile Drawer */
    .sidebar-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.55);
      backdrop-filter: blur(3px);
      z-index: 90;
      opacity: 0;
      transition: opacity 0.25s ease;
      pointer-events: none;
    }
    .sidebar-backdrop.active {
      display: block;
      opacity: 1;
      pointer-events: auto;
    }

    /* Left Sidebar */
    .sidebar {
      width: 280px;
      background: var(--sidebar-bg);
      border-right: 1px solid var(--border-soft);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 22px 18px 20px;
      flex-shrink: 0;
      z-index: 100;
      transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), background 0.25s ease, border-color 0.25s ease;
    }
    .sidebar-top {
      display: flex;
      flex-direction: column;
      gap: 12px;
      overflow: hidden;
    }
    .sidebar-drawer-header {
      display: none;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 6px;
      padding: 0 4px;
    }
    .sidebar-drawer-title {
      font-size: 1rem;
      font-weight: 700;
      color: var(--text-heading);
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .drawer-close-btn {
      background: var(--theme-toggle-bg);
      border: 1px solid var(--border-soft);
      width: 32px;
      height: 32px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      font-size: 1.1rem;
      color: var(--text-sub);
    }

    /* Action Buttons Row in Sidebar */
    .btn-row {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .new-chat-btn {
      flex: 1;
      background: var(--primary-btn);
      color: #0f172a;
      border: none;
      padding: 12px 18px;
      border-radius: 9999px;
      font-size: 0.88rem;
      font-weight: 700;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      box-shadow: 0 4px 12px rgba(254, 231, 92, 0.4);
      transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .new-chat-btn:hover {
      background: var(--primary-btn-hover);
      transform: translateY(-1px);
    }
    .icon-action-btn {
      background: var(--theme-toggle-bg);
      color: var(--theme-toggle-text);
      border: 1px solid var(--border-soft);
      width: 42px;
      height: 42px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.05rem;
      cursor: pointer;
      transition: all 0.2s;
      flex-shrink: 0;
    }
    .icon-action-btn:hover {
      background: var(--history-hover-bg);
      color: var(--text-heading);
      transform: scale(1.05);
    }
    .icon-action-btn.danger:hover {
      background: #fee2e2;
      color: #ef4444;
      border-color: #fca5a5;
    }
    body.dark-theme .icon-action-btn.danger:hover {
      background: #7f1d1d;
      color: #fca5a5;
      border-color: #991b1b;
    }

    /* Inner Menu Theme Switcher (Segmented Pill) */
    .theme-switch-row {
      margin-top: 2px;
      display: flex;
      justify-content: center;
    }
    .theme-pill-selector {
      width: 100%;
      background: var(--bg-app);
      border: 1px solid var(--border-soft);
      border-radius: 9999px;
      padding: 3px;
      display: flex;
      gap: 2px;
    }
    .theme-pill-btn {
      flex: 1;
      border: none;
      background: transparent;
      padding: 7px 12px;
      border-radius: 9999px;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--text-sub);
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .theme-pill-btn:hover:not(.active) {
      color: var(--text-heading);
    }
    .theme-pill-btn.active {
      background: var(--sidebar-bg);
      color: var(--text-heading);
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }
    body.dark-theme .theme-pill-btn.active {
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    }

    /* Conversation History */
    .history-title {
      font-size: 0.92rem;
      font-weight: 700;
      color: var(--text-heading);
      margin-top: 14px;
      margin-bottom: 6px;
      padding-left: 6px;
    }
    .history-list {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-top: 4px;
      max-height: calc(94vh - 270px);
      padding-right: 4px;
    }
    .history-item {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 12px;
      border-radius: 12px;
      color: var(--text-sub);
      font-size: 0.84rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      position: relative;
    }
    .history-item:hover {
      background: var(--history-hover-bg);
      color: var(--text-heading);
    }
    .history-item.active {
      background: var(--history-active-bg);
      color: var(--primary-navy);
      font-weight: 600;
    }
    body.dark-theme .history-item.active {
      color: #60a5fa;
    }
    .chat-bubble-icon {
      width: 24px;
      height: 24px;
      border-radius: 6px;
      background: var(--history-icon-bg);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 0.8rem;
      flex-shrink: 0;
    }

    /* Bottom Profile / Model Card */
    .profile-card {
      background: var(--primary-navy);
      border-radius: 16px;
      padding: 12px 14px;
      display: flex;
      align-items: center;
      gap: 10px;
      color: #ffffff;
      box-shadow: 0 6px 18px rgba(9, 18, 42, 0.18);
      transition: background 0.25s ease;
    }
    body.dark-theme .profile-card {
      background: #090e1a;
      border: 1px solid #1a2740;
    }
    .profile-avatar {
      width: 36px;
      height: 36px;
      border-radius: 50%;
      background: linear-gradient(135deg, #3b82f6, #fee75c);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.1rem;
      flex-shrink: 0;
    }
    .profile-info {
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .profile-name {
      font-size: 0.85rem;
      font-weight: 700;
      color: #ffffff;
    }
    .profile-badge {
      font-size: 0.68rem;
      color: #38bdf8;
      font-weight: 500;
    }

    /* Main Chat Workspace */
    .main-chat {
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      position: relative;
      background: var(--bg-app);
      overflow: hidden;
      height: 100%;
      transition: background 0.25s ease;
    }

    /* Mobile Top Header (Visible only on tablets & phones) */
    .mobile-header {
      display: none;
      align-items: center;
      justify-content: space-between;
      padding: 12px 18px;
      background: var(--sidebar-bg);
      border-bottom: 1px solid var(--border-soft);
      z-index: 40;
      transition: background 0.25s ease, border-color 0.25s ease;
    }
    .mobile-nav-toggle {
      background: var(--theme-toggle-bg);
      border: 1px solid var(--border-soft);
      width: 38px;
      height: 38px;
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.15rem;
      cursor: pointer;
      color: var(--text-heading);
    }
    .mobile-brand {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 1rem;
      color: var(--text-heading);
    }
    .mobile-brand .badge {
      font-size: 0.65rem;
      background: #fee75c;
      color: #0f172a;
      padding: 2px 6px;
      border-radius: 4px;
      font-weight: 700;
    }
    .mobile-actions {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .mobile-action-btn {
      background: var(--theme-toggle-bg);
      border: 1px solid var(--border-soft);
      width: 36px;
      height: 36px;
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 0.95rem;
      cursor: pointer;
      color: var(--text-heading);
    }

    /* Scrollable Container */
    .chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 30px 40px 10px;
      display: flex;
      flex-direction: column;
      scroll-behavior: smooth;
      -webkit-overflow-scrolling: touch;
    }

    /* Welcome Hero State */
    .hero-view {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      margin: auto 0;
      padding: 20px 0;
      animation: fadeIn 0.3s ease-out;
      width: 100%;
    }
    .hero-title {
      font-size: 2.1rem;
      font-weight: 700;
      color: var(--hero-title-color);
      margin-bottom: 34px;
      letter-spacing: -0.02em;
      text-align: center;
      transition: color 0.25s ease;
    }

    /* 6 Prompt Cards Grid */
    .prompt-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      width: 100%;
      max-width: 920px;
    }
    .prompt-card {
      background: var(--card-bg);
      border-radius: 18px;
      padding: 28px 20px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      gap: 12px;
      box-shadow: 0 4px 16px var(--card-shadow);
      border: 1px solid var(--card-border);
      cursor: pointer;
      transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
      -webkit-tap-highlight-color: transparent;
    }
    .prompt-card:hover {
      transform: translateY(-4px);
      box-shadow: 0 10px 24px var(--card-shadow-hover);
      border-color: #3b82f6;
    }
    .prompt-card:active {
      transform: scale(0.98);
    }
    .prompt-icon {
      font-size: 1.8rem;
    }
    .prompt-text {
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text-heading);
    }

    /* Messages Stream View */
    .messages-stream {
      display: flex;
      flex-direction: column;
      gap: 18px;
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
    }
    .msg-row {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 6px;
      animation: slideIn 0.2s ease-out;
    }
    @keyframes slideIn {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .msg-row.user {
      align-items: flex-end;
    }
    .msg-actions {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      align-items: center;
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.15s ease;
    }
    .msg-row:hover .msg-actions,
    .msg-row:focus-within .msg-actions,
    .msg-row.show-actions .msg-actions {
      opacity: 1;
      pointer-events: auto;
    }
    .msg-act-btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 4px 9px;
      border-radius: 8px;
      border: 1px solid var(--card-border);
      background: var(--card-bg);
      color: var(--text-sub);
      font-size: 0.74rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s;
    }
    .msg-act-btn.icon-only {
      width: 28px;
      height: 28px;
      padding: 0;
      border-radius: 50%;
      justify-content: center;
      font-size: 0;
    }
    .msg-act-btn.is-loading svg {
      animation: pgSpin 0.8s linear infinite;
    }
    @keyframes pgSpin {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }
    .msg-act-btn:hover {
      border-color: #3b82f6;
      color: var(--text-heading);
    }
    .msg-act-btn svg {
      width: 12px;
      height: 12px;
      flex-shrink: 0;
    }
    .msg-act-btn.active-good {
      background: rgba(16, 185, 129, 0.15);
      border-color: #10b981;
      color: #059669;
    }
    .msg-act-btn.active-bad {
      background: rgba(239, 68, 68, 0.14);
      border-color: #ef4444;
      color: #dc2626;
    }
    .msg-inline-box {
      max-width: 86%;
      width: 100%;
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px solid var(--card-border);
      background: var(--card-bg);
      box-shadow: 0 4px 12px var(--card-shadow);
    }
    .msg-inline-chips {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin: 6px 0 8px;
    }
    .msg-chip {
      padding: 3px 9px;
      border-radius: 999px;
      border: 1px solid var(--card-border);
      background: transparent;
      color: var(--text-sub);
      font-size: 0.72rem;
      cursor: pointer;
    }
    .msg-chip:hover {
      border-color: #3b82f6;
      color: #3b82f6;
    }
    .msg-inline-row {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      align-items: center;
    }
    .msg-inline-input, .msg-edit-ta {
      flex: 1;
      min-width: 180px;
      padding: 7px 10px;
      border-radius: 8px;
      border: 1px solid var(--card-border);
      background: transparent;
      color: var(--text-heading);
      font-family: inherit;
      font-size: 0.82rem;
    }
    .msg-edit-ta {
      width: 100%;
      min-height: 68px;
      margin-bottom: 8px;
      resize: vertical;
    }
    .note-export-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 10px;
      border-radius: 8px;
      border: 1px solid rgba(16, 185, 129, 0.4);
      background: rgba(16, 185, 129, 0.1);
      font-size: 0.76rem;
    }
    .note-export-pill a {
      color: #059669;
      font-weight: 600;
      text-decoration: none;
    }
    .bubble {
      padding: 14px 18px;
      border-radius: 18px;
      font-size: 0.94rem;
      line-height: 1.6;
      word-break: break-word;
      transition: background 0.2s ease, color 0.2s ease;
    }
    .msg-row.user .bubble {
      background: var(--user-bubble-bg);
      color: var(--user-bubble-text);
      border-bottom-right-radius: 4px;
      max-width: 80%;
      white-space: pre-wrap;
    }
    .msg-row.assistant .bubble {
      background: var(--asst-bubble-bg);
      color: var(--asst-bubble-text);
      border: 1px solid var(--asst-bubble-border);
      border-bottom-left-radius: 4px;
      box-shadow: 0 4px 16px var(--card-shadow);
      max-width: 86%;
    }

    /* Markdown inside Assistant Bubble */
    .bubble p { margin-bottom: 12px; }
    .bubble p:last-child { margin-bottom: 0; }
    .bubble h1, .bubble h2, .bubble h3 { color: var(--text-heading); margin: 14px 0 6px; font-weight: 700; }
    .bubble ul, .bubble ol { margin-left: 20px; margin-bottom: 12px; }
    .bubble li { margin-bottom: 4px; }
    .bubble code {
      background: var(--asst-code-inline);
      font-family: 'JetBrains Mono', monospace;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 0.86rem;
      color: #e11d48;
    }
    body.dark-theme .bubble code {
      color: #f43f5e;
    }

    /* Code Block inside Assistant Bubble */
    .code-wrapper {
      position: relative;
      margin: 12px 0;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid #1e293b;
      background: #0f172a;
    }
    .code-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #1e293b;
      padding: 6px 14px;
      font-size: 0.74rem;
      color: #94a3b8;
      font-family: 'JetBrains Mono', monospace;
    }
    .copy-code-btn {
      background: transparent;
      border: none;
      color: #cbd5e1;
      font-size: 0.72rem;
      cursor: pointer;
    }
    .copy-code-btn:hover { color: #38bdf8; }
    .code-wrapper pre {
      margin: 0;
      padding: 14px;
      overflow-x: auto;
    }
    .code-wrapper pre code {
      background: transparent !important;
      padding: 0 !important;
      color: #e2e8f0;
      font-size: 0.85rem;
      font-family: 'JetBrains Mono', monospace;
      line-height: 1.5;
    }

    /* Telemetry Badge */
    .telemetry-meta {
      font-size: 0.72rem;
      color: var(--text-muted);
      margin-top: 6px;
      font-family: 'JetBrains Mono', monospace;
    }

    /* Thinking State */
    .thinking-dots {
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--text-sub);
      font-size: 0.86rem;
    }
    .dot-pulse {
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #3b82f6;
      animation: pulseDot 1.2s infinite ease-in-out;
    }
    .dot-pulse:nth-child(2) { animation-delay: 0.2s; }
    .dot-pulse:nth-child(3) { animation-delay: 0.4s; }
    @keyframes pulseDot {
      0%, 80%, 100% { transform: scale(0); opacity: 0.3; }
      40% { transform: scale(1); opacity: 1; }
    }

    /* Streaming Cursor */
    .typing-cursor {
      display: inline-block;
      width: 7px;
      height: 14px;
      background: var(--text-heading);
      margin-left: 2px;
      animation: blink 0.9s infinite;
      vertical-align: middle;
    }
    @keyframes blink { 0%, 50% { opacity: 1; } 51%, 100% { opacity: 0; } }

    /* Bottom Navy Pill Input Bar */
    .input-dock {
      padding: 14px 40px 22px;
      display: flex;
      flex-direction: column;
      align-items: center;
      background: linear-gradient(180deg, transparent 0%, var(--bg-app) 45%);
    }
    .file-attachment-container {
      width: 100%;
      max-width: 920px;
      margin-bottom: 8px;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .file-chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: var(--card-bg);
      border: 1.5px solid var(--card-border);
      border-radius: 9999px;
      padding: 5px 14px;
      font-size: 0.82rem;
      color: var(--text-heading);
      box-shadow: 0 4px 12px var(--card-shadow);
      transition: all 0.2s;
    }
    .file-chip-icon {
      font-size: 1.05rem;
    }
    .file-chip-name {
      font-weight: 600;
      max-width: 260px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .file-chip-size {
      color: var(--text-muted);
      font-size: 0.75rem;
      font-family: 'JetBrains Mono', monospace;
    }
    .file-chip-remove {
      background: transparent;
      border: none;
      color: var(--text-muted);
      cursor: pointer;
      font-size: 0.95rem;
      padding: 0 3px;
      line-height: 1;
      transition: color 0.15s;
    }
    .file-chip-remove:hover {
      color: #ef4444;
    }
    .attach-pill-btn {
      width: 36px;
      height: 36px;
      border-radius: 50%;
      background: transparent;
      color: var(--text-sub);
      border: none;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      transition: all 0.2s;
      flex-shrink: 0;
    }
    .attach-pill-btn:hover {
      color: #3b82f6;
      background: var(--btn-hover-bg);
      transform: scale(1.05);
    }
    .user-attachment-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: rgba(255, 255, 255, 0.2);
      border: 1px solid rgba(255, 255, 255, 0.35);
      border-radius: 10px;
      padding: 3px 10px;
      font-size: 0.76rem;
      margin-bottom: 6px;
      font-weight: 600;
      width: fit-content;
    }
    body.dark-theme .user-attachment-badge {
      background: rgba(59, 130, 246, 0.2);
      border-color: rgba(59, 130, 246, 0.45);
    }
    .pill-input-box {
      width: 100%;
      max-width: 920px;
      background: var(--pill-bg);
      border: 2.5px solid var(--pill-border);
      border-radius: 9999px;
      padding: 6px 8px 6px 14px;
      display: flex;
      align-items: center;
      gap: 10px;
      box-shadow: 0 8px 24px var(--card-shadow);
      transition: all 0.2s;
    }
    .pill-input-box:focus-within {
      box-shadow: 0 10px 30px var(--card-shadow-hover);
      transform: translateY(-1px);
    }
    .chat-input {
      flex: 1;
      border: none;
      background: transparent;
      font-size: 0.98rem;
      font-family: inherit;
      color: var(--pill-text);
      outline: none;
      padding: 6px 0;
      min-width: 0;
    }
    .chat-input::placeholder {
      color: var(--text-muted);
    }
    .send-pill-btn {
      width: 44px;
      height: 44px;
      border-radius: 50%;
      background: var(--pill-btn-bg);
      color: #ffffff;
      border: none;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.15rem;
      transition: all 0.2s;
      flex-shrink: 0;
    }
    .send-pill-btn:hover:not(:disabled) {
      background: var(--pill-btn-hover);
      transform: scale(1.05);
    }
    .send-pill-btn:disabled {
      background: var(--text-muted);
      cursor: not-allowed;
    }
    .send-pill-btn.stop {
      background: #ef4444;
    }
    .send-pill-btn.stop:hover {
      background: #dc2626;
    }

    /* ========================================================= */
    /* RESPONSIVE BREAKPOINTS (Desktop, Tablet, Mobile)          */
    /* ========================================================= */

    /* 1. TABLET VIEW (768px to 1024px) */
    @media (max-width: 1024px) {
      body {
        padding: 0;
      }
      .app-window {
        width: 100vw;
        height: 100vh;
        border-radius: 0;
        border: none;
      }
      .sidebar {
        width: 250px;
        padding: 20px 14px 16px;
      }
      .chat-scroll {
        padding: 24px 28px 10px;
      }
      .prompt-grid {
        grid-template-columns: repeat(2, 1fr);
        gap: 14px;
      }
      .prompt-card {
        padding: 22px 16px;
      }
      .hero-title {
        font-size: 1.8rem;
        margin-bottom: 24px;
      }
      .input-dock {
        padding: 14px 28px 20px;
      }
    }

    /* 2. MOBILE VIEW (under 768px) */
    @media (max-width: 768px) {
      body {
        padding: 0;
      }
      .app-window {
        width: 100vw;
        height: 100vh;
        height: 100dvh;
        border-radius: 0;
        border: none;
      }

      /* Sliding Mobile Drawer */
      .sidebar {
        position: fixed;
        left: 0;
        top: 0;
        bottom: 0;
        width: 290px;
        max-width: 84vw;
        transform: translateX(-100%);
        box-shadow: none;
        z-index: 100;
      }
      .sidebar.open {
        transform: translateX(0);
        box-shadow: 12px 0 35px rgba(0, 0, 0, 0.4);
      }
      .sidebar-drawer-header {
        display: flex;
      }
      .history-list {
        max-height: calc(100vh - 280px);
      }

      /* Top Mobile App Header */
      .mobile-header {
        display: flex;
      }

      /* Main Area */
      .main-chat {
        height: 100%;
      }
      .chat-scroll {
        padding: 16px 14px 10px;
      }
      .hero-view {
        padding: 10px 0;
      }
      .hero-title {
        font-size: 1.45rem;
        margin-bottom: 18px;
      }

      /* Prompt Cards (Single Column) */
      .prompt-grid {
        grid-template-columns: 1fr;
        gap: 10px;
      }
      .prompt-card {
        padding: 16px 16px;
        flex-direction: row;
        justify-content: flex-start;
        text-align: left;
        gap: 14px;
        border-radius: 14px;
      }
      .prompt-icon {
        font-size: 1.4rem;
      }
      .prompt-text {
        font-size: 0.85rem;
      }

      /* Message Bubbles on Mobile */
      .msg-row.user .bubble {
        max-width: 90%;
        padding: 12px 14px;
        font-size: 0.9rem;
      }
      .msg-row.assistant .bubble {
        max-width: 95%;
        padding: 14px 14px;
        font-size: 0.9rem;
      }

      /* Bottom Input Dock on Mobile */
      .input-dock {
        padding: 10px 14px;
        padding-bottom: max(14px, env(safe-area-inset-bottom));
      }
      .pill-input-box {
        padding: 4px 6px 4px 16px;
        border-width: 2px;
      }
      .chat-input {
        font-size: 0.92rem;
        padding: 4px 0;
      }
      .send-pill-btn {
        width: 38px;
        height: 38px;
        font-size: 1rem;
      }
    }

    /* Small Mobile Phones (under 480px) */
    @media (max-width: 480px) {
      .hero-title {
        font-size: 1.35rem;
      }
      .sidebar {
        width: 270px;
      }
      .prompt-card {
        padding: 14px 14px;
      }
    }
  </style>
</head>
<body>

  <!-- Backdrop for Mobile Sidebar Drawer -->
  <div class="sidebar-backdrop" id="sidebarBackdrop"></div>

  <!-- Main Application Window -->
  <div class="app-window">

    <!-- Left Sidebar (Inner Menu with Drawer on Mobile / Fixed on Desktop) -->
    <aside class="sidebar" id="sidebar">
      <div class="sidebar-top">
        <!-- Drawer Header for Mobile -->
        <div class="sidebar-drawer-header">
          <div class="sidebar-drawer-title">
            <span>⚡ Somi • AI Co-Founder</span>
          </div>
          <button class="drawer-close-btn" id="closeDrawerBtn" title="Close Drawer">✕</button>
        </div>

        <!-- Top Action Buttons Row -->
        <div class="btn-row">
          <button class="new-chat-btn" id="newChatBtn">
            <span>+</span> New Conversation
          </button>
          <button class="icon-action-btn danger" id="clearChatBtn" title="Clear Chat History">
            🗑️
          </button>
        </div>

        <!-- Inner Menu Dark / Light Selector (Segmented Pill) -->
        <div class="theme-switch-row">
          <div class="theme-pill-selector">
            <button class="theme-pill-btn active" id="lightThemeOption">
              <span>☀️</span> Light
            </button>
            <button class="theme-pill-btn" id="darkThemeOption">
              <span>🌙</span> Dark
            </button>
          </div>
        </div>

        <div class="history-title">Conversation History</div>
        <div class="history-list" id="historyList">
          <!-- Dynamically populated conversations -->
        </div>
      </div>

      <!-- Bottom Profile / Model Card -->
      <div class="profile-card">
        <div class="profile-avatar">⚡</div>
        <div class="profile-info">
          <div class="profile-name">Somi • AI Co-Founder</div>
          <div class="profile-badge">Somi • Multi-Model Engine</div>
        </div>
      </div>
    </aside>

    <!-- Main Chat Workspace -->
    <main class="main-chat">

      <!-- Top Header for Mobile & Tablet -->
      <header class="mobile-header">
        <button class="mobile-nav-toggle" id="openDrawerBtn" title="Open History">☰</button>
        <div class="mobile-brand">
          <span>Somi • AI Co-Founder</span>
          <span class="badge">A100</span>
        </div>
        <div class="mobile-actions">
          <button class="mobile-action-btn" id="mobileThemeToggleBtn" title="Toggle Theme">🌙</button>
          <button class="mobile-action-btn" id="mobileNewChatBtn" title="New Chat">➕</button>
        </div>
      </header>

      <!-- Scrollable Chat Stream -->
      <div class="chat-scroll" id="chatScroll">

        <!-- Welcome Hero View (Matching GenAI Screenshot) -->
        <div class="hero-view" id="heroView">
          <h1 class="hero-title">Start collaborating with Somi • AI Co-Founder</h1>

          <div class="prompt-grid">
            <div class="prompt-card" onclick="triggerPrompt('Write an engaging technical social media post about distributed systems.')">
              <div class="prompt-icon">📢</div>
              <div class="prompt-text">Write Social media post</div>
            </div>

            <div class="prompt-card" onclick="triggerPrompt('Create a 60-second video script explaining how Redis pub/sub works.')">
              <div class="prompt-icon">🎥</div>
              <div class="prompt-text">Create video script</div>
            </div>

            <div class="prompt-card" onclick="triggerPrompt('Write an official product press release for our new low-latency AI API.')">
              <div class="prompt-icon">📰</div>
              <div class="prompt-text">Write a press release</div>
            </div>

            <div class="prompt-card" onclick="triggerPrompt('Give me 5 actionable ergonomics and health tips for software engineers working long hours.')">
              <div class="prompt-icon">📋</div>
              <div class="prompt-text">Health Tips</div>
            </div>

            <div class="prompt-card" onclick="triggerPrompt('Design an optimal PostgreSQL database schema with indexing and relationships for an e-commerce platform.')">
              <div class="prompt-icon">🗄️</div>
              <div class="prompt-text">Design a database schema</div>
            </div>

            <div class="prompt-card" onclick="triggerPrompt('Write clean, responsive frontend code in React with Tailwind CSS for a dashboard card.')">
              <div class="prompt-icon">💻</div>
              <div class="prompt-text">Write frontend code</div>
            </div>
          </div>
        </div>

        <!-- Messages Stream (Shown when chatting) -->
        <div class="messages-stream" id="messagesStream" style="display: none;"></div>

      </div>

      <!-- Bottom Navy Pill Input Dock -->
      <div class="input-dock">
        <!-- File Attachment Preview Bar -->
        <div class="file-attachment-container" id="fileAttachmentContainer" style="display: none;">
          <div class="file-chip">
            <span class="file-chip-icon" id="fileChipIcon">📄</span>
            <span class="file-chip-name" id="fileChipName">document.pdf</span>
            <span class="file-chip-size" id="fileChipSize">(0 KB)</span>
            <button type="button" class="file-chip-remove" id="fileChipRemove" title="Remove attachment">✕</button>
          </div>
        </div>

        <div class="pill-input-box" id="pillInputBox">
          <!-- Hidden File Upload Input -->
          <input type="file" id="fileInput" style="display: none;" accept=".pdf,.docx,.doc,.xlsx,.xls,.csv,.tsv,.pptx,.txt,.md,.py,.js,.jsx,.ts,.tsx,.html,.css,.json,.xml,.sql,.yaml,.yml,.png,.jpg,.jpeg,.webp,.bmp,.mp3,.wav,.m4a,.ogg,.flac,.mp4,.mkv,.webm,.avi,.mov">
          
          <!-- Attachment Paperclip Button -->
          <button type="button" id="attachBtn" class="attach-pill-btn" title="Attach Document, Sheet, Image or File">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"></path>
            </svg>
          </button>

          <input type="text" id="chatInput" class="chat-input" placeholder="Ask a question, request code, or attach a file..." autocomplete="off">
          <button id="sendBtn" class="send-pill-btn" title="Send Message">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
              <line x1="22" y1="2" x2="11" y2="13"></line>
              <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
            </svg>
          </button>
        </div>
      </div>

    </main>
  </div>

  <script>
    // State
    let conversation = [];
    let isGenerating = false;
    let abortController = null;
    let currentSessionId = null;
    let currentAttachedFile = null;

    // Elements
    const sidebar = document.getElementById("sidebar");
    const sidebarBackdrop = document.getElementById("sidebarBackdrop");
    const openDrawerBtn = document.getElementById("openDrawerBtn");
    const closeDrawerBtn = document.getElementById("closeDrawerBtn");
    const chatScroll = document.getElementById("chatScroll");
    const heroView = document.getElementById("heroView");
    const messagesStream = document.getElementById("messagesStream");
    const chatInput = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    const newChatBtn = document.getElementById("newChatBtn");
    const mobileNewChatBtn = document.getElementById("mobileNewChatBtn");
    const clearChatBtn = document.getElementById("clearChatBtn");
    const historyList = document.getElementById("historyList");

    // Attachment Elements
    const attachBtn = document.getElementById("attachBtn");
    const fileInput = document.getElementById("fileInput");
    const fileAttachmentContainer = document.getElementById("fileAttachmentContainer");
    const fileChipIcon = document.getElementById("fileChipIcon");
    const fileChipName = document.getElementById("fileChipName");
    const fileChipSize = document.getElementById("fileChipSize");
    const fileChipRemove = document.getElementById("fileChipRemove");
    const pillInputBox = document.getElementById("pillInputBox");

    // Theme Elements
    const mobileThemeToggleBtn = document.getElementById("mobileThemeToggleBtn");
    const lightThemeOption = document.getElementById("lightThemeOption");
    const darkThemeOption = document.getElementById("darkThemeOption");

    // --- Theme Switcher Logic ---
    function applyTheme(theme) {
      const isDark = theme === "dark";
      if (isDark) {
        document.body.classList.add("dark-theme");
        if (mobileThemeToggleBtn) {
          mobileThemeToggleBtn.innerHTML = "☀️";
          mobileThemeToggleBtn.title = "Switch to Light Mode";
        }
        if (darkThemeOption) darkThemeOption.classList.add("active");
        if (lightThemeOption) lightThemeOption.classList.remove("active");
      } else {
        document.body.classList.remove("dark-theme");
        if (mobileThemeToggleBtn) {
          mobileThemeToggleBtn.innerHTML = "🌙";
          mobileThemeToggleBtn.title = "Switch to Dark Mode";
        }
        if (lightThemeOption) lightThemeOption.classList.add("active");
        if (darkThemeOption) darkThemeOption.classList.remove("active");
      }
      localStorage.setItem("hermes_theme", theme);
    }

    function toggleTheme() {
      const current = localStorage.getItem("hermes_theme") || "light";
      applyTheme(current === "dark" ? "light" : "dark");
    }

    if (mobileThemeToggleBtn) mobileThemeToggleBtn.addEventListener("click", toggleTheme);
    if (lightThemeOption) lightThemeOption.addEventListener("click", () => applyTheme("light"));
    if (darkThemeOption) darkThemeOption.addEventListener("click", () => applyTheme("dark"));

    // Apply saved theme immediately
    const savedTheme = localStorage.getItem("hermes_theme") || "light";
    applyTheme(savedTheme);

    // Drawer Controls for Mobile/Tablet
    function openSidebar() {
      sidebar.classList.add("open");
      sidebarBackdrop.classList.add("active");
    }
    function closeSidebar() {
      sidebar.classList.remove("open");
      sidebarBackdrop.classList.remove("active");
    }
    if (openDrawerBtn) openDrawerBtn.addEventListener("click", openSidebar);
    if (closeDrawerBtn) closeDrawerBtn.addEventListener("click", closeSidebar);
    if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeSidebar);

    // --- File Attachment & Drag-Drop Logic ---
    function getFileIcon(filename) {
      const ext = filename.split('.').pop().toLowerCase();
      if (['pdf'].includes(ext)) return '📄';
      if (['doc', 'docx'].includes(ext)) return '📝';
      if (['xls', 'xlsx', 'csv', 'tsv'].includes(ext)) return '📊';
      if (['ppt', 'pptx'].includes(ext)) return '📽️';
      if (['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'svg'].includes(ext)) return '🖼️';
      if (['mp3', 'wav', 'm4a', 'ogg', 'flac'].includes(ext)) return '🎵';
      if (['mp4', 'mkv', 'webm', 'mov'].includes(ext)) return '🎬';
      if (['js', 'ts', 'py', 'html', 'css', 'json', 'sql', 'cpp', 'java'].includes(ext)) return '💻';
      return '📎';
    }

    function formatFileSize(bytes) {
      if (!bytes) return '0 B';
      const k = 1024;
      const sizes = ['B', 'KB', 'MB', 'GB'];
      const i = Math.floor(Math.log(bytes) / Math.log(k));
      return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
    }

    function handleFileSelection(file) {
      if (!file) return;
      const sizeStr = formatFileSize(file.size);
      const icon = getFileIcon(file.name);
      currentAttachedFile = {
        file: file,
        name: file.name,
        sizeFormatted: sizeStr,
        icon: icon
      };
      if (fileChipIcon) fileChipIcon.textContent = icon;
      if (fileChipName) fileChipName.textContent = file.name;
      if (fileChipSize) fileChipSize.textContent = `(${sizeStr})`;
      if (fileAttachmentContainer) fileAttachmentContainer.style.display = "flex";
      chatInput.focus();
    }

    function removeAttachedFile() {
      currentAttachedFile = null;
      if (fileInput) fileInput.value = "";
      if (fileAttachmentContainer) fileAttachmentContainer.style.display = "none";
    }

    if (attachBtn) {
      attachBtn.addEventListener("click", () => {
        if (fileInput) fileInput.click();
      });
    }

    if (fileInput) {
      fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files.length > 0) {
          handleFileSelection(e.target.files[0]);
        }
      });
    }

    if (fileChipRemove) {
      fileChipRemove.addEventListener("click", (e) => {
        e.stopPropagation();
        removeAttachedFile();
      });
    }

    // Drag and Drop support
    ['dragenter', 'dragover'].forEach(eventName => {
      window.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (pillInputBox) pillInputBox.style.borderColor = "#3b82f6";
      }, false);
    });
    ['dragleave', 'drop'].forEach(eventName => {
      window.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (pillInputBox) pillInputBox.style.borderColor = "";
      }, false);
    });
    window.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      if (dt && dt.files && dt.files.length > 0) {
        handleFileSelection(dt.files[0]);
      }
    });

    // Configure Marked
    marked.setOptions({
      highlight: function(code, lang) {
        if (lang && hljs.getLanguage(lang)) {
          return hljs.highlight(code, { language: lang }).value;
        }
        return hljs.highlightAuto(code).value;
      },
      breaks: true
    });

    const renderer = new marked.Renderer();
    renderer.code = function(code, language) {
      const validLang = language || 'plaintext';
      const fm = (code || "").match(/^(?:\/\/|#|<!--|--)\s*File:\s*([^\s>]+)/m);
      const fileLabel = fm ? `File: ${escapeHtml(fm[1])} &bull; ` : "";
      const highlighted = (language && hljs.getLanguage(language))
        ? hljs.highlight(code, { language }).value
        : hljs.highlightAuto(code).value;
      const id = 'code_' + Math.random().toString(36).substr(2, 9);
      return `
        <div class="code-wrapper">
          <div class="code-header">
            <span>${fileLabel}${validLang.toUpperCase()}</span>
            <button class="copy-code-btn" onclick="copyCodeSnippet('${id}')">📋 Copy</button>
          </div>
          <pre><code id="${id}" class="hljs ${validLang}">${highlighted}</code></pre>
        </div>
      `;
    };
    marked.use({ renderer });

    window.copyCodeSnippet = function(id) {
      const el = document.getElementById(id);
      if (el) {
        navigator.clipboard.writeText(el.innerText).then(() => {
          const btn = el.closest('.code-wrapper').querySelector('.copy-code-btn');
          const original = btn.innerText;
          btn.innerText = '✅ Copied!';
          setTimeout(() => { btn.innerText = original; }, 2000);
        });
      }
    };

    // --- Session History Storage ---
    function getStoredSessions() {
      try {
        return JSON.parse(localStorage.getItem("hermes_chat_sessions") || "[]");
      } catch (e) {
        return [];
      }
    }

    function saveSessions(sessions) {
      localStorage.setItem("hermes_chat_sessions", JSON.stringify(sessions));
    }

    function renderHistoryUI() {
      const sessions = getStoredSessions();
      historyList.innerHTML = "";

      if (sessions.length === 0) {
        historyList.innerHTML = `<div style="padding: 14px 12px; font-size: 0.82rem; color: var(--text-muted); text-align: center;">No saved conversations yet</div>`;
        return;
      }

      sessions.forEach(sess => {
        const item = document.createElement("div");
        item.className = "history-item" + (sess.id === currentSessionId ? " active" : "");
        item.innerHTML = `<span class="chat-bubble-icon">💬</span><span>${sess.title}</span>`;
        item.onclick = () => {
          closeSidebar();
          loadSession(sess.id);
        };
        historyList.appendChild(item);
      });
    }

    function makeUuidSession() {
      if (window.crypto && typeof crypto.randomUUID === "function") {
        return "sess_" + crypto.randomUUID();
      }
      return "sess_" + "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, c => {
        const r = (Math.random() * 16) | 0;
        return (c === "x" ? r : (r & 0x3) | 0x8).toString(16);
      });
    }

    function startNewSession() {
      if (isGenerating && abortController) abortController.abort();
      closeSidebar();
      currentSessionId = makeUuidSession();
      conversation = [];
      messagesStream.innerHTML = "";
      messagesStream.style.display = "none";
      heroView.style.display = "flex";
      chatInput.value = "";
      chatInput.focus();
      renderHistoryUI();
    }

    function clearAllHistory() {
      if (confirm("Are you sure you want to clear conversation history?")) {
        if (isGenerating && abortController) abortController.abort();
        closeSidebar();
        if (currentSessionId) {
          fetch(`/v1/sessions/${encodeURIComponent(currentSessionId)}/memory`, { method: "DELETE" }).catch(() => {});
        }
        localStorage.removeItem("hermes_chat_sessions");
        startNewSession();
      }
    }

    function loadSession(sessionId) {
      const sessions = getStoredSessions();
      const sess = sessions.find(s => s.id === sessionId);
      if (!sess) return;

      currentSessionId = sess.id;
      conversation = sess.messages || [];

      heroView.style.display = "none";
      messagesStream.style.display = "flex";
      rerenderConversation();
      renderHistoryUI();
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    // --- Interaction ---
    newChatBtn.addEventListener("click", () => {
      removeAttachedFile();
      startNewSession();
    });
    if (mobileNewChatBtn) {
      mobileNewChatBtn.addEventListener("click", () => {
        removeAttachedFile();
        startNewSession();
      });
    }
    clearChatBtn.addEventListener("click", () => {
      removeAttachedFile();
      clearAllHistory();
    });

    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!isGenerating) sendUserMessage();
      }
    });

    sendBtn.addEventListener("click", () => {
      if (isGenerating) {
        if (abortController) abortController.abort();
      } else {
        sendUserMessage();
      }
    });

    window.triggerPrompt = function(promptText) {
      chatInput.value = promptText;
      sendUserMessage();
    };

    function escapeHtml(str) {
      return (str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    }

    const PG_ICONS = {
      copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
      check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polyline points="20 6 9 17 4 12"/></svg>',
      edit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>',
      good: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3 3 0 0 1 3 3.88Z"/></svg>',
      bad: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3 3 0 0 1-3-3.88Z"/></svg>',
      reset: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>',
      export: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 2 11 13"/><path d="M22 2 15 22 11 13 2 9 22 2Z"/></svg>'
    };

    function mkPgBtn(label, iconHtml, onClick, iconOnly = false) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = iconOnly ? "msg-act-btn icon-only" : "msg-act-btn";
      b.title = label;
      b.setAttribute("aria-label", label);
      if (iconOnly && iconHtml) {
        b.innerHTML = iconHtml;
      } else if (iconHtml) {
        b.innerHTML = iconHtml + "<span></span>";
        b.querySelector("span").textContent = label;
      } else {
        b.textContent = label;
      }
      b.onclick = onClick;
      return b;
    }

    async function pgCopy(txt, btnEl) {
      try {
        await navigator.clipboard.writeText(txt || "");
        if (btnEl) {
          if (btnEl.classList.contains("icon-only")) {
            const prevSvg = btnEl.innerHTML;
            btnEl.innerHTML = PG_ICONS.check;
            btnEl.classList.add("active-good");
            setTimeout(() => { btnEl.innerHTML = prevSvg; btnEl.classList.remove("active-good"); }, 1400);
          } else {
            const sp = btnEl.querySelector("span");
            const prev = sp ? sp.textContent : "";
            if (sp) { sp.textContent = "Copied!"; setTimeout(() => { sp.textContent = prev; }, 1400); }
          }
        }
      } catch {}
    }

    function getPromptForAsst(idx) {
      for (let i = idx - 1; i >= 0; i--) {
        if (conversation[i] && conversation[i].role === "user") return conversation[i].content || "";
      }
      return "";
    }

    function persistCurrentSession() {
      let sessions = getStoredSessions();
      let sess = sessions.find(s => s.id === currentSessionId);
      if (sess) {
        sess.messages = conversation;
        saveSessions(sessions);
      }
    }

    async function pgSendFeedback(promptTxt, respTxt, rating, retryFlag, reasonTxt) {
      try {
        await fetch("/v1/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: currentSessionId || "default",
            prompt_id: "pg_" + Date.now(),
            prompt_text: promptTxt || "",
            response_text: respTxt || "",
            rating: rating,
            reason: reasonTxt || "",
            retry: !!retryFlag
          })
        });
      } catch {}
    }

    async function pgExportNote(msgIdx, btnEl) {
      const m = conversation[msgIdx];
      if (!m || !m.content) return;
      const pTxt = getPromptForAsst(msgIdx);
      try {
        const res = await fetch("/v1/notes", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: currentSessionId || "default",
            prompt_text: pTxt,
            response_text: m.content
          })
        });
        const data = await res.json();
        if (data.ok && data.url) {
          m.noteUrl = data.url;
          persistCurrentSession();
          const absUrl = data.full_url || (window.location.origin + data.url);
          await pgCopy(absUrl, btnEl);
          rerenderConversation();
        }
      } catch {}
    }

    async function streamAssistantAt(asstIdx, promptTxt, isRetry, feedbackReason, prevBadResp) {
      if (isGenerating) return;
      isGenerating = true;
      setButtonState(true);
      abortController = new AbortController();

      conversation[asstIdx].content = "";
      conversation[asstIdx].rating = null;
      conversation[asstIdx].askingReason = false;
      conversation[asstIdx].noteUrl = null;
      rerenderConversation();

      const targetRow = messagesStream.querySelector(`[data-msg-idx="${asstIdx}"]`);
      const contentEl = targetRow ? targetRow.querySelector(".pg-asst-content") : null;
      const metaEl = targetRow ? targetRow.querySelector(".telemetry-meta") : null;
      if (contentEl) {
        contentEl.innerHTML = `<div class="thinking-dots"><span class="dot-pulse"></span><span class="dot-pulse"></span><span class="dot-pulse"></span><span>${feedbackReason ? "Fixing response based on feedback..." : "Regenerating response..."}</span></div>`;
      }

      const startTime = performance.now();
      let tokenCount = 0;
      let fullResponse = "";
      try {
        const histMsgs = conversation.slice(0, asstIdx).map(m => ({ role: m.role, content: m.content }));
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: "Qwen/Qwen2.5-Coder-3B-Instruct",
            session_id: currentSessionId,
            messages: histMsgs.length ? histMsgs : [{ role: "user", content: promptTxt }],
            retry: !!isRetry,
            feedback_reason: feedbackReason || null,
            previous_response: prevBadResp || null,
            stream: true
          }),
          signal: abortController.signal
        });
        if (!res.ok) throw new Error("HTTP error " + res.status);
        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        if (contentEl) contentEl.innerHTML = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\\n");
          buffer = lines.pop();
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed.startsWith("data: ")) continue;
            const dataStr = trimmed.slice(6);
            if (dataStr === "[DONE]") break;
            try {
              const parsed = JSON.parse(dataStr);
              const delta = parsed.choices?.[0]?.delta?.content || "";
              if (delta) {
                fullResponse += delta;
                tokenCount++;
                if (contentEl) scheduleBatchedStreamRender(contentEl, fullResponse);
              }
            } catch {}
          }
        }
        if (renderRafId) { cancelAnimationFrame(renderRafId); renderRafId = null; }
        conversation[asstIdx].content = fullResponse;
        const dur = ((performance.now() - startTime) / 1000).toFixed(2);
        const tps = tokenCount > 0 ? (tokenCount / Math.max(dur, 0.1)).toFixed(1) : 0;
        conversation[asstIdx].meta = `⚡ ${dur}s • ${tps} tok/s • Somi`;
        persistCurrentSession();
      } catch (err) {
        if (err.name === "AbortError") {
          conversation[asstIdx].content = fullResponse;
          conversation[asstIdx].meta = "⚠️ Stopped by user.";
        } else {
          conversation[asstIdx].content = `❌ Error: ${err.message}`;
        }
      } finally {
        if (renderRafId) { cancelAnimationFrame(renderRafId); renderRafId = null; }
        isGenerating = false;
        setButtonState(false);
        abortController = null;
        rerenderConversation();
      }
    }

    function rerenderConversation() {
      messagesStream.innerHTML = "";
      let lastUserIdx = -1;
      let lastAsstIdx = -1;
      conversation.forEach((m, i) => {
        if (m.role === "user") lastUserIdx = i;
        if (m.role === "assistant") lastAsstIdx = i;
      });
      conversation.forEach((m, idx) => {
        appendRenderedBubble(m.role, m.content, m.attachment, idx, idx === lastUserIdx, m, idx === lastAsstIdx);
      });
    }

    function appendRenderedBubble(role, content, attachment, msgIdx = null, isLastUser = false, msgObj = null, isLastAsst = false) {
      const row = document.createElement("div");
      row.className = `msg-row ${role}`;
      if (msgIdx !== null) row.setAttribute("data-msg-idx", String(msgIdx));

      const bubble = document.createElement("div");
      bubble.className = "bubble";

      if (role === "user") {
        if (msgObj && msgObj.editing) {
          const box = document.createElement("div");
          box.className = "msg-inline-box";
          const ta = document.createElement("textarea");
          ta.className = "msg-edit-ta";
          ta.value = content || "";
          const btnRow = document.createElement("div");
          btnRow.className = "msg-inline-row";
          const saveBtn = mkPgBtn("Update & Regenerate", PG_ICONS.reset, async () => {
            const updated = ta.value.trim();
            if (!updated || isGenerating) return;
            conversation[msgIdx].content = updated;
            conversation[msgIdx].editing = false;
            let nextIdx = msgIdx + 1;
            if (conversation[nextIdx] && conversation[nextIdx].role === "assistant") {
              conversation.splice(nextIdx + 1);
            } else {
              conversation.splice(msgIdx + 1);
              conversation.push({ role: "assistant", content: "" });
              nextIdx = msgIdx + 1;
            }
            persistCurrentSession();
            await streamAssistantAt(nextIdx, updated, true, "", "");
          });
          saveBtn.classList.add("active-good");
          const cancelBtn = mkPgBtn("Cancel", "", () => { msgObj.editing = false; rerenderConversation(); });
          btnRow.append(saveBtn, cancelBtn);
          box.append(ta, btnRow);
          row.appendChild(box);
          messagesStream.appendChild(row);
          return;
        }
        if (attachment) {
          const badge = document.createElement("div");
          badge.className = "user-attachment-badge";
          badge.innerHTML = `<span>${attachment.icon || "📎"}</span> <span>${escapeHtml(attachment.name)}</span> <span style="opacity: 0.8; font-size: 0.72rem;">${attachment.sizeFormatted ? `(${escapeHtml(attachment.sizeFormatted)})` : ""}</span>`;
          bubble.appendChild(badge);
        }
        if (content) {
          const txt = document.createElement("div");
          txt.className = "user-text-content";
          txt.textContent = content;
          bubble.appendChild(txt);
        }
      } else {
        const bodyDiv = document.createElement("div");
        bodyDiv.className = "pg-asst-content";
        bodyDiv.innerHTML = marked.parse(content || "");
        bubble.appendChild(bodyDiv);
        if (msgObj && msgObj.meta) {
          const metaEl = document.createElement("div");
          metaEl.className = "telemetry-meta";
          metaEl.textContent = msgObj.meta;
          bubble.appendChild(metaEl);
        }
      }

      row.appendChild(bubble);

      if (msgIdx !== null && (!isGenerating || role === "user")) {
        const acts = document.createElement("div");
        acts.className = "msg-actions";
        if (role === "user") {
          acts.appendChild(mkPgBtn("Copy", PG_ICONS.copy, (e) => pgCopy(content, e.currentTarget), true));
          if (isLastUser && !isGenerating) {
            acts.appendChild(mkPgBtn("Edit", PG_ICONS.edit, () => {
              conversation[msgIdx].editing = true;
              rerenderConversation();
            }, true));
          }
        } else {
          const pTxt = getPromptForAsst(msgIdx);
          acts.appendChild(mkPgBtn("Copy", PG_ICONS.copy, (e) => pgCopy(content, e.currentTarget), true));
          const gBtn = mkPgBtn("Good", PG_ICONS.good, async () => {
            conversation[msgIdx].rating = "good";
            conversation[msgIdx].askingReason = false;
            await pgSendFeedback(pTxt, content, "good", false, "");
            persistCurrentSession();
            rerenderConversation();
          }, true);
          if (msgObj && msgObj.rating === "good") gBtn.classList.add("active-good");
          acts.appendChild(gBtn);

          const bBtn = mkPgBtn("Bad", PG_ICONS.bad, async () => {
            conversation[msgIdx].rating = "bad";
            conversation[msgIdx].askingReason = !(msgObj && msgObj.askingReason);
            await pgSendFeedback(pTxt, content, "bad", false, "");
            persistCurrentSession();
            rerenderConversation();
          }, true);
          if (msgObj && msgObj.rating === "bad") bBtn.classList.add("active-bad");
          acts.appendChild(bBtn);

          if (isLastAsst && pTxt && !isGenerating) {
            acts.appendChild(mkPgBtn("Reset", PG_ICONS.reset, async (e) => {
              e.currentTarget.classList.add("is-loading");
              await pgSendFeedback(pTxt, content, "bad", true, "Reset requested");
              await streamAssistantAt(msgIdx, pTxt, true, "", "");
            }, true));
          }
          acts.appendChild(mkPgBtn("Send & Export", PG_ICONS.export, (e) => pgExportNote(msgIdx, e.currentTarget), true));
        }
        if (msgObj && (msgObj.editing || msgObj.askingReason)) {
          row.classList.add("show-actions");
        }
        row.appendChild(acts);
      }

      if (role === "assistant" && msgObj && msgObj.askingReason) {
        const pTxt = getPromptForAsst(msgIdx);
        const box = document.createElement("div");
        box.className = "msg-inline-box";
        const heading = document.createElement("div");
        heading.style.fontSize = "0.78rem";
        heading.style.fontWeight = "600";
        heading.textContent = "Bad response ka karan batayein (taki agle baar aur response abhi sahi mile):";
        const chips = document.createElement("div");
        chips.className = "msg-inline-chips";
        const rInp = document.createElement("input");
        rInp.className = "msg-inline-input";
        rInp.placeholder = "Karan likho (e.g. Python me do, short rakho)...";
        ["Code galat hai", "Adhoora / cut gaya", "Galat language", "Repeat ho raha hai", "Short me do"].forEach(ch => {
          const c = document.createElement("button");
          c.type = "button";
          c.className = "msg-chip";
          c.textContent = ch;
          c.onclick = () => { rInp.value = ch; rInp.focus(); };
          chips.appendChild(c);
        });
        const rRow = document.createElement("div");
        rRow.className = "msg-inline-row";
        const fixBtn = mkPgBtn("Fix Response", PG_ICONS.reset, async () => {
          const reason = rInp.value.trim() || "Fix according to prompt accurately";
          await pgSendFeedback(pTxt, content, "bad", true, reason);
          await streamAssistantAt(msgIdx, pTxt, true, reason, content);
        });
        fixBtn.classList.add("active-good");
        const saveBtn = mkPgBtn("Save Only", "", async () => {
          const reason = rInp.value.trim();
          conversation[msgIdx].askingReason = false;
          await pgSendFeedback(pTxt, content, "bad", false, reason);
          persistCurrentSession();
          rerenderConversation();
        });
        const cancelBtn = mkPgBtn("Cancel", "", () => { conversation[msgIdx].askingReason = false; rerenderConversation(); });
        rRow.append(rInp, fixBtn, saveBtn, cancelBtn);
        box.append(heading, chips, rRow);
        row.appendChild(box);
      }

      if (role === "assistant" && msgObj && msgObj.noteUrl) {
        const pill = document.createElement("div");
        pill.className = "note-export-pill";
        const absUrl = window.location.origin + msgObj.noteUrl;
        pill.innerHTML = `<span>Note Ready:</span> <a href="${msgObj.noteUrl}" target="_blank" rel="noopener">Open Note ↗</a>`;
        pill.appendChild(mkPgBtn("Copy Link", PG_ICONS.copy, (e) => pgCopy(absUrl, e.currentTarget)));
        row.appendChild(pill);
      }

      messagesStream.appendChild(row);
    }

    async function sendUserMessage() {
      const text = chatInput.value.trim();
      if ((!text && !currentAttachedFile) || isGenerating) return;

      if (!currentSessionId || !/^sess_[0-9a-f-]{32,}$/i.test(currentSessionId)) {
        currentSessionId = makeUuidSession();
      }

      heroView.style.display = "none";
      messagesStream.style.display = "flex";

      const attachedSnapshot = currentAttachedFile;
      const userDisplayPrompt = text || (attachedSnapshot ? `Please analyze this file: ${attachedSnapshot.name}` : "");

      // Append user bubble to UI with attachment badge
      conversation.push({
        role: "user",
        content: userDisplayPrompt,
        attachment: attachedSnapshot ? {
          name: attachedSnapshot.name,
          sizeFormatted: attachedSnapshot.sizeFormatted,
          icon: attachedSnapshot.icon
        } : null
      });
      rerenderConversation();

      // Clear input and attachment preview
      chatInput.value = "";
      removeAttachedFile();

      // Save/Update session title in storage
      let sessions = getStoredSessions();
      let sess = sessions.find(s => s.id === currentSessionId);
      if (!sess) {
        sess = { id: currentSessionId, title: (attachedSnapshot ? attachedSnapshot.name : userDisplayPrompt).slice(0, 26), messages: [] };
        sessions.unshift(sess);
      }
      sess.messages = conversation;
      saveSessions(sessions);
      renderHistoryUI();

      // Setup Assistant Holder
      isGenerating = true;
      setButtonState(true);
      abortController = new AbortController();

      const startTime = performance.now();
      let firstTokenTime = null;
      let tokenCount = 0;

      const assistantHolder = createAssistantHolder();
      const contentEl = assistantHolder.content;
      const metaEl = assistantHolder.meta;

      let fullResponse = "";

      try {
        let injectedUserContent = userDisplayPrompt;

        // If a file was attached, extract its content via backend first!
        if (attachedSnapshot && attachedSnapshot.file) {
          contentEl.innerHTML = `
            <div class="thinking-dots">
              <span class="dot-pulse"></span>
              <span class="dot-pulse"></span>
              <span class="dot-pulse"></span>
              <span>Extracting content from ${escapeHtml(attachedSnapshot.name)}...</span>
            </div>
          `;
          try {
            const formData = new FormData();
            formData.append("file", attachedSnapshot.file);
            formData.append("session_id", currentSessionId);
            const [extRes] = await Promise.all([
              fetch("/v1/files/extract", {
                method: "POST",
                body: formData,
                signal: abortController.signal
              }),
              Promise.resolve().then(() => saveSessions(sessions))
            ]);
            if (extRes.ok) {
              const fileData = await extRes.json();
              window._lastUploadedDocId = fileData.doc_id || null;
              injectedUserContent = userDisplayPrompt;
            }
          } catch (extErr) {
            console.warn("File extraction fallback:", extErr);
          }

          contentEl.innerHTML = `
            <div class="thinking-dots">
              <span class="dot-pulse"></span>
              <span class="dot-pulse"></span>
              <span class="dot-pulse"></span>
              <span>Somi is analyzing document...</span>
            </div>
          `;
        }

        // Build messages payload for Hermes-3 (dynamically uses private Somi persona on backend)
        const apiMessages = conversation.map((msg, idx) => {
          if (idx === conversation.length - 1 && msg.role === "user") {
            return { role: "user", content: injectedUserContent };
          }
          return { role: msg.role, content: msg.content };
        });

        const payload = {
          model: "Qwen/Qwen2.5-Coder-3B-Instruct",
          session_id: currentSessionId,
          file_id: window._lastUploadedDocId || null,
          messages: apiMessages,
          temperature: 0.7,
          max_tokens: 300,
          stream: true
        };

        const response = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: abortController.signal
        });

        if (!response.ok) {
          throw new Error("HTTP error " + response.status);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        contentEl.innerHTML = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          if (!firstTokenTime) {
            firstTokenTime = performance.now();
          }

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\\n");
          buffer = lines.pop();

          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.startsWith("data: ")) {
              const dataStr = trimmed.slice(6);
              if (dataStr === "[DONE]") break;
              try {
                const parsed = JSON.parse(dataStr);
                const delta = parsed.choices?.[0]?.delta?.content || "";
                if (delta) {
                  fullResponse += delta;
                  tokenCount++;
                  scheduleBatchedStreamRender(contentEl, fullResponse);
                }
              } catch (err) {}
            }
          }
        }

        if (renderRafId) {
          cancelAnimationFrame(renderRafId);
          renderRafId = null;
        }
        renderStreamedContent(contentEl, fullResponse, false);
        chatScroll.scrollTop = chatScroll.scrollHeight;
        const totalDuration = ((performance.now() - startTime) / 1000).toFixed(2);
        const tokPerSec = tokenCount > 0 ? (tokenCount / Math.max(totalDuration, 0.1)).toFixed(1) : 0;
        const metaStr = `⚡ ${totalDuration}s • ${tokPerSec} tok/s • Somi A100`;
        metaEl.textContent = metaStr;
        conversation.push({ role: "assistant", content: fullResponse, meta: metaStr });

        sess.messages = conversation;
        saveSessions(sessions);

      } catch (err) {
        if (err.name === 'AbortError') {
          if (renderRafId) {
            cancelAnimationFrame(renderRafId);
            renderRafId = null;
          }
          renderStreamedContent(contentEl, fullResponse, false);
          metaEl.textContent = "⚠️ Stopped by user.";
        } else {
          contentEl.innerHTML = `<span style="color: #ef4444;">❌ Error: ${err.message}</span>`;
        }
      } finally {
        if (renderRafId) {
          cancelAnimationFrame(renderRafId);
          renderRafId = null;
        }
        isGenerating = false;
        setButtonState(false);
        abortController = null;
        rerenderConversation();
        chatScroll.scrollTop = chatScroll.scrollHeight;
        chatInput.focus();
      }
    }

    let renderRafId = null;
    let pendingStreamText = "";

    function scheduleBatchedStreamRender(el, text) {
      pendingStreamText = text;
      if (!renderRafId) {
        renderRafId = requestAnimationFrame(() => {
          renderRafId = null;
          renderStreamedContent(el, pendingStreamText, true);
          chatScroll.scrollTop = chatScroll.scrollHeight;
        });
      }
    }

    function renderStreamedContent(el, text, isStreaming) {
      let html = marked.parse(text || "");
      if (isStreaming) {
        html += `<span class="typing-cursor"></span>`;
      }
      el.innerHTML = html;
    }

    function createAssistantHolder() {
      const row = document.createElement("div");
      row.className = "msg-row assistant";

      const bubble = document.createElement("div");
      bubble.className = "bubble";

      const content = document.createElement("div");
      content.innerHTML = `
        <div class="thinking-dots">
          <span class="dot-pulse"></span>
          <span class="dot-pulse"></span>
          <span class="dot-pulse"></span>
          <span>Somi is thinking...</span>
        </div>
      `;

      const meta = document.createElement("div");
      meta.className = "telemetry-meta";

      bubble.appendChild(content);
      bubble.appendChild(meta);
      row.appendChild(bubble);
      messagesStream.appendChild(row);
      chatScroll.scrollTop = chatScroll.scrollHeight;

      return { row, content, meta };
    }

    function setButtonState(generating) {
      if (generating) {
        sendBtn.classList.add("stop");
        sendBtn.title = "Stop Generation";
        sendBtn.innerHTML = `
          <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
            <rect x="4" y="4" width="16" height="16" rx="2"></rect>
          </svg>
        `;
      } else {
        sendBtn.classList.remove("stop");
        sendBtn.title = "Send Message";
        sendBtn.innerHTML = `
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
            <line x1="22" y1="2" x2="11" y2="13"></line>
            <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
          </svg>
        `;
      }
    }

    // Init
    renderHistoryUI();
  </script>
</body>
</html>
"""

# --- Root Endpoint (Serves HTML for Browser, JSON for Postman / API) ---
@app.get("/")
async def root_view(request: Request):
    accept = request.headers.get("accept", "")
    # If API client or Postman requests JSON specifically
    if "application/json" in accept and "text/html" not in accept:
        return JSONResponse({
            "status": "online",
            "service": "Somi Multi-Model Gateway",
            "model": MODEL_ID,
            "backend": "ZeroGPU Nvidia A100",
            "endpoints": {
                "chat_completions": f"{HF_SPACE_URL}/v1/chat/completions",
                "sessions": f"{HF_SPACE_URL}/v1/sessions",
                "health": f"{HF_SPACE_URL}/health",
                "warmup": f"{HF_SPACE_URL}/v1/warmup",
                "models": f"{HF_SPACE_URL}/v1/models",
                "docs": f"{HF_SPACE_URL}/docs",
                "gradio_ui": f"{HF_SPACE_URL}/gradio"
            }
        })
    # Default: Serve the Interactive Web Chatbot Playground
    return HTMLResponse(content=HTML_PLAYGROUND)

# --- Gradio UI Mounted at /gradio ---
try:
    import gradio as gr

    async def gradio_chat_fn(user_message, history):
        if not user_message:
            return ""
        return await handle_chat(user_message.strip())

    _gradio_css_p = Path(__file__).parent / "static" / "chat_icons.css"
    _gradio_js_p = Path(__file__).parent / "static" / "chat_icons.js"
    _gradio_css = _gradio_css_p.read_text(encoding="utf-8") if _gradio_css_p.exists() else ""
    _gradio_js_raw = _gradio_js_p.read_text(encoding="utf-8") if _gradio_js_p.exists() else ""
    _gradio_head = f"<script>{_gradio_js_raw}</script>" if _gradio_js_raw else ""
    _gradio_js_fn = f"() => {{\n{_gradio_js_raw}\n}}" if _gradio_js_raw else None

    with gr.Blocks(css=_gradio_css, head=_gradio_head, js=_gradio_js_fn, title="Somi Multi-Model AI Co-Founder") as demo:
        gr.ChatInterface(
            fn=gradio_chat_fn,
            title="Somi Multi-Model AI Co-Founder",
            description="Unified Somi Gateway: Fast-path Greetings & Identity (<1ms), DiskCache (<5ms), In-Flight Promise Dedup & Dynamic GGUF Routing."
        )

    # Mount Gradio WITHOUT demo.queue() to eliminate double queueing and thread contention
    app = gr.mount_gradio_app(app, demo, path="/gradio")
    logger.info("Gradio UI mounted on /gradio.")

    # ZeroGPU registration hook
    try:
        from spaces import zero as _spaces_zero
        if hasattr(_spaces_zero, "startup"):
            _spaces_zero.startup()
            logger.info("[ZeroGPU] spaces.zero.startup() registered successfully.")
    except Exception as hook_err:
        logger.info(f"[ZeroGPU] Startup hook note: {hook_err}")

except Exception as gr_err:
    logger.info(f"Gradio mounting note: {gr_err}")

if __name__ == "__main__":
    try:
        from spaces import zero as _spaces_zero
        if hasattr(_spaces_zero, "startup"):
            _spaces_zero.startup()
            print("[ZeroGPU] spaces.zero.startup() triggered before uvicorn.", flush=True)
    except Exception as e:
        pass

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
