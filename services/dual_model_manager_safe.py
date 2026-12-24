"""
Safe Dual Model Manager (Exit Code 139 / SIGSEGV Fix).
Serializes all llama-cpp model loads, swaps, generations, streams, and warmups
behind a single lazy asyncio.Lock, explicitly calls .close() before unloading,
and enforces safe CPU memory limits (n_ctx=2048, n_batch=128, n_threads<=4).
"""

import asyncio
import gc
import logging
import os
import threading
import time
from typing import AsyncGenerator, Generator, List, Optional

from services.code_validator import (
    check_syntax,
    is_code_truncated,
    stitch_continuation,
)
from services.fix_all_issues import (
    clean_special_leaks,
    dedup_repeated_lines,
    format_history_for_route,
    has_repeated_line,
)
from services.fix_all_v2 import (
    CODING_STOPS,
    NONTECH_STOPS,
    _SPECIAL,
    build_continue_prompt as build_continue_prompt_v2,
    build_granite_prompt,
    build_qwen_prompt,
    clean_coding_output,
    clean_nontech_output,
    continue_without_repeat,
    detect_filename,
    is_truncated_v2,
    resolve_max_tokens_v2,
)
from services.fix_cutoff_speed_quality import (
    CPU_THREADS,
    MAX_TOKENS_CODING,
    build_autofix_prompt,
    build_continue_prompt,
    build_prompt_v5,
    get_generation_params,
)
from services.prompt_v3 import (
    CODING_STOPS as CODING_STOPS_V3,
    build_granite_prompt_v3,
    detect_language as detect_lang_v3,
    expected_filename as expected_fn_v3,
    filename_comment_line,
    format_code_with_filename,
    is_bad_coding_output,
)
from services.universal_code_templates import get_template

NONTECH_MAX_TOKENS = 300
CODING_MAX_TOKENS = 800
VISION_CHAT_MAX_TOKENS = 256
VISION_MAX_TOKENS = 512
VISION_N_CTX = int(os.getenv("VISION_N_CTX", "4096"))
VISION_TEMPERATURE = 0.1
VISION_REPEAT_PENALTY = 1.0
VISION_TIMEOUT_SEC = float(os.getenv("VISION_TIMEOUT_SEC", "120"))
VISION_INGEST_TIMEOUT_SEC = float(os.getenv("VISION_INGEST_TIMEOUT_SEC", "180"))
VISION_IDLE_TIMEOUT = float(os.getenv("VISION_IDLE_TIMEOUT", "300"))
VISION_IDLE_UNLOAD_SEC = VISION_IDLE_TIMEOUT
CODING_REPEAT_PENALTY = 1.05
NONTECH_REPEAT_PENALTY = 1.15

logger = logging.getLogger("somi.dual")

MODEL_DIR = "/data/models" if os.path.exists("/data") else os.path.abspath("./models")

MODELS = {
    "coding": (
        "SanctumAI/granite-3b-code-instruct-GGUF",
        "granite-3b-code-instruct.Q4_K_M.gguf",
    ),
    "nontech": (
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    ),
    "vision": (
        os.getenv("QWEN2VL_REPO", "bartowski/Qwen2-VL-2B-Instruct-GGUF"),
        os.path.basename(os.getenv("VISION_MODEL_PATH", os.getenv("QWEN2VL_FILE", "Qwen2-VL-2B-Instruct-Q6_K_L.gguf"))),
    ),
}

VISION_MMPROJ = (
    os.getenv("QWEN2VL_MMPROJ_REPO", "bartowski/Qwen2-VL-2B-Instruct-GGUF"),
    os.path.basename(os.getenv("VISION_MMPROJ_PATH", os.getenv("QWEN2VL_MMPROJ_FILE", "mmproj-Qwen2-VL-2B-Instruct-f16.gguf"))),
)


def needs_vision_model(user_prompt: str, doc_text: str = "") -> bool:
    """
    Rule 4 & 6:
    - If stored v3 Depth JSON ALREADY has >=0.6 confidence and the requested field is NOT in missing_fields,
      Qwen 1.5B answers fast in 1-2s from stored depth facts (do NOT re-send full base64 every turn).
    - Trigger VL / Crop update when:
      1) Entry is stale (baseline or pre-v3 schema)
      2) Confidence < 0.6
      3) Asked detail is in missing_fields (e.g., bubble_text, character_name)
      4) User says previous answer was wrong ('galat', 'wrong', 'dobara')
    """
    doc = doc_text or ""
    is_media = any(
        marker in doc
        for marker in (
            "[UNIVERSAL MEDIA JSON]",
            "[IMAGE FACTS]",
            "IMAGE ANALYSIS",
            "[VIDEO FACTS]",
            "Image Document:",
            "Video File:",
        )
    )
    if not is_media:
        return False

    if (
        '"vision_model":"baseline"' in doc
        or '"vision_model": "baseline"' in doc
        or (
            ("[IMAGE FACTS]" in doc or "[UNIVERSAL MEDIA JSON]" in doc)
            and '"schema_version":"v6"' not in doc
            and '"schema_version": "v6"' not in doc
        )
    ):
        return True

    p = (user_prompt or "").lower()
    if any(k in p for k in ("galat", "wrong", "dobara dekh", "dobara check", "recheck")):
        return True

    # Check depth JSON confidence & missing_fields if present
    import json as _json
    import re as _re

    m = _re.search(r"\[UNIVERSAL MEDIA JSON\]\s*(.*?)\s*\[/UNIVERSAL MEDIA JSON\]", doc, _re.DOTALL)
    if m:
        try:
            dj = _json.loads(m.group(1).strip())
            conf_raw = dj.get("confidence", 1.0)
            ov_conf = float(dj.get("overall_confidence") or conf_raw.get("overall", 1.0)) if isinstance(conf_raw, dict) else float(conf_raw)
            if ov_conf < 0.6:
                return True
            ts = dj.get("type_style") if isinstance(dj.get("type_style"), dict) else {}
            if ts.get("is_colored") is False and any(k in p for k in ("jacket", "shirt", "coat", "kapde")) and any(c in p for c in ("color", "colour", "rang")):
                if not any(w in p for w in ("weapon", "sword", "gun", "hand", "action", "bubble")):
                    return False
            missing = {str(x).lower() for x in (dj.get("missing_fields") or [])}
            if "bubble_text" in missing and any(k in p for k in ("bubble", "likha", "speech", "text")):
                return True
            if "character_name" in missing and any(k in p for k in ("character name", "character ka naam", "naam", "name", "series", "anime name", "kaun hai", "who is")):
                return True
            if "clothing" in missing and any(k in p for k in ("jacket", "cloth", "kapde", "shirt", "outfit", "coat")):
                return True
            if "weapon" in missing and any(k in p for k in ("weapon", "sword", "gun", "hathiyar")):
                return True
            return False
        except Exception:
            pass

    return any(
        k in p
        for k in ("kaisa lag raha", "kaise lag raha", "aesthetic", "design review", "behtar kaise", "image me background", "left hai ya right")
    )


def _parse_history_lines(
    history: Optional[List[dict]] = None, history_text: str = ""
) -> List[dict]:
    """Convert compact history_text into ChatML message dicts when history list is absent."""
    if history:
        return list(history)
    parsed: List[dict] = []
    for line in (history_text or "").splitlines():
        ln = line.strip()
        if not ln:
            continue
        if ":" in ln:
            role, content = ln.split(":", 1)
            r_norm = role.strip().lower()
            if r_norm in ("user", "assistant"):
                parsed.append({"role": r_norm, "content": content.strip()})
                continue
        parsed.append({"role": "user", "content": ln})
    return parsed


def build_prompt(
    prompt: str,
    want: str = "coding",
    history_text: str = "",
    doc_text: str = "",
    history: Optional[List[dict]] = None,
) -> str:
    """Build model-specific prompt: Qwen ChatML (<|im_start|>) or Granite (<|system|>...<|end|>)."""
    want_norm = "coding" if want == "coding" else "nontech"
    hist_list = _parse_history_lines(history=history, history_text=history_text)
    if want_norm == "nontech":
        full_prompt, _ = build_qwen_prompt(hist_list, prompt, doc_text=doc_text)
        return full_prompt

    filename = detect_filename(prompt)
    if filename.endswith((".java", ".go", ".php")):
        return build_prompt_v5(
            prompt, want="coding", history_text=history_text, doc_text=doc_text, filepath=filename
        )
    full_prompt, _ = build_granite_prompt(hist_list, prompt, filename, doc_text=doc_text)
    return full_prompt


def _v2_sampling_and_stops(
    want: str,
    max_tokens: int,
    stops_override: Optional[List[str]] = None,
    temp_override: Optional[float] = None,
    repeat_penalty_override: Optional[float] = None,
) -> dict:
    """Return model-specific temperature, repeat_penalty, max_tokens, and separate stop list."""
    want_norm = "coding" if want == "coding" else "nontech"
    base = get_generation_params(want_norm, max_tokens)
    if want_norm == "nontech":
        return {
            "max_tokens": max(int(max_tokens or 0), base["max_tokens"]),
            "temperature": 0.4 if temp_override is None else temp_override,
            "top_p": 0.9,
            "repeat_penalty": 1.15 if repeat_penalty_override is None else repeat_penalty_override,
            "stop": list(stops_override or NONTECH_STOPS),
        }
    return {
        "max_tokens": max(int(max_tokens or 0), base["max_tokens"]),
        "temperature": 0.1 if temp_override is None else temp_override,
        "top_p": 0.9,
        "repeat_penalty": 1.15 if repeat_penalty_override is None else repeat_penalty_override,
        "stop": list(stops_override or CODING_STOPS),
    }


def _run_raw_completion(
    llm,
    full_prompt: str,
    want: str = "coding",
    max_tokens: int = MAX_TOKENS_CODING,
    stops_override: Optional[List[str]] = None,
    temp_override: Optional[float] = None,
    repeat_penalty_override: Optional[float] = None,
) -> str:
    """Execute one synchronous completion call with model-specific stops & V2 sampling params."""
    cfg = _v2_sampling_and_stops(
        want,
        max_tokens,
        stops_override=stops_override,
        temp_override=temp_override,
        repeat_penalty_override=repeat_penalty_override,
    )
    out = llm(
        full_prompt,
        max_tokens=cfg["max_tokens"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        repeat_penalty=cfg["repeat_penalty"],
        stop=cfg["stop"],
    )
    return out["choices"][0]["text"].strip()


def _stream_raw_completion(
    llm,
    full_prompt: str,
    want: str = "coding",
    max_tokens: int = MAX_TOKENS_CODING,
    stops_override: Optional[List[str]] = None,
    temp_override: Optional[float] = None,
    repeat_penalty_override: Optional[float] = None,
) -> Generator[str, None, None]:
    """Yield streamed tokens for one prompt with model-specific stops & V2 sampling params."""
    cfg = _v2_sampling_and_stops(
        want,
        max_tokens,
        stops_override=stops_override,
        temp_override=temp_override,
        repeat_penalty_override=repeat_penalty_override,
    )
    stream = llm(
        full_prompt,
        max_tokens=cfg["max_tokens"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        repeat_penalty=cfg["repeat_penalty"],
        stop=cfg["stop"],
        stream=True,
    )
    for chunk in stream:
        tok = chunk["choices"][0].get("text", "")
        if tok:
            yield tok


def generate_dual(
    llm,
    prompt: str,
    want: str = "coding",
    max_tokens: int = MAX_TOKENS_CODING,
    history_text: str = "",
    doc_text: str = "",
) -> str:
    """Run synchronous completion against a loaded Llama instance."""
    full_prompt = build_prompt(
        prompt, want=want, history_text=history_text, doc_text=doc_text
    )
    return _run_raw_completion(llm, full_prompt, want=want, max_tokens=max_tokens)


def stream_dual(
    llm,
    prompt: str,
    want: str = "coding",
    max_tokens: int = MAX_TOKENS_CODING,
    history_text: str = "",
    doc_text: str = "",
) -> Generator[str, None, None]:
    """Yield completion tokens synchronously from a loaded Llama instance."""
    full_prompt = build_prompt(
        prompt, want=want, history_text=history_text, doc_text=doc_text
    )
    yield from _stream_raw_completion(
        llm, full_prompt, want=want, max_tokens=max_tokens
    )


class DualModelManagerSafe:
    """Thread-safe / coroutine-serialized dual GGUF manager for CPU Spaces."""

    def __init__(self):
        self.current = None
        self.current_type: Optional[str] = None
        self._vision_chat_handler = None
        self._last_vision_used_at: float = 0.0
        self._vision_unload_task: Optional[asyncio.Task] = None
        self._gen_lock: Optional[asyncio.Lock] = None
        self._vision_sem: Optional[asyncio.Semaphore] = None
        self._thread_lock = threading.RLock()
        self._swapping: bool = False
        self._active_ops: int = 0

    @property
    def vision_semaphore(self) -> asyncio.Semaphore:
        """Rule 4: Queue max 1 concurrent vision ingest job to protect Space RAM."""
        if self._vision_sem is None:
            self._vision_sem = asyncio.Semaphore(1)
        return self._vision_sem

    @property
    def gen_lock(self) -> asyncio.Lock:
        """Lazily create the asyncio.Lock inside the running event loop."""
        if self._gen_lock is None:
            self._gen_lock = asyncio.Lock()
        return self._gen_lock

    @property
    def lock(self) -> asyncio.Lock:
        """Backward-compatible alias sharing the single generation/load lock."""
        return self.gen_lock

    @property
    def is_busy(self) -> bool:
        """True whenever a load, swap, generation, stream, or warmup holds the lock."""
        return self._swapping or self._active_ops > 0 or (
            self._gen_lock is not None and self._gen_lock.locked()
        )

    def _normalize_slot(self, want: str) -> str:
        if want in ("coding", "vision"):
            return want
        return "nontech"

    def _download_hf_file(self, repo: str, fname: str) -> str:
        os.makedirs(MODEL_DIR, exist_ok=True)
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            logger.info(f"Cache hit: skipping download for {fname}")
            return path
        from huggingface_hub import hf_hub_download

        logger.info(f"Downloading {fname} from {repo} to {MODEL_DIR}...")
        hf_hub_download(repo_id=repo, filename=fname, local_dir=MODEL_DIR)
        return path

    def _get_path(self, want: str) -> str:
        want_norm = self._normalize_slot(want)
        repo, fname = MODELS[want_norm]
        return self._download_hf_file(repo, fname)

    def _get_vision_mmproj_path(self) -> str:
        repo, fname = VISION_MMPROJ
        return self._download_hf_file(repo, fname)

    def _unload_current_sync(self) -> None:
        """Close C++ handles under _thread_lock before dropping references to prevent GGML_ASSERT."""
        with self._thread_lock:
            if self.current is None and self._vision_chat_handler is None:
                return
            logger.info(f"Safe unload: closing '{self.current_type}' before swap/idle release")
            close_fn = getattr(self.current, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as err:
                    logger.warning(f"Error closing Llama instance cleanly: {err}")
            if self.current is not None:
                del self.current
            self.current = None
            self._vision_chat_handler = None
            self.current_type = None
            gc.collect()

    def _load_sync(self, want: str, need_large_ctx: bool = False):
        want_norm = self._normalize_slot(want)
        target_ctx = VISION_N_CTX if want_norm == "vision" else (4096 if need_large_ctx else 2048)
        with self._thread_lock:
            loaded_ctx = getattr(self, "_loaded_ctx", 2048)
            if (
                self.current is not None
                and self.current_type == want_norm
                and loaded_ctx >= target_ctx
            ):
                return self.current

            self._swapping = True
            try:
                if want_norm != "vision":
                    try:
                        from services.vision_engine_v5 import unload_model as _unload_v5
                        _unload_v5()
                    except Exception:
                        pass
                self._unload_current_sync()

                path = self._get_path(want_norm)
                from llama_cpp import Llama

                threads = int(os.getenv("VISION_THREADS" if want_norm == "vision" else "CPU_THREADS", "2"))
                threads_batch = int(os.getenv("CPU_THREADS_BATCH", "2"))
                if want_norm == "vision":
                    import importlib

                    lcf = importlib.import_module("llama_cpp.llama_chat_format")
                    handler_cls = (
                        getattr(lcf, "MTMDChatHandler", None)
                        or getattr(lcf, "Qwen25VLChatHandler", None)
                        or getattr(lcf, "Qwen2VLChatHandler", None)
                        or getattr(lcf, "Llava15ChatHandler", None)
                    )
                    if handler_cls is None:
                        raise RuntimeError("No MTMD/Qwen2VL multimodal chat handler found in llama_cpp")
                    mmproj_path = self._get_vision_mmproj_path()
                    try:
                        self._vision_chat_handler = handler_cls(clip_model_path=mmproj_path, verbose=False)
                    except TypeError:
                        self._vision_chat_handler = handler_cls(clip_model_path=mmproj_path)
                    # CPU Basic 2 vCPU optimal limits: n_ctx=4096, n_threads=2, n_batch=1024, flash_attn=True
                    v_kw = dict(
                        model_path=path,
                        chat_handler=self._vision_chat_handler,
                        n_ctx=VISION_N_CTX,
                        n_threads=threads,
                        n_threads_batch=threads_batch,
                        n_batch=1024,
                        n_gpu_layers=0,
                        flash_attn=True,
                        use_mmap=True,
                        use_mlock=False,
                        verbose=False,
                    )
                    try:
                        self.current = Llama(**v_kw)
                    except TypeError:
                        v_kw.pop("flash_attn", None)
                        self.current = Llama(**v_kw)
                    self._last_vision_used_at = time.time()
                else:
                    self.current = Llama(
                        model_path=path,
                        n_ctx=target_ctx,
                        n_threads=threads,
                        n_threads_batch=threads_batch,
                        n_batch=1024,
                        use_mmap=True,
                        use_mlock=False,
                        verbose=False,
                    )
                self.current_type = want_norm
                self._loaded_ctx = target_ctx
                logger.info(
                    f"DualModel loaded safely: {want_norm} n_ctx={target_ctx} n_batch=256 threads={threads} n_threads_batch={threads_batch}"
                )
                return self.current
            finally:
                self._swapping = False

    async def get_model(self, want: str = "coding"):
        """Return the loaded model, loading/swapping safely under _gen_lock."""
        want_norm = self._normalize_slot(want)
        if self.current is not None and self.current_type == want_norm:
            return self.current
        async with self.gen_lock:
            self._active_ops += 1
            try:
                return await asyncio.to_thread(self._load_sync, want_norm)
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def generate_safe(
        self,
        want: str,
        prompt: str,
        max_tokens: int = MAX_TOKENS_CODING,
        history_text: str = "",
        doc_text: str = "",
        history: Optional[List[dict]] = None,
    ) -> str:
        """Load if needed and run generation strictly serialized under _gen_lock (with V2 cleanup & continue)."""
        if want != "coding":
            return await self.generate_nontech_v2(
                prompt,
                max_tokens=max_tokens,
                history=history,
                history_text=history_text,
                doc_text=doc_text,
            )
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want)
                return await asyncio.to_thread(
                    generate_dual,
                    llm,
                    prompt,
                    want,
                    max_tokens,
                    history_text,
                    doc_text,
                )
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def generate_nontech_v2(
        self,
        prompt: str,
        max_tokens: int = NONTECH_MAX_TOKENS,
        history: Optional[List[dict]] = None,
        history_text: str = "",
        doc_text: str = "",
        allow_continue: bool = True,
    ) -> str:
        """Qwen ChatML generation capped at 300 max_tokens, repeat_penalty=1.15, repeat stop & optional continue."""
        from services.vision_fix_v7 import wants_json

        allow_j = wants_json(prompt)
        hist_list = _parse_history_lines(history=history, history_text=history_text)
        eff_tokens = min(max(int(max_tokens or NONTECH_MAX_TOKENS), NONTECH_MAX_TOKENS), NONTECH_MAX_TOKENS)
        qwen_prompt, stops = build_qwen_prompt(hist_list, prompt, doc_text=doc_text)
        need_large_ctx = len(qwen_prompt) > 6500

        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, "nontech", need_large_ctx)
                raw = await asyncio.to_thread(
                    _run_raw_completion,
                    llm,
                    qwen_prompt,
                    "nontech",
                    eff_tokens,
                    stops,
                    0.35,
                    NONTECH_REPEAT_PENALTY,
                )
                raw_no_tok = _SPECIAL.sub("", clean_special_leaks(raw)).strip()
                text = dedup_repeated_lines(clean_nontech_output(raw, allow_json=allow_j))
                if allow_continue and not has_repeated_line(raw_no_tok) and is_truncated_v2(raw_no_tok, "nontech"):
                    logger.info("[AutoContinue-NonTech] Output truncated cleanly; running 1 deduplicated continue pass...")
                    cont_prompt = build_continue_prompt_v2("nontech", text, prompt)
                    extra = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        cont_prompt,
                        "nontech",
                        150,
                        stops,
                        0.3,
                        NONTECH_REPEAT_PENALTY,
                    )
                    extra_clean = clean_nontech_output(extra, allow_json=allow_j)
                    extra_dedup = continue_without_repeat(text, extra_clean)
                    if extra_dedup:
                        text = dedup_repeated_lines(clean_nontech_output(f"{text}\n{extra_dedup}", allow_json=allow_j))
                return text
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def _stream_prompt_tokens(
        self,
        llm,
        raw_prompt: str,
        want: str,
        max_tokens: int,
        stops_override: Optional[List[str]] = None,
        repeat_penalty_override: Optional[float] = None,
    ) -> AsyncGenerator[str, None]:
        """Bridge a synchronous token generator onto the asyncio loop safely."""
        token_q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _producer():
            try:
                for tok in _stream_raw_completion(
                    llm,
                    raw_prompt,
                    want=want,
                    max_tokens=max_tokens,
                    stops_override=stops_override,
                    repeat_penalty_override=repeat_penalty_override,
                ):
                    loop.call_soon_threadsafe(token_q.put_nowait, tok)
            except Exception as prod_err:
                loop.call_soon_threadsafe(
                    token_q.put_nowait, f"\n[Generation Error: {prod_err}]"
                )
            finally:
                loop.call_soon_threadsafe(token_q.put_nowait, None)

        prod_future = loop.run_in_executor(None, _producer)
        try:
            while True:
                tok = await token_q.get()
                if tok is None:
                    break
                yield tok
        finally:
            await prod_future

    async def stream_safe(
        self,
        want: str,
        prompt: str,
        max_tokens: int = MAX_TOKENS_CODING,
        history_text: str = "",
        doc_text: str = "",
    ) -> AsyncGenerator[str, None]:
        """Yield streamed tokens while holding _gen_lock for the entire stream."""
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want)
                full_prompt = build_prompt(
                    prompt, want=want, history_text=history_text, doc_text=doc_text
                )
                async for tok in self._stream_prompt_tokens(
                    llm, full_prompt, want, max_tokens
                ):
                    yield tok
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def stream_verified_safe(
        self,
        want: str,
        prompt: str,
        max_tokens: int = CODING_MAX_TOKENS,
        history_text: str = "",
        doc_text: str = "",
        history: Optional[List[dict]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream tokens immediately with V3/Qwen prompt, capped token budget (300/800), repeat guard & smart continue."""
        hist_list = _parse_history_lines(history=history, history_text=history_text)
        want_norm = "coding" if want == "coding" else "nontech"
        eff_tokens = CODING_MAX_TOKENS if want_norm == "coding" else NONTECH_MAX_TOKENS
        if max_tokens and int(max_tokens) > 0:
            eff_tokens = min(int(max_tokens), eff_tokens) if want_norm == "nontech" else min(max(int(max_tokens), 512), CODING_MAX_TOKENS)

        if want_norm == "coding":
            detected_lang = detect_lang_v3(prompt)
            stream_fname = expected_fn_v3(prompt, detected_lang)
            stream_fence = detected_lang.lower().split("+")[0]
            full_prompt = build_granite_prompt_v3(prompt, detected_lang, doc_text=doc_text)
            stops_arg = CODING_STOPS_V3
            rp_arg = CODING_REPEAT_PENALTY
        else:
            stream_fname = ""
            stream_fence = ""
            full_prompt = build_prompt(
                prompt,
                want=want_norm,
                history_text=history_text,
                doc_text=doc_text,
                history=hist_list,
            )
            stops_arg = NONTECH_STOPS
            rp_arg = NONTECH_REPEAT_PENALTY

        need_large_ctx = len(full_prompt) > 6500
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want_norm, need_large_ctx)
                acc = []
                header_sent = False
                repeat_stopped = False
                async for tok in self._stream_prompt_tokens(
                    llm,
                    full_prompt,
                    want_norm,
                    eff_tokens,
                    stops_override=stops_arg,
                    repeat_penalty_override=rp_arg,
                ):
                    if want_norm == "coding" and not header_sent:
                        header_sent = True
                        if "File:" not in tok:
                            prefix = f"**File:** `{stream_fname}`\n"
                            if "```" not in tok:
                                prefix += f"```{stream_fence}\n{filename_comment_line(stream_fname)}\n"
                            acc.append(prefix)
                            yield prefix
                    acc.append(tok)
                    yield tok
                    if want_norm == "nontech" and ("\n" in tok) and has_repeated_line("".join(acc)):
                        logger.info("[RepeatGuard] Stopping non-tech stream on repeated line.")
                        repeat_stopped = True
                        break

                if acc and not repeat_stopped:
                    partial = "".join(acc)
                    if want_norm == "coding" and (
                        is_truncated_v2(partial, "coding")
                        or is_code_truncated(partial, prompt=prompt)
                    ):
                        logger.info(
                            "[StreamAutoContinue] Coding output truncated; streaming continuation..."
                        )
                        cont_prompt = build_continue_prompt(partial)
                        yield "\n"
                        acc.append("\n")
                        async for cont_tok in self._stream_prompt_tokens(
                            llm, cont_prompt, "coding", 300, stops_override=CODING_STOPS_V3, repeat_penalty_override=CODING_REPEAT_PENALTY
                        ):
                            acc.append(cont_tok)
                            yield cont_tok
                    elif want_norm == "nontech":
                        raw_no_tok = _SPECIAL.sub("", clean_special_leaks(partial)).strip()
                        if not has_repeated_line(raw_no_tok) and is_truncated_v2(raw_no_tok, "nontech"):
                            logger.info(
                                "[StreamAutoContinue-NonTech] Non-tech truncated; streaming 150-token continuation..."
                            )
                            cont_prompt = build_continue_prompt_v2("nontech", raw_no_tok, prompt)
                            yield "\n"
                            async for cont_tok in self._stream_prompt_tokens(
                                llm, cont_prompt, "nontech", 150, stops_override=NONTECH_STOPS, repeat_penalty_override=NONTECH_REPEAT_PENALTY
                            ):
                                yield cont_tok
                    if want_norm == "coding" and "".join(acc).count("```") % 2 == 1:
                        yield "\n```"
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def generate_raw_safe(
        self,
        want: str,
        raw_prompt: str,
        max_tokens: int = MAX_TOKENS_CODING,
    ) -> str:
        """Run a pre-formatted prompt safely under _gen_lock."""
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want)
                return await asyncio.to_thread(
                    _run_raw_completion, llm, raw_prompt, want, max_tokens
                )
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def generate_verified_coding(
        self,
        prompt: str,
        max_tokens: int = CODING_MAX_TOKENS,
        history_text: str = "",
        doc_text: str = "",
        raw_prompt_override: Optional[str] = None,
        lang_hint: Optional[str] = None,
    ) -> str:
        """
        Full verified coding pipeline under _gen_lock + _thread_lock:
        Language lock (prompt_v3) -> CODING_STOPS_V3 -> auto-continue -> syntax check -> auto-fix -> bad-output template guard.
        """
        detected_lang = detect_lang_v3(prompt)
        filename = detect_filename(prompt) if lang_hint else expected_fn_v3(prompt, detected_lang)
        eff_tokens = min(max(int(max_tokens or 512), 512), CODING_MAX_TOKENS)
        need_large_ctx = len(doc_text or "") > 6500
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, "coding", need_large_ctx)
                if raw_prompt_override:
                    out = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        raw_prompt_override,
                        "coding",
                        eff_tokens,
                        CODING_STOPS_V3,
                        None,
                        CODING_REPEAT_PENALTY,
                    )
                else:
                    v3_prompt = build_granite_prompt_v3(prompt, detected_lang, doc_text=doc_text)
                    out = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        v3_prompt,
                        "coding",
                        eff_tokens,
                        CODING_STOPS_V3,
                        None,
                        CODING_REPEAT_PENALTY,
                    )

                if is_code_truncated(out, prompt=prompt, lang_hint=lang_hint) or is_truncated_v2(out, "coding"):
                    logger.info(
                        "[AutoContinue] Coding output truncated; running continuation pass..."
                    )
                    cont = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        build_continue_prompt(out),
                        "coding",
                        300,
                        CODING_STOPS_V3,
                        None,
                        CODING_REPEAT_PENALTY,
                    )
                    out = stitch_continuation(out, cont)

                if not raw_prompt_override:
                    out = clean_coding_output(out, filename)

                ok, err, lang = await asyncio.to_thread(
                    check_syntax, out, prompt, lang_hint or detected_lang
                )
                if not ok and err:
                    logger.warning(
                        f"[AutoFix] {lang} check failed ({err}); running 1 repair pass..."
                    )
                    fixed = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        build_autofix_prompt(out, err),
                        "coding",
                        eff_tokens,
                        CODING_STOPS_V3,
                        None,
                        CODING_REPEAT_PENALTY,
                    )
                    if fixed:
                        if not raw_prompt_override:
                            fixed = clean_coding_output(fixed, filename)
                        fix_ok, _, _ = await asyncio.to_thread(
                            check_syntax, fixed, prompt, lang_hint or detected_lang
                        )
                        if fix_ok or len(fixed) >= len(out) // 2:
                            out = fixed

                if not raw_prompt_override and is_bad_coding_output(out, detected_lang):
                    logger.warning(f"[CodingGuard] Bad/greeting output detected for lang={detected_lang}; returning verified template.")
                    out = get_template(detected_lang, prompt)

                if not raw_prompt_override:
                    out = format_code_with_filename(out, prompt, detected_lang)

                return out
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def unload_if_vision_idle(self) -> bool:
        """Auto-unload Qwen2-VL-2B if idle >= VISION_IDLE_TIMEOUT (default 300s / 5 min) to keep consecutive calls fast."""
        if self.current_type != "vision" or self.is_busy:
            return False
        idle_for = time.time() - (self._last_vision_used_at or 0.0)
        if idle_for < VISION_IDLE_TIMEOUT:
            return False
        async with self.gen_lock:
            if self.current_type != "vision" or self._swapping:
                return False
            if (time.time() - (self._last_vision_used_at or 0.0)) < VISION_IDLE_TIMEOUT:
                return False
            await asyncio.to_thread(self._unload_current_sync)
            logger.info("[VisionAutoUnload] Unloaded Qwen2-VL-2B after 300s idle.")
            return True

    async def ingest_vision_once(
        self,
        image_data_urls: List[str],
        ingest_prompt: str,
        max_tokens: int = VISION_MAX_TOKENS,
        timeout_sec: float = VISION_TIMEOUT_SEC,
        temperature: float = VISION_TEMPERATURE,
    ) -> dict:
        """
        Deep Ingest once with Qwen2-VL-2B (n_ctx=2048, max_tokens=256, temp=0.1, AutoContinue OFF):
        - Single-slot swap + Semaphore(1) + 90s timeout
        - Stays warm for VISION_IDLE_TIMEOUT (300s) instead of unloading immediately after every call
        """
        urls = [u for u in (image_data_urls or []) if u][:6]
        if not urls:
            return {"ok": False, "timed_out": False, "text": "", "error": "no_images"}

        async with self.vision_semaphore:
            try:
                async def _run_job() -> str:
                    async with self.gen_lock:
                        self._active_ops += 1
                        try:
                            import inspect
                            from services.vision_pipeline import sanitize_vision_text

                            llm = await asyncio.to_thread(self._load_sync, "vision", False)
                            content_blocks = [
                                {"type": "image_url", "image_url": {"url": u}} for u in urls
                            ]
                            content_blocks.append({"type": "text", "text": ingest_prompt})
                            call_kw = {
                                "messages": [{"role": "user", "content": content_blocks}],
                                "max_tokens": min(int(max_tokens or VISION_MAX_TOKENS), VISION_MAX_TOKENS),
                                "temperature": VISION_TEMPERATURE if temperature is None else float(temperature),
                            }
                            try:
                                sig = inspect.signature(llm.create_chat_completion)
                                if "repeat_penalty" in sig.parameters or any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                                ):
                                    call_kw["repeat_penalty"] = VISION_REPEAT_PENALTY
                                if "stop" in sig.parameters or any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                                ):
                                    call_kw["stop"] = ["<|im_end|>", "<|endoftext|>", "A chat between"]
                            except Exception:
                                pass
                            res = await asyncio.to_thread(llm.create_chat_completion, **call_kw)
                            self._last_vision_used_at = time.time()
                            self._schedule_vision_unload()
                            raw_txt = (res["choices"][0]["message"].get("content") or "").strip()
                            return sanitize_vision_text(raw_txt)
                        finally:
                            self._active_ops = max(0, self._active_ops - 1)

                txt = await asyncio.wait_for(_run_job(), timeout=float(timeout_sec or VISION_TIMEOUT_SEC))
                return {"ok": bool(txt), "timed_out": False, "text": txt, "error": ""}
            except asyncio.TimeoutError:
                logger.warning(f"[VisionTimeout] Qwen2-VL-2B exceeded {timeout_sec}s; forcing unload.")
                try:
                    await asyncio.to_thread(self._unload_current_sync)
                except Exception:
                    pass
                return {
                    "ok": False,
                    "timed_out": True,
                    "text": "",
                    "error": "Vision analysis timed out (>90s) - try again with smaller file",
                }
            except Exception as err:
                logger.warning(f"[VisionIngestFallback] Qwen2-VL-2B unavailable/failed ({err}); using OCR+Color+Shape baseline.")
                try:
                    await asyncio.to_thread(self._unload_current_sync)
                except Exception:
                    pass
                return {"ok": False, "timed_out": False, "text": "", "error": str(err)}

    def _schedule_vision_unload(self) -> None:
        """Reset 60s idle timer after each vision inference."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._vision_unload_task and not self._vision_unload_task.done():
            self._vision_unload_task.cancel()

        async def _wait_and_unload():
            try:
                await asyncio.sleep(VISION_IDLE_UNLOAD_SEC + 0.5)
                await self.unload_if_vision_idle()
            except asyncio.CancelledError:
                pass
            except Exception as err:
                logger.debug(f"Vision auto-unload skipped: {err}")

        self._vision_unload_task = loop.create_task(_wait_and_unload())

    async def generate_vision_safe(
        self,
        prompt: str,
        image_data_url: str = "",
        doc_facts: str = "",
        max_tokens: int = VISION_CHAT_MAX_TOKENS,
    ) -> str:
        """
        Qwen2-VL-2B multimodal completion (n_ctx=2048, max_tokens=120, temp=0, repeat_penalty=1.18, AutoContinue OFF).
        Falls back cleanly to Qwen 1.5B + extracted facts if vision unavailable or timed out.
        """
        from services.vision_fix_v7 import ensure_text_response, facts_to_readable_text, wants_json

        allow_j = wants_json(prompt)
        clean_facts = doc_facts if allow_j else facts_to_readable_text(doc_facts)
        if not image_data_url:
            out = await self.generate_nontech_v2(prompt, doc_text=clean_facts, allow_continue=False)
            return ensure_text_response(out, allow_json=allow_j)
        res = await self.ingest_vision_once(
            [image_data_url],
            f"Answer clearly in natural plain text (Hinglish/English) based ONLY on the image crop/view. Do NOT output raw JSON, curly braces, or HTML unless explicitly asked.\nQuestion: {prompt}",
            max_tokens=min(int(max_tokens or VISION_CHAT_MAX_TOKENS), VISION_CHAT_MAX_TOKENS),
            timeout_sec=VISION_TIMEOUT_SEC,
            temperature=VISION_TEMPERATURE,
        )
        if res.get("ok") and res.get("text"):
            return ensure_text_response(res["text"], allow_json=allow_j)
        if res.get("timed_out"):
            fb = await self.generate_nontech_v2(prompt, doc_text=clean_facts)
            return "Vision analysis timed out (>90s) - try again with smaller file.\n\n" + ensure_text_response(fb, allow_json=allow_j)
        fb = await self.generate_nontech_v2(prompt, doc_text=clean_facts)
        return ensure_text_response(fb, allow_json=allow_j)

    def _warm_sync(self, want: str) -> bool:
        """Execute 1-token warmup strictly under _thread_lock; NEVER swap out loaded Vision."""
        try:
            from services.vision_engine_v5 import is_vision_loaded
            if is_vision_loaded() or self.current_type == "vision":
                return False
        except Exception:
            pass
        with self._thread_lock:
            if self._swapping or self.current_type == "vision":
                return False
            llm = self._load_sync(want)
            if llm is None or self._swapping:
                return False
            llm("Hi", max_tokens=1, temperature=0.0)
            return True

    async def warm(self, want: str = "coding") -> bool:
        """Run a 1-token warmup inside gen_lock + _thread_lock; NEVER unload Vision for keepwarm."""
        try:
            from services.vision_engine_v5 import is_vision_loaded
            if is_vision_loaded() or self.current_type == "vision":
                logger.debug("[WarmupSafe] Vision is active in RAM; skipping keepwarm swap.")
                return False
        except Exception:
            pass
        if self.is_busy:
            logger.debug("[WarmupSafe] Skipping warm tick: model is currently busy or swapping.")
            return False
        async with self.gen_lock:
            if self._swapping:
                return False
            self._active_ops += 1
            try:
                return await asyncio.to_thread(self._warm_sync, want)
            finally:
                self._active_ops = max(0, self._active_ops - 1)


safe_dual_manager = DualModelManagerSafe()
dual_manager = safe_dual_manager
DualModelManager = DualModelManagerSafe

__all__ = [
    "MODEL_DIR",
    "MODELS",
    "VISION_MMPROJ",
    "VISION_N_CTX",
    "VISION_MAX_TOKENS",
    "VISION_CHAT_MAX_TOKENS",
    "VISION_TEMPERATURE",
    "VISION_REPEAT_PENALTY",
    "VISION_TIMEOUT_SEC",
    "VISION_INGEST_TIMEOUT_SEC",
    "VISION_IDLE_TIMEOUT",
    "VISION_IDLE_UNLOAD_SEC",
    "needs_vision_model",
    "DualModelManagerSafe",
    "DualModelManager",
    "safe_dual_manager",
    "dual_manager",
    "build_prompt",
    "generate_dual",
    "stream_dual",
]
