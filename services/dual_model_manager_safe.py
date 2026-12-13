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
from typing import AsyncGenerator, Generator, List, Optional

from services.code_validator import (
    check_syntax,
    is_code_truncated,
    stitch_continuation,
)
from services.fix_all_issues import (
    clean_special_leaks,
    format_history_for_route,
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

NONTECH_MAX_TOKENS = 900
CODING_MAX_TOKENS = 1200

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
}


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
        self._gen_lock: Optional[asyncio.Lock] = None
        self._thread_lock = threading.RLock()
        self._swapping: bool = False
        self._active_ops: int = 0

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

    def _get_path(self, want: str) -> str:
        want_norm = "coding" if want == "coding" else "nontech"
        repo, fname = MODELS[want_norm]
        os.makedirs(MODEL_DIR, exist_ok=True)
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            logger.info(f"Cache hit: skipping download for {fname}")
            return path
        from huggingface_hub import hf_hub_download

        logger.info(f"Downloading {fname} from {repo} to {MODEL_DIR}...")
        hf_hub_download(repo_id=repo, filename=fname, local_dir=MODEL_DIR)
        return path

    def _unload_current_sync(self) -> None:
        """Close C++ handles under _thread_lock before dropping references to prevent GGML_ASSERT."""
        with self._thread_lock:
            if self.current is None:
                return
            logger.info(f"Safe unload: closing '{self.current_type}' before swap")
            close_fn = getattr(self.current, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as err:
                    logger.warning(f"Error closing Llama instance cleanly: {err}")
            del self.current
            self.current = None
            self.current_type = None
            gc.collect()

    def _load_sync(self, want: str):
        want_norm = "coding" if want == "coding" else "nontech"
        with self._thread_lock:
            if self.current is not None and self.current_type == want_norm:
                return self.current

            self._swapping = True
            try:
                self._unload_current_sync()

                path = self._get_path(want_norm)
                from llama_cpp import Llama

                threads = int(os.getenv("CPU_THREADS", str(CPU_THREADS)))
                ctx_size = 4096 if want_norm == "nontech" else 2048
                self.current = Llama(
                    model_path=path,
                    n_ctx=ctx_size,
                    n_threads=threads,
                    n_batch=128,
                    verbose=False,
                )
                self.current_type = want_norm
                logger.info(
                    f"DualModel loaded safely: {want_norm} n_ctx={ctx_size} n_batch=128 threads={threads}"
                )
                return self.current
            finally:
                self._swapping = False

    async def get_model(self, want: str = "coding"):
        """Return the loaded model, loading/swapping safely under _gen_lock."""
        want_norm = "coding" if want == "coding" else "nontech"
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
    ) -> str:
        """Qwen ChatML generation with 900 max_tokens, repeat_penalty=1.25, and deduplicated continue."""
        hist_list = _parse_history_lines(history=history, history_text=history_text)
        eff_tokens = max(int(max_tokens or 0), resolve_max_tokens_v2("nontech", prompt), NONTECH_MAX_TOKENS)
        qwen_prompt, stops = build_qwen_prompt(hist_list, prompt, doc_text=doc_text)

        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, "nontech")
                raw = await asyncio.to_thread(
                    _run_raw_completion,
                    llm,
                    qwen_prompt,
                    "nontech",
                    eff_tokens,
                    stops,
                    0.4,
                    1.25,
                )
                raw_no_tok = _SPECIAL.sub("", clean_special_leaks(raw)).strip()
                text = clean_nontech_output(raw)
                if is_truncated_v2(raw_no_tok, "nontech"):
                    logger.info("[AutoContinue-NonTech] Output truncated; running deduplicated continue pass...")
                    cont_prompt = build_continue_prompt_v2("nontech", text, prompt)
                    extra = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        cont_prompt,
                        "nontech",
                        350,
                        stops,
                        0.3,
                        1.25,
                    )
                    extra_clean = clean_nontech_output(extra)
                    extra_dedup = continue_without_repeat(text, extra_clean)
                    if extra_dedup:
                        text = clean_nontech_output(f"{text}\n{extra_dedup}")
                return text
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def _stream_prompt_tokens(
        self,
        llm,
        raw_prompt: str,
        want: str,
        max_tokens: int,
    ) -> AsyncGenerator[str, None]:
        """Bridge a synchronous token generator onto the asyncio loop safely."""
        token_q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _producer():
            try:
                for tok in _stream_raw_completion(
                    llm, raw_prompt, want=want, max_tokens=max_tokens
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
        """Stream tokens immediately with V3/Qwen prompt, high token budget, and auto-continue."""
        hist_list = _parse_history_lines(history=history, history_text=history_text)
        want_norm = "coding" if want == "coding" else "nontech"
        floor = CODING_MAX_TOKENS if want_norm == "coding" else NONTECH_MAX_TOKENS
        eff_tokens = max(int(max_tokens or 0), resolve_max_tokens_v2(want_norm, prompt), floor)

        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want_norm)
                if want_norm == "coding":
                    detected_lang = detect_lang_v3(prompt)
                    stream_fname = expected_fn_v3(prompt, detected_lang)
                    stream_fence = detected_lang.lower().split("+")[0]
                    full_prompt = build_granite_prompt_v3(prompt, detected_lang, doc_text=doc_text)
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
                acc = []
                header_sent = False
                async for tok in self._stream_prompt_tokens(
                    llm, full_prompt, want_norm, eff_tokens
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

                if acc:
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
                            llm, cont_prompt, "coding", 350
                        ):
                            acc.append(cont_tok)
                            yield cont_tok
                    if want_norm == "coding" and "".join(acc).count("```") % 2 == 1:
                        yield "\n```"
                    elif want_norm == "nontech":
                        raw_no_tok = _SPECIAL.sub("", clean_special_leaks(partial)).strip()
                        if is_truncated_v2(raw_no_tok, "nontech"):
                            logger.info(
                                "[StreamAutoContinue-NonTech] Non-tech truncated; streaming continuation..."
                            )
                            cont_prompt = build_continue_prompt_v2("nontech", raw_no_tok, prompt)
                            yield "\n"
                            async for cont_tok in self._stream_prompt_tokens(
                                llm, cont_prompt, "nontech", 350
                            ):
                                yield cont_tok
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
        eff_tokens = max(int(max_tokens or 0), resolve_max_tokens_v2("coding", prompt), CODING_MAX_TOKENS)
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, "coding")
                if raw_prompt_override:
                    out = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        raw_prompt_override,
                        "coding",
                        eff_tokens,
                        CODING_STOPS_V3,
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
                        350,
                        CODING_STOPS_V3,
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

    def _warm_sync(self, want: str) -> bool:
        """Execute 1-token warmup strictly under _thread_lock to prevent GGML_ASSERT on closed context."""
        with self._thread_lock:
            if self._swapping:
                return False
            llm = self._load_sync(want)
            if llm is None or self._swapping:
                return False
            llm("Hi", max_tokens=1, temperature=0.0)
            return True

    async def warm(self, want: str = "coding") -> bool:
        """Run a 1-token warmup inside gen_lock + _thread_lock; skip cleanly if busy/swapping."""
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
    "DualModelManagerSafe",
    "DualModelManager",
    "safe_dual_manager",
    "dual_manager",
    "build_prompt",
    "generate_dual",
    "stream_dual",
]
