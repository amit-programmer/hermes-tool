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
from typing import AsyncGenerator, Generator, Optional

from services.code_validator import (
    check_syntax,
    is_code_truncated,
    stitch_continuation,
)
from services.fix_cutoff_speed_quality import (
    CPU_THREADS,
    MAX_TOKENS_CODING,
    STOP_TOKENS,
    build_autofix_prompt,
    build_continue_prompt,
    build_prompt_v5,
    get_generation_params,
)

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


def build_prompt(
    prompt: str,
    want: str = "coding",
    history_text: str = "",
    doc_text: str = "",
) -> str:
    """Build structured <|system|>/<|user|>/<|assistant|> prompt sized for n_ctx=2048."""
    return build_prompt_v5(
        prompt, want=want, history_text=history_text, doc_text=doc_text
    )


def _run_raw_completion(
    llm,
    full_prompt: str,
    want: str = "coding",
    max_tokens: int = MAX_TOKENS_CODING,
) -> str:
    """Execute one synchronous completion call with tuned V5 sampling parameters."""
    params = get_generation_params(want, max_tokens)
    out = llm(
        full_prompt,
        max_tokens=params["max_tokens"],
        temperature=params["temperature"],
        top_p=params["top_p"],
        repeat_penalty=params["repeat_penalty"],
        stop=STOP_TOKENS,
    )
    return out["choices"][0]["text"].strip()


def _stream_raw_completion(
    llm,
    full_prompt: str,
    want: str = "coding",
    max_tokens: int = MAX_TOKENS_CODING,
) -> Generator[str, None, None]:
    """Yield streamed tokens for one prompt with tuned V5 sampling parameters."""
    params = get_generation_params(want, max_tokens)
    stream = llm(
        full_prompt,
        max_tokens=params["max_tokens"],
        temperature=params["temperature"],
        top_p=params["top_p"],
        repeat_penalty=params["repeat_penalty"],
        stop=STOP_TOKENS,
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
        return self._active_ops > 0 or (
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
        """Close C++ handles before dropping references to prevent use-after-free."""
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
        if self.current is not None and self.current_type == want_norm:
            return self.current

        self._unload_current_sync()

        path = self._get_path(want_norm)
        from llama_cpp import Llama

        threads = int(os.getenv("CPU_THREADS", str(CPU_THREADS)))
        self.current = Llama(
            model_path=path,
            n_ctx=2048,
            n_threads=threads,
            n_batch=128,
            verbose=False,
        )
        self.current_type = want_norm
        logger.info(
            f"DualModel loaded safely: {want_norm} n_ctx=2048 n_batch=128 threads={threads}"
        )
        return self.current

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
    ) -> str:
        """Load if needed and run generation strictly serialized under _gen_lock."""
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
        max_tokens: int = MAX_TOKENS_CODING,
        history_text: str = "",
        doc_text: str = "",
    ) -> AsyncGenerator[str, None]:
        """Stream tokens immediately, then auto-continue once if coding output cuts off."""
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want)
                full_prompt = build_prompt(
                    prompt, want=want, history_text=history_text, doc_text=doc_text
                )
                acc = []
                async for tok in self._stream_prompt_tokens(
                    llm, full_prompt, want, max_tokens
                ):
                    acc.append(tok)
                    yield tok

                if want == "coding" and acc:
                    partial = "".join(acc)
                    if is_code_truncated(partial, prompt=prompt):
                        logger.info(
                            "[StreamAutoContinue] Coding output truncated; streaming continuation..."
                        )
                        cont_prompt = build_continue_prompt(partial)
                        yield "\n"
                        async for cont_tok in self._stream_prompt_tokens(
                            llm, cont_prompt, "coding", 256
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
        max_tokens: int = MAX_TOKENS_CODING,
        history_text: str = "",
        doc_text: str = "",
        raw_prompt_override: Optional[str] = None,
        lang_hint: Optional[str] = None,
    ) -> str:
        """
        Full verified coding pipeline under _gen_lock:
        generate -> auto-continue if truncated -> syntax check (py_compile / node --check / javac / gofmt / php -l / brackets) -> 1 auto-fix pass.
        """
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
                        max_tokens,
                    )
                else:
                    out = await asyncio.to_thread(
                        generate_dual,
                        llm,
                        prompt,
                        "coding",
                        max_tokens,
                        history_text,
                        doc_text,
                    )

                if is_code_truncated(out, prompt=prompt, lang_hint=lang_hint):
                    logger.info(
                        "[AutoContinue] Coding output truncated; running continuation pass..."
                    )
                    cont = await asyncio.to_thread(
                        _run_raw_completion,
                        llm,
                        build_continue_prompt(out),
                        "coding",
                        256,
                    )
                    out = stitch_continuation(out, cont)

                ok, err, lang = await asyncio.to_thread(
                    check_syntax, out, prompt, lang_hint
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
                        max_tokens,
                    )
                    if fixed:
                        fix_ok, _, _ = await asyncio.to_thread(
                            check_syntax, fixed, prompt, lang_hint
                        )
                        if fix_ok or len(fixed) >= len(out) // 2:
                            out = fixed

                return out
            finally:
                self._active_ops = max(0, self._active_ops - 1)

    async def warm(self, want: str = "coding") -> bool:
        """Run a 1-token warmup if idle; skip safely if an operation is already running."""
        if self.is_busy:
            logger.info("[WarmupSafe] Skipping warm tick: model is currently busy.")
            return False
        async with self.gen_lock:
            self._active_ops += 1
            try:
                llm = await asyncio.to_thread(self._load_sync, want)
                await asyncio.to_thread(
                    llm,
                    "Hi",
                    max_tokens=1,
                    temperature=0.0,
                )
                return True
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
