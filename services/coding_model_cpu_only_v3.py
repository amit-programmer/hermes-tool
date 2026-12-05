# CPU-Only V3 Coding Engine - SanctumAI/granite-3b-code-instruct-GGUF
# n_ctx=2048 (matches n_ctx_train=2048), n_batch=512, n_threads=min(8, cpu_count)
import os
import asyncio
import threading
import logging

logger = logging.getLogger("somi.coding_v3")

MODEL_REPO = os.getenv("CODING_MODEL_REPO", "SanctumAI/granite-3b-code-instruct-GGUF")
MODEL_FILE = os.getenv("CODING_MODEL_FILE", "granite-3b-code-instruct.Q4_K_M.gguf")
MODEL_DIR = "/data/models" if os.path.exists("/data") else os.path.abspath("./models")
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)

_coding_llm = None
_sync_lock = threading.Lock()
_async_lock = None


def _get_async_lock() -> asyncio.Lock:
    global _async_lock
    if _async_lock is None:
        _async_lock = asyncio.Lock()
    return _async_lock


def is_coding(prompt: str) -> bool:
    """Returns True when prompt is coding/heavy/technical rather than casual chat."""
    from router import identify_message
    return identify_message(prompt or "") in ("coding", "heavy")


def build_cpu_prompt(user_prompt: str, history_text: str = "", doc_text: str = "") -> str:
    """Compact CPU prompt: short system line + max 600 char history + max 1200 char doc."""
    hist = (history_text or "").strip()[-600:]
    doc = (doc_text or "").strip()[:1200]
    parts = ["Code only."]
    if doc:
        parts.append(f"Doc:{doc}")
    if hist:
        parts.append(f"Hist:{hist}")
    parts.append(f"User:{(user_prompt or '').strip()}\nCode:")
    return "\n".join(parts)


def get_coding_model():
    """Synchronously loads (and downloads once if missing) Granite-3B-Code with n_ctx=2048, n_batch=512."""
    global _coding_llm
    if _coding_llm is not None:
        return _coding_llm

    with _sync_lock:
        if _coding_llm is not None:
            return _coding_llm

        os.makedirs(MODEL_DIR, exist_ok=True)
        if not os.path.exists(MODEL_PATH):
            from huggingface_hub import hf_hub_download
            token = (os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN") or "").strip() or None
            logger.info(f"Downloading coding model {MODEL_FILE} from {MODEL_REPO}...")
            hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                local_dir=MODEL_DIR,
                token=token,
            )
        else:
            logger.info(f"Cache se - Download SKIP: {MODEL_FILE}")

        from llama_cpp import Llama
        threads = int(os.getenv("CPU_THREADS", str(min(4, os.cpu_count() or 4))))
        _coding_llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=2048,
            n_threads=threads,
            n_batch=128,
            verbose=False,
        )
        logger.info(f"Coding model V3 loaded: {MODEL_FILE} n_ctx=2048 n_batch=128 threads={threads}")
        return _coding_llm


async def get_coding_model_cpu():
    """Async singleton getter for Granite-3B-Code CPU engine."""
    if _coding_llm is not None:
        return _coding_llm
    async with _get_async_lock():
        if _coding_llm is not None:
            return _coding_llm
        return await asyncio.to_thread(get_coding_model)


def generate_code(llm, user_prompt: str, max_tokens: int = 128, history_text: str = "", doc_text: str = "") -> str:
    """Generates concise code (max 128 tokens, temp=0.2) using compact CPU prompt."""
    cpu_prompt = build_cpu_prompt(user_prompt, history_text=history_text, doc_text=doc_text)
    out = llm(
        cpu_prompt,
        max_tokens=max_tokens,
        temperature=0.2,
        stop=["<|endoftext|>", "<|im_end|>", "\nUser:", "\n\nUser:"],
    )
    return out["choices"][0]["text"].strip()


def stream_code_cpu(llm, user_prompt: str, max_tokens: int = 128, history_text: str = "", doc_text: str = ""):
    """Token-by-token streaming generator for fast first-token latency (2-3s)."""
    cpu_prompt = build_cpu_prompt(user_prompt, history_text=history_text, doc_text=doc_text)
    for chunk in llm(
        cpu_prompt,
        max_tokens=max_tokens,
        temperature=0.2,
        stop=["<|endoftext|>", "<|im_end|>", "\nUser:", "\n\nUser:"],
        stream=True,
    ):
        delta = chunk["choices"][0]["text"]
        if delta:
            yield delta
