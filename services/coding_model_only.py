# CODING MODEL ONLY - granite-code:3b - Sirf Coding
import os
import threading
import logging

logger = logging.getLogger("somi.coding_only")

MODEL_REPO = os.getenv("CODING_MODEL_REPO", "SanctumAI/granite-3b-code-instruct-GGUF")
MODEL_FILE = os.getenv("CODING_MODEL_FILE", "granite-3b-code-instruct.Q4_K_M.gguf")
MODEL_DIR = "/data/models" if os.path.exists("/data") else os.path.abspath("./models")
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)

_coding_llm = None
_load_lock = threading.Lock()


def is_coding(prompt: str) -> bool:
    """Returns True when prompt is coding/heavy/technical rather than casual chat."""
    from router import identify_message
    return identify_message(prompt or "") in ("coding", "heavy")


def get_coding_model():
    """Lazily downloads (once) and loads Granite-3B-Code-Instruct GGUF into RAM."""
    global _coding_llm
    if _coding_llm is not None:
        return _coding_llm

    with _load_lock:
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
        threads = int(os.getenv("CPU_THREADS", str(min(8, os.cpu_count() or 4))))
        _coding_llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=4096,
            n_threads=threads,
            n_batch=128,
            verbose=False,
        )
        logger.info(f"Coding model loaded: granite-3b-code-instruct threads={threads}")
        return _coding_llm


def generate_code(llm, user_prompt: str, max_tokens: int = 128) -> str:
    """Generates concise code (max 128 tokens, temp=0.2) using Granite-3B-Code."""
    prompt = f"You are coding assistant. Only code, no extra explanation.\nUser: {user_prompt}\nCode:"
    out = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,
        stop=["<|endoftext|>", "<|im_end|>", "\nUser:", "\n\nUser:"],
    )
    return out["choices"][0]["text"].strip()
