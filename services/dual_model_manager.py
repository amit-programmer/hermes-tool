# DUAL MODEL MANAGER - Coding (Granite 3B) + Non-tech (Qwen2.5-1.5B) - CPU Only, Swap
import os
import gc
import asyncio
import logging

logger = logging.getLogger("somi.dual")

MODELS = {
    "coding": (
        os.getenv("CODING_MODEL_REPO", "SanctumAI/granite-3b-code-instruct-GGUF"),
        os.getenv("CODING_MODEL_FILE", "granite-3b-code-instruct.Q4_K_M.gguf"),
    ),
    "nontech": (
        os.getenv("NONTECH_MODEL_REPO", "Qwen/Qwen2.5-1.5B-Instruct-GGUF"),
        os.getenv("NONTECH_MODEL_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ),
}

MODEL_DIR = "/data/models" if os.path.exists("/data") else os.path.abspath("./models")


class DualModelManager:
    def __init__(self):
        self.current = None
        self.current_type = None
        self._lock = None

    @property
    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _get_path(self, want_type: str) -> str:
        repo, fname = MODELS[want_type]
        os.makedirs(MODEL_DIR, exist_ok=True)
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            logger.info(f"Cache se SKIP: {fname}")
            return path
        from huggingface_hub import hf_hub_download
        token = (os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN") or "").strip() or None
        logger.info(f"Downloading {fname} from {repo}...")
        hf_hub_download(repo_id=repo, filename=fname, local_dir=MODEL_DIR, token=token)
        return path

    def _load_sync(self, want: str):
        if self.current is not None and self.current_type == want:
            return self.current

        if self.current is not None:
            logger.info(f"Swap: Unload {self.current_type} -> Load {want} (2-3 sec)")
            del self.current
            self.current = None
            self.current_type = None
            gc.collect()

        path = self._get_path(want)
        from llama_cpp import Llama
        threads = int(os.getenv("CPU_THREADS", str(min(8, os.cpu_count() or 4))))
        # Dono pe same V3 tuning: n_ctx=2048, n_batch=512
        self.current = Llama(
            model_path=path,
            n_ctx=2048,
            n_threads=threads,
            n_batch=512,
            verbose=False,
        )
        self.current_type = want
        logger.info(f"DualModel loaded: {want} n_ctx=2048 n_batch=512 threads={threads}")
        return self.current

    async def get_model(self, want: str):
        want_norm = "coding" if want in ("coding", "heavy") else "nontech"
        if self.current is not None and self.current_type == want_norm:
            return self.current
        async with self.lock:
            return await asyncio.to_thread(self._load_sync, want_norm)

    def warm_sync(self, want: str = "coding"):
        """Loads model synchronously and runs 1-token KV/CPU cache warmup."""
        want_norm = "coding" if want in ("coding", "heavy") else "nontech"
        llm = self._load_sync(want_norm)
        warm_prompt = build_prompt("hi", want_norm)
        llm(warm_prompt, max_tokens=1, temperature=0.2)
        return llm

    async def warm(self, want: str = "coding"):
        """Async 1-token warmup inside lock so first request is already warm."""
        want_norm = "coding" if want in ("coding", "heavy") else "nontech"
        async with self.lock:
            return await asyncio.to_thread(self.warm_sync, want_norm)


dual_manager = DualModelManager()


def build_prompt(prompt: str, want: str, history_text: str = "", doc_text: str = "") -> str:
    hist = (history_text or "").strip()[-600:]
    doc = (doc_text or "").strip()[:1200]
    parts = []
    if want == "coding":
        parts.append("Code only.")
        if doc:
            parts.append(f"Doc:{doc}")
        if hist:
            parts.append(f"Hist:{hist}")
        parts.append(f"User:{(prompt or '').strip()}\nCode:")
    else:
        parts.append("You are helpful assistant. Answer in Hinglish, short and clear.")
        if doc:
            parts.append(f"Doc:{doc}")
        if hist:
            parts.append(f"Hist:{hist}")
        parts.append(f"User:{(prompt or '').strip()}\nAnswer:")
    return "\n".join(parts)


def generate_dual(llm, prompt: str, want: str, max_tokens: int = 128, history_text: str = "", doc_text: str = "") -> str:
    cpu_prompt = build_prompt(prompt, want, history_text=history_text, doc_text=doc_text)
    temp = 0.2 if want == "coding" else 0.4
    out = llm(
        cpu_prompt,
        max_tokens=max_tokens,
        temperature=temp,
        stop=["<|endoftext|>", "<|im_end|>", "\nUser:", "\n\nUser:"],
    )
    return out["choices"][0]["text"].strip()


def stream_dual(llm, prompt: str, want: str, max_tokens: int = 128, history_text: str = "", doc_text: str = ""):
    cpu_prompt = build_prompt(prompt, want, history_text=history_text, doc_text=doc_text)
    temp = 0.2 if want == "coding" else 0.4
    for chunk in llm(
        cpu_prompt,
        max_tokens=max_tokens,
        temperature=temp,
        stop=["<|endoftext|>", "<|im_end|>", "\nUser:", "\n\nUser:"],
        stream=True,
    ):
        delta = chunk["choices"][0]["text"]
        if delta:
            yield delta
