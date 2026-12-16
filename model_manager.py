# model_manager.py
"""
Single-Model Dynamic Memory Manager (CPU / GGUF).
Ensures only ONE LLM resides in RAM at any given time.
Features:
- Instant skip if model is already downloaded in /data/models/
- Hysteresis: If Qwen Coder 3B is loaded, reuses it for normal chat without swapping
- Async Lock to prevent race conditions during model initialization
"""
import os
import gc
import asyncio
import logging
from huggingface_hub import hf_hub_download

try:
    from services.fast_config import FAST_SETTINGS, should_swap
except Exception:
    FAST_SETTINGS = {"single_model": "coding", "n_threads": 8, "n_batch": 128, "n_ctx": 4096}
    def should_swap(current, want):
        if current == "coding":
            return False
        return current != want

logger = logging.getLogger("model_manager")

# Models Directory: /data/models for persistent Space storage, else local fallback
if os.path.exists("/data"):
    BASE_MODEL_DIR = "/data/models"
else:
    BASE_MODEL_DIR = os.path.abspath("./models")

try:
    os.makedirs(BASE_MODEL_DIR, exist_ok=True)
except Exception:
    pass

try:
    from llama_cpp import Llama
    HAS_LLAMA_CPP = True
except Exception:
    Llama = None
    HAS_LLAMA_CPP = False


class ModelManager:
    def __init__(self):
        self.current_model = None
        self.current_type = None
        self._lock = None

    @property
    def lock(self):
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @property
    def current_model_type(self):
        return self.current_type

    def _get_path(self, model_type: str) -> str:
        files = {
            "normal": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            "coding": (
                os.getenv("CODING_MODEL_REPO", "SanctumAI/granite-3b-code-instruct-GGUF"),
                os.getenv("CODING_MODEL_FILE", "granite-3b-code-instruct.Q4_K_M.gguf"),
            ),
            "logic": ("bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"),
            "vision": (
                os.getenv("QWEN2VL_REPO", "bartowski/Qwen2-VL-2B-Instruct-GGUF"),
                os.getenv("QWEN2VL_FILE", "Qwen2-VL-2B-Instruct-Q4_K_M.gguf"),
            ),
            "audio": ("openai/whisper-tiny", "whisper-tiny.bin"),
        }
        mtype = model_type.lower() if model_type.lower() in files else "normal"
        repo, fname = files[mtype]
        target_path = os.path.join(BASE_MODEL_DIR, fname)

        # Download SKIP: If file already exists locally or in /data/models, use it directly!
        if os.path.exists(target_path):
            return target_path

        # Case-insensitive local check
        if os.path.exists(BASE_MODEL_DIR):
            for existing in os.listdir(BASE_MODEL_DIR):
                if existing.lower() == fname.lower():
                    return os.path.join(BASE_MODEL_DIR, existing)

        logger.info(f"Downloading {fname} from {repo} (one-time setup into {BASE_MODEL_DIR})...")
        token = (os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN") or "").strip()
        token_arg = token if token else None
        downloaded = hf_hub_download(
            repo_id=repo,
            filename=fname,
            local_dir=BASE_MODEL_DIR,
            token=token_arg
        )
        return downloaded

    def get_model_path(self, model_type: str) -> str:
        return self._get_path(model_type)

    def _resolve_want_type(self, want_type: str) -> str:
        want = (want_type or "normal").lower()
        if want in ("logical", "reasoning"):
            want = "logic"
        # Fast Mode: use single_model ('coding') for normal/logic so no swap happens
        if FAST_SETTINGS.get("single_model") == "coding" and want in ("normal", "logic"):
            return "coding"
        return want

    def _load_sync(self, want_type: str):
        """Loads target GGUF model synchronously using fast_config parameters."""
        want = self._resolve_want_type(want_type)
        if self.current_model is not None and not should_swap(self.current_type, want):
            return self.current_model
        if not HAS_LLAMA_CPP:
            raise RuntimeError("llama-cpp-python is not installed. Please check requirements.")

        if self.current_model is not None:
            logger.info(f"Unloading '{self.current_type}' from RAM to load '{want}'...")
            close_fn = getattr(self.current_model, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as close_err:
                    logger.warning(f"Error closing '{self.current_type}': {close_err}")
            del self.current_model
            self.current_model = None
            self.current_type = None
            gc.collect()

        path = self._get_path(want)
        threads = int(os.getenv("CPU_THREADS", "2")) if want == "vision" else int(
            os.getenv("CPU_THREADS", str(min(FAST_SETTINGS["n_threads"], os.cpu_count() or 4)))
        )
        n_batch = int(FAST_SETTINGS.get("n_batch", 128))
        n_ctx = 4096 if want == "vision" else int(FAST_SETTINGS.get("n_ctx", 4096))
        logger.info(f"Loading GGUF '{want}' with {threads} threads, n_batch={n_batch}, n_ctx={n_ctx} from {path}...")
        self.current_model = Llama(
            model_path=path,
            n_ctx=n_ctx,
            n_threads=threads,
            n_batch=n_batch,
            n_gpu_layers=0,
            verbose=False
        )
        self.current_type = want
        logger.info(f"Model '{want}' successfully active in RAM.")
        return self.current_model

    async def get_model(self, want_type: str):
        want = self._resolve_want_type(want_type)

        # 1. Fast check without acquiring lock
        if self.current_model is not None and not should_swap(self.current_type, want):
            return self.current_model

        # 2. Acquire lock so 2 concurrent requests don't load models at the same time
        async with self.lock:
            return self._load_sync(want)

    def load_model(self, model_type: str):
        """Synchronous wrapper for legacy code."""
        want = self._resolve_want_type(model_type)
        if self.current_model is not None and not should_swap(self.current_type, want):
            return self.current_model
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                return self._load_sync(want)
        except Exception:
            pass
        return asyncio.run(self.get_model(want))

    def generate(self, prompt: str, model_type: str = "normal", max_tokens: int = 300, **kwargs) -> str:
        """Helper to generate text directly without nested ChatML injection."""
        m = self.load_model(model_type)
        if "<|im_start|>" in prompt:
            # Already formatted ChatML: invoke completion directly with stops
            out = m(
                prompt,
                max_tokens=max_tokens,
                temperature=kwargs.get("temperature", 0.7),
                stop=["<|im_end|>", "<|endoftext|>"]
            )
            return out["choices"][0]["text"].strip()
        else:
            out = m.create_chat_completion(
                messages=[
                    {"role": "system", "content": "You are Somi, an elite AI Co-Founder."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=kwargs.get("temperature", 0.7)
            )
            return out["choices"][0]["message"]["content"].strip()


model_manager = ModelManager()
manager = model_manager
get_model = model_manager.get_model
