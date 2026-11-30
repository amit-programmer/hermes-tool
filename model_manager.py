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
            "coding": ("Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", "qwen2.5-coder-3b-instruct-q4_k_m.gguf"),
            "logic": ("bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF", "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"),
            "vision": ("vikhyatk/moondream2", "moondream2-q4_k_m.gguf"),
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

    async def get_model(self, want_type: str):
        want_type = want_type.lower()
        if want_type in ("logical", "reasoning"):
            want_type = "logic"

        # 1. HYSTERESIS: Coder 3B loaded hai toh Normal/Logic ke liye swap mat karo
        if self.current_model is not None:
            if self.current_type == "coding" and want_type in ["normal", "logic"]:
                return self.current_model
            if self.current_type == want_type:
                return self.current_model

        # 2. Acquire lock so 2 concurrent requests don't load models at the same time
        async with self.lock:
            # Re-check under lock
            if self.current_model is not None:
                if self.current_type == "coding" and want_type in ["normal", "logic"]:
                    return self.current_model
                if self.current_type == want_type:
                    return self.current_model

            if not HAS_LLAMA_CPP:
                raise RuntimeError("llama-cpp-python is not installed. Please check requirements.")

            # Unload previous model from RAM
            if self.current_model is not None:
                logger.info(f"Unloading '{self.current_type}' from RAM to load '{want_type}'...")
                del self.current_model
                self.current_model = None
                self.current_type = None
                gc.collect()

            path = self._get_path(want_type)
            threads = int(os.getenv("CPU_THREADS", str(min(8, os.cpu_count() or 4))))
            logger.info(f"Loading GGUF '{want_type}' with {threads} threads, n_batch=128 from {path}...")
            self.current_model = Llama(
                model_path=path,
                n_ctx=4096,
                n_threads=threads,
                n_batch=128,
                verbose=False
            )
            self.current_type = want_type
            logger.info(f"Model '{want_type}' successfully active in RAM.")
            return self.current_model

    def load_model(self, model_type: str):
        """Synchronous wrapper for legacy code."""
        # Check if running in async event loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Already in running loop, use synchronous path
                if self.current_model is not None:
                    if self.current_type == "coding" and model_type in ["normal", "logic"]:
                        return self.current_model
                    if self.current_type == model_type:
                        return self.current_model
                if self.current_model is not None:
                    del self.current_model
                    self.current_model = None
                    self.current_type = None
                    gc.collect()
                path = self._get_path(model_type)
                threads = int(os.getenv("CPU_THREADS", str(min(8, os.cpu_count() or 4))))
                self.current_model = Llama(model_path=path, n_ctx=4096, n_threads=threads, n_batch=128, verbose=False)
                self.current_type = model_type
                return self.current_model
        except Exception:
            pass
        return asyncio.run(self.get_model(model_type))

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
