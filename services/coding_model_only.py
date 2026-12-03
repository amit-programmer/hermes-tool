# CODING MODEL ONLY - Re-exports CPU-Only V3 Engine (n_ctx=2048, n_batch=512)
from services.coding_model_cpu_only_v3 import (
    MODEL_REPO,
    MODEL_FILE,
    MODEL_DIR,
    MODEL_PATH,
    is_coding,
    build_cpu_prompt,
    get_coding_model,
    get_coding_model_cpu,
    generate_code,
    stream_code_cpu,
)

__all__ = [
    "MODEL_REPO",
    "MODEL_FILE",
    "MODEL_DIR",
    "MODEL_PATH",
    "is_coding",
    "build_cpu_prompt",
    "get_coding_model",
    "get_coding_model_cpu",
    "generate_code",
    "stream_code_cpu",
]
