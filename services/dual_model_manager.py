"""
Backward-compatible re-export of DualModelManagerSafe (Exit Code 139 fix).
"""

from services.dual_model_manager_safe import (  # noqa: F401
    MODEL_DIR,
    MODELS,
    DualModelManager,
    DualModelManagerSafe,
    build_prompt,
    dual_manager,
    generate_dual,
    safe_dual_manager,
    stream_dual,
)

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
