"""
Cutoff + Speed + Quality Fix (V5)
4 targeted fixes without touching surrounding routing or lock architecture:
1. MAX_TOKENS_CODING = 512, MAX_TOKENS_NONTECH = 256 (no 128 mid-code truncation)
2. CPU_THREADS = 2 (avoids 4-thread contention on 2-vCPU Hugging Face Space)
3. Structured <|system|> / <|user|> / <|assistant|> prompt templates
4. Tuned sampling params with top_p + repeat_penalty to stop loops & drift
"""

import os
from typing import Dict, Optional

MAX_TOKENS_CODING = 512
MAX_TOKENS_NONTECH = 256
CPU_THREADS = int(os.getenv("CPU_THREADS", "2"))

CODING_PARAMS: Dict[str, float | int] = {
    "temperature": 0.1,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "max_tokens": MAX_TOKENS_CODING,
}

NONTECH_PARAMS: Dict[str, float | int] = {
    "temperature": 0.3,
    "top_p": 0.9,
    "repeat_penalty": 1.15,
    "max_tokens": MAX_TOKENS_NONTECH,
}

STOP_TOKENS = ["</s>", "<|end|>", "<|im_end|>", "<|user|>", "<|assistant|>", "<|system|>"]


def resolve_max_tokens(want: str, requested_max: Optional[int] = None) -> int:
    """Enforce >=512 tokens for coding and >=256 for nontech so outputs never truncate."""
    if want == "coding":
        floor = MAX_TOKENS_CODING
        cap = 1024
    else:
        floor = MAX_TOKENS_NONTECH
        cap = 512
    val = max(floor, int(requested_max or 0))
    return min(val, cap)


def get_generation_params(want: str = "coding", requested_max: Optional[int] = None) -> Dict[str, float | int]:
    """Return tuned llama_cpp generation kwargs for coding or nontech."""
    base = dict(CODING_PARAMS if want == "coding" else NONTECH_PARAMS)
    base["max_tokens"] = resolve_max_tokens(want, requested_max)
    return base


def build_prompt_v5(
    prompt: str,
    want: str = "coding",
    history_text: str = "",
    doc_text: str = "",
) -> str:
    """Build structured <|system|>/<|user|>/<|assistant|> prompt sized for n_ctx=2048."""
    want_norm = "coding" if want == "coding" else "nontech"
    if want_norm == "coding":
        sys_msg = (
            "You are a code assistant. Output ONLY complete working code. "
            "No explanation. Close all brackets. Do not stop mid-function."
        )
    else:
        sys_msg = (
            "You are helpful assistant. Answer in Hinglish, short and clear. "
            "Do not repeat same line. Do not hallucinate place names."
        )

    sys_parts = [sys_msg]
    if doc_text:
        sys_parts.append(f"Context:\n{doc_text[:1200]}")
    if history_text:
        sys_parts.append(f"Recent History:\n{history_text[-600:]}")

    system_block = "\n\n".join(sys_parts)
    return (
        f"<|system|>\n{system_block}\n"
        f"<|user|>\n{prompt}\n"
        f"<|assistant|>\n"
    )
