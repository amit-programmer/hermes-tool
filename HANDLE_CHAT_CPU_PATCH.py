# HANDLE_CHAT_CPU_PATCH.py - Reference patch (already integrated into app.py)
# Coding queries bypass HF Router (avoids 402 delay) and go straight to Granite CPU V3 (n_ctx=2048, n_batch=512).
import asyncio
from services.coding_model_cpu_only_v3 import (
    is_coding,
    get_coding_model_cpu,
    generate_code,
)
import cache_manager


async def handle_coding_direct_cpu(prompt: str, history_text: str = "", doc_text: str = "", max_tokens: int = 128) -> str:
    if not is_coding(prompt):
        return "Main abhi Coding-Only Fast Mode (Granite 3B) pe hu! Mujhe koi bhi code, API, bug fix, ya technical prompt do."
    cached = cache_manager.get(prompt)
    if cached:
        return cached
    llm = await get_coding_model_cpu()
    text = await asyncio.to_thread(generate_code, llm, prompt, max_tokens, history_text, doc_text)
    if text:
        cache_manager.set(prompt, text)
    return text
