# FAST CONFIG V3 - CPU Only Optimized (n_ctx=2048 matches Granite train ctx, n_batch=512)

FAST_SETTINGS = {
    "single_model": "coding",  # Granite 3B coding model only, zero swap
    "cpu_only": True,  # Bypass HF Router 402 delay on coding queries
    "n_threads": 2,
    "n_threads_batch": 4,
    "n_batch": 256,  # Balanced prompt throughput without 512 RAM spike
    "n_ctx": 2048,  # Default 2048; dynamically upgrades to 4096 only for large PDFs
    "use_mmap": True,
    "use_mlock": False,
    "max_tokens_chat": 300,
    "max_tokens_code": 800,
    "history_limit": 2,  # Compact 2-turn history (max 600 chars)
    "doc_max_chars": 8000,  # Small PDFs passed in full without top-k slicing
    "temperature": 0.1,
}


def should_swap(current: str | None, want: str) -> bool:
    """Router fix: Agar coding loaded hai toh swap mat karo."""
    if current == "coding":
        return False
    if current == want:
        return False
    return True
