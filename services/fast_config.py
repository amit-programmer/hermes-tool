# FAST CONFIG V3 - CPU Only Optimized (n_ctx=2048 matches Granite train ctx, n_batch=512)

FAST_SETTINGS = {
    "single_model": "coding",  # Granite 3B coding model only, zero swap
    "cpu_only": True,  # Bypass HF Router 402 delay on coding queries
    "n_threads": 2,
    "n_batch": 128,  # Safe CPU memory footprint to prevent Exit 139 (was 512)
    "n_ctx": 2048,  # Matches granite-3b-code n_ctx_train=2048 (was 4096)
    "max_tokens_chat": 256,
    "max_tokens_code": 512,
    "history_limit": 2,  # Compact 2-turn history (max 600 chars)
    "doc_max_chars": 1200,  # Compact doc context (was 3000)
    "temperature": 0.1,
}


def should_swap(current: str | None, want: str) -> bool:
    """Router fix: Agar coding loaded hai toh swap mat karo."""
    if current == "coding":
        return False
    if current == want:
        return False
    return True
