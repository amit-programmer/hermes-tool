# FAST CONFIG - Isko model_manager / app.py me use karo, koi problem nahi hogi
# Ek model, chhota context, chhota output = fast

FAST_SETTINGS = {
    "single_model": "coding",  # coding hi sab karega, normal pe swap nahi
    "n_threads": 8,
    "n_batch": 128,
    "n_ctx": 4096,
    "max_tokens_chat": 256,  # Fast Mode V2: 256 tokens = 2x fast
    "max_tokens_code": 128,  # Granite Coding-Only: 128 tokens max for fast CPU codegen
    "history_limit": 4,  # pehle 12 tha, ab 4 = prompt chhota
    "doc_max_chars": 3000,  # pehle 20000+ tha, ab 3000 = prompt chhota
    "temperature": 0.2,  # code ke liye low temp = kam tokens, fast
}


def should_swap(current: str | None, want: str) -> bool:
    """Router fix: Agar coding loaded hai toh normal/logic ke liye bhi coding hi use karo."""
    if current == "coding":
        return False  # Coder sab kar lega, swap mat karo
    if current == want:
        return False
    return True
