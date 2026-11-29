# cache_manager.py
"""
High-Performance Dual-Tier Caching Module (RAM + Persistent DiskCache).
Key is strictly derived from normalized prompt (ZERO session_id, ZERO timestamp).
"""
import os
import hashlib

CACHE_DIR = "/data/cache" if os.path.exists("/data") else "./cache"
try:
    os.makedirs(CACHE_DIR, exist_ok=True)
except Exception:
    pass

_mem = {}  # RAM Fast Cache (<0.001s)
try:
    import diskcache
    _disk = diskcache.Cache(CACHE_DIR)
except Exception:
    _disk = {}

def make_key(msg: str) -> str:
    """Deterministic MD5 from message only - zero session_id or timestamp."""
    return hashlib.md5((msg or "").strip().lower().encode("utf-8")).hexdigest()

def get(msg: str):
    """Retrieves cached response from RAM or DiskCache."""
    k = make_key(msg)
    if k in _mem:
        return _mem[k]
    if hasattr(_disk, "get"):
        try:
            val = _disk.get(k)
            if val is not None:
                _mem[k] = val  # promote to RAM
                return val
        except Exception:
            pass
    return None

def has(msg: str) -> bool:
    """Checks whether a response is cached in RAM or DiskCache."""
    return get(msg) is not None

def set(msg: str, ans: str):
    """Persists response to both RAM and persistent DiskCache."""
    if not ans:
        return
    k = make_key(msg)
    _mem[k] = ans
    if hasattr(_disk, "set"):
        try:
            _disk.set(k, ans, expire=86400 * 7)  # 7 days TTL
        except Exception:
            pass

# Backward-compatible helpers
def get_from_cache(file_name_or_domain: str, question: str):
    return get(question)

def save_to_cache(file_name_or_domain: str, question: str, answer: str):
    set(question, answer)
