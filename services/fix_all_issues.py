"""
File: services/fix_all_issues.py
16 Log & Quality Fixes - Helper Reference & Runtime Guards
"""
import hashlib
import os
import re

# Issue 5: Allow disabling cache via env (default False during 1-day poisoning check)
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "false").strip().lower() in ("1", "true", "yes")

# Issue 8: Bounded history window by route (Coding/Browser=2, Nontech=4, never 12)
HISTORY_LIMIT_CODING = 2
HISTORY_LIMIT_BROWSER = 2
HISTORY_LIMIT_NONTECH = 4


def is_cache_enabled() -> bool:
    """Dynamically check CACHE_ENABLED env override (Issue #5)."""
    return os.getenv("CACHE_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def build_strict_cache_key(
    route: str, full_prompt: str, web_hash: str = "", doc_hash: str = ""
) -> str:
    """Issue 5 + Doc Fix: Hash route + entire normalized prompt + web_hash + doc_hash."""
    norm = re.sub(r"\s+", " ", (full_prompt or "").strip().lower())
    raw = f"{route} || {norm} || web_hash={web_hash} || doc_hash={doc_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def clean_special_leaks(output: str) -> str:
    """Issue 9: Strip any leaked <|user|>, <|im_start|>, <|im_end|>, <|endoftext|> tokens."""
    if not output:
        return output
    for tok in ("<|user|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|endinput|>"):
        output = output.split(tok)[0]
    return output.strip()


def should_continue_nontech(output: str) -> bool:
    """Issue 10: Continue ONLY if text stopped mid-sentence without ., ?, ! (stops duplicate sources)."""
    txt = (output or "").strip()
    if not txt:
        return True
    if txt.endswith((" or", " both", " and", " or}", "In summary, both")):
        return True
    return txt[-1] not in (".", "?", "!")


def dedup_sources(sources: list) -> list:
    """Issue 10: Deduplicate web citation sources preserving order."""
    return list(dict.fromkeys(sources or []))


def format_history_for_route(rows: list, route: str, is_browser: bool = False) -> list:
    """Issue 8: Enforce strict 2-turn (coding/browser) or 4-turn (nontech) history limit."""
    limit = HISTORY_LIMIT_CODING if (route == "coding" or is_browser) else HISTORY_LIMIT_NONTECH
    out = []
    for r in (rows or [])[-limit:]:
        if isinstance(r, dict) and "prompt" in r and "response" in r:
            if r["prompt"]:
                out.append({"role": "user", "content": r["prompt"]})
            if r["response"]:
                out.append({"role": "assistant", "content": r["response"]})
        elif isinstance(r, dict) and "role" in r:
            out.append(r)
    return out[-(limit * 2) :]
