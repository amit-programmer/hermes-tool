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
    route: str,
    full_prompt: str,
    web_hash: str = "",
    doc_hash: str = "",
    category: str = "chat",
    model_name: str = "",
) -> str:
    """Issue 5 + P0 Cache Fix: Hash category (chat/doc/image) + route + model + full normalized prompt + web_hash + doc_hash."""
    norm = re.sub(r"\s+", " ", (full_prompt or "").strip().lower())
    raw = f"{category} || {route} || {model_name} || {norm} || web_hash={web_hash} || doc_hash={doc_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def clean_special_leaks(output: str) -> str:
    """Issue 9: Strip any leaked <|user|>, <|im_start|>, <|im_end|>, <|endoftext|> tokens."""
    if not output:
        return output
    for tok in ("<|user|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|endinput|>"):
        output = output.split(tok)[0]
    return output.strip()


def should_continue_nontech(output: str) -> bool:
    """P1 Smart AutoContinue: Continue ONLY if text stopped mid-sentence without ., ?, ! and no duplicate loop."""
    txt = (output or "").strip()
    if not txt:
        return False
    if txt.endswith((" or", " both", " and", " or}", "In summary, both")):
        return True
    # Stop continuing when numbered list already contains duplicate consecutive/repeated lines
    lines = [re.sub(r"\s+", " ", ln.strip().lower()) for ln in txt.splitlines() if len(ln.strip()) > 15]
    if len(lines) != len(set(lines)):
        return False
    return txt[-1] not in (".", "?", "!", "।")


def has_repeated_line(output: str, min_len: int = 18) -> bool:
    """Detect if the model repeated any substantive line twice (stops 1000-token loops early)."""
    seen = set()
    for raw in (output or "").splitlines():
        norm = re.sub(r"^\d+[\.\)]\s*", "", raw.strip().lower())
        norm = re.sub(r"\s+", " ", norm)
        if len(norm) < min_len:
            continue
        if norm in seen:
            return True
        seen.add(norm)
    return False


def dedup_repeated_lines(output: str, min_len: int = 18) -> str:
    """Keep first occurrence of each substantive line and trim trailing repeat loops."""
    seen = set()
    out = []
    for raw in (output or "").splitlines():
        norm = re.sub(r"^\d+[\.\)]\s*", "", raw.strip().lower())
        norm = re.sub(r"\s+", " ", norm)
        if len(norm) >= min_len:
            if norm in seen:
                continue
            seen.add(norm)
        out.append(raw)
    return "\n".join(out).strip()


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
