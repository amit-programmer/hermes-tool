"""
Code Validation & Auto-Continue Utilities (Final Coding Pipeline).
Provides:
1. Fenced code extraction & language inference (Python / JS / TS)
2. String/comment-aware bracket balance checking ({}, (), [])
3. Mid-code truncation detection for auto-continue
4. Real syntax validation via py_compile (Python) and node --check (JS when node exists)
5. Clean continuation stitching
"""

import os
import py_compile
import re
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_OPEN_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*)$", re.DOTALL)


def extract_code_block(text: str) -> Tuple[str, Optional[str], bool]:
    """
    Extract code body and optional fence language.
    Returns (code, fence_lang, has_unclosed_fence).
    """
    raw = (text or "").strip()
    if not raw:
        return "", None, False

    m = _FENCE_RE.search(raw)
    if m:
        lang = m.group(1).strip().lower() or None
        return m.group(2).strip(), lang, False

    m_open = _OPEN_FENCE_RE.search(raw)
    if m_open:
        lang = m_open.group(1).strip().lower() or None
        return m_open.group(2).strip(), lang, True

    return raw, None, False


def detect_language(code: str, prompt: str = "", lang_hint: Optional[str] = None) -> str:
    """Detect whether code is python, javascript, or typescript."""
    hint = (lang_hint or "").strip().lower()
    if hint in ("py", "python"):
        return "python"
    if hint in ("js", "javascript", "node", "nodejs", "mjs", "cjs", "jsx"):
        return "javascript"
    if hint in ("ts", "typescript", "tsx"):
        return "typescript"

    combined = f"{prompt}\n{code}".lower()
    js_markers = (
        "express",
        "node ",
        "mongoose",
        "app.get(",
        "app.post(",
        "app.listen(",
        "const ",
        "let ",
        "export default",
        "module.exports",
        "console.log",
        "=>",
    )
    py_markers = (
        "def ",
        "fastapi",
        "flask",
        "import asyncio",
        "if __name__",
        "elif ",
        "print(",
        "python",
    )
    js_score = sum(1 for m in js_markers if m in combined)
    py_score = sum(1 for m in py_markers if m in combined)

    if py_score > js_score:
        return "python"
    if js_score > 0:
        return "javascript"
    return "unknown"


def check_brackets(code: str, lang: str = "unknown") -> Tuple[bool, Optional[str]]:
    """
    Check (), {}, [] balance outside strings and line/block comments.
    Returns (is_balanced, error_detail).
    """
    pairs = {"(": ")", "{": "}", "[": "]"}
    closing = {")": "(", "}": "{", "]": "["}
    stack = []

    i = 0
    n = len(code)
    in_quote = None
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_quote:
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue

        # Comment starts
        if lang != "python" and ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if lang != "python" and ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if lang == "python" and ch == "#":
            in_line_comment = True
            i += 1
            continue

        # String starts
        if ch in ("'", '"', "`"):
            in_quote = ch
            i += 1
            continue

        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                expected = pairs[stack[-1]] if stack else "none"
                return False, f"Mismatched bracket '{ch}' (expected {expected})"
            stack.pop()
        i += 1

    if stack:
        unclosed = "".join(stack)
        return False, f"Unclosed brackets: {unclosed}"
    return True, None


def is_code_truncated(text: str, prompt: str = "", lang_hint: Optional[str] = None) -> bool:
    """Detect if generated code stopped mid-way (unclosed fence, open brackets, dangling line)."""
    code, fence_lang, has_unclosed_fence = extract_code_block(text)
    if not code:
        return False
    if has_unclosed_fence:
        return True

    lang = detect_language(code, prompt=prompt, lang_hint=lang_hint or fence_lang)
    balanced, err = check_brackets(code, lang=lang)
    if not balanced and err and err.startswith("Unclosed brackets"):
        return True

    lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
    if not lines:
        return False
    last_line = lines[-1]

    dangling_suffixes = (",", "=", "(", "{", "[", ":", "\\", "=>", ".", "&&", "||")
    if any(last_line.endswith(suf) for suf in dangling_suffixes):
        return True

    if lang in ("javascript", "typescript"):
        if not any(last_line.endswith(ok) for ok in ("}", ";", ")", "`", "'", '"', "*/")):
            return True

    return False


def check_syntax(
    text: str, prompt: str = "", lang_hint: Optional[str] = None
) -> Tuple[bool, Optional[str], str]:
    """
    Validate code syntax with bracket check + py_compile (Python) or node --check (JS).
    Returns (is_valid, error_message, detected_language).
    """
    code, fence_lang, has_unclosed_fence = extract_code_block(text)
    lang = detect_language(code, prompt=prompt, lang_hint=lang_hint or fence_lang)

    if not code:
        return False, "Empty code output", lang

    if has_unclosed_fence:
        return False, "Code block was cut off before closing fence", lang

    balanced, bracket_err = check_brackets(code, lang=lang)
    if not balanced:
        return False, bracket_err, lang

    if lang == "python":
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", encoding="utf-8", delete=False
            ) as tmp:
                tmp.write(code)
                tmp_path = tmp.name
            py_compile.compile(tmp_path, doraise=True)
            return True, None, lang
        except py_compile.PyCompileError as err:
            return False, f"Python SyntaxError: {err.msg}", lang
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    if lang == "javascript":
        node_bin = shutil.which("node")
        if node_bin:
            is_esm = bool(re.search(r"^\s*(import|export)\s+", code, re.MULTILINE))
            suffix = ".mjs" if is_esm else ".js"
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=suffix, encoding="utf-8", delete=False
                ) as tmp:
                    tmp.write(code)
                    tmp_path = tmp.name
                proc = subprocess.run(
                    [node_bin, "--check", tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode != 0:
                    err_txt = (proc.stderr or proc.stdout or "JavaScript syntax error").strip()
                    return False, err_txt[:400], lang
                return True, None, lang
            except Exception:
                pass
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    return True, None, lang


def stitch_continuation(partial: str, addition: str) -> str:
    """Stitch continuation output onto truncated partial code without duplicating fences or overlap."""
    part = (partial or "").rstrip()
    add = (addition or "").lstrip()
    if not add:
        return part

    # Strip leading ```lang line if continuation started a new fence inside an unclosed block
    if add.startswith("```"):
        add = re.sub(r"^```[a-zA-Z0-9_+-]*\s*\n?", "", add, count=1)

    # Remove overlapping tail/head lines if model echoed the last line
    part_lines = part.splitlines()
    add_lines = add.splitlines()
    if part_lines and add_lines and part_lines[-1].strip() and part_lines[-1].strip() == add_lines[0].strip():
        add_lines = add_lines[1:]
        add = "\n".join(add_lines)

    joiner = "\n" if part and add and not add.startswith(("\n", "}", ")", "]", ";")) else ""
    return f"{part}{joiner}{add}".strip()
