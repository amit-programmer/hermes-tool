"""
File: services/prompt_v3.py
Strict Language-Locked Coding Prompt + Coding Stops + Bad-Output Guard.
Defaults coding tasks to Python (never accidental JS bias when Python requested).
"""

import re

CODING_STOPS = [
    "<|end_of_text|>",
    "<|end|>",
    "<|endinput|>",
    "<|user|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "\nUser:",
    "\nHuman:",
    "\n```",
]


def detect_language(prompt: str, code_block: str = "") -> str:
    """Detect coding target language; Python is default (never accidental JS bias)."""
    p = (prompt or "").lower()
    cb = (code_block or "").lower()
    combined = f"{p}\n{cb}"

    if any(k in combined for k in ("python", "print(", ".py", "flask", "django", "fastapi", "def ")):
        return "Python"
    if any(k in combined for k in ("html", "<div", "<html", "landing page", "button banao", "css")):
        return "HTML+CSS+JS"
    if any(k in combined for k in ("javascript", "js ", "node", "express", "react", "mongoose", "console.log", "app.js")) or (
        "todo" in p and "html" in p
    ):
        return "JavaScript"
    if "java" in combined and "javascript" not in combined:
        return "Java"
    if "php" in combined or "laravel" in combined:
        return "PHP"
    if "go " in p or "golang" in combined or ".go" in combined:
        return "Go"
    return "Python"


def expected_filename(prompt: str, lang: str) -> str:
    """Return concrete filename for the detected language."""
    m = re.search(r"([\w\-]+\.(?:py|js|ts|jsx|html|java|php|go))", prompt or "", re.I)
    if m:
        return m.group(1)
    lang_low = (lang or "").lower()
    if "html" in lang_low:
        return "index.html"
    if "javascript" in lang_low:
        return "app.js"
    if "java" in lang_low:
        return "Main.java"
    if "php" in lang_low:
        return "index.php"
    if "go" in lang_low:
        return "main.go"
    return "app.py"


def build_granite_prompt_v3(user_prompt: str, lang: str, doc_text: str = "") -> str:
    """Build strict language-locked Granite coding prompt with optional grounded document context."""
    fence_lang = lang.lower().split("+")[0]
    fname = expected_filename(user_prompt, lang)
    doc_block = (doc_text or "").strip()[:4000] or "None"
    return f"""You are Somi, coding assistant made by Amit.
RULES - todna mana hai:
1. Sirf {lang} me code do. Dusri language ka ek line bhi mat likho.
2. Pehli line me exact likho: File: {fname}
3. Uske baad sirf ek code block do: ```{fence_lang}
4. Code ke baad max 2 line me Hinglish me samjhao.
5. Greeting, 'Main Somi hu', 'Batao kya banana hai' mat likho.
6. Agar user ne code diya hai to wahi language rakho, language mat badlo.

USER TASK:
{user_prompt}

DOCUMENT CONTEXT (agar hai to isi se jawab do, bahar se mat gado):
{doc_block}

File: {fname}
```{fence_lang}
"""


def is_bad_coding_output(text: str, lang: str = "Python") -> bool:
    """Return True if model leaked a greeting or failed to produce valid code."""
    raw = (text or "").strip()
    if not raw or len(raw) < 40:
        return True
    if ("Main Somi hu" in raw or "kya help chahiye" in raw.lower()) and "```" not in raw:
        return True
    if "```" not in raw and "File:" not in raw and not any(
        tok in raw for tok in ("def ", "import ", "const ", "function ", "<html", "<!doctype", "class ", "print(", "return ")
    ):
        return True
    if len(raw) < 80 and "def " not in raw and "import " not in raw and "<" not in raw and "function" not in raw:
        return True
    return False


def filename_comment_line(fname: str) -> str:
    """Return single-line File comment appropriate for fname extension."""
    low = (fname or "").lower()
    if low.endswith((".py", ".sh", ".yaml", ".yml")):
        return f"# File: {fname}"
    if low.endswith(".html"):
        return f"<!-- File: {fname} -->"
    if low.endswith(".sql"):
        return f"-- File: {fname}"
    return f"// File: {fname}"


def _fence_lang_for_file(fname: str, fallback_lang: str = "python") -> str:
    ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
    ext_map = {
        "py": "python",
        "js": "javascript",
        "jsx": "jsx",
        "ts": "typescript",
        "tsx": "tsx",
        "html": "html",
        "css": "css",
        "java": "java",
        "go": "go",
        "php": "php",
        "sql": "sql",
    }
    return ext_map.get(ext, (fallback_lang or "python").lower().split("+")[0])


def format_code_with_filename(text: str, user_prompt: str = "", lang: str = "") -> str:
    """Ensure every coding answer clearly shows `**File:** \\`<fname>\\`` and a fenced code block."""
    raw = (text or "").strip()
    if not raw:
        return raw

    det_lang = lang or detect_language(user_prompt, raw)
    explicit_md = re.search(r"\*\*File:\*\*\s*`([^`]+)`", raw, re.I)
    explicit_cmt = re.search(r"^(?:\/\/|#|<!--|--)?\s*File:\s*([^\s>`*\n]+)", raw, re.M | re.I)
    fname = (
        (explicit_md.group(1).strip() if explicit_md else None)
        or (explicit_cmt.group(1).strip() if explicit_cmt else None)
        or expected_filename(user_prompt, det_lang)
    )
    fence_lang = _fence_lang_for_file(fname, det_lang)
    cmt = filename_comment_line(fname)

    m_fence = re.search(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", raw, re.DOTALL)
    trailing = ""
    if m_fence:
        body = m_fence.group(2).strip()
        fence_lang = m_fence.group(1).strip() or fence_lang
        after = raw[m_fence.end():].strip()
        if after and len(after) <= 400:
            trailing = f"\n\n{after}"
    else:
        lines = raw.splitlines()
        cleaned_lines = []
        for idx, ln in enumerate(lines):
            if idx == 0 and re.match(r"^(?:\*\*File:\*\*|(?:\/\/|#|<!--|--)?\s*File:)", ln.strip(), re.I):
                continue
            cleaned_lines.append(ln)
        body = "\n".join(cleaned_lines).strip()

    body_lines = body.splitlines()
    if body_lines and re.match(r"^(?:\/\/|#|<!--|--)?\s*File:", body_lines[0].strip(), re.I):
        body_lines = body_lines[1:]
    clean_body = "\n".join(body_lines).strip()
    code_inner = f"{cmt}\n{clean_body}".strip() if clean_body else cmt
    return f"**File:** `{fname}`\n```{fence_lang}\n{code_inner}\n```{trailing}"
