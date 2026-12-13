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
