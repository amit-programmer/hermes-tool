"""
Somi Fix V2 - Non-tech break + Coding filename + Cache collision
File: services/fix_all_v2.py
Purani UI ko touch mat karna. Isko app.py / dual_model_manager_safe.py me import karo.
"""
import hashlib
import re

# ---------- 1. SYSTEM PROMPTS ----------

NONTECH_SYSTEM = """You are Somi, a helpful assistant.
Rules:
1. Answer in SAME language as user. If user writes Hinglish (Hindi in Roman script like 'batao, ghumne, banao'), answer in Hinglish. If user writes English, answer in English. Never switch to pure English when user asked in Hinglish.
2. Never repeat previous answer. If user says 'inke alawa / alag / nayi / aur batao', give COMPLETELY NEW items. Do not repeat old items.
3. Always complete the answer. Never stop mid-sentence. If asked for N items, give exactly N items, numbered 1..N.
4. Never output special tokens like <|im_end|>, <|endinput|>, <|endoftext|>, <} or similar.
5. Do not mention rivers (Ganga/Yamuna/Indus) unless user actually asked about rivers. Delhi ghumne ki jagah = Red Fort, India Gate, Qutub Minar, Humayun Tomb, Lotus Temple, Akshardham, Chandni Chowk, Connaught Place, Lodhi Garden, Hauz Khas - not rivers.
6. For plan/compare, give full structure and finish with conclusion line. Do not leave hanging words like 'or', 'both', 'and'.
7. Keep answer short but complete. No extra lecture."""

CODING_SYSTEM = """You are Somi, expert coding assistant.
Rules:
1. Output ONLY code in ONE code block. No explanation before or after. No 'Sure, here is', no 'This code does', no 'Note that'.
2. ONE file only, complete code, all brackets closed. Never output 'Here is corrected code' second block.
3. First line of code must be filename comment. Example JS: // File: app.js , Python: # File: app.py
4. Use modern syntax. Node 20 ESM = import/export. Python 3.11 = clean code.
5. Do not invent DB models that user did not ask. If user asks routes, give routes only, with in-memory array, no User.find() unless Mongoose asked.
6. Complete all functions. No '...', no TODO, no placeholder."""

CODING_STOPS = ["<|end_of_text|>", "<|end|>", "<|endinput|>"]
NONTECH_STOPS = ["<|im_end|>", "<|endoftext|>", "<|endinput|>"]

# ---------- 2. FILENAME DETECT ----------


def detect_filename(prompt: str) -> str:
    p = (prompt or "").lower()
    m = re.search(r"([\w\-/]+\.(js|py|ts|jsx|tsx|java|go|php|html|css))", prompt or "")
    if m:
        return m.group(1).split("/")[-1]
    if "fastapi" in p:
        return "main.py"
    if "flask" in p or "django" in p or ".py" in p or "python" in p:
        return "app.py"
    if "react" in p:
        return "App.jsx"
    if "typescript" in p or "nestjs" in p:
        return "app.ts"
    if "express" in p or "node" in p or "middleware" in p or "routes" in p or "mongodb" in p or "mongoose" in p:
        return "app.js"
    if "java" in p or "spring" in p:
        return "Main.java"
    if "go " in p or "golang" in p:
        return "main.go"
    if "php" in p or "laravel" in p:
        return "index.php"
    if "html" in p:
        return "index.html"
    return "app.js"


def filename_comment(filename: str) -> str:
    if filename.endswith(".py"):
        return f"# File: {filename}"
    if filename.endswith((".java", ".go", ".php", ".js", ".ts", ".jsx", ".tsx", ".css")):
        return f"// File: {filename}"
    if filename.endswith(".html"):
        return f"<!-- File: {filename} -->"
    return f"// File: {filename}"


# ---------- 3. CACHE KEY - FULL PROMPT, NOT PREFIX ----------


def get_cache_key(model_type: str, prompt: str, max_tokens: int) -> str:
    norm = re.sub(r"\s+", " ", (prompt or "").strip().lower())
    raw = f"{model_type}|{norm}|{max_tokens}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------- 4. MAX TOKENS - BREAK FIX ----------


def resolve_max_tokens_v2(route: str, prompt: str) -> int:
    p = (prompt or "").lower()
    if route == "coding":
        if any(k in p for k in ["10 ", "10 routes", "integrate", "full", "complete project", "crud"]):
            return 700
        return 512
    # nontech
    if any(k in p for k in ["10 jagah", "10 ", "compare", "plan", "1 din", "proper explanation", "5 point", "5 "]):
        return 600
    if "3 jagah" in p or "short" in p:
        return 400
    return 512


# ---------- 5. PROMPT BUILDERS - ALAG FORMAT, ALAG STOP ----------


def build_qwen_prompt(history: list, user_prompt: str, doc_text: str = "") -> tuple[str, list[str]]:
    """Qwen needs ChatML (<|im_start|>). Granite format yahan mat bhejo."""
    sys_block = NONTECH_SYSTEM
    if doc_text:
        sys_block += f"\n\nContext:\n{doc_text[:1200]}"
    parts = [f"<|im_start|>system\n{sys_block}<|im_end|>"]

    clean_hist = []
    for h in (history or [])[-4:]:
        txt = h.get("content", "") if isinstance(h, dict) else str(h)
        if "Ganga" in txt and "Yamuna" in txt and "Indus" in txt and "ghumne" in (user_prompt or "").lower():
            continue
        clean_hist.append(h)

    for h in clean_hist:
        role = h.get("role", "user") if isinstance(h, dict) else "user"
        content = h.get("content", "") if isinstance(h, dict) else str(h)
        if role not in ("user", "assistant"):
            role = "user"
        if content:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    extra = ""
    if any(k in (user_prompt or "").lower() for k in ["inke alawa", "in ke alawa", "alag", "nay", "nayi", "aur batao"]):
        extra = "\nIMPORTANT: Give ONLY NEW items, do not repeat any item from previous answer."
    parts.append(f"<|im_start|>user\n{user_prompt}{extra}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts), list(NONTECH_STOPS)


def build_granite_prompt(history: list, user_prompt: str, filename: str, doc_text: str = "") -> tuple[str, list[str]]:
    """Granite format with filename lock; history kept clean to prevent code echo."""
    sys2 = CODING_SYSTEM + f"\nFilename for this task: {filename}"
    if doc_text:
        sys2 += f"\n\nContext:\n{doc_text[:1200]}"
    prompt = (
        f"<|system|>\n{sys2}\n<|end|>\n"
        f"<|user|>\n{user_prompt}\nOnly code, one file: {filename}\n<|end|>\n"
        f"<|assistant|>\n"
    )
    return prompt, list(CODING_STOPS)


# ---------- 6. CLEANUP - SPECIAL TOKENS + EXPLANATION HATAO ----------

_SPECIAL = re.compile(r"<\|.*?\|>|<\|end.*?\|>|<\}|\{\s*$")


def clean_nontech_output(text: str) -> str:
    if not text:
        return text
    t = _SPECIAL.sub("", text)
    t = re.sub(r"\s+(or|both|and|In summary, both)\s*$", ".", t.strip())
    t = t.strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t


def clean_coding_output(text: str, filename: str) -> str:
    if not text:
        return text
    t = _SPECIAL.sub("", text)
    blocks = re.findall(r"```(?:\w+)?\n(.*?)```", t, flags=re.DOTALL)
    if blocks:
        t = max(blocks, key=len)
    else:
        lines = []
        for line in t.splitlines():
            low = line.strip().lower()
            if low.startswith((
                "sure,",
                "here is",
                "here are",
                "this code",
                "note that",
                "to integrate",
                "install the",
                "define a",
                "call the",
                "use the",
            )):
                continue
            lines.append(line)
        t = "\n".join(lines)
    t = t.strip()
    comment = filename_comment(filename)
    first_line = t.splitlines()[0] if t.splitlines() else ""
    if comment not in first_line:
        t = f"{comment}\n{t}" if t else comment
    return t


# ---------- 7. TRUNCATION CHECK + AUTO-CONTINUE ----------


def is_truncated_v2(text: str, route: str) -> bool:
    if not text:
        return True
    t = text.strip()
    if route == "coding":
        if t.count("{") != t.count("}"):
            return True
        if t.count("(") != t.count(")"):
            return True
        if t.count("[") != t.count("]"):
            return True
        if t.endswith((",", ":", "=", "=>", "(", "{", "return", "await", "const", "import")):
            return True
        return False

    # nontech
    if t.endswith((" or", " both", " and", " or}", "In summary, both")):
        return True
    last = t.split("\n")[-1].strip()
    if len(last) > 5 and last[-1] not in (".", "!", "?", ":", ")", "]"):
        if len(t) < 50:
            return True
        return True if not last.endswith((".", "!", "?")) else False
    return False


def build_continue_prompt(route: str, prev_text: str, user_prompt: str) -> str:
    if route == "coding":
        return (
            f"<|system|>\n{CODING_SYSTEM}\n<|end|>\n"
            f"<|user|>\nContinue EXACTLY from where previous code stopped. Do not repeat code. "
            f"Do not say 'Here is corrected code'. Just continue code so brackets close.\n"
            f"Previous tail:\n{prev_text[-500:]}\nUser task: {user_prompt}\n<|end|>\n"
            f"<|assistant|>\n"
        )
    return (
        f"<|im_start|>system\n{NONTECH_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\nContinue your previous answer from exactly where it stopped. Do not repeat. "
        f"Finish all remaining points and end with a complete conclusion.\n"
        f"Previous tail:\n{prev_text[-500:]}\nUser task: {user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
