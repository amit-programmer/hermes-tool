"""
Somi Fix V2 - Non-tech break + Coding filename + Cache collision
File: services/fix_all_v2.py
Purani UI ko touch mat karna. Isko app.py / dual_model_manager_safe.py me import karo.
"""
import hashlib
import re

from services.fix_all_issues import (
    build_strict_cache_key,
    clean_special_leaks,
    should_continue_nontech,
)

# ---------- 1. SYSTEM PROMPTS (Short & Direct - Issue #7) ----------

NONTECH_SYSTEM = """Tu Somi hai, Amit ne banaya hai.
Rules:
1. User jis language me puche (Hindi/Hinglish/English), exact usi me jawab do — Hindi/Hinglish me English mat milao.
2. User candidate/user hai, tum advisor ho (Example: Agar user puche 'interview tips do', to candidate ke liye practical tips do, interviewer script mat likho).
3. Sawaal dobara mat likho, seedha jawab ya message likho.
4. User ne jitne point mange hain utne hi do; ek baat/line sirf ek hi baar likho, kabhi repeat mat karo.
5. Agar web data ya document diya hai: sirf matching facts use karo; agar web data prompt se match na kare to ignore kar do.
6. Agar Context me [IMAGE FACTS], [IMAGE FACTS JSON], [VIDEO FACTS], ya [AUDIO FACTS] diya hai: sirf unhi exact facts/positions (left/right/center)/colors/logos/arrows se seedha jawab do. Facts se bahar koi naam (AWS, MongoDB, Amit, etc.) mat jodo; agar detail missing ho to 'Image me mention nahi hai' bolo.
7. Hamesha clear, readable plain text ya simple bullet points me jawab do. Raw JSON format kabhi mat do jab tak user explicitly JSON na maange."""

CODING_SYSTEM = """Tu Somi hai, coding expert.
Rules:
1. Pehli line me File: naam.js ya naam.py comment likh, phir sirf ek code block me poora working code de.
2. Koi explanation mat likh, 'Here is corrected code' mat likh, saare brackets close kar.
3. Node 20 ESM (import/export) aur Python 3.11 use kar. TODO ya placeholder mat chhod."""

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


def get_cache_key(
    model_type: str,
    prompt: str,
    max_tokens: int = 0,
    web_hash: str = "",
    doc_hash: str = "",
    category: str = "chat",
) -> str:
    return build_strict_cache_key(
        model_type,
        prompt,
        f"{max_tokens}|{web_hash}",
        doc_hash=doc_hash,
        category=category,
        model_name=model_type,
    )


# ---------- 4. MAX TOKENS - BREAK FIX ----------


def resolve_max_tokens_v2(route: str, prompt: str) -> int:
    p = (prompt or "").lower()
    if route == "coding":
        if any(k in p for k in ["10 ", "10 routes", "integrate", "full", "complete project", "crud"]):
            return 700
        return 512
    # nontech (Issue #11: default 400 tokens, 600 for 10 items / compare / plan)
    if any(k in p for k in ["10 jagah", "10 ", "compare", "plan", "1 din", "proper explanation", "5 point", "5 "]):
        return 600
    return 400


# ---------- 5. PROMPT BUILDERS - ALAG FORMAT, ALAG STOP ----------


def build_qwen_prompt(history: list, user_prompt: str, doc_text: str = "") -> tuple[str, list[str]]:
    """Qwen needs ChatML (<|im_start|>). Supports full small PDFs/images without truncating small docs."""
    sys_block = NONTECH_SYSTEM
    if doc_text:
        sys_block += f"\n\nContext:\n{doc_text[:6000]}"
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


def continue_without_repeat(prev_text: str, new_text: str) -> str:
    """Strip duplicate lines (>=20 chars) already emitted in prev_text before joining."""
    prev_lines = {ln.strip() for ln in (prev_text or "").splitlines() if len(ln.strip()) > 20}
    out = []
    for line in (new_text or "").splitlines():
        if line.strip() not in prev_lines:
            out.append(line)
    return "\n".join(out).strip()


def clean_nontech_output(text: str, allow_json: bool = False) -> str:
    if not text:
        return text
    from services.vision_fix_v7 import ensure_text_response

    t = clean_special_leaks(text)
    t = _SPECIAL.sub("", t)
    for bad in ("User task:", "Explanation:", "User:", "Assistant:"):
        t = t.replace(bad, "")
    t = re.sub(r"\s+(or|both|and|In summary, both)\s*$", ".", t.strip())
    t = t.strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return ensure_text_response(t, allow_json=allow_json)


def clean_coding_output(text: str, filename: str) -> str:
    if not text:
        return text
    t = clean_special_leaks(text)
    t = _SPECIAL.sub("", t)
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

    # nontech (Issue #10: only continue if mid-sentence and not ending on . ? !)
    return should_continue_nontech(t)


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
