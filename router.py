# router.py
"""
Intelligent Query & Intent Router (CPU-Only).
Classifies requests within 0.001 seconds:
- Greeting: 'hi', 'hello', 'hey', 'namaste', etc. -> <1ms template
- Identity: 'naam', 'tum kaun', 'who are you', etc. -> <1ms template
- Heavy: >500 words or >100 lines -> ZeroGPU Qwen Coder
- Coding: Code generation, debug, functions -> Qwen Coder 3B
- Logic: Math, proof, deep reasoning -> DeepSeek / Qwen Coder
- Normal: Short chat queries -> Qwen 1.5B
"""
import re
from typing import Dict, Any, Optional

GREETING_WORDS = {
    "hi", "hello", "hey", "hii", "hiii", "helo", "hlo", "yo", "sup", "namaste", "hola", "greetings", 
    "good morning", "good afternoon", "good evening", "kaise ho", "kya haal hai"
}

IDENTITY_KEYWORDS = [
    "naam", "tum kaun", "kaun ho", "who are you", "your name", "tumhara naam", 
    "apna naam", "what is your name", "somi kaun ho", "tum kaun", "introduce yourself"
]

CODING_KEYWORDS = [
    "code", "python", "javascript", "typescript", "java", "c++", "rust",
    "function", "class", "def ", "class ", "async", "await", "import",
    "bug", "error", "error de raha", "fix karo", "traceback", "exception",
    "api", "json", "endpoint", "route", "middleware", "component",
    "html", "css", "sql", "database", "query", "regex", "algorithm",
    "script", "unittest", "pytest", "fastapi", "flask", "django",
    "node", "express", "react", "mongodb", "mongoose", "docker", "git",
    "syntax", "app banao", "landing page", "button banao", "website banao", "todo",
]

LOGICAL_KEYWORDS = [
    "kyu", "kaise", "why", "how", "compare", "logic", "reason", "analyze",
    "analysis", "explain", "samjhao", "strategy", "architecture", "solve",
    "proof", "prove", "calculate", "math", "derive", "evaluate", "optimize", "diff"
]

class RouteResult(str):
    """String subclass with dictionary compatibility for legacy callers."""
    @property
    def route(self) -> str:
        return str(self)

    @property
    def model_type(self) -> str:
        if self in ("coding", "heavy"):
            return "coding"
        if self == "logic":
            return "logical"
        return "normal"

    @property
    def is_greeting(self) -> bool:
        return self == "greeting"

    @property
    def is_identity(self) -> bool:
        return self == "identity"

    def get(self, key: str, default=None):
        if key == "route":
            return str(self)
        if key == "model_type":
            return self.model_type
        if key == "is_greeting":
            return self.is_greeting
        if key == "is_identity":
            return self.is_identity
        return default

    def __getitem__(self, key: str):
        val = self.get(key)
        if val is not None:
            return val
        raise KeyError(key)


def is_greeting(msg: str) -> bool:
    """Fast check for simple greeting in <1ms."""
    clean = (msg or "").strip().lower()
    clean_words = set(re.findall(r"\b\w+\b", clean))
    if not clean_words:
        return False
    # Exact word match for short messages (avoids "yo" matching "your")
    single_word_greetings = {"hi", "hello", "hey", "hii", "hiii", "helo", "hlo", "yo", "sup", "namaste", "hola", "greetings"}
    if len(clean_words) <= 3 and bool(clean_words & single_word_greetings):
        return True
    # Multi-word greeting phrase check
    for phrase in ["good morning", "good afternoon", "good evening", "kaise ho", "kya haal hai"]:
        if phrase in clean:
            return True
    return False


def identify_message(msg: str, has_file: bool = False, file_type: Optional[str] = None) -> RouteResult:
    """
    Classifies the prompt into:
    'greeting' | 'identity' | 'heavy' | 'coding' | 'logic' | 'normal' | 'vision' | 'audio'
    """
    m = (msg or "").strip().lower()

    # 1. Greeting Check
    if m in GREETING_WORDS or is_greeting(m):
        return RouteResult("greeting")

    # 2. Identity Check (Momi/Identity fix)
    if any(w in m for w in IDENTITY_KEYWORDS):
        return RouteResult("identity")

    # 3. File type check if attached
    if file_type:
        ft = file_type.strip().lower()
        if ft in ("image", "png", "jpg", "jpeg", "webp", "gif") or any(ext in ft for ext in ["png", "jpg", "jpeg", "image"]):
            return RouteResult("vision")
        if ft in ("audio", "mp3", "wav", "m4a", "ogg", "flac") or any(ext in ft for ext in ["mp3", "wav", "audio", "voice"]):
            return RouteResult("audio")

    # 4. Heavy Check (>500 words or >100 lines)
    if len(m.split()) > 500 or m.count("\n") > 100:
        return RouteResult("heavy")

    # 5. Coding Check
    if any(w in m for w in CODING_KEYWORDS) or "```" in msg:
        return RouteResult("coding")

    # 6. Logic Check
    if any(w in m for w in LOGICAL_KEYWORDS):
        return RouteResult("logic")

    # 7. Default Normal
    return RouteResult("normal")


def is_coding(msg: str) -> bool:
    """Fast check for whether a prompt should trigger the coding model."""
    return identify_message(msg) in ("coding", "heavy")
