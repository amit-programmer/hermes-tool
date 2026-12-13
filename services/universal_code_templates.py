"""
Universal Language Detection & Specialized System Templates (Step 4).
Detects the target programming language from prompt / filename and injects
language-specific expert rules, security rules, and anti-hallucination locks
so a 3B model never mixes language idioms (e.g., JS patterns in Python).
"""

import os
import re
from typing import Dict, Optional

LANGUAGE_TEMPLATES: Dict[str, Dict[str, str]] = {
    "python": {
        "fence": "python",
        "validator": "py_compile",
        "system_header": (
            "You are a Python expert. Use Python 3.11, type hints, async/await where appropriate, "
            "and PEP 8 structure.\n"
            "Rules:\n"
            "- Output ONLY complete working Python code matching the exact request. No explanation.\n"
            "- Do NOT add unrequested third-party libraries. Close all brackets and keep one clean file.\n"
            "- Security: hash passwords with bcrypt/passlib, use parameterized SQL queries, read secrets from os.getenv, validate inputs."
        ),
    },
    "javascript": {
        "fence": "javascript",
        "validator": "node --check",
        "system_header": (
            "You are a JS expert. Use Node 20, ESM import/export, async/await, and Express 4 when building APIs.\n"
            "Rules:\n"
            "- Output ONLY complete working JavaScript code matching the exact request. Do NOT use old require() unless asked.\n"
            "- Do NOT add unrequested libraries (no helmet or rateLimit unless asked). No explanation.\n"
            "- Close all brackets and never stop mid-function. Keep output scoped to one clean file.\n"
            "- Security: hash passwords with bcrypt, use parameterized SQL queries, read JWT secrets from process.env, validate user inputs."
        ),
    },
    "typescript": {
        "fence": "typescript",
        "validator": "brackets",
        "system_header": (
            "You are a TypeScript expert. Use Node 20 ESM import/export, strict interfaces/types, and async/await.\n"
            "Rules:\n"
            "- Output ONLY complete working TypeScript code matching the exact request. No explanation.\n"
            "- Do NOT add unrequested libraries. Close all brackets and keep one clean file.\n"
            "- Security: hash passwords with bcrypt, parameterized queries, process.env secrets, validate all inputs."
        ),
    },
    "java": {
        "fence": "java",
        "validator": "javac",
        "system_header": (
            "You are a Java expert. Use Java 17 and Spring Boot clean architecture where building web services.\n"
            "Rules:\n"
            "- Output ONLY complete working Java code matching the exact request. No explanation.\n"
            "- Include clean package/imports, close all braces, and avoid unrequested dependencies.\n"
            "- Security: use BCryptPasswordEncoder, PreparedStatement/JPA parameterized queries, env config, and Bean Validation."
        ),
    },
    "go": {
        "fence": "go",
        "validator": "gofmt",
        "system_header": (
            "You are a Go expert. Use Go 1.22 idioms, standard net/http or requested framework, and explicit error handling.\n"
            "Rules:\n"
            "- Output ONLY complete working Go code matching the exact request. No explanation.\n"
            "- Close all braces and avoid unused imports.\n"
            "- Security: use bcrypt, parameterized SQL ($1/?), os.Getenv for secrets, and validate all request inputs."
        ),
    },
    "php": {
        "fence": "php",
        "validator": "php -l",
        "system_header": (
            "You are a PHP expert. Use PHP 8.2+ strict types or Laravel clean controllers/routes as requested.\n"
            "Rules:\n"
            "- Output ONLY complete working PHP code starting with <?php. No explanation.\n"
            "- Close all braces and avoid unrequested packages.\n"
            "- Security: use password_hash(PASSWORD_BCRYPT), PDO prepared statements, $_ENV secrets, and input validation."
        ),
    },
    "universal": {
        "fence": "text",
        "validator": "brackets",
        "system_header": (
            "You are a senior software engineer. Output ONLY complete working code matching the exact requested language and stack.\n"
            "Rules:\n"
            "- Do NOT add unrequested libraries. No explanation. Close all brackets and keep one clean file.\n"
            "- Security: hash passwords with bcrypt, parameterize queries, read secrets from env vars, validate inputs."
        ),
    },
}

_EXT_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".php": "php",
}


def detect_target_language(
    prompt: str = "", filepath: str = "", lang_hint: Optional[str] = None
) -> str:
    """Detect universal language target: python | javascript | typescript | java | go | php | universal."""
    hint = (lang_hint or "").strip().lower()
    alias_map = {
        "py": "python",
        "python": "python",
        "flask": "python",
        "django": "python",
        "fastapi": "python",
        "js": "javascript",
        "javascript": "javascript",
        "node": "javascript",
        "nodejs": "javascript",
        "express": "javascript",
        "react": "javascript",
        "mjs": "javascript",
        "cjs": "javascript",
        "jsx": "javascript",
        "ts": "typescript",
        "typescript": "typescript",
        "tsx": "typescript",
        "java": "java",
        "spring": "java",
        "springboot": "java",
        "go": "go",
        "golang": "go",
        "php": "php",
        "laravel": "php",
    }
    if hint in alias_map:
        return alias_map[hint]

    if filepath:
        _, ext = os.path.splitext(filepath.strip().lower())
        if ext in _EXT_MAP:
            return _EXT_MAP[ext]

    text = f"{filepath} {prompt}".lower()
    keyword_rules = [
        ("typescript", (r"\btypescript\b", r"\.tsx?\b", r"\btsx\b", r"\binterface\s+\w+")),
        ("python", (r"\bpython\b", r"\bflask\b", r"\bdjango\b", r"\bfastapi\b", r"\bpytest\b", r"\.py\b")),
        ("java", (r"\bjava\b", r"\bspring\s*boot\b", r"\bspring\b", r"\.java\b", r"\bmaven\b")),
        ("go", (r"\bgolang\b", r"\bgo\s+(?:api|server|http|gin|fiber|code|project)\b", r"\.go\b")),
        ("php", (r"\bphp\b", r"\blaravel\b", r"\.php\b")),
        ("javascript", (r"\bjavascript\b", r"\bexpress\b", r"\bnode(?:\.js|js|\s*20)?\b", r"\breact\b", r"\bmongoose\b", r"\bnext(?:\.js)?\b", r"\.jsx?\b", r"\bmjs\b")),
    ]
    for lang, patterns in keyword_rules:
        if any(re.search(pat, text) for pat in patterns):
            return lang

    return "universal"


def get_universal_coding_system_prompt(
    prompt: str = "", filepath: str = "", lang_hint: Optional[str] = None
) -> str:
    """Return specialized system instructions tailored to the detected language."""
    lang = detect_target_language(prompt=prompt, filepath=filepath, lang_hint=lang_hint)
    entry = LANGUAGE_TEMPLATES.get(lang, LANGUAGE_TEMPLATES["universal"])
    return entry["system_header"]


def get_template(lang: str, user_prompt: str = "") -> str:
    """Fallback clean starter template when model leaks greeting or invalid short output."""
    low_lang = (lang or "python").lower()
    p = (user_prompt or "").lower()

    if "html" in low_lang:
        return (
            "// File: index.html\n```html\n<!doctype html>\n<html lang=\"en\">\n<head>\n"
            "  <meta charset=\"utf-8\" />\n  <title>App</title>\n"
            "  <style>body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px}</style>\n"
            "</head>\n<body>\n  <h1>Task App</h1>\n"
            "  <input id=\"item\" placeholder=\"Enter text\" />\n  <button id=\"addBtn\">Add</button>\n  <ul id=\"list\"></ul>\n"
            "  <script>\n"
            "    document.getElementById('addBtn').onclick = () => {\n"
            "      const val = document.getElementById('item').value.trim();\n"
            "      if (!val) return;\n"
            "      const li = document.createElement('li');\n"
            "      li.textContent = val;\n"
            "      document.getElementById('list').appendChild(li);\n"
            "      document.getElementById('item').value = '';\n"
            "    };\n"
            "  </script>\n</body>\n</html>\n```"
        )

    if "javascript" in low_lang:
        return (
            "// File: app.js\n```javascript\nimport express from 'express';\n\n"
            "const app = express();\napp.use(express.json());\n\n"
            "app.get('/', (_req, res) => res.json({ ok: true }));\n\n"
            "app.listen(3000, () => console.log('Server running on 3000'));\n```"
        )

    if "java" in low_lang:
        return (
            "// File: Main.java\n```java\npublic class Main {\n"
            "    public static void main(String[] args) {\n"
            "        System.out.println(\"Hello from Somi Java template\");\n"
            "    }\n}\n```"
        )

    if "go" in low_lang:
        return (
            "// File: main.go\n```go\npackage main\n\nimport \"fmt\"\n\n"
            "func main() {\n\tfmt.Println(\"Hello from Somi Go template\")\n}\n```"
        )

    if "php" in low_lang:
        return "<?php\n// File: index.php\necho 'Hello from Somi PHP template';\n"

    # Python templates (calculator / password / hello / general)
    if "calculator" in p:
        return (
            "# File: app.py\n```python\ndef calculate(a: float, op: str, b: float) -> float:\n"
            "    ops = {'+': a + b, '-': a - b, '*': a * b, '/': a / b if b != 0 else float('nan')}\n"
            "    return ops[op]\n\nif __name__ == '__main__':\n"
            "    print(calculate(10, '+', 5))\n```"
        )
    if "password" in p:
        return (
            "# File: app.py\n```python\nimport secrets\nimport string\n\n"
            "def generate_password(length: int = 12) -> str:\n"
            "    chars = string.ascii_letters + string.digits + '!@#$%^&*'\n"
            "    return ''.join(secrets.choice(chars) for _ in range(length))\n\n"
            "if __name__ == '__main__':\n    print(generate_password(12))\n```"
        )
    return (
        "# File: app.py\n```python\ndef main() -> None:\n"
        "    print('Hello World')\n\nif __name__ == '__main__':\n    main()\n```"
    )
