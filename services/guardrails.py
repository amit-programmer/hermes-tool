import re

BLOCKED = [
    (r"password\s*=\s*['\"][^'\"]+['\"]", "Hardcoded password"),
    (r"api_key\s*=\s*['\"][^'\"]+['\"]", "Hardcoded API key"),
    (r"hf_[A-Za-z0-9]{10,}", "Hardcoded HF token"),
    (r"console\.log", "console.log in production")
]

def check_code(code: str) -> list[str]:
    issues = []
    for pat, msg in BLOCKED:
        if re.search(pat, code, re.IGNORECASE):
            issues.append(msg)
    if len(code.splitlines()) > 200:
        issues.append("File >200 line - chhota part me todo")
    return issues

def mask_sensitive(text: str) -> str:
    text = re.sub(r"(hf_[A-Za-z0-9]{4})[A-Za-z0-9]+", r"\1****", text)
    text = re.sub(r"(password=)[^\s,]+", r"\1****", text, flags=re.I)
    return text
