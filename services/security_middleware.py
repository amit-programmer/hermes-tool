# SECURITY - Bot jo /.env chura raha hai usko block karo
# Logs me dikha: GET /.env, /.env.local, /.streamlit/secrets.toml, /file=../.env - Ye hacker bots hai

BLOCKED_PATHS = [
    ".env",
    ".git",
    "secrets.toml",
    ".streamlit",
    "wp-admin",
    "wp-login",
    ".aws",
    "phpinfo",
    ".ssh",
    "/config",
    "/openapi.json",
    "/docs",
    "/redoc",
]


def is_blocked(path: str) -> bool:
    """Returns True if path looks like a secret scanner / traversal probe."""
    if not path:
        return False
    low = path.lower()
    if low == "/api" or low.startswith("/api/"):
        return True
    for b in BLOCKED_PATHS:
        if b in low:
            return True
    if ".." in path or "%2e" in low or "%2f.." in low:
        return True
    return False
