"""
5-Step Big Code + Universal Project Engine.
Solves 512-token cutoff & 2048-context overflow for multi-file projects:
1. Plan first (~150 tokens, numbered file list, no raw code)
2. Generate 1 file at a time (each <= 512 tokens)
3. Maintain ONLY 1-line rolling summaries across files (never full source history)
4. Inject universal language templates per target file
5. Validate & auto-fix each file individually, then wire the main entry file last
"""

import logging
import os
import re
import time
from typing import Dict, List, Optional

from services.code_validator import check_syntax, extract_code_block
from services.universal_code_templates import (
    LANGUAGE_TEMPLATES,
    detect_target_language,
    get_universal_coding_system_prompt,
)

logger = logging.getLogger("somi.bigcode")

_ENTRYPOINT_NAMES = {
    "server.js",
    "server.mjs",
    "index.js",
    "index.mjs",
    "app.js",
    "main.py",
    "app.py",
    "server.py",
    "main.go",
    "application.java",
    "main.java",
    "index.php",
    "server.ts",
    "index.ts",
}

_PLAN_LINE_RE = re.compile(
    r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)[`'\"]?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)[`'\"]?\s*(?:[-–—:]\s*(.+))?$"
)


def is_big_code_request(prompt: str) -> bool:
    """Detect whether a prompt asks for a multi-file / big-code project."""
    text = (prompt or "").lower()
    explicit_markers = (
        "big code",
        "multi file",
        "multi-file",
        "multifile",
        "full project",
        "pura project",
        "complete project",
        "entire project",
        "2000 line",
        "1000 line",
        "project scaffold",
    )
    if any(m in text for m in explicit_markers):
        return True

    # Detect combined backend + database + auth/routes/frontend asks in one prompt
    layer_groups = (
        ("express", "fastapi", "django", "flask", "spring boot", "laravel", "gin"),
        ("mongodb", "mongoose", "postgres", "postgresql", "mysql", "sqlite", "database"),
        ("auth", "login", "register", "jwt", "crud"),
        ("frontend", "react", "dashboard", "html", "ui"),
    )
    hits = sum(1 for group in layer_groups if any(k in text for k in group))
    return hits >= 3


def build_project_plan_prompt(project_prompt: str, lang: str = "universal") -> str:
    """Step 1: Compact planning prompt (~150 tokens, returns numbered file map only)."""
    return (
        "<|system|>\n"
        "You are a software architect. Do NOT write code yet.\n"
        "Output ONLY a numbered file plan (3 to 7 files max), 1 line per file:\n"
        "1. path/to/file.ext - one-line purpose\n"
        "Put config/database and models/routes first, and put the main entry file (e.g. server.js / app.py) LAST.\n"
        "<|user|>\n"
        f"Project: {project_prompt}\n"
        f"Target language: {lang}\n"
        "Give only the numbered file list:\n"
        "<|assistant|>\n"
    )


def _fallback_plan(default_lang: str, project_prompt: str) -> List[Dict[str, str]]:
    """Deterministic multi-file fallback map if model plan output is unparseable."""
    desc = (project_prompt or "project")[:80]
    if default_lang == "python":
        return [
            {"path": "config.py", "purpose": f"Environment settings and database connection for {desc}"},
            {"path": "models.py", "purpose": "Data schemas and validation models"},
            {"path": "routes.py", "purpose": "API route handlers and auth helpers"},
            {"path": "app.py", "purpose": "Main entrypoint wiring config, models, and routes"},
        ]
    if default_lang == "java":
        return [
            {"path": "model/Entity.java", "purpose": f"Core domain model for {desc}"},
            {"path": "controller/ApiController.java", "purpose": "REST endpoints and validation"},
            {"path": "Application.java", "purpose": "Spring Boot main entrypoint"},
        ]
    if default_lang == "go":
        return [
            {"path": "config.go", "purpose": f"Configuration and database setup for {desc}"},
            {"path": "handlers.go", "purpose": "HTTP route handlers and auth middleware"},
            {"path": "main.go", "purpose": "Main Go HTTP server entrypoint"},
        ]
    if default_lang == "php":
        return [
            {"path": "config.php", "purpose": f"PDO config and env loader for {desc}"},
            {"path": "routes.php", "purpose": "Controller and API routes"},
            {"path": "index.php", "purpose": "Main entrypoint loading config and routes"},
        ]
    ext = "ts" if default_lang == "typescript" else "js"
    return [
        {"path": f"config/db.{ext}", "purpose": f"Database connection module for {desc}"},
        {"path": f"models/User.{ext}", "purpose": "User schema and password hashing helpers"},
        {"path": f"routes/api.{ext}", "purpose": "REST endpoints and input validation"},
        {"path": f"server.{ext}", "purpose": "Main Express server wiring db and routes"},
    ]


def parse_file_plan(
    plan_text: str, project_prompt: str = "", default_lang: str = "javascript", max_files: int = 7
) -> List[Dict[str, str]]:
    """Parse numbered file plan lines and ensure main entrypoint runs LAST."""
    seen = set()
    items: List[Dict[str, str]] = []

    for line in (plan_text or "").splitlines():
        m = _PLAN_LINE_RE.match(line)
        if not m:
            continue
        path = m.group(1).strip().lstrip("./")
        purpose = (m.group(2) or f"Implement {os.path.basename(path)}").strip()
        if path.lower() in seen:
            continue
        seen.add(path.lower())
        items.append({"path": path, "purpose": purpose})
        if len(items) >= max_files:
            break

    if not items:
        return _fallback_plan(default_lang, project_prompt)[:max_files]

    regular = [
        it for it in items if os.path.basename(it["path"]).lower() not in _ENTRYPOINT_NAMES
    ]
    entrypoints = [
        it for it in items if os.path.basename(it["path"]).lower() in _ENTRYPOINT_NAMES
    ]
    return (regular + entrypoints)[:max_files]


def build_big_file_prompt(
    filepath: str,
    purpose: str,
    project_prompt: str,
    prior_summaries: List[str],
    is_entrypoint: bool = False,
) -> str:
    """Steps 2, 3, 4: Language-locked single-file prompt using ONLY 1-line summaries."""
    sys_header = get_universal_coding_system_prompt(project_prompt, filepath=filepath)
    summary_block = (
        "\n".join(f"- {s}" for s in prior_summaries[-8:])
        if prior_summaries
        else "- None yet (first file)"
    )
    entry_note = (
        "\nThis is the final main entrypoint file: import and wire the completed modules cleanly."
        if is_entrypoint
        else "\nGenerate ONLY this single file cleanly."
    )
    return (
        f"<|system|>\n{sys_header}\n"
        f"Already completed files (1-line summary):\n{summary_block}{entry_note}\n"
        f"<|user|>\n"
        f"Create file: {filepath}\n"
        f"Purpose: {purpose}\n"
        f"Project context: {project_prompt[:220]}\n"
        f"Output ONLY the complete working code for {filepath}:\n"
        f"<|assistant|>\n"
    )


def summarize_generated_file(filepath: str, purpose: str, code: str) -> str:
    """Step 3: Deterministically create a compact 1-line summary (saves LLM context & time)."""
    clean_code, _, _ = extract_code_block(code)
    symbols: List[str] = []
    patterns = (
        r"export\s+(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)",
        r"export\s+const\s+([A-Za-z_]\w*)",
        r"(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        r"class\s+([A-Za-z_]\w*)",
        r"func\s+([A-Za-z_]\w*)\s*\(",
    )
    for pat in patterns:
        for match in re.findall(pat, clean_code):
            if match not in symbols:
                symbols.append(match)
            if len(symbols) >= 4:
                break
        if len(symbols) >= 4:
            break

    base = f"{filepath} - {purpose}"
    if symbols:
        base += f" (defines: {', '.join(symbols)})"
    return base[:160]


def format_project_markdown(plan: List[Dict[str, str]], files: List[Dict]) -> str:
    """Render structured multi-file Big Code output cleanly for chat/UI consumers."""
    lines = ["### Project Plan"]
    for idx, item in enumerate(plan, 1):
        lines.append(f"{idx}. `{item['path']}` - {item['purpose']}")

    lines.append("\n### Generated Files")
    for f in files:
        status = "SYNTAX OK" if f.get("syntax_ok") else f"CHECK NOTE: {f.get('syntax_error') or 'review'}"
        lang = f.get("language") or "universal"
        fence = LANGUAGE_TEMPLATES.get(lang, LANGUAGE_TEMPLATES["universal"])["fence"]
        code_body, _, _ = extract_code_block(f.get("code", ""))
        lines.append(f"\n#### `{f['path']}` ({lang} | {status})")
        lines.append(f"> Summary: {f.get('summary', '')}")
        lines.append(f"```{fence}\n{code_body}\n```")

    return "\n".join(lines)


async def run_big_code_workflow(
    project_prompt: str,
    manager,
    max_files: int = 7,
) -> Dict:
    """
    Execute the full 5-step Big Code pipeline using DualModelManagerSafe:
    Plan -> One file per step + 1-line summaries -> Syntax verify & repair -> Main file last.
    """
    t0 = time.time()
    default_lang = detect_target_language(project_prompt)
    plan_prompt = build_project_plan_prompt(project_prompt, lang=default_lang)

    # Step 1: Plan (~150 tokens)
    plan_raw = await manager.generate_raw_safe(
        "coding", plan_prompt, max_tokens=180
    )
    plan = parse_file_plan(
        plan_raw, project_prompt=project_prompt, default_lang=default_lang, max_files=max_files
    )

    prior_summaries: List[str] = []
    generated_files: List[Dict] = []

    # Steps 2-5: Build, validate, auto-fix, and summarize 1 file at a time
    for idx, item in enumerate(plan):
        filepath = item["path"]
        purpose = item["purpose"]
        is_entry = (idx == len(plan) - 1) and (
            os.path.basename(filepath).lower() in _ENTRYPOINT_NAMES or len(plan) > 1
        )
        file_lang = detect_target_language(project_prompt, filepath=filepath)
        file_prompt = build_big_file_prompt(
            filepath=filepath,
            purpose=purpose,
            project_prompt=project_prompt,
            prior_summaries=prior_summaries,
            is_entrypoint=is_entry,
        )

        code = await manager.generate_verified_coding(
            f"{filepath}: {purpose} ({project_prompt[:160]})",
            max_tokens=512,
            raw_prompt_override=file_prompt,
            lang_hint=file_lang,
        )
        syntax_ok, syntax_err, detected_lang = check_syntax(
            code, prompt=f"{project_prompt} {filepath}", lang_hint=file_lang
        )
        summary = summarize_generated_file(filepath, purpose, code)
        prior_summaries.append(summary)
        generated_files.append(
            {
                "path": filepath,
                "purpose": purpose,
                "language": detected_lang if detected_lang != "unknown" else file_lang,
                "summary": summary,
                "code": code,
                "syntax_ok": syntax_ok,
                "syntax_error": syntax_err,
            }
        )

    elapsed_ms = int((time.time() - t0) * 1000)
    markdown = format_project_markdown(plan, generated_files)
    logger.info(
        f"[BigCode] Completed {len(generated_files)} files in {elapsed_ms}ms (lang={default_lang})."
    )
    return {
        "ok": True,
        "language": default_lang,
        "plan": plan,
        "files": generated_files,
        "summaries": prior_summaries,
        "markdown": markdown,
        "elapsed_ms": elapsed_ms,
    }
