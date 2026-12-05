# Universal + Big Code Engine (5-Step Architecture)

## Overview

Single-shot generation on a 3B GGUF CPU model (`n_ctx=2048`, `max_tokens=512`) hits hard limits on multi-file projects (truncation around ~400 lines, context forgetting across files, and mixed language patterns like Node `require` mixed into Python/ESM).

This update implements a **5-Step Big Code Engine + Universal Language Template System**:

1. **Universal Language Templates ([services/universal_code_templates.py](services/universal_code_templates.py)):**
   - Detects target language from prompt or file extension (`python`, `javascript`, `typescript`, `java`, `go`, `php`, fallback `universal`).
   - Injects tailored stack conventions (`Python 3.11 + type hints`, `Node 20 ESM + Express 4`, `Java 17 + Spring Boot`, `Go 1.22`, `PHP 8.2`), anti-hallucination locks (no unrequested libraries), and security rules.
2. **Multi-Language Validator ([services/code_validator.py](services/code_validator.py)):**
   - String/comment-aware bracket checks `{ } ( ) [ ]` plus `py_compile` (Python), `node --check` (JS/ESM `.mjs`), and `javac` / `gofmt -e` / `php -l` when those runtimes exist on the host.
3. **5-Step Big Code Project Engine ([services/big_code_engine.py](services/big_code_engine.py)):**
   - **Step 1 (Plan Only, ~150 tokens):** Generates a numbered file plan (`config`, `models`, `routes`, ..., main entry file **last**).
   - **Step 2 (One File at a Time):** Generates each file separately within `512` tokens so no file truncates.
   - **Step 3 (1-Line Rolling Summaries):** Stores deterministic 1-line module summaries (`summarize_generated_file`) instead of raw code in the next prompt, keeping 7-10 file projects cleanly inside `n_ctx=2048`.
   - **Step 4 & 5 (Per-File Verify, Auto-Fix, Main File Last):** Runs `check_syntax()` + 1 auto-fix pass on every generated file individually before generating the final entrypoint wiring all completed modules.
4. **Endpoints Wired ([app.py](app.py)):**
   - `handle_chat()` auto-routes `is_big_code_request(msg)` prompts through `run_big_code_workflow()`.
   - Dedicated `POST /v1/big-code` endpoint returns structured `{plan, files, summaries, markdown, elapsed_ms}` JSON.
