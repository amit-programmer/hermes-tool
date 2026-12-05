# Final Coding Flow Fix — 8-Point Complete Pipeline

## Implemented Pipeline

```text
User Prompt (English / Stack / Single-file scoped)
  -> Structured System Prompt Lock (no extra libs, security rules, Node 20 ESM / modern stack)
  -> DualModelManagerSafe (CPU_THREADS=2, n_batch=128, n_ctx=2048, temp=0.1, repeat_penalty=1.1, max_tokens=512)
  -> Truncation Check (unclosed fences / open brackets / incomplete tail) -> Auto-Continue (1 bounded pass)
  -> Code Validator (bracket balance + py_compile / node --check)
  -> Error -> 1 Auto-Fix pass with compiler error + code -> Re-validate
  -> Valid Code -> Cached (<5ms repeat hit) / Streamed live via SSE
```

## Components Added & Updated

1. **Syntax, Bracket, & Auto-Continue Validator ([services/code_validator.py](services/code_validator.py)):**
   - `extract_code_block()`, `detect_language()`, `check_brackets()`, `is_code_truncated()`, `check_syntax()`, and `stitch_continuation()`.
   - Uses `py_compile.compile(..., doraise=True)` for Python and `node --check` (auto-selecting `.mjs` for ESM `import`/`export`) when `node` is installed, plus string/comment-aware bracket checks `{ } ( ) [ ]`.
2. **Anti-Hallucination, Security, & Modern Stack Prompt ([services/fix_cutoff_speed_quality.py](services/fix_cutoff_speed_quality.py)):**
   - System prompt locks out unrequested packages (`helmet`, `rateLimit`, etc.), enforces `bcrypt` / parameterized SQL / `.env` JWT secrets / input validation, targets Node 20 ESM `async/await` when JS, and enforces `max_tokens=512` (coding) / `256` (nontech) with `CPU_THREADS=2`.
   - Provides `build_continue_prompt()` and `build_autofix_prompt()`.
3. **Serialized Verified Execution & Streaming Continuation ([services/dual_model_manager_safe.py](services/dual_model_manager_safe.py)):**
   - `generate_verified_coding()` runs initial coding generation -> auto-continue if truncated -> `check_syntax()` -> 1 auto-fix pass if syntax/bracket errors exist, all atomically under `_gen_lock`.
   - `stream_verified_safe()` streams initial tokens immediately for low TTFT and transparently streams continuation tokens if coding output cuts mid-block.
4. **Endpoints Wired ([app.py](app.py), [services/codegen_service.py](services/codegen_service.py)):**
   - `handle_chat()` uses `generate_verified_coding()` for `want == "coding"` and `generate_safe()` for `want == "nontech"`.
   - `chat_completions()` streaming uses `stream_verified_safe()`.
   - `codegen_service.generate_code()` runs `check_syntax()` on generated output as well.
