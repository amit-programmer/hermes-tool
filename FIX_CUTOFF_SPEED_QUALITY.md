# Cutoff + Speed + Quality Fix (V5)

## 1. Teeno Issues Ka Root Cause

1. **Mid-response Cutoff (`max_tokens=128`):**
   - `FAST_SETTINGS["max_tokens_code"]`, `FAST_SETTINGS["max_tokens_chat"]`, `app.py` (`effective_max` / `eff_max`), aur `dual_model_manager_safe.py` defaults sab `128` par capped the (~90 words / 10-12 lines).
   - Express API ya multi-route generation ko `350-512` tokens chahiye hote hain, isliye closing braces `}` se pehle hi generation cut ho rahi thi.

2. **Cold / Slow Latency (`411s`, `1597s` -> `17s`):**
   - HF free CPU Spaces me **2 vCPU** hote hain; `threads=4` set karne se 4 threads 2 cores par context-switch fight kar rahe the.
   - `15-18s` (7-10 tok/s) CPU ki normal speed hai warm hone ke baad; `CPU_THREADS=2` context switching overhead kam karta hai while keeping `n_batch=128` aur `n_ctx=2048` stable.

3. **Quality / Repetition / Extra Hallucination:**
   - Granite coding ko plain prompt (`Code only...`) ki jagah structured `<|system|> / <|user|> / <|assistant|>` format chahiye.
   - `repeat_penalty` set nahi tha aur temperature `0.2` / `0.4` high tha, jisse Qwen 1.5B Hinglish lines repeat kar raha tha aur Granite extra middleware hallucinate kar raha tha.

---

## 2. Sirf 4 Targeted Fixes

| # | Parameter / Area | Old | New |
|---|---|---|---|
| **Fix 1** | `max_tokens` | `128` cap | `MAX_TOKENS_CODING = 512`, `MAX_TOKENS_NONTECH = 256` (ignores lower `128` cap on coding/nontech) |
| **Fix 2** | CPU threads | `4` (`min(4, cpu_count)`) | `CPU_THREADS = 2` (matches 2 vCPU; keeps `n_batch=128`, `n_ctx=2048`) |
| **Fix 3** | Prompt format | Plain `Code only.\n...\nUser:` | Structured `<|system|>\n...\n<|user|>\n...\n<|assistant|>\n` |
| **Fix 4** | Sampling params | `temp=0.2/0.4`, no `repeat_penalty`/`top_p` | Coding: `temp=0.1, top_p=0.9, repeat_penalty=1.1`; Non-tech: `temp=0.3, top_p=0.9, repeat_penalty=1.15` |
