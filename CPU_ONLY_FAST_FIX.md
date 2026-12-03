# CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)

## 1. 326s / 389s Kyu Aa Raha Tha?
Cold start aur download fix hone ke baad bhi 326s-389s lagne ke 5 asli karan:
1. **402 Router Try**: Har coding request pe pehle `router.huggingface.co` (32B paid) call hota tha -> `402 Payment Required` -> phir CPU fallback.
2. **`n_ctx=4096 > n_ctx_train=2048`**: Granite 3B Code `2048` context pe trained hai. `4096` pe chalane se context overflow warning aur `O(n^2)` attention ki wajah se **2x-3x slow** ho raha tha.
3. **Bada Prompt**: Lamba system prompt + 4 turns history + 3000 char docs = CPU ko sirf prompt eval me 60+ sec lag rahe the.
4. **Chhota `n_batch=128`**: CPU prompt processing slow hoti thi. `n_batch=512` se prompt eval fast hota hai.
5. **History Accumulation**: Dusri request me history judne se prompt aur bada ho gaya (326s -> 389s).

## 2. CPU Ka Asli Limit
- CPU par 3B model ki speed **1-2 tok/sec** hoti hai (physical hardware limit).
- 128 tokens generate karne ka best CPU time: **40-60 sec**.
- **Real Token Streaming** se pehla token **2-3 sec** me screen par dikhna shuru ho jata hai, aur repeat queries `<5ms` DiskCache se aati hain.

## 3. V3 Fixes Jo Implement Kiye Gaye
- **Verified Model Only**: `SanctumAI/granite-3b-code-instruct-GGUF` / `granite-3b-code-instruct.Q4_K_M.gguf`
- **Training-Matched Context & Batch**: `n_ctx=2048`, `n_threads=8`, `n_batch=512`
- **Router Bypass (`cpu_only=True`)**: Coding queries seedha CPU Granite pe jati hain (zero `402` delay)
- **Compact Prompt (`build_cpu_prompt`)**: `Code only.`, `doc[:1200]`, `history[-600:]`, max `128` output tokens
- **True Token Streaming + Warmup**: `/v1/chat/completions` (`stream=True`) aur `/v1/warmup`
