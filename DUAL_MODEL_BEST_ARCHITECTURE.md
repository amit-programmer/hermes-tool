# DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only

## MODELS:
- **Coding**: `SanctumAI/granite-3b-code-instruct-GGUF` / `granite-3b-code-instruct.Q4_K_M.gguf` (`2.13 GB`, Apache 2.0, FREE)
- **Non-tech**: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1.0 GB`, Apache 2.0, FREE)

## ARCHITECTURE - 5 Layer, Dual Model, CPU Only:
1. **Layer 1 Gateway**: `/v1/chat/completions`, `/chat`, `/gradio`, `/generate_code` $\rightarrow$ `handle_chat`
2. **Layer 2 Router**: `is_coding(prompt)` ? Granite (`coding`) : Qwen (`nontech`)
   - Greeting / Identity (`hi`, `tum kaun ho`) $\rightarrow$ `<1ms` template, model nahi chalta
3. **Layer 3 Cache + Dedup**: `MD5(want + "|" + prompt)` $\rightarrow$ RAM + DiskCache `<5ms` (Coding aur Non-tech ka cache alag hai)
4. **Layer 4 Dual Model Manager (`services/dual_model_manager.py`)**:
   - Ek time pe ek model RAM me (**Swap**) — CPU contention se bachne ke liye best
   - Lazy load + Async Lock + Warmup V4 (`1` token KV warmup)
   - Swap: Coding se Non-tech pe jate waqt Granite unload $\rightarrow$ Qwen load (`2-3 sec`)
5. **Layer 5 Inference**: Dono pe `n_ctx=2048`, `n_batch=512`, `threads=8`, `max_tokens=128`, real token streaming

## EXPECTED TIME DUAL MODE CPU:
- `hi` / greeting $\rightarrow$ `<1ms` template
- Same prompt dobara $\rightarrow$ `<5ms` cache
- Coding (Granite, warm) $\rightarrow$ `11-15 sec`
- Non-tech (Qwen, warm) $\rightarrow$ `8-12 sec`
- Model swap (`coding` $\leftrightarrow$ `nontech`) $\rightarrow$ `+2-3 sec`
- First token streaming $\rightarrow$ `2-3 sec`
