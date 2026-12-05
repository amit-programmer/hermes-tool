# Exit Code 139 (SIGSEGV) Fix — Safe Dual Model Manager

## Why Exit Code 139 Occurred

`Exit Code 139` is `SIGSEGV` (Segmentation Fault) inside the `llama-cpp-python` C++ engine (`llama.cpp`), which bypasses Python `try/except` handlers and terminates the Space container.

Based on the Space logs (`DualModel loaded` -> `AutoPing` / `KeepWarm` -> `POST /v1/chat/completions` -> `Exit 139`):

1. **Concurrent `llama_cpp.Llama` execution:** `llama.cpp` contexts/models are not thread-safe. Background Keep-Warm / `/v1/warmup` ticks and concurrent `/v1/chat/completions` or Gradio requests invoked `llm(...)` on the same C++ instance simultaneously, corrupting KV-cache/heap memory.
2. **Unsafe `del self.current` swap:** Unloading a loaded `Llama` object via `del self.current` without closing its C++ resources (`close()`) or synchronizing with an active generation lock caused use-after-free crashes.
3. **High CPU/Memory pressure (`n_batch=512`, `threads=8`):** On CPU containers running FastAPI + Gradio alongside a 2.1GB GGUF model, `n_batch=512` and 8 threads increased memory fragmentation and peak allocation spikes during prompt evaluation.

---

## Implemented Fixes

1. **Unified Lazy Generation Lock (`_gen_lock`):**
   - `DualModelManagerSafe` (`services/dual_model_manager_safe.py`) serializes all model loads, swaps, synchronous/async generations (`generate_safe`), token streams (`stream_safe`), and warmups (`warm`) behind one shared `asyncio.Lock`.
   - `keep_warm_loop` (`services/warmup_fix_v4.py`) checks `dual_manager.is_busy` and skips warm ticks whenever user inference or loading is already active.
2. **Safe Model Unload (`close()` + `gc.collect()`):**
   - `_unload_current_sync()` explicitly invokes `self.current.close()` (when present) before `del self.current` and `gc.collect()` while holding `_gen_lock`.
   - Applied identically in `ModelManager._load_sync()` (`model_manager.py`).
3. **Stable CPU Inference Parameters:**
   - Updated defaults across `services/dual_model_manager_safe.py`, `services/fast_config.py`, `services/coding_model_cpu_only_v3.py`, and `app.py` (`generate_on_gpu_heavy`) to `n_ctx=2048`, `n_batch=128`, and `n_threads <= 4`.
4. **End-to-End Safe Endpoint Wiring:**
   - `app.py` routes `handle_chat` through `safe_dual_manager.generate_safe(...)` and `chat_completions` streaming through `safe_dual_manager.stream_safe(...)` so the generation lock remains held for the entire stream lifetime.
