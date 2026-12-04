# SETUP ORDER - Pehle Coding, Phir Non-tech

## STEP 1 - CODING SETUP (Already Active):
1. File: `services/coding_model_cpu_only_v3.py` (`SanctumAI/granite-3b-code-instruct-GGUF`)
2. Test prompt: `Express me hello world API banao, Node 20, sirf code, 128 tokens`
3. PASS hai agar: `11-15 sec` me code aaye, pehla token `2-3 sec` me dikhe.

## STEP 2 - NON-TECH SETUP (Dual Model Active):
1. File: `services/dual_model_manager.py` (Coding Granite + Non-tech Qwen 1.5B with clean Swap)
2. Router logic in `app.py` (`handle_chat` & `chat_completions`):
   - `greeting` / `identity` $\rightarrow$ `<1ms` template
   - `is_coding(prompt)` $\rightarrow$ `want = 'coding'` (Granite 3B, `temp=0.2`)
   - Baaki sab $\rightarrow$ `want = 'nontech'` (Qwen 1.5B, `temp=0.4`, Hinglish concise answer)
3. Cache key separated by model (`f"{want}|{msg}"`), taaki coding aur non-tech responses mix na hon.
4. Test prompt: `Delhi me ghumne ke liye 3 achhi jagah batao, short me`
5. PASS hai agar: Coding-Only template ke bajaye asli Hinglish jawab aaye (`8-12 sec`).
