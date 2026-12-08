# Graph Report - hermes-tool  (2026-12-08)

## Corpus Check
- 62 files · ~39,195 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 735 nodes · 1462 edges · 51 communities (30 shown, 21 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 80 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4afe1642`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- generate_on_gpu_heavy
- app.py
- big_file_handler.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- DualModelManagerSafe
- neon_db.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- steps
- coding_model_cpu_only_v3.py
- big_code_endpoint
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- session_memory.py
- os
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- PinnedDocs
- fix_cutoff_speed_quality.py
- HfFolder
- ChatMessage
- Cutoff + Speed + Quality Fix (V5)
- CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye
- test_fix_all_v2_and_feedback_and_chat_ui
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- os
- .generate_verified_coding
- dual_model_manager_safe.py
- delete_session_memory
- test_codegen.py
- get
- test_codegen.py
- SessionState
- ._stream_prompt_tokens
- handle_chat
- Exit Code 139 (SIGSEGV) Fix — Safe Dual Model Manager
- Somi Fix V2 - Lagane ke steps (Hinglish, 10 minute)
- SETUP ORDER - Pehle Coding, Phir Non-tech
- test_safe_dual_manager_139_fix
- test_verified_coding_autofix_and_stream_continue
- DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only

## God Nodes (most connected - your core abstractions)
1. `handle_chat()` - 33 edges
2. `DualModelManagerSafe` - 24 edges
3. `check_syntax()` - 23 edges
4. `SessionState` - 21 edges
5. `chat_completions()` - 20 edges
6. `get()` - 19 edges
7. `run_big_code_workflow()` - 16 edges
8. `chat_upload_and_complete()` - 15 edges
9. `generate_code()` - 14 edges
10. `test_fix_all_v2_and_feedback_and_chat_ui()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `Components Added & Updated` --references--> `generate_code()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/codegen_service.py
- `3. V3 Fixes Jo Implement Kiye Gaye` --references--> `build_cpu_prompt()`  [INFERRED]
  CPU_ONLY_FAST_FIX.md → services/coding_model_cpu_only_v3.py
- `Implemented Fixes` --references--> `DualModelManagerSafe`  [INFERRED]
  FIX_EXIT_139_SEGFAULT.md → services/dual_model_manager_safe.py
- `Components Added & Updated` --references--> `build_autofix_prompt()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/fix_cutoff_speed_quality.py

## Import Cycles
- None detected.

## Communities (51 total, 21 thin omitted)

### Community 0 - "generate_on_gpu_heavy"
Cohesion: 0.18
Nodes (5): enforce_context_budget(), generate_on_gpu_heavy(), generate_on_zerogpu(), stream_on_cpu(), _zerogpu_startup()

### Community 1 - "app.py"
Cohesion: 0.16
Nodes (6): BigCodeRequest, ChatCompletionRequest, CodeGenRequest, DirectChatRequest, gradio_chat_fn(), health_check()

### Community 2 - "big_file_handler.py"
Cohesion: 0.15
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 4 - "ModelManager"
Cohesion: 0.13
Nodes (4): ModelManager, should_swap(), should_swap(), test_fast_config()

### Community 6 - "neon_db.py"
Cohesion: 0.12
Nodes (12): Neon Database kya hai? Kya fayda?, Neon Setup Steps, Saare Issue Fix + Neon Setup - Detail Guide, get_conn(), _get_database_url(), get_history(), get_stats(), init_db() (+4 more)

### Community 8 - "client_example.py"
Cohesion: 0.18
Nodes (13): get_client_headers(), print_separator(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup(), fetch_page_text() (+5 more)

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "coding_model_cpu_only_v3.py"
Cohesion: 0.06
Nodes (21): direct_chat_endpoint(), has(), make_key(), set(), 1. 326s / 389s Kyu Aa Raha Tha?, 2. CPU Ka Asli Limit, 3. V3 Fixes Jo Implement Kiye Gaye, CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes) (+13 more)

### Community 12 - "big_code_endpoint"
Cohesion: 0.11
Nodes (12): 2. Security (Zero Compromise), all_exception_handler(), big_code_endpoint(), block_scan(), _check_auth(), _check_rate(), feedback_endpoint(), generate_code_endpoint() (+4 more)

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.15
Nodes (10): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, get_from_cache() (+2 more)

### Community 15 - "extract_content_from_file"
Cohesion: 0.17
Nodes (11): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+3 more)

### Community 17 - "os"
Cohesion: 0.06
Nodes (26): Overview, Universal + Big Code Engine (5-Step Architecture), resolve_gateway_url(), Components Added & Updated, Final Coding Flow Fix — 8-Point Complete Pipeline, Implemented Pipeline, create_rag(), build_big_file_prompt() (+18 more)

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 26 - "fix_cutoff_speed_quality.py"
Cohesion: 0.13
Nodes (7): _v2_sampling_and_stops(), build_autofix_prompt(), build_continue_prompt(), build_prompt_v5(), get_generation_params(), resolve_max_tokens(), test_dual_model_manager()

### Community 29 - "Cutoff + Speed + Quality Fix (V5)"
Cohesion: 0.50
Nodes (3): 1. Teeno Issues Ka Root Cause, 2. Sirf 4 Targeted Fixes, Cutoff + Speed + Quality Fix (V5)

### Community 31 - "CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye"
Cohesion: 0.25
Nodes (7): CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye, PERFORMANCE:, ROUTER RULE:, STEP 1 - `requirements.txt` me ye rakho:, STEP 2 - Model download karo (Ek baar, har restart pe nahi):, STEP 3 - Load karo (CPU, 8 threads, 4096 ctx):, STEP 4 - Code generate karo (Max 128 tokens):

### Community 32 - "test_fix_all_v2_and_feedback_and_chat_ui"
Cohesion: 0.19
Nodes (4): _parse_history_lines(), build_qwen_prompt(), resolve_max_tokens_v2(), test_fix_all_v2_and_feedback_and_chat_ui()

### Community 33 - "FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)"
Cohesion: 0.29
Nodes (6): DAILY WORKFLOW (Isse karo, 227s nahi aayega):, EXPECTED TIME V2:, FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem), FIX V2 - Download Hi Mat Karo:, KYU 227s AAYA? (Is log se):, SECURITY - Bot Attack:

### Community 34 - "os"
Cohesion: 0.09
Nodes (16): lifespan(), lifespan(), _neon_session_prune_loop(), AB KYA HUA? - Logs Se Sach:, BEST ARCHITECTURE CPU V4 - First Response Bhi Fast - Warm Model Pool, BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:, EXPECTED TIME V4 KE BAAD:, WHY FIRST 301s, SECOND 11s? (+8 more)

### Community 35 - ".generate_verified_coding"
Cohesion: 0.21
Nodes (5): build_prompt(), generate_dual(), _run_raw_completion(), stream_dual(), detect_filename()

### Community 36 - "dual_model_manager_safe.py"
Cohesion: 0.18
Nodes (10): 16 Issues & Implemented Fixes, clean_special_leaks(), dedup_sources(), should_continue_nontech(), build_continue_prompt(), build_granite_prompt(), clean_coding_output(), clean_nontech_output() (+2 more)

### Community 39 - "test_codegen.py"
Cohesion: 0.06
Nodes (25): 1. Sahi Kaam (Correctness & Input Validation), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards (+17 more)

### Community 40 - "get"
Cohesion: 0.10
Nodes (12): feedback_counts(), get_session_memory(), list_active_sessions(), list_models(), root_view(), search_chats_endpoint(), serve_chat_v2_page(), serve_example_human_page() (+4 more)

### Community 41 - "test_codegen.py"
Cohesion: 0.21
Nodes (8): build_strict_cache_key(), check_frontend_ai_look(), is_blocked(), format_web_sources(), test_16_fixes_and_neon_db(), test_frontend_guard_buzzword(), test_frontend_guard_gradient(), test_security_middleware()

### Community 44 - "handle_chat"
Cohesion: 0.20
Nodes (10): chat_completions(), event_generator(), handle_chat(), sanitize_assistant_output(), Implemented Fixes, is_big_code_request(), format_history_for_route(), is_cache_enabled() (+2 more)

### Community 46 - "Somi Fix V2 - Lagane ke steps (Hinglish, 10 minute)"
Cohesion: 0.15
Nodes (12): 1. Exact cause - kyu non-tech break ho raha tha, 2. Files kahan daalo, 3. app.py me 4 jagah badlo, 3a. Import (top par), 3b. handle_chat() me - prompt build + max_tokens + cache key, 3c. Route ke hisab se prompt + stop + temp, 3d. Generate ke baad cleanup + auto-continue (NONTECH KE LIYE BHI), 3e. Feedback + Retry endpoints (app.py ke end par, Gradio ke paas) (+4 more)

### Community 50 - "test_safe_dual_manager_139_fix"
Cohesion: 0.29
Nodes (3): test_safe_dual_manager_139_fix(), __call__(), _run()

### Community 55 - "DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only"
Cohesion: 0.40
Nodes (4): ARCHITECTURE - 5 Layer, Dual Model, CPU Only:, DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only, EXPECTED TIME DUAL MODE CPU:, MODELS:

## Knowledge Gaps
- **21 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `session_memory.py`, `PinnedDocs`, `ChatMessage`, `.touch`?**
  _High betweenness centrality (0.088) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `handle_chat()` (e.g. with `search_both()` and `BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:`) actually correct?**
  _`handle_chat()` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.057) - this node is a cross-community bridge._
- **Should `ModelManager` be split into smaller, more focused modules?**
  _Cohesion score 0.13405797101449277 - nodes in this community are weakly interconnected._
- **Why does `handle_chat()` connect `handle_chat` to `generate_on_gpu_heavy`, `app.py`, `os`, `test_fix_all_v2_and_feedback_and_chat_ui`, `neon_db.py`, `test_codegen.py`, `get`, `client_example.py`, `test_codegen.py`, `coding_model_cpu_only_v3.py`, `os`, `DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only`, `fix_cutoff_speed_quality.py`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Should `DualModelManagerSafe` be split into smaller, more focused modules?**
  _Cohesion score 0.11956521739130435 - nodes in this community are weakly interconnected._