# Graph Report - hermes-tool  (2026-12-07)

## Corpus Check
- 58 files · ~37,087 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 687 nodes · 1339 edges · 51 communities (30 shown, 21 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 72 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4f04a17d`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- generate_on_gpu_heavy
- app.py
- big_file_handler.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- DualModelManagerSafe
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- steps
- coding_model_cpu_only_v3.py
- Production AI Rules - Somi Code Generation Standards
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- session_memory.py
- big_code_engine.py
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- PinnedDocs
- dual_model_manager_safe.py
- HfFolder
- Cutoff + Speed + Quality Fix (V5)
- CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye
- dual_model_manager_safe.py
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- os
- Components Added & Updated
- os
- delete_session_memory
- test_codegen.py
- get
- detect_target_language
- SessionState
- rag_processing.py
- handle_chat
- RouteResult
- Somi Fix V2 - Lagane ke steps (Hinglish, 10 minute)
- build_continue_prompt
- test_safe_dual_manager_139_fix
- test_verified_coding_autofix_and_stream_continue
- DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only

## God Nodes (most connected - your core abstractions)
1. `handle_chat()` - 30 edges
2. `DualModelManagerSafe` - 24 edges
3. `check_syntax()` - 23 edges
4. `SessionState` - 21 edges
5. `chat_completions()` - 18 edges
6. `get()` - 17 edges
7. `run_big_code_workflow()` - 16 edges
8. `chat_upload_and_complete()` - 15 edges
9. `generate_code()` - 14 edges
10. `test_fix_all_v2_and_feedback_and_chat_ui()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `Components Added & Updated` --references--> `extract_code_block()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/code_validator.py
- `Overview` --references--> `check_syntax()`  [INFERRED]
  BIG_CODE_UNIVERSAL_ENGINE.md → services/code_validator.py
- `Components Added & Updated` --references--> `check_syntax()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/code_validator.py
- `Components Added & Updated` --references--> `generate_code()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/codegen_service.py

## Import Cycles
- None detected.

## Communities (51 total, 21 thin omitted)

### Community 0 - "generate_on_gpu_heavy"
Cohesion: 0.18
Nodes (5): enforce_context_budget(), generate_on_gpu_heavy(), generate_on_zerogpu(), stream_on_cpu(), _zerogpu_startup()

### Community 1 - "app.py"
Cohesion: 0.10
Nodes (12): ChatCompletionRequest, CodeGenRequest, DirectChatRequest, feedback_counts(), feedback_endpoint(), gradio_chat_fn(), health_check(), _run_warmup() (+4 more)

### Community 2 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "DualModelManagerSafe"
Cohesion: 0.13
Nodes (5): Exit Code 139 (SIGSEGV) Fix — Safe Dual Model Manager, Implemented Fixes, Why Exit Code 139 Occurred, DualModelManagerSafe, _producer()

### Community 8 - "client_example.py"
Cohesion: 0.18
Nodes (13): get_client_headers(), print_separator(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup(), fetch_page_text() (+5 more)

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "coding_model_cpu_only_v3.py"
Cohesion: 0.14
Nodes (13): 1. 326s / 389s Kyu Aa Raha Tha?, 2. CPU Ka Asli Limit, 3. V3 Fixes Jo Implement Kiye Gaye, CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes), handle_coding_direct_cpu(), build_cpu_prompt(), generate_code(), _get_async_lock() (+5 more)

### Community 12 - "Production AI Rules - Somi Code Generation Standards"
Cohesion: 0.09
Nodes (18): 1. Sahi Kaam (Correctness & Input Validation), 2. Security (Zero Compromise), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD (+10 more)

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.16
Nodes (9): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, save_to_cache() (+1 more)

### Community 15 - "extract_content_from_file"
Cohesion: 0.17
Nodes (11): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+3 more)

### Community 17 - "big_code_engine.py"
Cohesion: 0.12
Nodes (11): Overview, Universal + Big Code Engine (5-Step Architecture), build_big_file_prompt(), build_project_plan_prompt(), _fallback_plan(), format_project_markdown(), parse_file_plan(), run_big_code_workflow() (+3 more)

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 26 - "dual_model_manager_safe.py"
Cohesion: 0.12
Nodes (12): build_prompt(), generate_dual(), _run_raw_completion(), stream_dual(), _stream_raw_completion(), _v2_sampling_and_stops(), build_granite_prompt(), detect_filename() (+4 more)

### Community 29 - "Cutoff + Speed + Quality Fix (V5)"
Cohesion: 0.50
Nodes (3): 1. Teeno Issues Ka Root Cause, 2. Sirf 4 Targeted Fixes, Cutoff + Speed + Quality Fix (V5)

### Community 31 - "CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye"
Cohesion: 0.25
Nodes (7): CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye, PERFORMANCE:, ROUTER RULE:, STEP 1 - `requirements.txt` me ye rakho:, STEP 2 - Model download karo (Ek baar, har restart pe nahi):, STEP 3 - Load karo (CPU, 8 threads, 4096 ctx):, STEP 4 - Code generate karo (Max 128 tokens):

### Community 32 - "dual_model_manager_safe.py"
Cohesion: 0.15
Nodes (8): _parse_history_lines(), build_continue_prompt(), build_qwen_prompt(), clean_coding_output(), clean_nontech_output(), filename_comment(), is_truncated_v2(), test_fix_all_v2_and_feedback_and_chat_ui()

### Community 33 - "FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)"
Cohesion: 0.29
Nodes (6): DAILY WORKFLOW (Isse karo, 227s nahi aayega):, EXPECTED TIME V2:, FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem), FIX V2 - Download Hi Mat Karo:, KYU 227s AAYA? (Is log se):, SECURITY - Bot Attack:

### Community 34 - "os"
Cohesion: 0.10
Nodes (15): lifespan(), lifespan(), AB KYA HUA? - Logs Se Sach:, BEST ARCHITECTURE CPU V4 - First Response Bhi Fast - Warm Model Pool, BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:, EXPECTED TIME V4 KE BAAD:, WHY FIRST 301s, SECOND 11s?, CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE) (+7 more)

### Community 35 - "Components Added & Updated"
Cohesion: 0.16
Nodes (9): Components Added & Updated, Final Coding Flow Fix — 8-Point Complete Pipeline, Implemented Pipeline, check_brackets(), detect_language(), is_code_truncated(), stitch_continuation(), build_autofix_prompt() (+1 more)

### Community 36 - "os"
Cohesion: 0.20
Nodes (3): resolve_gateway_url(), check_syntax(), _run_syntax_cmd()

### Community 39 - "test_codegen.py"
Cohesion: 0.07
Nodes (23): CodeGenRequest, handle_generate_code(), generate_code(), _validate(), should_swap(), generate_fast(), check_frontend_ai_look(), check_code() (+15 more)

### Community 40 - "get"
Cohesion: 0.10
Nodes (11): get_session_memory(), list_active_sessions(), list_models(), serve_chat_v2_page(), serve_example_human_page(), web_search_get(), get(), get_from_cache() (+3 more)

### Community 41 - "detect_target_language"
Cohesion: 0.50
Nodes (3): detect_target_language(), get_universal_coding_system_prompt(), test_universal_templates_and_validators()

### Community 44 - "handle_chat"
Cohesion: 0.15
Nodes (13): chat_completions(), event_generator(), direct_chat_endpoint(), handle_chat(), sanitize_assistant_output(), identify_message(), is_big_code_request(), get_cache_key() (+5 more)

### Community 45 - "RouteResult"
Cohesion: 0.17
Nodes (3): is_coding(), is_greeting(), RouteResult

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

- **Why does `SessionState` connect `SessionState` to `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `session_memory.py`, `PinnedDocs`, `.add_message`, `.touch`?**
  _High betweenness centrality (0.093) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `handle_chat()` (e.g. with `search_both()` and `BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:`) actually correct?**
  _`handle_chat()` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09788359788359788 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `check_syntax()` (e.g. with `Overview` and `Components Added & Updated`) actually correct?**
  _`check_syntax()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Should `DualModelManagerSafe` be split into smaller, more focused modules?**
  _Cohesion score 0.12554112554112554 - nodes in this community are weakly interconnected._