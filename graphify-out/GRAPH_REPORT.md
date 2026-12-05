# Graph Report - hermes-tool  (2026-12-05)

## Corpus Check
- 51 files · ~28,582 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 583 nodes · 1060 edges · 45 communities (27 shown, 18 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 64 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c829711b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- generate_on_gpu_heavy
- app.py
- big_file_handler.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- DualModelManagerSafe
- test_codegen.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- steps
- coding_model_cpu_only_v3.py
- block_scan
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- session_memory.py
- RouteResult
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- PinnedDocs
- dual_model_manager_safe.py
- HfFolder
- ChatMessage
- Cutoff + Speed + Quality Fix (V5)
- CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye
- SessionState
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- os
- CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)
- DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only
- delete_session_memory
- codegen_service.py
- handle_chat
- get
- cache_manager.py
- identify_message
- construct_chatml_prompt

## God Nodes (most connected - your core abstractions)
1. `handle_chat()` - 21 edges
2. `DualModelManagerSafe` - 21 edges
3. `SessionState` - 21 edges
4. `check_syntax()` - 18 edges
5. `chat_completions()` - 15 edges
6. `chat_upload_and_complete()` - 15 edges
7. `Components Added & Updated` - 15 edges
8. `get()` - 14 edges
9. `generate_code()` - 14 edges
10. `extract_content_from_file()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `3. V3 Fixes Jo Implement Kiye Gaye` --references--> `build_cpu_prompt()`  [INFERRED]
  CPU_ONLY_FAST_FIX.md → services/coding_model_cpu_only_v3.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `Components Added & Updated` --references--> `generate_code()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/codegen_service.py
- `2. Security (Zero Compromise)` --references--> `mask_sensitive()`  [INFERRED]
  .ai-rules.md → services/guardrails.py
- `Implemented Fixes` --references--> `keep_warm_loop()`  [INFERRED]
  FIX_EXIT_139_SEGFAULT.md → services/warmup_fix_v4.py

## Import Cycles
- None detected.

## Communities (45 total, 18 thin omitted)

### Community 0 - "generate_on_gpu_heavy"
Cohesion: 0.18
Nodes (5): enforce_context_budget(), generate_on_gpu_heavy(), generate_on_zerogpu(), stream_on_cpu(), _zerogpu_startup()

### Community 1 - "app.py"
Cohesion: 0.13
Nodes (10): 2. Security (Zero Compromise), ChatCompletionRequest, _check_auth(), _check_rate(), CodeGenRequest, DirectChatRequest, generate_code_endpoint(), health_check() (+2 more)

### Community 2 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "DualModelManagerSafe"
Cohesion: 0.06
Nodes (10): Exit Code 139 (SIGSEGV) Fix — Safe Dual Model Manager, Implemented Fixes, Why Exit Code 139 Occurred, DualModelManagerSafe, _producer(), test_safe_dual_manager_139_fix(), __call__(), _run() (+2 more)

### Community 6 - "test_codegen.py"
Cohesion: 0.09
Nodes (24): 1. Sahi Kaam (Correctness & Input Validation), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards (+16 more)

### Community 8 - "client_example.py"
Cohesion: 0.35
Nodes (8): get_client_headers(), print_separator(), resolve_gateway_url(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "coding_model_cpu_only_v3.py"
Cohesion: 0.19
Nodes (9): handle_coding_direct_cpu(), build_cpu_prompt(), generate_code(), _get_async_lock(), get_coding_model(), get_coding_model_cpu(), is_coding(), stream_code_cpu() (+1 more)

### Community 12 - "block_scan"
Cohesion: 0.25
Nodes (3): all_exception_handler(), block_scan(), root_view()

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.20
Nodes (8): chat_upload_and_complete(), _local_caller(), extract_file_endpoint(), generate_on_cpu(), warmup_post(), get_from_cache(), save_to_cache(), check_file()

### Community 15 - "extract_content_from_file"
Cohesion: 0.17
Nodes (11): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+3 more)

### Community 17 - "RouteResult"
Cohesion: 0.17
Nodes (3): is_coding(), is_greeting(), RouteResult

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 26 - "dual_model_manager_safe.py"
Cohesion: 0.07
Nodes (20): Components Added & Updated, Final Coding Flow Fix — 8-Point Complete Pipeline, Implemented Pipeline, check_brackets(), check_syntax(), detect_language(), extract_code_block(), is_code_truncated() (+12 more)

### Community 29 - "Cutoff + Speed + Quality Fix (V5)"
Cohesion: 0.50
Nodes (3): 1. Teeno Issues Ka Root Cause, 2. Sirf 4 Targeted Fixes, Cutoff + Speed + Quality Fix (V5)

### Community 31 - "CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye"
Cohesion: 0.25
Nodes (7): CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye, PERFORMANCE:, ROUTER RULE:, STEP 1 - `requirements.txt` me ye rakho:, STEP 2 - Model download karo (Ek baar, har restart pe nahi):, STEP 3 - Load karo (CPU, 8 threads, 4096 ctx):, STEP 4 - Code generate karo (Max 128 tokens):

### Community 33 - "FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)"
Cohesion: 0.29
Nodes (6): DAILY WORKFLOW (Isse karo, 227s nahi aayega):, EXPECTED TIME V2:, FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem), FIX V2 - Download Hi Mat Karo:, KYU 227s AAYA? (Is log se):, SECURITY - Bot Attack:

### Community 34 - "os"
Cohesion: 0.09
Nodes (16): lifespan(), lifespan(), AB KYA HUA? - Logs Se Sach:, BEST ARCHITECTURE CPU V4 - First Response Bhi Fast - Warm Model Pool, BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:, EXPECTED TIME V4 KE BAAD:, WHY FIRST 301s, SECOND 11s?, CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE) (+8 more)

### Community 35 - "CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)"
Cohesion: 0.40
Nodes (4): 1. 326s / 389s Kyu Aa Raha Tha?, 2. CPU Ka Asli Limit, 3. V3 Fixes Jo Implement Kiye Gaye, CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)

### Community 36 - "DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only"
Cohesion: 0.40
Nodes (4): ARCHITECTURE - 5 Layer, Dual Model, CPU Only:, DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only, EXPECTED TIME DUAL MODE CPU:, MODELS:

### Community 39 - "codegen_service.py"
Cohesion: 0.12
Nodes (7): CodeGenRequest, handle_generate_code(), generate_code(), generate_fast(), MockModel, MockModelManager, run_async_tests()

### Community 40 - "handle_chat"
Cohesion: 0.19
Nodes (9): chat_completions(), event_generator(), gradio_chat_fn(), handle_chat(), sanitize_assistant_output(), resolve_max_tokens(), SETUP ORDER - Pehle Coding, Phir Non-tech, STEP 1 - CODING SETUP (Already Active): (+1 more)

### Community 41 - "get"
Cohesion: 0.20
Nodes (5): get_session_memory(), list_active_sessions(), list_models(), serve_example_human_page(), get()

### Community 43 - "identify_message"
Cohesion: 0.33
Nodes (3): direct_chat_endpoint(), has(), identify_message()

### Community 44 - "construct_chatml_prompt"
Cohesion: 0.40
Nodes (3): construct_chatml_prompt(), get_default_system_prompt(), Message

## Knowledge Gaps
- **18 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `session_memory.py`, `PinnedDocs`, `ChatMessage`, `.touch`?**
  _High betweenness centrality (0.109) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `handle_chat()` (e.g. with `BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:` and `ARCHITECTURE - 5 Layer, Dual Model, CPU Only:`) actually correct?**
  _`handle_chat()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Are the 2 inferred relationships involving `check_syntax()` (e.g. with `Components Added & Updated` and `.generate_verified_coding()`) actually correct?**
  _`check_syntax()` has 2 INFERRED edges - model-reasoned connections that need verification._