# Graph Report - hermes-tool  (2026-12-05)

## Corpus Check
- 49 files · ~26,363 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 540 nodes · 958 edges · 39 communities (21 shown, 18 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 51 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1df08ecd`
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
- handle_chat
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
- format_dataframe_to_markdown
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

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `handle_chat()` - 20 edges
3. `DualModelManagerSafe` - 17 edges
4. `chat_upload_and_complete()` - 15 edges
5. `chat_completions()` - 14 edges
6. `get()` - 14 edges
7. `extract_content_from_file()` - 12 edges
8. `PinnedDocRef` - 12 edges
9. `generate_code()` - 12 edges
10. `Implemented Fixes` - 12 edges

## Surprising Connections (you probably didn't know these)
- `3. V3 Fixes Jo Implement Kiye Gaye` --references--> `build_cpu_prompt()`  [INFERRED]
  CPU_ONLY_FAST_FIX.md → services/coding_model_cpu_only_v3.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `2. Security (Zero Compromise)` --references--> `mask_sensitive()`  [INFERRED]
  .ai-rules.md → services/guardrails.py
- `Implemented Fixes` --references--> `keep_warm_loop()`  [INFERRED]
  FIX_EXIT_139_SEGFAULT.md → services/warmup_fix_v4.py
- `Why Exit Code 139 Occurred` --references--> `close()`  [INFERRED]
  FIX_EXIT_139_SEGFAULT.md → tests/test_codegen.py

## Import Cycles
- None detected.

## Communities (39 total, 18 thin omitted)

### Community 0 - "generate_on_gpu_heavy"
Cohesion: 0.22
Nodes (4): enforce_context_budget(), generate_on_gpu_heavy(), stream_on_cpu(), _zerogpu_startup()

### Community 1 - "app.py"
Cohesion: 0.12
Nodes (12): 2. Security (Zero Compromise), ChatCompletionRequest, _check_auth(), _check_rate(), CodeGenRequest, DirectChatRequest, generate_code_endpoint(), gradio_chat_fn() (+4 more)

### Community 2 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "DualModelManagerSafe"
Cohesion: 0.06
Nodes (15): Exit Code 139 (SIGSEGV) Fix — Safe Dual Model Manager, Implemented Fixes, Why Exit Code 139 Occurred, build_prompt(), DualModelManagerSafe, _producer(), generate_dual(), stream_dual() (+7 more)

### Community 6 - "test_codegen.py"
Cohesion: 0.06
Nodes (31): 1. Sahi Kaam (Correctness & Input Validation), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards (+23 more)

### Community 8 - "client_example.py"
Cohesion: 0.35
Nodes (8): get_client_headers(), print_separator(), resolve_gateway_url(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "handle_chat"
Cohesion: 0.06
Nodes (29): chat_completions(), event_generator(), direct_chat_endpoint(), generate_on_zerogpu(), get_session_memory(), handle_chat(), list_active_sessions(), list_models() (+21 more)

### Community 12 - "block_scan"
Cohesion: 0.25
Nodes (3): all_exception_handler(), block_scan(), root_view()

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.16
Nodes (9): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, save_to_cache() (+1 more)

### Community 15 - "extract_content_from_file"
Cohesion: 0.22
Nodes (10): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+2 more)

### Community 17 - "RouteResult"
Cohesion: 0.17
Nodes (3): is_coding(), is_greeting(), RouteResult

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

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

## Knowledge Gaps
- **18 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `session_memory.py`, `PinnedDocs`, `ChatMessage`, `.touch`?**
  _High betweenness centrality (0.119) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1225296442687747 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.076) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `handle_chat()` (e.g. with `BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:` and `ARCHITECTURE - 5 Layer, Dual Model, CPU Only:`) actually correct?**
  _`handle_chat()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Should `DualModelManagerSafe` be split into smaller, more focused modules?**
  _Cohesion score 0.059506531204644414 - nodes in this community are weakly interconnected._