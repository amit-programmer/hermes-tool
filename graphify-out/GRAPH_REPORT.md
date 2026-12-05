# Graph Report - hermes-tool  (2026-12-05)

## Corpus Check
- 54 files · ~31,416 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 621 nodes · 1164 edges · 46 communities (26 shown, 20 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 68 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0e4ffa7d`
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
- big_code_endpoint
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
- ChatMessage
- Cutoff + Speed + Quality Fix (V5)
- SessionState
- CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye
- ChatMemory
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- os
- Components Added & Updated
- os
- delete_session_memory
- codegen_service.py
- handle_chat
- is_blocked
- rag_processing.py
- Final Coding Flow Fix — 8-Point Complete Pipeline

## God Nodes (most connected - your core abstractions)
1. `handle_chat()` - 24 edges
2. `check_syntax()` - 23 edges
3. `DualModelManagerSafe` - 22 edges
4. `SessionState` - 21 edges
5. `chat_completions()` - 16 edges
6. `run_big_code_workflow()` - 16 edges
7. `chat_upload_and_complete()` - 15 edges
8. `get()` - 14 edges
9. `generate_code()` - 14 edges
10. `Components Added & Updated` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Components Added & Updated` --references--> `extract_code_block()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/code_validator.py
- `Components Added & Updated` --references--> `detect_language()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/code_validator.py
- `Overview` --references--> `check_syntax()`  [INFERRED]
  BIG_CODE_UNIVERSAL_ENGINE.md → services/code_validator.py
- `Components Added & Updated` --references--> `check_syntax()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/code_validator.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py

## Import Cycles
- None detected.

## Communities (46 total, 20 thin omitted)

### Community 0 - "generate_on_gpu_heavy"
Cohesion: 0.18
Nodes (5): enforce_context_budget(), generate_on_gpu_heavy(), generate_on_zerogpu(), stream_on_cpu(), _zerogpu_startup()

### Community 1 - "app.py"
Cohesion: 0.18
Nodes (4): health_check(), _run_warmup(), warmup_get(), warmup_post()

### Community 2 - "big_file_handler.py"
Cohesion: 0.15
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 4 - "ModelManager"
Cohesion: 0.13
Nodes (4): ModelManager, should_swap(), should_swap(), test_fast_config()

### Community 5 - "DualModelManagerSafe"
Cohesion: 0.06
Nodes (7): DualModelManagerSafe, _producer(), test_safe_dual_manager_139_fix(), __call__(), _run(), test_verified_coding_autofix_and_stream_continue(), __call__()

### Community 6 - "test_codegen.py"
Cohesion: 0.26
Nodes (9): resolve_gateway_url(), check_frontend_ai_look(), check_code(), mask_sensitive(), test_frontend_guard_buzzword(), test_frontend_guard_gradient(), test_guardrail_console(), test_guardrail_hardcoded() (+1 more)

### Community 8 - "client_example.py"
Cohesion: 0.45
Nodes (7): get_client_headers(), print_separator(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "coding_model_cpu_only_v3.py"
Cohesion: 0.08
Nodes (17): 1. 326s / 389s Kyu Aa Raha Tha?, 2. CPU Ka Asli Limit, 3. V3 Fixes Jo Implement Kiye Gaye, CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes), handle_coding_direct_cpu(), identify_message(), is_coding(), is_greeting() (+9 more)

### Community 12 - "big_code_endpoint"
Cohesion: 0.14
Nodes (12): 2. Security (Zero Compromise), all_exception_handler(), big_code_endpoint(), BigCodeRequest, ChatCompletionRequest, _check_auth(), _check_rate(), CodeGenRequest (+4 more)

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.16
Nodes (9): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, save_to_cache() (+1 more)

### Community 15 - "extract_content_from_file"
Cohesion: 0.17
Nodes (11): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+3 more)

### Community 17 - "big_code_engine.py"
Cohesion: 0.10
Nodes (14): Overview, Universal + Big Code Engine (5-Step Architecture), build_big_file_prompt(), build_project_plan_prompt(), _fallback_plan(), format_project_markdown(), parse_file_plan(), run_big_code_workflow() (+6 more)

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 26 - "dual_model_manager_safe.py"
Cohesion: 0.16
Nodes (8): build_prompt(), generate_dual(), _run_raw_completion(), stream_dual(), _stream_raw_completion(), build_prompt_v5(), get_generation_params(), test_dual_model_manager()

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
Cohesion: 0.10
Nodes (15): lifespan(), lifespan(), AB KYA HUA? - Logs Se Sach:, BEST ARCHITECTURE CPU V4 - First Response Bhi Fast - Warm Model Pool, BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:, EXPECTED TIME V4 KE BAAD:, WHY FIRST 301s, SECOND 11s?, CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE) (+7 more)

### Community 35 - "Components Added & Updated"
Cohesion: 0.19
Nodes (7): Components Added & Updated, check_brackets(), is_code_truncated(), stitch_continuation(), build_autofix_prompt(), build_continue_prompt(), test_code_validator_and_continue()

### Community 36 - "os"
Cohesion: 0.28
Nodes (3): check_syntax(), detect_language(), _run_syntax_cmd()

### Community 39 - "codegen_service.py"
Cohesion: 0.07
Nodes (19): 1. Sahi Kaam (Correctness & Input Validation), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards (+11 more)

### Community 40 - "handle_chat"
Cohesion: 0.06
Nodes (26): chat_completions(), event_generator(), get_session_memory(), gradio_chat_fn(), handle_chat(), list_active_sessions(), list_models(), sanitize_assistant_output() (+18 more)

### Community 41 - "is_blocked"
Cohesion: 0.29
Nodes (3): block_scan(), is_blocked(), test_security_middleware()

## Knowledge Gaps
- **20 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `ChatMemory`, `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `.to_dict`, `session_memory.py`, `PinnedDocs`, `ChatMessage`?**
  _High betweenness centrality (0.103) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `handle_chat()` (e.g. with `BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:` and `Overview`) actually correct?**
  _`handle_chat()` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.068) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `check_syntax()` (e.g. with `Overview` and `Components Added & Updated`) actually correct?**
  _`check_syntax()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Should `ModelManager` be split into smaller, more focused modules?**
  _Cohesion score 0.13405797101449277 - nodes in this community are weakly interconnected._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._