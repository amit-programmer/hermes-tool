# Graph Report - hermes-tool  (2026-12-13)

## Corpus Check
- 68 files · ~47,697 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 5 file(s) not represented in the graph (top: (none) 3, .example 1, .css 1)

## Summary
- 825 nodes · 1716 edges · 46 communities (31 shown, 15 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 81 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `476ee750`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Implemented Fixes
- app.py
- big_file_handler.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- DualModelManagerSafe
- notes_store.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- steps
- RouteResult
- big_code_endpoint
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- os
- os
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- PinnedDocs
- dual_model_manager_safe.py
- test_5_pipeline_fixes
- ChatMessage
- Cutoff + Speed + Quality Fix (V5)
- refreshActions
- CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye
- Components Added & Updated
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- os
- DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only
- router.py
- Production AI Rules - Somi Code Generation Standards
- test_codegen.py
- get
- test_codegen.py
- SETUP ORDER - Pehle Coding, Phir Non-tech
- SessionState
- handle_chat
- Somi Fix V2 - Lagane ke steps (Hinglish, 10 minute)

## God Nodes (most connected - your core abstractions)
1. `handle_chat()` - 40 edges
2. `DualModelManagerSafe` - 26 edges
3. `check_syntax()` - 23 edges
4. `chat_completions()` - 22 edges
5. `get()` - 21 edges
6. `SessionState` - 21 edges
7. `run_big_code_workflow()` - 16 edges
8. `chat_upload_and_complete()` - 15 edges
9. `identify_message()` - 14 edges
10. `generate_code()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Overview` --references--> `check_syntax()`  [INFERRED]
  BIG_CODE_UNIVERSAL_ENGINE.md → services/code_validator.py
- `Components Added & Updated` --references--> `check_syntax()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/code_validator.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `Components Added & Updated` --references--> `generate_code()`  [INFERRED]
  FINAL_CODING_FLOW_FIX.md → services/codegen_service.py
- `3. V3 Fixes Jo Implement Kiye Gaye` --references--> `build_cpu_prompt()`  [INFERRED]
  CPU_ONLY_FAST_FIX.md → services/coding_model_cpu_only_v3.py

## Import Cycles
- None detected.

## Communities (46 total, 15 thin omitted)

### Community 0 - "Implemented Fixes"
Cohesion: 0.12
Nodes (8): enforce_context_budget(), generate_on_gpu_heavy(), generate_on_zerogpu(), stream_on_cpu(), _zerogpu_startup(), Exit Code 139 (SIGSEGV) Fix — Safe Dual Model Manager, Implemented Fixes, Why Exit Code 139 Occurred

### Community 1 - "app.py"
Cohesion: 0.11
Nodes (9): BigCodeRequest, ChatCompletionRequest, CodeGenRequest, delete_session_memory(), DirectChatRequest, gradio_chat_fn(), HfFolder, root_view() (+1 more)

### Community 2 - "big_file_handler.py"
Cohesion: 0.14
Nodes (5): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file(), extract_pdf_text()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 4 - "ModelManager"
Cohesion: 0.13
Nodes (4): ModelManager, should_swap(), should_swap(), test_fast_config()

### Community 5 - "DualModelManagerSafe"
Cohesion: 0.06
Nodes (7): DualModelManagerSafe, _producer(), test_safe_dual_manager_139_fix(), __call__(), _run(), test_verified_coding_autofix_and_stream_continue(), __call__()

### Community 6 - "notes_store.py"
Cohesion: 0.12
Nodes (12): Neon Database kya hai? Kya fayda?, Neon Setup Steps, Saare Issue Fix + Neon Setup - Detail Guide, get_conn(), _get_database_url(), get_history(), get_stats(), init_db() (+4 more)

### Community 8 - "client_example.py"
Cohesion: 0.21
Nodes (12): get_client_headers(), print_separator(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup(), render_note_html() (+4 more)

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 12 - "big_code_endpoint"
Cohesion: 0.11
Nodes (13): 2. Security (Zero Compromise), all_exception_handler(), big_code_endpoint(), _check_auth(), _check_rate(), create_note_endpoint(), feedback_endpoint(), generate_code_endpoint() (+5 more)

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.12
Nodes (9): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, save_to_cache() (+1 more)

### Community 15 - "extract_content_from_file"
Cohesion: 0.09
Nodes (15): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+7 more)

### Community 16 - "os"
Cohesion: 0.16
Nodes (5): resolve_gateway_url(), create_rag(), check_syntax(), detect_language(), _run_syntax_cmd()

### Community 17 - "os"
Cohesion: 0.11
Nodes (13): Overview, Universal + Big Code Engine (5-Step Architecture), build_big_file_prompt(), build_project_plan_prompt(), _fallback_plan(), format_project_markdown(), parse_file_plan(), run_big_code_workflow() (+5 more)

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 26 - "dual_model_manager_safe.py"
Cohesion: 0.09
Nodes (14): build_prompt(), generate_dual(), _parse_history_lines(), _run_raw_completion(), stream_dual(), _stream_raw_completion(), _v2_sampling_and_stops(), build_granite_prompt() (+6 more)

### Community 27 - "test_5_pipeline_fixes"
Cohesion: 0.15
Nodes (6): detect_filename(), build_granite_prompt_v3(), detect_language(), expected_filename(), is_bad_coding_output(), get_template()

### Community 29 - "Cutoff + Speed + Quality Fix (V5)"
Cohesion: 0.50
Nodes (3): 1. Teeno Issues Ka Root Cause, 2. Sirf 4 Targeted Fixes, Cutoff + Speed + Quality Fix (V5)

### Community 30 - "refreshActions"
Cohesion: 0.61
Nodes (7): findFollowingBot(), findPrecedingPrompt(), getSessionId(), getText(), isUserMsg(), refreshActions(), regenerateReply()

### Community 31 - "CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye"
Cohesion: 0.25
Nodes (7): CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye, PERFORMANCE:, ROUTER RULE:, STEP 1 - `requirements.txt` me ye rakho:, STEP 2 - Model download karo (Ek baar, har restart pe nahi):, STEP 3 - Load karo (CPU, 8 threads, 4096 ctx):, STEP 4 - Code generate karo (Max 128 tokens):

### Community 32 - "Components Added & Updated"
Cohesion: 0.18
Nodes (8): Components Added & Updated, Final Coding Flow Fix — 8-Point Complete Pipeline, Implemented Pipeline, check_brackets(), extract_code_block(), is_code_truncated(), stitch_continuation(), test_code_validator_and_continue()

### Community 33 - "FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)"
Cohesion: 0.29
Nodes (6): DAILY WORKFLOW (Isse karo, 227s nahi aayega):, EXPECTED TIME V2:, FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem), FIX V2 - Download Hi Mat Karo:, KYU 227s AAYA? (Is log se):, SECURITY - Bot Attack:

### Community 34 - "os"
Cohesion: 0.06
Nodes (29): lifespan(), lifespan(), _neon_session_prune_loop(), AB KYA HUA? - Logs Se Sach:, BEST ARCHITECTURE CPU V4 - First Response Bhi Fast - Warm Model Pool, BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:, EXPECTED TIME V4 KE BAAD:, WHY FIRST 301s, SECOND 11s? (+21 more)

### Community 35 - "DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only"
Cohesion: 0.40
Nodes (4): ARCHITECTURE - 5 Layer, Dual Model, CPU Only:, DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only, EXPECTED TIME DUAL MODE CPU:, MODELS:

### Community 38 - "Production AI Rules - Somi Code Generation Standards"
Cohesion: 0.25
Nodes (7): 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards

### Community 39 - "test_codegen.py"
Cohesion: 0.06
Nodes (20): CodeGenRequest, handle_generate_code(), estimate_tokens(), generate_code(), generate_fast(), _detect_good_style_hint(), record_session_guidance(), save_feedback() (+12 more)

### Community 40 - "get"
Cohesion: 0.06
Nodes (18): feedback_counts(), get_session_memory(), health_check(), list_active_sessions(), list_models(), search_chats_endpoint(), serve_chat_v2_page(), serve_example_human_page() (+10 more)

### Community 41 - "test_codegen.py"
Cohesion: 0.06
Nodes (37): 1. Sahi Kaam (Correctness & Input Validation), block_scan(), 16 Issues & Implemented Fixes, is_coding(), _validate(), build_strict_cache_key(), clean_special_leaks(), dedup_sources() (+29 more)

### Community 44 - "handle_chat"
Cohesion: 0.11
Nodes (17): chat_completions(), event_generator(), direct_chat_endpoint(), handle_chat(), sanitize_assistant_output(), identify_message(), is_big_code_request(), extract_pdf_projects() (+9 more)

### Community 46 - "Somi Fix V2 - Lagane ke steps (Hinglish, 10 minute)"
Cohesion: 0.15
Nodes (12): 1. Exact cause - kyu non-tech break ho raha tha, 2. Files kahan daalo, 3. app.py me 4 jagah badlo, 3a. Import (top par), 3b. handle_chat() me - prompt build + max_tokens + cache key, 3c. Route ke hisab se prompt + stop + temp, 3d. Generate ke baad cleanup + auto-continue (NONTECH KE LIYE BHI), 3e. Feedback + Retry endpoints (app.py ke end par, Gradio ke paas) (+4 more)

## Knowledge Gaps
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `.get_context_block`, `SessionMemoryStore`, `test_codegen.py`, `PinnedDocRef`, `PinnedDocs`, `ChatMessage`?**
  _High betweenness centrality (0.076) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `handle_chat()` (e.g. with `search_both()` and `BEST ARCHITECTURE V4 - CPU Only, First Bhi Fast:`) actually correct?**
  _`handle_chat()` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Should `Implemented Fixes` be split into smaller, more focused modules?**
  _Cohesion score 0.11764705882352941 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.051) - this node is a cross-community bridge._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10952380952380952 - nodes in this community are weakly interconnected._
- **Why does `handle_chat()` connect `handle_chat` to `Implemented Fixes`, `app.py`, `os`, `DUAL MODEL BEST ARCHITECTURE - Coding + Non-tech Alag-Alag - CPU Only`, `Components Added & Updated`, `notes_store.py`, `test_codegen.py`, `get`, `test_codegen.py`, `client_example.py`, `os`, `dual_model_manager_safe.py`?**
  _High betweenness centrality (0.050) - this node is a cross-community bridge._
- **Should `big_file_handler.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14035087719298245 - nodes in this community are weakly interconnected._