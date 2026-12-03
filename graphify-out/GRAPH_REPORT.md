# Graph Report - hermes-tool  (2026-12-03)

## Corpus Check
- 40 files · ~23,419 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 463 nodes · 817 edges · 38 communities (20 shown, 18 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 28 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- generate_on_gpu_heavy
- app.py
- big_file_handler.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- Production AI Rules - Somi Code Generation Standards
- test_codegen.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- steps
- identify_message
- block_scan
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- codegen_service.py
- handle_chat
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- PinnedDocs
- format_dataframe_to_markdown
- HfFolder
- ChatMessage
- ChatMemory
- CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye
- SessionState
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- os
- CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)
- delete_session_memory

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `handle_chat()` - 16 edges
3. `chat_upload_and_complete()` - 15 edges
4. `get()` - 14 edges
5. `extract_content_from_file()` - 12 edges
6. `PinnedDocRef` - 12 edges
7. `generate_code()` - 12 edges
8. `chat_completions()` - 11 edges
9. `ModelManager` - 11 edges
10. `identify_message()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `3. V3 Fixes Jo Implement Kiye Gaye` --references--> `build_cpu_prompt()`  [INFERRED]
  CPU_ONLY_FAST_FIX.md → services/coding_model_cpu_only_v3.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `2. Security (Zero Compromise)` --references--> `mask_sensitive()`  [INFERRED]
  .ai-rules.md → services/guardrails.py
- `CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE)` --references--> `keep_alive_loop()`  [INFERRED]
  CRON_SETUP.md → services/auto_ping.py
- `handle_coding_direct_cpu()` --indirect_call--> `generate_code()`  [INFERRED]
  HANDLE_CHAT_CPU_PATCH.py → services/coding_model_cpu_only_v3.py

## Import Cycles
- None detected.

## Communities (38 total, 18 thin omitted)

### Community 0 - "generate_on_gpu_heavy"
Cohesion: 0.18
Nodes (5): enforce_context_budget(), generate_on_gpu_heavy(), generate_on_zerogpu(), stream_on_cpu(), _zerogpu_startup()

### Community 1 - "app.py"
Cohesion: 0.15
Nodes (8): 2. Security (Zero Compromise), ChatCompletionRequest, _check_auth(), _check_rate(), CodeGenRequest, generate_code_endpoint(), gradio_chat_fn(), health_check()

### Community 2 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "Production AI Rules - Somi Code Generation Standards"
Cohesion: 0.25
Nodes (7): 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards

### Community 6 - "test_codegen.py"
Cohesion: 0.14
Nodes (17): 1. Sahi Kaam (Correctness & Input Validation), _validate(), should_swap(), check_frontend_ai_look(), check_code(), mask_sensitive(), is_blocked(), test_fast_config() (+9 more)

### Community 8 - "client_example.py"
Cohesion: 0.35
Nodes (8): get_client_headers(), print_separator(), resolve_gateway_url(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "identify_message"
Cohesion: 0.17
Nodes (3): is_coding(), is_greeting(), RouteResult

### Community 12 - "block_scan"
Cohesion: 0.25
Nodes (3): all_exception_handler(), block_scan(), root_view()

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.16
Nodes (9): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, save_to_cache() (+1 more)

### Community 15 - "extract_content_from_file"
Cohesion: 0.22
Nodes (10): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+2 more)

### Community 16 - "codegen_service.py"
Cohesion: 0.09
Nodes (8): CodeGenRequest, handle_generate_code(), estimate_tokens(), generate_code(), generate_fast(), MockModel, MockModelManager, run_async_tests()

### Community 17 - "handle_chat"
Cohesion: 0.06
Nodes (29): chat_completions(), event_generator(), _producer(), direct_chat_endpoint(), DirectChatRequest, get_session_memory(), handle_chat(), list_active_sessions() (+21 more)

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 31 - "CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye"
Cohesion: 0.25
Nodes (7): CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye, PERFORMANCE:, ROUTER RULE:, STEP 1 - `requirements.txt` me ye rakho:, STEP 2 - Model download karo (Ek baar, har restart pe nahi):, STEP 3 - Load karo (CPU, 8 threads, 4096 ctx):, STEP 4 - Code generate karo (Max 128 tokens):

### Community 33 - "FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)"
Cohesion: 0.29
Nodes (6): DAILY WORKFLOW (Isse karo, 227s nahi aayega):, EXPECTED TIME V2:, FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem), FIX V2 - Download Hi Mat Karo:, KYU 227s AAYA? (Is log se):, SECURITY - Bot Attack:

### Community 34 - "os"
Cohesion: 0.12
Nodes (9): lifespan(), lifespan(), CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE), Hugging Face Space Secrets Check, Option 1: cron-job.org (100% Free, Recommended), Option 2: UptimeRobot (Free 5-min Monitor), Option 3: Laptop Script, create_rag() (+1 more)

### Community 35 - "CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)"
Cohesion: 0.40
Nodes (4): 1. 326s / 389s Kyu Aa Raha Tha?, 2. CPU Ka Asli Limit, 3. V3 Fixes Jo Implement Kiye Gaye, CPU ONLY FAST FIX - 326s -> 40-60s (CPU Limit & Exact Fixes)

## Knowledge Gaps
- **18 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `codegen_service.py`, `PinnedDocs`, `ChatMessage`, `ChatMemory`, `.touch`?**
  _High betweenness centrality (0.136) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.088) - this node is a cross-community bridge._
- **Should `test_codegen.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14 - nodes in this community are weakly interconnected._
- **Should `steps` be split into smaller, more focused modules?**
  _Cohesion score 0.11764705882352941 - nodes in this community are weakly interconnected._
- **Should `codegen_service.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08906882591093117 - nodes in this community are weakly interconnected._