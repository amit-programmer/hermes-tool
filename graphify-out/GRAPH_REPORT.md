# Graph Report - hermes-tool  (2026-12-02)

## Corpus Check
- 35 files · ~22,003 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .example 1)

## Summary
- 427 nodes · 741 edges · 39 communities (18 shown, 21 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 24 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `920a73bc`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- generate_on_cpu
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
- handle_chat
- app_codegen_endpoint.py
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- codegen_service.py
- get
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- PinnedDocs
- format_dataframe_to_markdown
- HfFolder
- ChatMessage
- session_memory.py
- generate_on_gpu_heavy
- SessionState
- FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)
- CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE)
- construct_chatml_prompt
- ChatMemory
- delete_session_memory

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `chat_upload_and_complete()` - 15 edges
3. `handle_chat()` - 14 edges
4. `generate_code()` - 14 edges
5. `get()` - 13 edges
6. `extract_content_from_file()` - 12 edges
7. `PinnedDocRef` - 12 edges
8. `ModelManager` - 11 edges
9. `chat_completions()` - 10 edges
10. `ChatMessage` - 10 edges

## Surprising Connections (you probably didn't know these)
- `5. Code Quality & Modularity` --references--> `generate_code()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE)` --references--> `keep_alive_loop()`  [INFERRED]
  CRON_SETUP.md → services/auto_ping.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `2. Security (Zero Compromise)` --references--> `mask_sensitive()`  [INFERRED]
  .ai-rules.md → services/guardrails.py
- `📦 Tech Stack & Dependencies` --references--> `spaces`  [INFERRED]
  readme.md → app.py

## Import Cycles
- None detected.

## Communities (39 total, 21 thin omitted)

### Community 0 - "generate_on_cpu"
Cohesion: 0.20
Nodes (6): _local_caller(), enforce_context_budget(), generate_on_cpu(), _run_warmup(), stream_on_cpu(), warmup_get()

### Community 2 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "Production AI Rules - Somi Code Generation Standards"
Cohesion: 0.11
Nodes (14): 2. Security (Zero Compromise), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards (+6 more)

### Community 6 - "test_codegen.py"
Cohesion: 0.14
Nodes (17): 1. Sahi Kaam (Correctness & Input Validation), _validate(), should_swap(), check_frontend_ai_look(), check_code(), mask_sensitive(), is_blocked(), test_fast_config() (+9 more)

### Community 8 - "client_example.py"
Cohesion: 0.35
Nodes (8): get_client_headers(), print_separator(), resolve_gateway_url(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "handle_chat"
Cohesion: 0.09
Nodes (12): chat_completions(), ChatCompletionRequest, CodeGenRequest, direct_chat_endpoint(), DirectChatRequest, gradio_chat_fn(), handle_chat(), sanitize_assistant_output() (+4 more)

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.25
Nodes (6): chat_upload_and_complete(), extract_file_endpoint(), warmup_post(), get_from_cache(), save_to_cache(), check_file()

### Community 15 - "extract_content_from_file"
Cohesion: 0.27
Nodes (9): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+1 more)

### Community 16 - "codegen_service.py"
Cohesion: 0.10
Nodes (9): lifespan(), lifespan(), create_rag(), keep_alive_loop(), generate_code(), generate_fast(), MockModel, MockModelManager (+1 more)

### Community 17 - "get"
Cohesion: 0.13
Nodes (7): get_session_memory(), list_active_sessions(), list_models(), serve_example_human_page(), get(), make_key(), set()

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

### Community 31 - "generate_on_gpu_heavy"
Cohesion: 0.29
Nodes (3): generate_on_gpu_heavy(), generate_on_zerogpu(), _zerogpu_startup()

### Community 33 - "FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)"
Cohesion: 0.29
Nodes (6): DAILY WORKFLOW (Isse karo, 227s nahi aayega):, EXPECTED TIME V2:, FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem), FIX V2 - Download Hi Mat Karo:, KYU 227s AAYA? (Is log se):, SECURITY - Bot Attack:

### Community 34 - "CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE)"
Cohesion: 0.33
Nodes (5): CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE), Hugging Face Space Secrets Check, Option 1: cron-job.org (100% Free, Recommended), Option 2: UptimeRobot (Free 5-min Monitor), Option 3: Laptop Script

### Community 35 - "construct_chatml_prompt"
Cohesion: 0.40
Nodes (3): construct_chatml_prompt(), get_default_system_prompt(), Message

## Knowledge Gaps
- **21 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `ChatMemory`, `SessionMemoryStore`, `PinnedDocRef`, `PinnedDocs`, `ChatMessage`, `session_memory.py`, `.touch`?**
  _High betweenness centrality (0.147) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.096) - this node is a cross-community bridge._
- **Should `Production AI Rules - Somi Code Generation Standards` be split into smaller, more focused modules?**
  _Cohesion score 0.10526315789473684 - nodes in this community are weakly interconnected._
- **Should `test_codegen.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14 - nodes in this community are weakly interconnected._
- **Should `steps` be split into smaller, more focused modules?**
  _Cohesion score 0.11764705882352941 - nodes in this community are weakly interconnected._