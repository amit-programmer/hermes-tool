# Graph Report - hermes-tool  (2026-12-01)

## Corpus Check
- 29 files · ~20,750 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 2 file(s) not represented in the graph (top: (none) 2)

## Summary
- 396 nodes · 677 edges · 29 communities (17 shown, 12 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 23 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9acb4eec`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- handle_chat
- app.py
- big_file_handler.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- chat_completions
- test_codegen.py
- SessionMemoryStore
- client_example.py
- SessionState
- steps
- RouteResult
- session_memory.py
- LazyQueue
- chat_upload_and_complete
- extract_content_from_file
- get
- cache_manager.py
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md
- FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)
- all_exception_handler
- format_dataframe_to_markdown
- HfFolder
- startup_event

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `chat_upload_and_complete()` - 15 edges
3. `handle_chat()` - 13 edges
4. `generate_code()` - 13 edges
5. `extract_content_from_file()` - 12 edges
6. `get()` - 12 edges
7. `PinnedDocRef` - 12 edges
8. `ModelManager` - 11 edges
9. `chat_completions()` - 10 edges
10. `ChatMessage` - 10 edges

## Surprising Connections (you probably didn't know these)
- `5. Code Quality & Modularity` --references--> `generate_code()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `2. Security (Zero Compromise)` --references--> `mask_sensitive()`  [INFERRED]
  .ai-rules.md → services/guardrails.py
- `📦 Tech Stack & Dependencies` --references--> `spaces`  [INFERRED]
  readme.md → app.py
- `2. Security (Zero Compromise)` --references--> `_check_rate()`  [INFERRED]
  .ai-rules.md → app.py

## Import Cycles
- None detected.

## Communities (29 total, 12 thin omitted)

### Community 0 - "handle_chat"
Cohesion: 0.10
Nodes (11): _local_caller(), enforce_context_budget(), generate_on_cpu(), generate_on_gpu_heavy(), generate_on_zerogpu(), gradio_chat_fn(), handle_chat(), sanitize_assistant_output() (+3 more)

### Community 1 - "app.py"
Cohesion: 0.14
Nodes (3): delete_session_memory(), health_check(), summarize_dataframe_schema()

### Community 2 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "chat_completions"
Cohesion: 0.10
Nodes (17): 2. Security (Zero Compromise), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD, Production AI Rules - Somi Code Generation Standards (+9 more)

### Community 6 - "test_codegen.py"
Cohesion: 0.09
Nodes (19): 1. Sahi Kaam (Correctness & Input Validation), generate_code(), _validate(), should_swap(), check_frontend_ai_look(), check_code(), mask_sensitive(), MockModel (+11 more)

### Community 8 - "client_example.py"
Cohesion: 0.16
Nodes (9): get_client_headers(), print_separator(), resolve_gateway_url(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup() (+1 more)

### Community 9 - "SessionState"
Cohesion: 0.05
Nodes (4): ChatMemory, PinnedDocRef, PinnedDocs, SessionState

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "RouteResult"
Cohesion: 0.19
Nodes (3): identify_message(), is_greeting(), RouteResult

### Community 12 - "session_memory.py"
Cohesion: 0.11
Nodes (4): CodeGenRequest, handle_generate_code(), ChatMessage, estimate_tokens()

### Community 14 - "chat_upload_and_complete"
Cohesion: 0.19
Nodes (7): chat_upload_and_complete(), construct_chatml_prompt(), extract_file_endpoint(), get_default_system_prompt(), Message, get_from_cache(), check_file()

### Community 15 - "extract_content_from_file"
Cohesion: 0.27
Nodes (9): decode_text_bytes(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code(), extract_word() (+1 more)

### Community 16 - "get"
Cohesion: 0.20
Nodes (5): get_session_memory(), list_active_sessions(), list_models(), serve_example_human_page(), get()

### Community 17 - "cache_manager.py"
Cohesion: 0.29
Nodes (3): make_key(), save_to_cache(), set()

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

### Community 24 - "FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)"
Cohesion: 0.29
Nodes (6): AGAR PHIR BHI SLOW LAGE TOH:, DAILY WORKFLOW:, EXPECTED TIME AB:, FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke), FIX - 4 Rule:, KYU LATE HAI? 3 Wajah:

## Knowledge Gaps
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `session_memory.py`, `SessionMemoryStore`?**
  _High betweenness centrality (0.159) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `handle_chat` be split into smaller, more focused modules?**
  _Cohesion score 0.09956709956709957 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.104) - this node is a cross-community bridge._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14285714285714285 - nodes in this community are weakly interconnected._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Should `chat_completions` be split into smaller, more focused modules?**
  _Cohesion score 0.09782608695652174 - nodes in this community are weakly interconnected._