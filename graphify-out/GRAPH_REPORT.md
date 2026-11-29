# Graph Report - hermes-tool  (2026-11-29)

## Corpus Check
- 26 files · ~19,986 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 2 file(s) not represented in the graph (top: (none) 2)

## Summary
- 379 nodes · 647 edges · 24 communities (9 shown, 15 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 23 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c60a2a9f`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- chat_upload_and_complete
- SessionState
- app.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- handle_chat
- test_codegen.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- steps
- RouteResult
- session_memory.py
- LazyQueue
- ChatMessage
- PinnedDocs
- app_codegen_endpoint.py
- EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.
- MANUAL_CHECKLIST.md

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `chat_upload_and_complete()` - 15 edges
3. `handle_chat()` - 13 edges
4. `generate_code()` - 13 edges
5. `extract_content_from_file()` - 12 edges
6. `get()` - 12 edges
7. `PinnedDocRef` - 12 edges
8. `chat_completions()` - 10 edges
9. `ChatMessage` - 10 edges
10. `ChatMemory` - 10 edges

## Surprising Connections (you probably didn't know these)
- `1. Sahi Kaam (Correctness & Input Validation)` --references--> `_validate()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `5. Code Quality & Modularity` --references--> `generate_code()`  [INFERRED]
  .ai-rules.md → services/codegen_service.py
- `2. Security (Zero Compromise)` --references--> `mask_sensitive()`  [INFERRED]
  .ai-rules.md → services/guardrails.py
- `📦 Tech Stack & Dependencies` --references--> `spaces`  [INFERRED]
  readme.md → app.py
- `2. Security (Zero Compromise)` --references--> `_check_rate()`  [INFERRED]
  .ai-rules.md → app.py

## Import Cycles
- None detected.

## Communities (24 total, 15 thin omitted)

### Community 0 - "chat_upload_and_complete"
Cohesion: 0.07
Nodes (15): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), enforce_context_budget(), extract_file_endpoint(), generate_on_cpu(), generate_on_gpu_heavy(), generate_on_zerogpu() (+7 more)

### Community 2 - "app.py"
Cohesion: 0.06
Nodes (19): decode_text_bytes(), delete_session_memory(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code() (+11 more)

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "handle_chat"
Cohesion: 0.06
Nodes (19): all_exception_handler(), chat_completions(), ChatCompletionRequest, CodeGenRequest, direct_chat_endpoint(), DirectChatRequest, get_session_memory(), gradio_chat_fn() (+11 more)

### Community 6 - "test_codegen.py"
Cohesion: 0.09
Nodes (28): 1. Sahi Kaam (Correctness & Input Validation), 2. Security (Zero Compromise), 3. Error Handling & Resilience, 4. Performance & Caching, 5. Code Quality & Modularity, 6. Testing & Guardrails, 7. Structured Logging & Observability, 8. Configuration & CI/CD (+20 more)

### Community 8 - "client_example.py"
Cohesion: 0.21
Nodes (9): get_client_headers(), print_separator(), resolve_gateway_url(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup() (+1 more)

### Community 10 - "steps"
Cohesion: 0.12
Nodes (16): jobs, test, name, on, pull_request, push, branches, branches (+8 more)

### Community 11 - "RouteResult"
Cohesion: 0.19
Nodes (3): identify_message(), is_greeting(), RouteResult

### Community 18 - "EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao."
Cohesion: 0.33
Nodes (5): AI-Generated Lagta Hai - Ye MAT Karo:, Existing UI Protection:, EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao., Frontend Human Rules - AI-Generated Na Lage, Human-Made Lagta Hai - Ye KARO:

## Knowledge Gaps
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `app.py`, `SessionMemoryStore`, `PinnedDocRef`, `session_memory.py`, `ChatMessage`, `PinnedDocs`, `.touch`?**
  _High betweenness centrality (0.171) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `chat_upload_and_complete` be split into smaller, more focused modules?**
  _Cohesion score 0.0677361853832442 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.110) - this node is a cross-community bridge._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0602322206095791 - nodes in this community are weakly interconnected._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._
- **Should `handle_chat` be split into smaller, more focused modules?**
  _Cohesion score 0.06219512195121951 - nodes in this community are weakly interconnected._