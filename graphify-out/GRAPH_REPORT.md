# Graph Report - hermes-tool  (2026-11-28)

## Corpus Check
- 12 files · ~17,316 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 2 file(s) not represented in the graph (top: (none) 2)

## Summary
- 303 nodes · 518 edges · 14 communities (9 shown, 5 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 18 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `5aa34219`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- chat_upload_and_complete
- SessionState
- app.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- handle_chat
- model_manager.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- big_file_handler.py
- RouteResult
- session_memory.py
- LazyQueue

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `chat_upload_and_complete()` - 15 edges
3. `handle_chat()` - 13 edges
4. `extract_content_from_file()` - 12 edges
5. `PinnedDocRef` - 12 edges
6. `get()` - 11 edges
7. `chat_completions()` - 10 edges
8. `ChatMessage` - 10 edges
9. `ChatMemory` - 10 edges
10. `PinnedDocs` - 10 edges

## Surprising Connections (you probably didn't know these)
- `📦 Tech Stack & Dependencies` --references--> `spaces`  [INFERRED]
  readme.md → app.py
- `SessionState` --uses--> `PinnedDocRef`  [INFERRED]
  session_memory.py → pinned_docs.py
- `handle_chat()` --calls--> `identify_message()`  [EXTRACTED]
  app.py → router.py
- `chat_completions()` --calls--> `identify_message()`  [EXTRACTED]
  app.py → router.py
- `direct_chat_endpoint()` --calls--> `identify_message()`  [EXTRACTED]
  app.py → router.py

## Import Cycles
- None detected.

## Communities (14 total, 5 thin omitted)

### Community 0 - "chat_upload_and_complete"
Cohesion: 0.13
Nodes (10): chat_upload_and_complete(), _local_caller(), construct_chatml_prompt(), extract_file_endpoint(), generate_on_cpu(), get_default_system_prompt(), Message, warmup_endpoint() (+2 more)

### Community 1 - "SessionState"
Cohesion: 0.06
Nodes (4): ChatMemory, ChatMessage, PinnedDocs, SessionState

### Community 2 - "app.py"
Cohesion: 0.07
Nodes (18): decode_text_bytes(), delete_session_memory(), enforce_context_budget(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet() (+10 more)

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "handle_chat"
Cohesion: 0.07
Nodes (14): all_exception_handler(), generate_on_zerogpu(), get_session_memory(), gradio_chat_fn(), handle_chat(), health_check(), list_active_sessions(), list_models() (+6 more)

### Community 8 - "client_example.py"
Cohesion: 0.45
Nodes (7): get_client_headers(), print_separator(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "big_file_handler.py"
Cohesion: 0.15
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 11 - "RouteResult"
Cohesion: 0.16
Nodes (4): resolve_gateway_url(), identify_message(), is_greeting(), RouteResult

### Community 12 - "session_memory.py"
Cohesion: 0.12
Nodes (6): chat_completions(), ChatCompletionRequest, direct_chat_endpoint(), DirectChatRequest, has(), estimate_tokens()

## Knowledge Gaps
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `PinnedDocRef`, `app.py`, `session_memory.py`, `SessionMemoryStore`?**
  _High betweenness centrality (0.235) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `chat_upload_and_complete` be split into smaller, more focused modules?**
  _Cohesion score 0.1286549707602339 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.148) - this node is a cross-community bridge._
- **Should `SessionState` be split into smaller, more focused modules?**
  _Cohesion score 0.061979648473635525 - nodes in this community are weakly interconnected._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06570048309178744 - nodes in this community are weakly interconnected._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._