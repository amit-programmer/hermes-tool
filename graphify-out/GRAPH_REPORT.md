# Graph Report - hermes-tool  (2026-11-28)

## Corpus Check
- 12 files · ~18,159 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 2 file(s) not represented in the graph (top: (none) 2)

## Summary
- 287 nodes · 499 edges · 12 communities (9 shown, 3 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 17 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d5d39c49`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- chat_upload_and_complete
- SessionState
- app.py
- ⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine
- ModelManager
- time
- model_manager.py
- SessionMemoryStore
- client_example.py
- PinnedDocRef
- big_file_handler.py
- identify_message

## God Nodes (most connected - your core abstractions)
1. `SessionState` - 21 edges
2. `chat_completions()` - 17 edges
3. `chat_upload_and_complete()` - 15 edges
4. `extract_content_from_file()` - 12 edges
5. `PinnedDocRef` - 12 edges
6. `save_to_cache()` - 11 edges
7. `generate_on_cpu()` - 10 edges
8. `direct_chat_endpoint()` - 10 edges
9. `gradio_chat_fn()` - 10 edges
10. `get_from_cache()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `📦 Tech Stack & Dependencies` --references--> `spaces`  [INFERRED]
  readme.md → app.py
- `SessionState` --uses--> `PinnedDocRef`  [INFERRED]
  session_memory.py → pinned_docs.py
- `stream_on_cpu()` --calls--> `get_model()`  [EXTRACTED]
  app.py → model_manager.py
- `health_check()` --references--> `get()`  [EXTRACTED]
  app.py → cache_manager.py
- `chat_completions()` --calls--> `identify_message()`  [EXTRACTED]
  app.py → router.py

## Import Cycles
- None detected.

## Communities (12 total, 3 thin omitted)

### Community 0 - "chat_upload_and_complete"
Cohesion: 0.07
Nodes (23): chat_completions(), event_generator(), chat_upload_and_complete(), _local_caller(), ChatCompletionRequest, construct_chatml_prompt(), direct_chat_endpoint(), DirectChatRequest (+15 more)

### Community 1 - "SessionState"
Cohesion: 0.06
Nodes (5): ChatMemory, ChatMessage, estimate_tokens(), PinnedDocs, SessionState

### Community 2 - "app.py"
Cohesion: 0.07
Nodes (16): decode_text_bytes(), delete_session_memory(), extract_content_from_file(), extract_image(), extract_pdf(), extract_powerpoint(), extract_spreadsheet(), extract_text_code() (+8 more)

### Community 3 - "⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine"
Cohesion: 0.08
Nodes (22): spaces, 1. 4-Bit NF4 Quantization (~70% Memory Reduction), 1. Chat Completions (OpenAI Compatible), 1. Clone & Setup Virtual Environment, 2. Install Dependencies, 2. Multi-Format File Extraction, 2. Persistent Storage Caching (`/data/hf_cache`), 3. Dynamic Private Persona Engine ("Somi") (+14 more)

### Community 5 - "time"
Cohesion: 0.15
Nodes (6): all_exception_handler(), get_session_memory(), list_active_sessions(), list_models(), root_view(), get()

### Community 6 - "model_manager.py"
Cohesion: 0.10
Nodes (3): generate_text(), get_model(), create_rag()

### Community 8 - "client_example.py"
Cohesion: 0.45
Nodes (7): get_client_headers(), print_separator(), test_chat_completion(), test_health(), test_models(), test_streaming_chat(), test_warmup()

### Community 10 - "big_file_handler.py"
Cohesion: 0.16
Nodes (4): extract_chunks(), find_relevant_chunks(), get_embedder(), process_big_file()

### Community 11 - "identify_message"
Cohesion: 0.27
Nodes (3): resolve_gateway_url(), identify_message(), is_greeting()

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SessionState` connect `SessionState` to `PinnedDocRef`, `app.py`, `SessionMemoryStore`?**
  _High betweenness centrality (0.239) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SessionState` (e.g. with `ChatMemory` and `ChatMessage`) actually correct?**
  _`SessionState` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `chat_upload_and_complete` be split into smaller, more focused modules?**
  _Cohesion score 0.0653061224489796 - nodes in this community are weakly interconnected._
- **Why does `spaces` connect `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` to `app.py`?**
  _High betweenness centrality (0.155) - this node is a cross-community bridge._
- **Should `SessionState` be split into smaller, more focused modules?**
  _Cohesion score 0.05589225589225589 - nodes in this community are weakly interconnected._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06767676767676768 - nodes in this community are weakly interconnected._
- **Should `⚡ Hermes-3 8B Standalone AI Server & Somi Co-Founder Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.08 - nodes in this community are weakly interconnected._