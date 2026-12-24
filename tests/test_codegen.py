import sys
sys.path.insert(0, '.')

from services.guardrails import check_code, mask_sensitive
from services.codegen_service import _validate
from services.frontend_guard import check_frontend_ai_look
from services.fast_config import FAST_SETTINGS, should_swap
from services.security_middleware import is_blocked
from services.coding_model_only import MODEL_REPO, MODEL_FILE, is_coding, build_cpu_prompt, generate_code as granite_generate_code, stream_code_cpu
from services.dual_model_manager import MODELS as DUAL_MODELS, build_prompt as dual_build_prompt, generate_dual, stream_dual
from services.coding_model_only import MODEL_REPO, MODEL_FILE, is_coding, generate_code as granite_generate_code

def test_validation_empty():
    err = _validate({'prompt': '', 'language': 'python'})
    assert err is not None
    assert 'kam se kam 5 char' in err

def test_validation_invalid_lang():
    err = _validate({'prompt': 'valid prompt here', 'language': 'ruby'})
    assert err is not None
    assert 'Language allowed nahi' in err

def test_validation_valid():
    err = _validate({'prompt': 'valid prompt here', 'language': 'python'})
    assert err is None

def test_guardrail_hardcoded():
    issues = check_code('password = "12345"')
    assert 'Hardcoded password' in issues

def test_guardrail_console():
    issues = check_code('console.log(1)')
    assert 'console.log in production' in issues

def test_mask():
    masked = mask_sensitive('token hf_1234567890 password=secret123')
    assert 'hf_1234****' in masked
    assert 'password=****' in masked

def test_frontend_guard_gradient():
    issues = check_frontend_ai_look('<div style="background: linear-gradient(red, blue)">')
    assert any('Gradient' in i for i in issues)

def test_frontend_guard_buzzword():
    issues = check_frontend_ai_look('<h1>AI-Powered Revolutionize Tool</h1>')
    assert any('AI buzzword' in i for i in issues)

def test_fast_config():
    assert FAST_SETTINGS['single_model'] == 'coding'
    assert FAST_SETTINGS['cpu_only'] is True
    assert FAST_SETTINGS['n_ctx'] == 2048
    assert FAST_SETTINGS['n_batch'] == 256
    assert FAST_SETTINGS['n_threads'] == 2
    assert FAST_SETTINGS['n_threads_batch'] == 4
    assert FAST_SETTINGS['max_tokens_chat'] == 300
    assert FAST_SETTINGS['max_tokens_code'] == 800
    assert FAST_SETTINGS['temperature'] == 0.1
    assert FAST_SETTINGS['history_limit'] == 2
    assert FAST_SETTINGS['doc_max_chars'] == 8000
    assert should_swap('coding', 'normal') is False
    assert should_swap('coding', 'logic') is False
    assert should_swap('normal', 'normal') is False
    assert should_swap('normal', 'coding') is True

def test_security_middleware():
    assert is_blocked('/.env') is True
    assert is_blocked('/.env.local') is True
    assert is_blocked('/.streamlit/secrets.toml') is True
    assert is_blocked('/file=../.env') is True
    assert is_blocked('/%2e%2e/.git/config') is True
    assert is_blocked('/health') is False
    assert is_blocked('/v1/chat/completions') is False

def test_coding_model_only():
    assert MODEL_REPO == 'SanctumAI/granite-3b-code-instruct-GGUF'
    assert MODEL_FILE == 'granite-3b-code-instruct.Q4_K_M.gguf'
    assert is_coding('Express me hello world API banao') is True
    assert is_coding('hi') is False
    p = build_cpu_prompt('hello', history_text='x' * 1000, doc_text='y' * 2000)
    assert 'Code only.' in p
    assert len(p) < 1900
    class FakeLlama:
        def __call__(self, prompt, max_tokens=128, temperature=0.2, stop=None, stream=False):
            assert max_tokens == 128
            assert temperature == 0.2
            if stream:
                return iter([{'choices': [{'text': 'const '}]}, {'choices': [{'text': 'app = 1;'}]}])
            return {'choices': [{'text': 'const app = require("express")();'}]}
    out = granite_generate_code(FakeLlama(), 'Express hello world')
    assert 'express' in out
    streamed = "".join(stream_code_cpu(FakeLlama(), 'Express hello world'))
    assert streamed == 'const app = 1;'

def test_dual_model_manager():
    from services.fix_cutoff_speed_quality import resolve_max_tokens
    assert DUAL_MODELS['coding'][0] == 'SanctumAI/granite-3b-code-instruct-GGUF'
    assert DUAL_MODELS['nontech'][0] == 'Qwen/Qwen2.5-1.5B-Instruct-GGUF'
    assert resolve_max_tokens('coding', 128) == 512
    assert resolve_max_tokens('nontech', 128) == 256
    p_code = dual_build_prompt('express api', 'coding')
    p_nontech = dual_build_prompt('Delhi places', 'nontech')
    assert p_code.startswith('<|system|>')
    assert 'Filename for this task: app.js' in p_code and '<|assistant|>' in p_code
    assert p_nontech.startswith('<|im_start|>system') and 'Hinglish' in p_nontech
    class FakeDualLlama:
        def __call__(self, prompt, max_tokens=512, temperature=0.1, top_p=0.9, repeat_penalty=1.15, stop=None, stream=False):
            if stream:
                return iter([{'choices': [{'text': 'India '}]}, {'choices': [{'text': 'Gate'}]}])
            s0 = stop[0] if stop else ''
            return {'choices': [{'text': f't={temperature},m={max_tokens},rp={repeat_penalty},tp={top_p},s={s0}'}]}
    assert generate_dual(FakeDualLlama(), 'express', 'coding', max_tokens=128) == 't=0.1,m=512,rp=1.15,tp=0.9,s=<|end_of_text|>'
    assert generate_dual(FakeDualLlama(), 'delhi', 'nontech', max_tokens=128) == 't=0.4,m=256,rp=1.15,tp=0.9,s=<|im_end|>'
    assert "".join(stream_dual(FakeDualLlama(), 'delhi', 'nontech')) == 'India Gate'

def test_safe_dual_manager_139_fix():
    import asyncio
    import threading
    import time
    import types
    from services.dual_model_manager_safe import DualModelManagerSafe

    mgr = DualModelManagerSafe()
    assert mgr._gen_lock is None  # Lazy init avoids Windows import/loop hang

    init_kwargs = []
    closed_models = []
    concurrent_state = {"active": 0, "max_active": 0, "lock": threading.Lock()}

    class MockLlama:
        def __init__(self, **kwargs):
            init_kwargs.append(kwargs)
            self.model_path = kwargs.get("model_path", "")

        def close(self):
            closed_models.append(self.model_path)

        def __call__(self, prompt, max_tokens=512, temperature=0.1, stop=None, stream=False, **kwargs):
            with concurrent_state["lock"]:
                concurrent_state["active"] += 1
                concurrent_state["max_active"] = max(
                    concurrent_state["max_active"], concurrent_state["active"]
                )
            try:
                time.sleep(0.05)
                if stream:
                    def _gen():
                        yield {"choices": [{"text": "hello "}]}
                        time.sleep(0.03)
                        yield {"choices": [{"text": "world"}]}
                    return _gen()
                return {"choices": [{"text": "safe_ok."}]}
            finally:
                with concurrent_state["lock"]:
                    concurrent_state["active"] -= 1

    fake_llama_mod = types.ModuleType("llama_cpp")
    fake_llama_mod.Llama = MockLlama
    prev_mod = sys.modules.get("llama_cpp")
    sys.modules["llama_cpp"] = fake_llama_mod
    mgr._get_path = lambda want: f"/tmp/{want}.gguf"

    async def _run():
        # Concurrent generate_safe calls + warm must serialize (max_active == 1)
        g1 = asyncio.create_task(mgr.generate_safe("coding", "write python"))
        await asyncio.sleep(0.01)
        assert mgr.is_busy is True
        warmed_while_busy = await mgr.warm("coding")
        assert warmed_while_busy is False
        g2 = asyncio.create_task(mgr.generate_safe("coding", "write js"))
        r1, r2 = await asyncio.gather(g1, g2)
        assert r1 == "safe_ok." and r2 == "safe_ok."

        # Verify CPU-safe load params
        assert init_kwargs[0]["n_ctx"] == 2048
        assert init_kwargs[0]["n_batch"] == 1024
        assert init_kwargs[0]["n_threads"] == 2
        assert init_kwargs[0]["n_threads_batch"] == 2
        assert init_kwargs[0]["use_mmap"] is True
        assert init_kwargs[0]["use_mlock"] is False

        # Stream while another generate_safe runs -> still serialized, swaps safely with close()
        async def _collect_stream():
            parts = []
            async for tok in mgr.stream_safe("nontech", "hi"):
                parts.append(tok)
            return "".join(parts)

        s_res, g3 = await asyncio.gather(
            _collect_stream(),
            mgr.generate_safe("nontech", "follow up"),
        )
        assert s_res == "hello world"
        assert g3 == "safe_ok."
        assert "/tmp/coding.gguf" in closed_models
        assert concurrent_state["max_active"] == 1

        # Idle warm runs cleanly
        assert await mgr.warm("nontech") is True

    try:
        asyncio.run(_run())
    finally:
        if prev_mod is not None:
            sys.modules["llama_cpp"] = prev_mod
        else:
            sys.modules.pop("llama_cpp", None)

def test_code_validator_and_continue():
    from services.code_validator import (
        check_brackets,
        check_syntax,
        is_code_truncated,
        stitch_continuation,
    )

    assert check_brackets("const f = () => { return [1, '{']; };", lang="javascript")[0] is True
    assert check_brackets("const f = () => { return 1;", lang="javascript")[0] is False

    assert is_code_truncated("app.get('/', (req, res) => {\n  res.send('hi')", "express api") is True
    assert is_code_truncated("app.get('/', (req, res) => {\n  res.send('hi');\n});", "express api") is False
    assert is_code_truncated("def add(a, b):\n    return (a + b", "python function") is True
    assert is_code_truncated("def add(a, b):\n    return a + b", "python function") is False

    py_ok, py_err, py_lang = check_syntax("```python\ndef add(a, b):\n    return a + b\n```", "python")
    assert py_ok is True and py_err is None and py_lang == "python"

    py_bad, py_bad_err, _ = check_syntax("```python\ndef add(a, b)\n    return a + b\n```", "python")
    assert py_bad is False and py_bad_err is not None

    merged = stitch_continuation("```js\napp.get('/', (req, res) => {", "```js\n  res.send('ok');\n});\n```")
    assert merged.endswith("```") and "res.send('ok');" in merged

def test_verified_coding_autofix_and_stream_continue():
    import asyncio
    import types
    from services.dual_model_manager_safe import DualModelManagerSafe

    mgr = DualModelManagerSafe()
    calls = []

    class PipelineMockLlama:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

        def __call__(self, prompt, max_tokens=512, temperature=0.1, stop=None, stream=False, **kwargs):
            calls.append(prompt)
            if stream:
                def _s():
                    if len(calls) == 1:
                        yield {"choices": [{"text": "```js\napp.get('/', () => {"}]}
                    else:
                        yield {"choices": [{"text": "  return 1;\n});\n```"}]}
                return _s()
            # 1st call: broken Python syntax + truncated; 2nd call: continuation still missing colon; 3rd call: autofix valid Python
            if "continue" in prompt.lower():
                return {"choices": [{"text": "    return a + b\n```"}]}
            if "ye error aa raha hai" in prompt.lower():
                return {"choices": [{"text": "```python\ndef add(a, b):\n    return a + b\n```"}]}
            return {"choices": [{"text": "```python\ndef add(a, b)\n"}]}

    fake_llama_mod = types.ModuleType("llama_cpp")
    fake_llama_mod.Llama = PipelineMockLlama
    prev_mod = sys.modules.get("llama_cpp")
    sys.modules["llama_cpp"] = fake_llama_mod
    mgr._get_path = lambda want: f"/tmp/{want}.gguf"

    async def _run():
        # Stream should auto-continue when truncated
        stream_parts = []
        async for tok in mgr.stream_verified_safe("coding", "express route"):
            stream_parts.append(tok)
        joined_stream = "".join(stream_parts)
        assert "return 1;" in joined_stream and "});" in joined_stream

        # Non-stream should auto-continue + py_compile auto-fix
        calls.clear()
        fixed_py = await mgr.generate_verified_coding("python add function")
        assert "def add(a, b):" in fixed_py
        assert len(calls) == 3  # initial + auto-continue + py_compile auto-fix

    try:
        asyncio.run(_run())
    finally:
        if prev_mod is not None:
            sys.modules["llama_cpp"] = prev_mod
        else:
            sys.modules.pop("llama_cpp", None)

def test_universal_templates_and_validators():
    from services.universal_code_templates import (
        detect_target_language,
        get_universal_coding_system_prompt,
    )
    from services.code_validator import check_syntax

    assert detect_target_language("Flask REST login API") == "python"
    assert detect_target_language("Express Node 20 ESM API") == "javascript"
    assert detect_target_language("Spring Boot REST controller", "UserController.java") == "java"
    assert detect_target_language("Golang HTTP handler", "main.go") == "go"
    assert detect_target_language("Laravel auth controller", "AuthController.php") == "php"

    assert "Python 3.11" in get_universal_coding_system_prompt("Flask API")
    assert "Node 20" in get_universal_coding_system_prompt("Express API")
    assert "Java 17" in get_universal_coding_system_prompt("Java Spring Boot API")
    assert "Go 1.22" in get_universal_coding_system_prompt("Golang server")
    assert "PHP 8.2" in get_universal_coding_system_prompt("Laravel routes")

    java_bad, java_err, java_lang = check_syntax("public class A { void f() { ", "Java", lang_hint="java")
    assert java_lang == "java" and java_bad is False and "Unclosed brackets" in java_err

def test_big_code_engine_5_steps():
    import asyncio
    from services.big_code_engine import (
        is_big_code_request,
        parse_file_plan,
        run_big_code_workflow,
    )

    assert is_big_code_request("Mujhe e-commerce project chahiye, Node + Express + MongoDB, big code") is True
    assert is_big_code_request("Create Express + MongoDB + JWT auth + React frontend") is True
    assert is_big_code_request("Create Express hello world API, Node 20") is False

    # Verify entrypoint automatically moves to LAST
    parsed = parse_file_plan(
        "1. server.js - Main Express app\n2. config/db.js - MongoDB connect\n3. models/User.js - User schema"
    )
    assert [p["path"] for p in parsed] == ["config/db.js", "models/User.js", "server.js"]

    seen_prompts = []

    class FakeManager:
        async def generate_raw_safe(self, want, raw_prompt, max_tokens=180):
            return (
                "1. config/db.js - Connect MongoDB\n"
                "2. server.js - Main Express server wiring db\n"
                "3. models/User.js - User schema with bcrypt\n"
            )

        async def generate_verified_coding(
            self, prompt, max_tokens=512, history_text="", doc_text="", raw_prompt_override=None, lang_hint=None
        ):
            seen_prompts.append(raw_prompt_override or prompt)
            if "config/db.js" in prompt:
                return "export async function connectDB() {\n  return true;\n}"
            if "models/User.js" in prompt:
                return "export const UserSchema = { name: String };"
            return "import { connectDB } from './config/db.js';\nconnectDB();"

    res = asyncio.run(
        run_big_code_workflow("E-commerce API, Node + Express + MongoDB, big code", FakeManager())
    )
    assert res["ok"] is True
    assert [f["path"] for f in res["files"]] == ["config/db.js", "models/User.js", "server.js"]
    assert all(f["syntax_ok"] for f in res["files"])
    # Step 3 rule: raw code of config/db.js MUST NOT be injected into models/User.js or server.js prompts, only 1-line summary!
    assert "return true;" not in seen_prompts[1]
    assert "defines: connectDB" in seen_prompts[2]
    assert "### Project Plan" in res["markdown"]

def test_fix_all_v2_and_feedback_and_chat_ui():
    import asyncio
    import tempfile
    from pathlib import Path
    import types
    import services.feedback_store as fb_store
    from services.dual_model_manager_safe import DualModelManagerSafe
    from services.fix_all_v2 import (
        build_qwen_prompt,
        clean_coding_output,
        clean_nontech_output,
        detect_filename,
        get_cache_key,
        is_truncated_v2,
        resolve_max_tokens_v2,
    )

    assert detect_filename("Express hello world API") == "app.js"
    assert detect_filename("Flask todo 3 routes") == "app.py"
    assert detect_filename("FastAPI login endpoint") == "main.py"
    assert detect_filename("React counter component") == "App.jsx"

    k1 = get_cache_key("nontech", "Delhi me ghumne ki 3 jagah batao", 400)
    k2 = get_cache_key("nontech", "Delhi me ghumne ki 10 jagah batao", 600)
    assert k1 != k2
    assert resolve_max_tokens_v2("nontech", "Delhi me ghumne ki 3 jagah batao, short me") == 400
    assert resolve_max_tokens_v2("nontech", "Delhi vs Jaipur 5 point compare") == 600
    assert resolve_max_tokens_v2("coding", "10 Express routes users+orders") == 700

    # History drops old river hallucination + adds anti-repeat on 'inke alawa'
    qp, qstops = build_qwen_prompt(
        [{"role": "assistant", "content": "Ganga Yamuna Indus river famous hai."}],
        "Delhi me ghumne ki 10 jagah batao, inke alawa",
    )
    assert "Ganga" not in qp.split("<|im_start|>assistant\n")[-2] or "Ganga Yamuna Indus river famous" not in qp
    assert "Give ONLY NEW items" in qp
    assert "<|im_end|>" in qstops and "<|endinput|>" in qstops

    assert clean_nontech_output("1. Red Fort<|endinput|>junk") == "1. Red Fort"
    assert clean_nontech_output("1. Red Fort In summary, both") == "1. Red Fort."
    assert is_truncated_v2("Delhi vs Jaipur: 1. Food or}", "nontech") is True

    cleaned_js = clean_coding_output(
        "Sure, here is the code:\n```js\nimport express from 'express';\n```\nHere is corrected code:\n```js\nshort();\n```",
        "app.js",
    )
    assert cleaned_js.startswith("// File: app.js")
    assert "import express" in cleaned_js and "short();" not in cleaned_js

    # Non-tech auto-continue under DualModelManagerSafe
    mgr = DualModelManagerSafe()
    nt_calls = []
    class NontechMockLlama:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def __call__(self, prompt, max_tokens=512, temperature=0.4, stop=None, stream=False, **kwargs):
            nt_calls.append((prompt, stop))
            if len(nt_calls) == 1:
                return {"choices": [{"text": "1. Red Fort\n2. India Gate or<|endinput|>"}]}
            return {"choices": [{"text": "3. Qutub Minar. Conclusion: Delhi historic aur lively city hai."}]}

    fake_mod = types.ModuleType("llama_cpp")
    fake_mod.Llama = NontechMockLlama
    prev = sys.modules.get("llama_cpp")
    sys.modules["llama_cpp"] = fake_mod
    mgr._get_path = lambda w: f"/tmp/{w}.gguf"
    try:
        nt_res = asyncio.run(mgr.generate_nontech_v2("Delhi 3 jagah batao"))
        assert len(nt_calls) == 2
        assert "<|endinput|>" not in nt_res
        assert "Qutub Minar" in nt_res
    finally:
        if prev is not None:
            sys.modules["llama_cpp"] = prev
        else:
            sys.modules.pop("llama_cpp", None)

    # Feedback store roundtrip in isolated temp file
    orig_fb = fb_store._FILE
    with tempfile.TemporaryDirectory() as td:
        fb_store._FILE = Path(td) / "fb.jsonl"
        assert fb_store.save_feedback("p1", "hi", "hello", "good", False)["ok"] is True
        assert fb_store.save_feedback("p2", "err", "bad", "bad", True)["ok"] is True
        counts = fb_store.get_counts()
        assert counts == {"good": 1, "bad": 1, "retry": 1}
    fb_store._FILE = orig_fb

    # Check templates_new/chat.html passes frontend human UI rules + required controls
    chat_html = Path("templates_new/chat.html").read_text(encoding="utf-8")
    assert check_frontend_ai_look(chat_html) == []
    for marker in ("Copy", "Share", "Edit", "Good", "Bad", "Retry", "File:", "/v1/feedback"):
        assert marker in chat_html

def test_web_both_tavily_and_duckduckgo_fallback():
    import services.web_both as wb

    assert wb.needs_fresh_web("aaj gold price kya hai?") is True
    assert wb.needs_fresh_web("today Delhi weather") is True
    assert wb.needs_fresh_web("Delhi me ghumne ki 3 jagah batao") is False
    assert wb.needs_fresh_web("Express hello world API") is False

    orig_t, orig_d, orig_f = wb.search_tavily, wb.search_duckduckgo, wb.fetch_page_text
    try:
        # 1. Tavily ok -> skips DuckDuckGo
        ddg_called = []
        wb.search_tavily = lambda q, max_results=3: {
            "ok": True,
            "source": "tavily",
            "answer": "24K gold is Rs 78,000 per 10g today.",
            "results": [{"title": "Gold Rate", "url": "https://example.com/gold", "snippet": "Rs 78,000"}],
        }
        wb.search_duckduckgo = lambda q, max_results=3: ddg_called.append(q) or {"ok": False}
        res_t = wb.search_both("aaj gold price kya hai?")
        assert res_t["used"] is True and res_t["source"] == "tavily"
        assert "78,000" in res_t["answer"] and ddg_called == []
        assert "Live Web Source (tavily)" in wb.format_web_context(res_t)

        # 2. Tavily fails -> DuckDuckGo + first page text fallback
        wb.search_tavily = lambda q, max_results=3: {"ok": False, "reason": "Tavily limit khatam"}
        wb.search_duckduckgo = lambda q, max_results=3: {
            "ok": True,
            "source": "duckduckgo",
            "results": [{"title": "Gold Live", "url": "https://ddg.example/gold", "snippet": ""}],
        }
        wb.fetch_page_text = lambda url: f"Fetched live text from {url}: Rs 78,100."
        res_d = wb.search_both("aaj gold price kya hai?")
        assert res_d["used"] is True and res_d["source"] == "duckduckgo"
        assert "78,100" in res_d["answer"] and "limit khatam" in res_d["tavily_reason"]

        # 3. Both fail -> fresh data nahi mila
        wb.search_duckduckgo = lambda q, max_results=3: {"ok": False, "reason": "DuckDuckGo timeout"}
        res_fail = wb.search_both("aaj gold price kya hai?")
        assert res_fail["used"] is False and res_fail["message"] == "fresh data nahi mila"
    finally:
        wb.search_tavily, wb.search_duckduckgo, wb.fetch_page_text = orig_t, orig_d, orig_f

def test_16_fixes_and_neon_db():
    import os
    from router import is_coding
    from services.security_middleware import is_blocked
    from services.web_both import format_web_sources
    from services.fix_all_issues import (
        build_strict_cache_key,
        clean_special_leaks,
        dedup_sources,
        format_history_for_route,
        should_continue_nontech,
    )
    import services.neon_db as neon_db

    # Issue 6: Router catches new Hinglish/web coding asks
    for p in ("To-Do app banao", "landing page banao", "button banao html css", "python function error de raha fix karo"):
        assert is_coding(p) is True, f"Expected coding for: {p}"

    # Issue 5: Strict cache key differs across full prompt & web_hash
    assert build_strict_cache_key("coding", "To-Do app banao") != build_strict_cache_key("coding", "Landing page banao")

    # Issue 9: Strip leaked special tokens
    assert clean_special_leaks("Hello dost<|user|>noise") == "Hello dost"

    # Issue 10: Don't continue finished sentences + dedup sources
    assert should_continue_nontech("Delhi historic city hai.") is False
    assert should_continue_nontech("1. Red Fort and") is True
    assert dedup_sources(["a", "b", "a"]) == ["a", "b"]
    src_block = format_web_sources({
        "source": "tavily",
        "links": [
            {"title": "Gold", "url": "https://g.com"},
            {"title": "Gold", "url": "https://g.com"},
        ],
    })
    assert src_block.count("https://g.com") == 1

    # Issue 8: History limits (2 for coding/browser, 4 for nontech)
    rows = [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(10)]
    assert len(format_history_for_route(rows, "coding")) == 4  # 2 turns * 2 msgs
    assert len(format_history_for_route(rows, "nontech", is_browser=True)) == 4
    assert len(format_history_for_route(rows, "nontech", is_browser=False)) == 8  # 4 turns * 2 msgs

    # Issue 13: Scanner paths blocked cleanly
    assert is_blocked("/config") is True
    assert is_blocked("/api/secrets") is True

    # Neon safe fallback when DATABASE_URL unset
    prev_db = os.environ.pop("DATABASE_URL", None)
    try:
        assert neon_db.init_db() is False
        assert neon_db.get_history("s1") == []
        assert neon_db.get_stats() == {"db": "off"}
        assert neon_db.save_chat("s1", "coding", "hi", "code") is None
    finally:
        if prev_db is not None:
            os.environ["DATABASE_URL"] = prev_db

def test_5_pipeline_fixes():
    import asyncio
    import tempfile
    from pathlib import Path
    from PIL import Image, ImageDraw
    from router import identify_message
    from services.doc_context import extract_pdf_projects, split_attached_message, get_doc_context
    from services.prompt_v3 import detect_language, build_granite_prompt_v3, is_bad_coding_output
    from services.fix_all_v2 import continue_without_repeat, get_cache_key
    from services.image_analyzer import analyze_image
    from services.dual_model_manager_safe import DualModelManagerSafe, NONTECH_MAX_TOKENS, CODING_MAX_TOKENS
    from session_memory import session_memory_store

    # Cause 1: Coding & doc prompts must NEVER route to greeting/identity
    assert identify_message("print('Hello World') iska file naam batao") != "identity"
    assert identify_message("Calculator banao Python me") == "coding"
    assert identify_message("Is pdf me kitne project hain?", has_doc=True) != "greeting"
    assert identify_message("hi", has_doc=True) == "normal"

    # Cause 2: Prompt V3 Python default + bad coding output guard
    assert detect_language("Calculator banao") == "Python"
    assert detect_language("Express me API banao") == "JavaScript"
    p_v3 = build_granite_prompt_v3("Calculator banao", "Python", "Sample doc")
    assert "Sirf Python me code do" in p_v3 and "Sample doc" in p_v3
    assert is_bad_coding_output("Main Somi hu! Batao kya banana hai", "Python") is True
    assert is_bad_coding_output("File: main.py\n```python\ndef greet():\n    print('Hello World')\ngreet()\n```", "Python") is False

    # P1 Token caps: 300 non-tech, 800 coding
    assert NONTECH_MAX_TOKENS == 300 and CODING_MAX_TOKENS == 800
    deduped = continue_without_repeat(
        "1. Red Fort ek historic monument hai\n2. India Gate",
        "1. Red Fort ek historic monument hai\n3. Qutub Minar Delhi me hai."
    )
    assert "Red Fort" not in deduped and "Qutub Minar" in deduped
    assert get_cache_key("nontech", "same", 900, doc_hash="aaa") != get_cache_key("nontech", "same", 900, doc_hash="bbb")

    # Cause 4: PDF project deterministic extraction + split_attached_message + Image analysis
    sample_pdf = "\n".join(f"{i}. Project {i} - React + Node.js - Demo app {i}" for i in range(1, 11))
    projects = extract_pdf_projects(sample_pdf)
    assert len(projects) == 10 and "Project 2" in projects[1]

    raw_att = (
        "[ATTACHED FILE: ideas.pdf (pdf)]\n"
        "--- BEGIN FILE CONTENT ---\n"
        + sample_pdf
        + "\n--- END FILE CONTENT ---\nUser Question: kitne project hain?"
    )
    clean_q, ext_doc = split_attached_message(raw_att)
    assert clean_q == "kitne project hain?" and "Project 10" in ext_doc

    sess = session_memory_store.get_or_create("test_pdf_sess_5")
    try:
        sess.pin_document("ideas.pdf", sample_pdf, "10 projects")
        doc_txt, doc_h = get_doc_context("test_pdf_sess_5", "kitne project")
        assert doc_h and "Project 10" in doc_txt
    finally:
        import shutil
        shutil.rmtree(Path("./pinned_docs/test_pdf_sess_5"), ignore_errors=True)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        img_p = Path(tf.name)
    try:
        im = Image.new("RGB", (200, 200), (0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.arc([30, 30, 170, 170], start=230, end=130, fill=(255, 255, 255), width=10)
        im.save(img_p)
        img_desc = analyze_image(str(img_p))
        assert "IMAGE ANALYSIS" in img_desc and ("black" in img_desc.lower() or "kaala" in img_desc.lower())
    finally:
        img_p.unlink(missing_ok=True)

    # Cause 5: Warmup skips safely while _swapping=True
    mgr = DualModelManagerSafe()
    mgr._swapping = True
    called = []
    mgr.current = lambda *a, **kw: called.append(a)
    assert asyncio.run(mgr.warm()) is False
    assert called == []

def test_notes_and_feedback_learning():
    import tempfile
    from pathlib import Path
    import services.feedback_store as fb_store
    import services.notes_store as notes_store

    orig_fb = fb_store._FILE
    orig_notes = notes_store._NOTES_FILE
    try:
        with tempfile.TemporaryDirectory() as td:
            fb_store._FILE = Path(td) / "fb.jsonl"
            notes_store._NOTES_FILE = Path(td) / "notes.json"

            # 1. Good feedback preserves style preference for session
            res_g = fb_store.save_feedback(
                "p_g", "Express API", "```js\napp.get('/', ...)\n```", "good", False, session_id="s_learn"
            )
            assert res_g["ok"] is True
            assert "KEEP STYLE" in fb_store.get_session_guidance("s_learn")

            # 2. Bad feedback with reason records correction rule
            res_b = fb_store.save_feedback(
                "p_b", "Calculator", "console.log(1)", "bad", True, reason="Python me do", session_id="s_learn"
            )
            assert res_b["ok"] is True and res_b["reason"] == "Python me do"
            assert "FIX RULE" in fb_store.get_session_guidance("s_learn")
            assert "Python me do" in fb_store.get_session_guidance("s_learn")

            # 3. Notes create + retrieve + HTML note rendering
            n = notes_store.create_shared_note("Explain Express", "## Summary\nExpress is fast.", session_id="s_learn")
            assert n["ok"] is True and n["url"].startswith("/notes/note_")
            loaded = notes_store.get_shared_note(n["note_id"])
            assert loaded is not None and loaded["title"] == "Explain Express"
            html_out = notes_store.render_note_html(loaded)
            assert "Somi" in html_out and "Explain Express" in html_out and "Download .md" in html_out

            # 4. Gradio /v1/share store + requirements build fix + session corrections + static icons
            import services.share_store as share_store
            from session_memory import save_session_correction, get_session_correction, clear_session_correction

            orig_share_dir = share_store.SHARE_DIR
            try:
                share_store.SHARE_DIR = str(Path(td) / "share")
                sid = share_store.create_share("Calculator", "def add(a,b): return a+b")
                loaded_share = share_store.get_share(sid)
                assert loaded_share is not None and loaded_share["prompt"] == "Calculator"
                assert "def add" in loaded_share["response"]
            finally:
                share_store.SHARE_DIR = orig_share_dir

            save_session_correction("s_corr", "Python me do")
            assert get_session_correction("s_corr") == "Python me do"
            clear_session_correction("s_corr")
            assert get_session_correction("s_corr") == ""

            assert "gradio" not in Path("requirements.txt").read_text(encoding="utf-8").lower()
            js_icons = Path("static/chat_icons.js").read_text(encoding="utf-8")
            css_icons = Path("static/chat_icons.css").read_text(encoding="utf-8")
            chat_v2_html = Path("templates_new/chat.html").read_text(encoding="utf-8")
            app_py_txt = Path("app.py").read_text(encoding="utf-8")
            assert ".message:hover .msg-actions" in css_icons and "opacity: 0;" in css_icons
            assert ".msg-wrap:hover .actions" in chat_v2_html and ".act-btn.icon-only" in chat_v2_html and "idx === lastAsstIdx" in chat_v2_html
            assert ".msg-row:hover .msg-actions" in app_py_txt and ".msg-act-btn.icon-only" in app_py_txt and "isLastAsst" in app_py_txt
            assert "SVG_ICONS" in js_icons and "aria-label" in js_icons and "somi-reset-btn" in js_icons and 'copyBtn.innerText = "Copy"' not in js_icons

            # 5. Every coding answer wraps cleanly with **File:** + fenced code + file comment
            from services.prompt_v3 import format_code_with_filename
            fmt_py = format_code_with_filename("def greet():\n    print('hi')", "Python greet function")
            assert "**File:** `app.py`" in fmt_py and "```python" in fmt_py and "# File: app.py" in fmt_py
            fmt_js = format_code_with_filename("```javascript\napp.get('/', (req,res)=>res.send('ok'));\n```", "Express server")
            assert "**File:** `app.js`" in fmt_js and "// File: app.js" in fmt_js
    finally:
        fb_store._FILE = orig_fb
        notes_store._NOTES_FILE = orig_notes

def test_p0_to_p3_fixes():
    import os
    import shutil
    from pathlib import Path
    import services.web_both as wb
    import services.neon_db as neon_db
    from services.doc_context import get_doc_context_typed
    from services.fix_all_v2 import NONTECH_SYSTEM, get_cache_key
    from services.fix_all_issues import dedup_repeated_lines, has_repeated_line, should_continue_nontech
    from services.dual_model_manager_safe import CODING_MAX_TOKENS, CODING_REPEAT_PENALTY, NONTECH_MAX_TOKENS, NONTECH_REPEAT_PENALTY
    from session_memory import session_memory_store

    # P0: Tight web gate + day/week freshness windows
    assert wb.needs_fresh_web("Mobile reels viral hone ke tips batao") is False
    assert wb.needs_fresh_web("Aaj dost ko ek pyaara message likho") is False
    assert wb.needs_fresh_web("Interview prep tips do") is False
    assert wb.needs_fresh_web("aaj gold price kya hai?") is True
    assert wb.needs_fresh_web("iPhone 16 price in India") is True
    assert wb._choose_fresh_days("iPhone 16 price") == 7
    assert wb._choose_fresh_days("today Delhi weather") == 1

    # P0: Image vs PDF isolation + small PDF full-text preservation + category cache separation
    sess_iso = session_memory_store.get_or_create("sess_p0_iso")
    try:
        small_pdf = "\n".join(f"{i}. Item {i} unique PDF entry" for i in range(1, 21))
        sess_iso.pin_document("notes.pdf", small_pdf, "small pdf")
        doc_t, _, cat_doc = get_doc_context_typed("sess_p0_iso", "pdf me item 18 kya hai?")
        assert cat_doc == "doc" and "Item 18" in doc_t and "Item 1" in doc_t

        sess_iso.pin_document("dsa.png", "IMAGE ANALYSIS\n- OCR Text: DSA\n- Background: black", "image")
        img_t, _, cat_img = get_doc_context_typed("sess_p0_iso", "Is image me kya likha hai?")
        assert cat_img == "image" and "DSA" in img_t and "unique PDF entry" not in img_t
    finally:
        shutil.rmtree(Path("./pinned_docs/sess_p0_iso"), ignore_errors=True)

    assert get_cache_key("nontech", "hi", 300, doc_hash="h1", category="chat") != get_cache_key("nontech", "hi", 300, doc_hash="h1", category="image")

    # P1: Token caps (300/800), coding repeat_penalty=1.05, repeat detector & smart continue, prompt rules
    assert NONTECH_MAX_TOKENS == 300 and CODING_MAX_TOKENS == 800
    assert CODING_REPEAT_PENALTY == 1.05 and NONTECH_REPEAT_PENALTY == 1.15
    rep_sample = "11. Visit Connaught Place in evening.\n12. Visit Connaught Place in evening."
    assert has_repeated_line(rep_sample) is True
    assert should_continue_nontech(rep_sample) is False
    assert dedup_repeated_lines(rep_sample).count("Connaught Place") == 1
    assert "candidate" in NONTECH_SYSTEM.lower() and "repeat" in NONTECH_SYSTEM.lower()

    # P2: Neon docs fallback when DATABASE_URL unset
    prev_db = os.environ.pop("DATABASE_URL", None)
    try:
        assert neon_db.save_doc("s1", "h1", "a.pdf", "text", "doc") is False
        assert neon_db.get_docs_for_session("s1") == []
    finally:
        if prev_db is not None:
            os.environ["DATABASE_URL"] = prev_db


def test_image_video_and_lazy_moondream_vision():
    import asyncio
    import os
    import shutil
    import tempfile
    import time
    import types
    from pathlib import Path
    from PIL import Image, ImageDraw

    import security_check
    from services.doc_context import classify_doc_type, get_doc_context_typed, get_session_media_thumb, save_session_media_thumb
    from services.dual_model_manager_safe import (
        MODELS,
        VISION_IDLE_UNLOAD_SEC,
        VISION_MMPROJ,
        VISION_N_CTX,
        VISION_TIMEOUT_SEC,
        DualModelManagerSafe,
        needs_vision_model,
    )
    from services.image_analyzer import analyze_image_pil_and_bgr, format_image_facts, make_media_thumbnail_b64
    from services.video_analyzer import MAX_FRAMES, FRAME_MAX_DIM, MAX_VIDEO_BYTES, MAX_VIDEO_SEC, analyze_video_bytes
    from session_memory import session_memory_store

    # 1. Synthetic DSA-style logo (black bg, white outer circle cut on LEFT, white bold center glyph)
    img_left = Image.new("RGB", (240, 240), (0, 0, 0))
    d = ImageDraw.Draw(img_left)
    # Arc from -50 deg to +230 deg? Wait: Pillow angle 0=3 o'clock (right), 90=bottom, 180=left, 270=top
    # To leave LEFT (180 deg) open, draw from 230 to 490 (i.e. bottom-left -> bottom -> right -> top -> top-left)
    d.arc((24, 24, 216, 216), start=225, end=135, fill=(255, 255, 255), width=16)
    d.rectangle((86, 95, 154, 145), fill=(255, 255, 255))

    facts_left = analyze_image_pil_and_bgr(img_left)
    facts_block = format_image_facts(facts_left)
    assert "[IMAGE FACTS]" in facts_block
    assert "black (#000000)" in facts_left["background"]
    assert "white (#FFFFFF)" in facts_left["text_color"]
    assert "#000000" in facts_left["top3_colors"] and "#FFFFFF" in facts_left["top3_colors"]
    assert "left" in facts_left["shape"].lower() and "circle" in facts_left["shape"].lower()
    assert facts_left["font"] == "bold"

    # Right-side gap check
    img_right = Image.new("RGB", (240, 240), (0, 0, 0))
    d2 = ImageDraw.Draw(img_right)
    d2.arc((24, 24, 216, 216), start=45, end=315, fill=(255, 255, 255), width=16)
    facts_right = analyze_image_pil_and_bgr(img_right)
    assert "right" in facts_right["shape"].lower()

    thumb_uri = make_media_thumbnail_b64(img_left, max_dim=384)
    assert thumb_uri.startswith("data:image/jpeg;base64,")

    # 2. Media upload size limits: Image 5MB, Video 50MB, Doc 10MB
    with tempfile.TemporaryDirectory() as td:
        big_img = Path(td) / "big.png"
        with open(big_img, "wb") as f:
            f.seek(6 * 1024 * 1024)
            f.write(b"\x89PNG\r\n\x1a\n")
        ok_img, msg_img = security_check.check_file(str(big_img), "big.png")
        assert ok_img is False and "5MB" in msg_img

        ok_vid_path = Path(td) / "clip.mp4"
        with open(ok_vid_path, "wb") as f:
            f.write(b"\x00" * 1024)
        ok_v, _ = security_check.check_file(str(ok_vid_path), "clip.mp4")
        assert ok_v is True

    # 3. Video analyzer limits & [VIDEO FACTS] output
    assert MAX_VIDEO_BYTES == 50 * 1024 * 1024
    assert MAX_VIDEO_SEC == 60.0 and MAX_FRAMES == 6 and FRAME_MAX_DIM == 384
    too_big_vid = analyze_video_bytes(b"0" * (MAX_VIDEO_BYTES + 10), "huge.mp4")
    assert "50MB" in too_big_vid["extracted_text"]

    # Create a tiny valid MP4 with OpenCV and verify frame sampling + 384px resize + [VIDEO FACTS]
    import cv2
    import numpy as np
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
        mp4_path = tf.name
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(mp4_path, fourcc, 2.0, (480, 480))
        for i in range(8):
            frame = np.zeros((480, 480, 3), dtype=np.uint8)
            cv2.circle(frame, (240, 240), 100 + i * 2, (255, 255, 255), 10)
            vw.write(frame)
        vw.release()
        with open(mp4_path, "rb") as vf:
            v_res = analyze_video_bytes(vf.read(), "demo.mp4")
        assert "[VIDEO FACTS]" in v_res["extracted_text"]
        assert v_res["metadata"]["frames_sampled"] <= 6
    finally:
        if os.path.exists(mp4_path):
            os.unlink(mp4_path)

    # 4. Fix 4: Chat visual questions (background, position left/right, design/character) bring VL back!
    assert needs_vision_model("image me background kya hai?", facts_block) is True
    assert needs_vision_model("circle kata hua left hai ya right?", facts_block) is True
    assert needs_vision_model("ye image dekh kar kaisa lag raha hai aesthetic?", facts_block) is True
    assert needs_vision_model("is design ko behtar kaise banaye?", facts_block) is True
    assert needs_vision_model("video me pehle kya aaya baad me kya aaya?", "[VIDEO FACTS]\naudio text: hello") is False

    # 5. Qwen2-VL-2B v5 config, single-slot swap (n_ctx=4096, threads=4, n_batch=512, MTMDChatHandler/Qwen25VL, 300s idle unload)
    assert "qwen2-vl-2b-instruct-q6_k_l" in MODELS["vision"][1].lower()
    assert "mmproj-qwen2-vl-2b" in VISION_MMPROJ[1].lower()
    assert VISION_N_CTX == 4096 and VISION_TIMEOUT_SEC == 120.0 and VISION_IDLE_UNLOAD_SEC == 300.0

    mgr = DualModelManagerSafe()
    vision_calls = []

    class FakeQwen25VLHandler:
        def __init__(self, clip_model_path=""):
            self.clip_model_path = clip_model_path

    class FakeVisionLlama:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
        def close(self):
            self.closed = True
        def create_chat_completion(self, messages, max_tokens=512, temperature=0.2):
            vision_calls.append((self.kwargs, messages))
            return {"choices": [{"message": {"content": "Design clean aur minimal black-white contrast me hai."}}]}

    fake_lcpp = types.ModuleType("llama_cpp")
    fake_lcpp.Llama = FakeVisionLlama
    fake_fmt = types.ModuleType("llama_cpp.llama_chat_format")
    fake_fmt.Qwen25VLChatHandler = FakeQwen25VLHandler
    prev_lcpp = sys.modules.get("llama_cpp")
    prev_fmt = sys.modules.get("llama_cpp.llama_chat_format")
    sys.modules["llama_cpp"] = fake_lcpp
    sys.modules["llama_cpp.llama_chat_format"] = fake_fmt
    mgr._download_hf_file = lambda repo, fname: f"/tmp/{fname}"
    try:
        v_ans = asyncio.run(mgr.generate_vision_safe("ye image dekh kar kaisa lag raha hai?", image_data_url=thumb_uri))
        assert "contrast" in v_ans
        # Fix 2: Vision stays warm in RAM during 300s window, unloads only after >=300s idle
        assert mgr.current_type == "vision"
        assert vision_calls[0][0]["n_ctx"] == 4096
        assert vision_calls[0][0]["n_threads"] == 2
        assert vision_calls[0][0]["n_batch"] == 1024
        assert vision_calls[0][0]["n_gpu_layers"] == 0
        assert asyncio.run(mgr.unload_if_vision_idle()) is False
        mgr._last_vision_used_at = time.time() - 310.0
        assert asyncio.run(mgr.unload_if_vision_idle()) is True
        assert mgr.current is None and mgr.current_type is None

        # Also test Universal Deep Ingest pipeline end-to-end (Image -> Universal JSON, no vision needed during chat!)
        import io as _io
        from services.universal_ingest import ingest_audio_bytes, ingest_image_bytes, ingest_video_bytes
        from services.image_qa_guard import extract_facts_json_from_doc
        buf = _io.BytesIO()
        img_left.save(buf, format="PNG")
        ing_res = asyncio.run(ingest_image_bytes("dsa.png", buf.getvalue(), size_kb=5.0))
        ujson = ing_res["universal_json"]
        assert ujson["file_type"] == "image" and ujson["schema_version"] == "v6"
        for req_k in ("schema_version", "meta", "type_style", "file_type", "subject_type", "center_colors", "background_colors", "caption", "traits", "summary", "persons", "objects", "colors", "text_present", "texts", "layout", "missing_fields", "vision_model"):
            assert req_k in ujson
        assert "confidence" not in ujson and "overall_confidence" not in ujson
        assert "specific_db" not in ujson and "specific_cloud" not in ujson
        assert "[UNIVERSAL MEDIA JSON]" in ing_res["extracted_text"]
        assert extract_facts_json_from_doc(ing_res["extracted_text"])["file_type"] == "image"
        # Fix 4 & Rule 4: Baseline fallback entry triggers VL re-check; explicit correction always triggers VL
        assert needs_vision_model("ye image dekh kar kaisa lag raha hai?", ing_res["extracted_text"]) is True
        assert needs_vision_model("ye answer galat hai dobara check karo", ing_res["extracted_text"]) is True

        aud_ing = asyncio.run(ingest_audio_bytes("clip.wav", b"RIFF0000WAVEfmt "))
        assert aud_ing["universal_json"]["file_type"] == "audio"
    finally:
        if prev_lcpp is not None:
            sys.modules["llama_cpp"] = prev_lcpp
        else:
            sys.modules.pop("llama_cpp", None)
        if prev_fmt is not None:
            sys.modules["llama_cpp.llama_chat_format"] = prev_fmt
        else:
            sys.modules.pop("llama_cpp.llama_chat_format", None)

    # 6. Follow-up persistence across turns (video & image never pull stale PDF)
    sid = "sess_media_followup_test"
    sess_m = session_memory_store.get_or_create(sid)
    try:
        save_session_media_thumb(sid, thumb_uri)
        assert get_session_media_thumb(sid).startswith("data:image/jpeg;base64,")
        sess_m.pin_document("resume.pdf", "PDF content only", "pdf")
        sess_m.pin_document("demo.mp4", "[VIDEO FACTS]\naudio text: Redis tutorial\nframe 1 (0.0s): text: Redis", "video")
        assert classify_doc_type("demo.mp4", "[VIDEO FACTS]") == "video"
        v_ctx, _, v_cat = get_doc_context_typed(sid, "video me pehle kya aaya?")
        assert v_cat == "video" and "Redis tutorial" in v_ctx and "PDF content only" not in v_ctx
    finally:
        shutil.rmtree(Path(f"./pinned_docs/{sid}"), ignore_errors=True)
        thumb_file = Path(f"./media_cache/{sid}.thumb")
        if thumb_file.exists():
            thumb_file.unlink()


def test_4layer_image_diagram_and_hallucination_guard():
    import json
    from PIL import Image

    from services.image_analyzer import (
        _cap_image_size,
        _infer_relations_layer4,
        _map_frameworks_layer3,
        format_image_facts,
    )
    from services.image_qa_guard import (
        build_grounded_fallback_answer,
        check_missing_fact_question,
        extract_facts_json_from_doc,
        format_image_json_response,
        is_image_code_build_request,
        is_image_json_request,
        validate_image_answer,
    )
    from services.doc_context import get_session_media_thumb, save_session_media_thumb
    from pathlib import Path

    # Rule F: Max resize <= 1024px
    huge_img = Image.new("RGB", (2400, 1200), (240, 235, 220))
    capped = _cap_image_size(huge_img)
    assert max(capped.size) == 1024 and capped.size == (1024, 512)

    # Layer 3 Logo Mapping + Layer 4 Diagram Relations on Backend Architecture items
    positioned_items = [
        {"text": "Backend", "pos": "top", "cx": 0.5, "cy": 0.1, "color": "orange"},
        {"text": "Mobile app", "pos": "left", "cx": 0.18, "cy": 0.4, "color": "black"},
        {"text": "Web app", "pos": "left", "cx": 0.18, "cy": 0.65, "color": "black"},
        {"text": "Server", "pos": "center", "cx": 0.5, "cy": 0.5, "color": "black"},
        {"text": "dj", "pos": "center", "cx": 0.45, "cy": 0.6, "color": "green"},
        {"text": "JS", "pos": "center", "cx": 0.52, "cy": 0.6, "color": "green"},
        {"text": "L", "pos": "center", "cx": 0.58, "cy": 0.6, "color": "red"},
        {"text": "Database", "pos": "right", "cx": 0.82, "cy": 0.4, "color": "black"},
        {"text": "Media storage", "pos": "right", "cx": 0.82, "cy": 0.65, "color": "black"},
        {"text": "Daniel Diaz", "pos": "bottom-left", "cx": 0.15, "cy": 0.9, "color": "orange"},
    ]
    fws = _map_frameworks_layer3("Backend dj JS L Server Database", positioned_items)
    assert "Django - dj green" in fws
    assert "Node.js - JS green hexagon" in fws
    assert "Laravel - red L" in fws

    rel = _infer_relations_layer4(positioned_items)
    assert rel["title"] == "Backend"
    assert "Server -> Mobile app" in rel["arrows"]
    assert "Server -> Database" in rel["arrows"]
    assert "Daniel Diaz - bottom-left orange badge" == rel["credit"]

    backend_facts = format_image_facts({
        "text": "Backend | Mobile app | Web app | Server | dj | JS | L | Database | Media storage | Daniel Diaz",
        "background": "beige (#F0EBD8)",
        "text_color": "black (#000000)",
        "top3_colors": "beige #F0EBD8 (78%), black #000000 (15%), orange #FF8000 (7%)",
        "shape": "5 diagram boxes / nodes detected",
        "font": "bold",
        "positioned_labels": [f"{i['text']} - {i['pos']}" for i in positioned_items],
        "frameworks": fws,
        "arrows": rel["arrows"],
        "facts_json": {
            "title": rel["title"],
            "labels": [i["text"] for i in positioned_items],
            "positioned_labels": [f"{i['text']} - {i['pos']}" for i in positioned_items],
            "clients": rel["clients"],
            "server": rel["server"],
            "frameworks": fws,
            "storage": rel["storage"],
            "credit": rel["credit"],
            "arrows": rel["arrows"],
            "background": "beige (#F0EBD8)",
            "text_color": "black (#000000)",
            "specific_db": "NOT MENTIONED",
            "specific_cloud": "NOT MENTIONED",
            "font_name": "NOT MENTIONED",
        },
    })
    parsed_fj = extract_facts_json_from_doc(backend_facts)
    assert parsed_fj and parsed_fj["specific_db"] == "NOT MENTIONED"

    # Type 6 (JSON only), Type 7 (Code build), Type 8 (Absent fact refusal)
    assert is_image_json_request("Is image ka JSON banao", backend_facts) is True
    json_ans = format_image_json_response(parsed_fj, backend_facts)
    assert json_ans.startswith("```json") and "Daniel Diaz" in json_ans
    assert is_image_code_build_request("Is image me kaunsa database hai?") is False
    assert is_image_code_build_request("Is logo jaisa HTML code banao") is True

    missing_db = check_missing_fact_question("Is image me kaunsa database hai?", parsed_fj, backend_facts)
    assert missing_db and "mention nahi hai" in missing_db
    missing_cloud = check_missing_fact_question("Kya AWS use hua hai?", parsed_fj, backend_facts)
    assert missing_cloud and "mention nahi hai" in missing_cloud

    # Section E Validation: catches AWS, MongoDB, Amit, Deter; allows grounded Django/Database
    ok_bad1, bad1 = validate_image_answer("Isme AWS aur MongoDB use hua hai.", backend_facts, "Cloud batao")
    assert ok_bad1 is False and "AWS" in bad1 and "MongoDB" in [b.title() if len(b) > 4 else b for b in bad1] or "Mongodb" in bad1
    ok_bad2, bad2 = validate_image_answer("Ye image Amit aur Deter ke liye hai.", backend_facts, "Author batao")
    assert ok_bad2 is False and ("Amit" in bad2 or "Deter" in bad2)
    ok_good, bad_good = validate_image_answer("Server center me hai aur Database right me hai. Frameworks Django, Node.js aur Laravel hain.", backend_facts, "Database aur frameworks batao")
    assert ok_good is True and bad_good == []

    fb_ans = build_grounded_fallback_answer(parsed_fj, backend_facts, "Arrow aur flow kya hai?")
    assert "Server -> Database" in fb_ans

    # Rule 5: doc_hash isolated thumbnail cache
    sid_hash = "sess_hash_iso"
    try:
        save_session_media_thumb(sid_hash, "data:image/jpeg;base64,AAA", doc_hash="hash_dsa")
        save_session_media_thumb(sid_hash, "data:image/jpeg;base64,BBB", doc_hash="hash_backend")
        assert get_session_media_thumb(sid_hash, doc_hash="hash_dsa").endswith("AAA")
        assert get_session_media_thumb(sid_hash, doc_hash="hash_backend").endswith("BBB")
    finally:
        for p in Path("./media_cache").glob(f"{sid_hash}*.thumb"):
            p.unlink(missing_ok=True)


def test_universal_vision_pipeline_and_fixes():
    from services.dual_model_manager_safe import VISION_IDLE_TIMEOUT, VISION_MAX_TOKENS, VISION_TEMPERATURE
    from services.image_qa_guard import validate_image_answer
    from services.vision_pipeline import (
        build_vision_prompt_for_type,
        check_image_mismatch,
        chunk_ocr_text,
        classify_image_type,
        image_hash,
        summarize_text_heavy_ocr,
        validate_vision_output,
    )

    assert len(image_hash(b"test-bytes")) == 16
    assert VISION_IDLE_TIMEOUT == 300.0 and VISION_MAX_TOKENS == 512 and VISION_TEMPERATURE == 0.1

    # Classify types cleanly
    assert classify_image_type("Character hairstyle aur kapde batao", "boy blue") == "character"
    assert classify_image_type("Summarize this page", "word " * 95) == "text_heavy"
    assert classify_image_type("Backend architecture arrows flow", "Server Database") == "diagram"
    assert classify_image_type("Logo colors batao", "DSA", {"shape": "1 circle"}) == "logo_banner"

    # Prompt customization & quoted OCR validation
    dp = build_vision_prompt_for_type("diagram", "Arrow batao", "Server Database")
    assert "DIAGRAM" in dp and "Do NOT invent" in dp
    cp = build_vision_prompt_for_type("character", "Appearance batao", "")
    assert "hairstyle" in cp and "clothing" in cp

    validated = validate_vision_output('The sign says "DSA" and also mentions "FAKECORP".', ["DSA"])
    assert '"DSA"' in validated and "FAKECORP" not in validated

    # Mismatch guard: character prompt on diagram -> clean refusal
    mis = check_image_mismatch("Character appearance aur hairstyle batao", "", {"arrows": ["Server -> Database"], "labels": ["Server", "Database"]})
    assert mis and "character" in mis.lower()

    # Text-heavy chunking (>1500 chars -> 1000-char chunks)
    long_ocr = ("Sentence about distributed microservices architecture scaling smoothly. " * 35).strip()
    assert len(long_ocr) > 1500
    chunks = chunk_ocr_text(long_ocr, chunk_size=1000)
    assert len(chunks) >= 2 and all(len(c) <= 1000 for c in chunks)
    chunked_summary = summarize_text_heavy_ocr(long_ocr)
    assert "[Chunk 1/" in chunked_summary

    # ImageGuard verb / sentence-starter regression fix
    prose_ans = "Observe the clean diagram. Determine the layout. Based on OCR, There is a Server box. They connect nicely."
    ok_verbs, bad_verbs = validate_image_answer(prose_ans, "[IMAGE FACTS]\nlabels: Server", "Describe image")
    assert ok_verbs is True and bad_verbs == []


def test_6_universal_image_fixes_v2():
    import asyncio
    import io as _io
    import json
    from PIL import Image, ImageDraw
    import services.universal_ingest as ui_mod
    from services.dual_model_manager_safe import VISION_INGEST_TIMEOUT_SEC, needs_vision_model
    from services.image_qa_guard import (
        extract_requested_json_keys,
        format_image_json_response,
        format_strict_json_answer,
        is_stale_media_cache,
        validate_json_keys_strict,
    )
    from services.vision_pipeline import check_image_mismatch, is_clean_ocr_token

    assert VISION_INGEST_TIMEOUT_SEC >= 180.0

    # Fix 3: Strict OCR Gate rejects hair-line / symbol noise (<65 conf or non-alnum)
    assert is_clean_ocr_token("///", 45.0) is False
    assert is_clean_ocr_token("re", 42.0) is False
    assert is_clean_ocr_token("===", 85.0) is False
    assert is_clean_ocr_token("DSA", 90.0) is True

    # Fix 1 & 2: Mock VL ingest for anime character -> stores vision_model='Qwen2-VL-2B', persons[], NO diagram keys
    anime_img = Image.new("RGB", (320, 320), (30, 35, 55))
    d = ImageDraw.Draw(anime_img)
    d.ellipse((110, 60, 210, 160), fill=(240, 210, 190))
    buf = _io.BytesIO()
    anime_img.save(buf, format="JPEG")
    anime_bytes = buf.getvalue()

    orig_ingest_vision = ui_mod.safe_dual_manager.ingest_vision_once
    async def _fake_vl_ingest(urls, prompt, max_tokens=256, timeout_sec=180.0, temperature=0.1):
        return {
            "ok": True,
            "timed_out": False,
            "text": json.dumps({
                "subject_type": "character",
                "summary": "Anime boy with spiky silver hair wearing a dark coat holding a katana sword.",
                "persons": [{"description": "anime boy", "hair": "spiky silver hair", "clothing": "dark high-collar coat", "accessories": "katana"}],
                "objects": ["katana sword"],
                "colors": ["dark blue background", "silver hair", "black coat"],
                "text_present": False,
                "texts": [],
                "layout": "character centered holding sword on right",
            }),
            "error": "",
        }
    ui_mod.safe_dual_manager.ingest_vision_once = _fake_vl_ingest
    try:
        ing = asyncio.run(ui_mod.ingest_image_bytes("anime.jpg", anime_bytes, size_kb=12.0))
        uj = ing["universal_json"]
        assert uj["schema_version"] == "v6"
        assert uj["vision_model"] == "Qwen2-VL-2B"
        assert uj["subject_type"] == "character"
        assert uj["text_present"] is False and uj["texts"] == []
        assert len(uj["persons"]) == 1 and "silver" in str(uj["persons"][0]["hair"])
        assert any("katana sword" in (o.get("name", "") if isinstance(o, dict) else str(o)) for o in uj["objects"])
        for bad_diag in ("server", "frameworks", "storage", "specific_db", "specific_cloud"):
            assert bad_diag not in uj

        # Fix 4 & Rule 4: Mismatch guard allows character questions; VL reload skips already-extracted clothing & triggers for missing character_name
        assert check_image_mismatch("Character appearance aur hairstyle batao", ing["extracted_text"], uj) is None
        assert needs_vision_model("is image me character kya pehna hai?", ing["extracted_text"]) is False
        assert needs_vision_model("is character ka naam aur series kya hai?", ing["extracted_text"]) is True

        # Fix 5 & P1: Cache versioning invalidates old baseline or pre-v6 poisoned entries
        assert is_stale_media_cache('{"vision_model": "baseline"}', "image") is True
        assert is_stale_media_cache('{"schema_version": "v5", "vision_model": "Qwen2-VL-2B"}', "image") is True
        assert is_stale_media_cache("[IMAGE FACTS]\ntext: DSA", "image") is True
        assert is_stale_media_cache(ing["extracted_text"], "image") is False
    finally:
        ui_mod.safe_dual_manager.ingest_vision_once = orig_ingest_vision

    # Fix 6: Enforce user-requested JSON keys strictly (reject extra keys)
    req_keys = extract_requested_json_keys("Return JSON with keys: character, clothing, weapon")
    assert req_keys == ["character", "clothing", "weapon"]
    ok_extra, _ = validate_json_keys_strict('{"character":"boy","clothing":"coat","weapon":"sword","extra":1}', req_keys)
    assert ok_extra is False
    ok_exact, parsed_ex = validate_json_keys_strict('```json\n{"character":"boy","clothing":"coat","weapon":"sword"}\n```', req_keys)
    assert ok_exact is True and parsed_ex["weapon"] == "sword"
    enforced = format_strict_json_answer(parsed_ex, req_keys)
    assert '"extra"' not in enforced and '"weapon"' in enforced
    # Generic JSON hides diagram fields when non-diagram
    gen_json_str = format_image_json_response({"subject_type": "character", "summary": "anime", "server": "NOT MENTIONED"}, "")
    assert '"server"' not in gen_json_str


def test_depth_v3_dudo_manga_6_prompts():
    """Verify 3-pass Depth v3, 10 sections, OCR 'vw' drop, monochrome gate, Rule 5 validator, Rule 4 incremental update, and zero File:app.py leak."""
    import asyncio
    import io as _io
    import json
    from PIL import Image, ImageDraw
    import services.universal_ingest as ui_mod
    from services.dual_model_manager_safe import (
        VISION_CHAT_MAX_TOKENS,
        VISION_REPEAT_PENALTY,
        VISION_TEMPERATURE,
        needs_vision_model,
    )
    from services.image_qa_guard import (
        check_missing_fact_question,
        classify_question_type,
        detect_triggered_update_field,
        extract_requested_json_keys,
        format_image_json_response,
        format_strict_json_answer,
    )
    from services.vision_pipeline import is_clean_ocr_token, sanitize_vision_text, validate_depth_schema

    # 1. Decoding defaults & strict >2 char OCR gate ('vw' rejected)
    assert VISION_CHAT_MAX_TOKENS == 256
    assert VISION_TEMPERATURE == 0.1
    assert is_clean_ocr_token("vw", 88.0) is False
    assert is_clean_ocr_token("mu", 95.0) is False
    assert is_clean_ocr_token("DSA", 80.0) is True

    # 2. Rule 5 Validation Gate catches dot collapse, HTML/prompt leaks, missing person, logo contradiction
    ok_dot, r_dot, _ = validate_depth_schema({"summary": ".... Sullivan / Lou .... / ...."}, has_face=False)
    assert ok_dot is False and "dot_slash_collapse" in r_dot
    ok_html, r_html, _ = validate_depth_schema({"summary": "Nice panel </head> File: app.py"}, has_face=False)
    assert ok_html is False and "prompt_or_html_leak" in r_html
    ok_contra, r_contra, repaired = validate_depth_schema({"subject_type": "logo", "summary": "male character", "persons": []}, has_face=True)
    assert ok_contra is False and "missing_person_with_face" in r_contra and "logo_vs_person_contradiction" in r_contra
    assert repaired["subject_type"] == "illustration" and len(repaired["persons"]) == 1

    # 3. 3-Pass Depth ingest on monochrome 236x236 panel with left white speech bubble
    panel = Image.new("RGB", (236, 236), (22, 22, 22))
    dr = ImageDraw.Draw(panel)
    dr.ellipse((8, 120, 62, 195), fill=(248, 248, 248))  # left bubble
    buf = _io.BytesIO()
    panel.save(buf, format="JPEG")
    panel_bytes = buf.getvalue()

    calls = []
    orig_iv = ui_mod.safe_dual_manager.ingest_vision_once
    async def _mock_vl_3pass(urls, prompt, max_tokens=220, timeout_sec=180.0, temperature=0.0):
        calls.append(prompt)
        if "face crop" in prompt.lower():
            return {"ok": True, "timed_out": False, "text": json.dumps({"hair": "black topknot bun", "mark": "left forehead stitches", "expression": "serious", "action": "hand covering mouth"}), "error": ""}
        if "speech bubble crop" in prompt.lower():
            return {"ok": True, "timed_out": False, "text": "UNCLEAR", "error": ""}
        return {
            "ok": True,
            "timed_out": False,
            "text": json.dumps({
                "type_style": {"subject_type": "illustration", "medium": "manga", "shading": "ink hatching"},
                "summary": "Black-white manga close-up of a male character with hand over mouth",
                "summary_detail": "Monochrome manga close-up panel. Male character with dark topknot and oval speech bubble on left.",
                "persons": [{"id": 1, "position": "center", "hair": "black topknot", "clothing": "not clearly visible", "action": "hand near mouth", "accessories": "no weapon"}],
                "objects": [{"name": "speech bubble", "position": "left", "count": 1}],
                "colors": ["black", "white"],
                "text_present": False,
                "texts": [],
                "identity_guess": {"name": "Suguru Geto", "series": "Jujutsu Kaisen", "confidence": 0.72},
                "missing_fields": ["bubble_text", "jacket_color"],
            }),
            "error": "",
        }

    ui_mod.safe_dual_manager.ingest_vision_once = _mock_vl_3pass
    try:
        res = asyncio.run(ui_mod.ingest_image_bytes("dudo.jpg", panel_bytes, size_kb=8.0))
        uj = res["universal_json"]
        assert uj["schema_version"] == "v6" and uj["version"] == 1
        assert uj["type_style"]["subject_type"] == "illustration"
        assert uj["type_style"]["is_colored"] is False
        assert uj["colors"] == ["black", "white"]
        assert uj["text_present"] is False and uj["texts"] == []
        assert "bubble_text" in uj["missing_fields"] and "jacket_color" in uj["missing_fields"]
        assert uj["identity_guess"]["series"] == "Jujutsu Kaisen"
        assert "confidence" not in uj and isinstance(uj["source"], dict) and isinstance(uj["missing"], dict)

        # Monochrome short-circuit: jacket color alone answers deterministically without running VL/re-extract
        mono_ans = check_missing_fact_question("Is character ke jacket ka color kya hai?", uj, res["extracted_text"])
        assert mono_ans and "is_colored: false" in mono_ans
        assert detect_triggered_update_field("Is character ke jacket ka color kya hai?", uj) is None
        # Compound question (jacket color + weapon) passes to model instead of short-circuiting weapon
        assert check_missing_fact_question("Is character ka jacket color aur weapon batao?", uj, res["extracted_text"]) is None

        # Question type cache scoping & Rule 4 targeted update (needs_update / add_new_data / re_extract_only)
        assert classify_question_type("Speech bubble me kya likha hai?") == "bubble_text"
        assert ui_mod.needs_update(uj, "bubble_text") is True
        assert ui_mod.needs_update(uj, "style") is False
        assert detect_triggered_update_field("Speech bubble me kya likha hai?", uj) == "bubble_text"

        upd_j, upd_doc = asyncio.run(ui_mod.re_extract_only("bubble_text", res["_thumbnail_b64"], uj, "Speech bubble me kya likha hai?"))
        assert upd_j["version"] == 2 and upd_j["meta"]["version"] == 2
        assert upd_j["source"]["bubble_text"] == "crop"
        assert "bubble_text" in upd_j["missing_fields"]

        # Direct add_new_data check when field resolves with >=0.6 confidence
        patched = ui_mod.add_new_data(upd_j, "bubble_text", ["Hello"], 0.85, "crop")
        assert patched["version"] == 3 and "bubble_text" not in patched["missing_fields"]

        # Prompt 6 JSON keys: extract all 6 keys, enforce no NOT MENTIONED, strip internal boxes
        keys6 = extract_requested_json_keys("6 keys me JSON do: character, series, medium, action, mark, clothing")
        assert keys6 == ["character", "series", "medium", "action", "mark", "clothing"]
        strict6 = format_strict_json_answer({"character": "Suguru Geto", "series": "Jujutsu Kaisen", "medium": "manga", "action": "hand covering mouth", "mark": "stitches"}, keys6)
        assert '"clothing": "not clearly visible"' in strict6
        assert "NOT MENTIONED" not in strict6 and "File: app.py" not in strict6
        clean_full_json = format_image_json_response(uj, "")
        assert '"face_boxes"' not in clean_full_json and '"type_style"' in clean_full_json
        assert sanitize_vision_text("Good response </head> junk") == "Good response"
    finally:
        ui_mod.safe_dual_manager.ingest_vision_once = orig_iv


def test_universal_image_v4_all_types():
    """Verify universal_image_v4: pixel truth, diagram->screenshot fix, arrow strip, text dedup, compact facts, invent check, and vision lock."""
    from PIL import Image, ImageDraw
    from services.universal_image_v4 import (
        build_answer_prompt,
        build_vision_prompt,
        check_answer,
        compress_facts,
        crop_boxes,
        guess_type_hint,
        parse_json_safe,
        pixel_stats,
        route_decision,
        second_pass_prompt,
        validate_and_fix,
    )

    # 1. Colored image vs grayscale pixel_stats truth
    colored_img = Image.new("RGB", (400, 220), (15, 25, 45))
    ImageDraw.Draw(colored_img).rectangle((20, 20, 200, 140), fill=(35, 190, 85))
    st_col = pixel_stats(colored_img)
    assert st_col["is_colored"] is True and st_col["send_width"] == 1280

    mono_img = Image.new("RGB", (200, 300), (20, 20, 20))
    ImageDraw.Draw(mono_img).ellipse((10, 40, 80, 120), fill=(245, 245, 245))
    st_mono = pixel_stats(mono_img)
    assert st_mono["is_colored"] is False and st_mono["send_width"] == 1024

    # 2. Wrong 'diagram' on GitHub/profile screenshot -> fixed to 'screenshot', arrows/clients/server stripped, duplicates collapsed
    scr_ocr = "Profile\nFollowers 120\nContributions: 315\nSettings\nSearch"
    hint_scr = guess_type_hint(scr_ocr, st_col)
    assert hint_scr == "screenshot"
    assert "Verify" in build_vision_prompt(hint_scr, scr_ocr) or "Hint" in build_vision_prompt(hint_scr, scr_ocr)

    raw_bad_vision = '''```json
    {
      "subject_type": "diagram",
      "summary": "Black-white monochrome diagram with arrows",
      "colors": ["black", "white"],
      "texts": ["Contributions: 315 - left (white)", "Contributions: 315", "Followers 120"],
      "type_specific": {"arrows": ["A->B"], "clients": ["App"], "ui_elements": ["Search bar"]},
      "arrows": ["X->Y"]
    }
    ```'''
    parsed = parse_json_safe(raw_bad_vision)
    fixed = validate_and_fix(parsed, scr_ocr, st_col)
    assert fixed["subject_type"] == "screenshot"
    assert fixed["is_colored"] is True
    assert fixed["colors"] != ["black", "white"]
    assert "arrows" not in fixed and "arrows" not in fixed["type_specific"]
    assert "clients" not in fixed["type_specific"]
    assert fixed["texts"].count("Contributions: 315") == 1
    assert "315" in fixed["numbers_in_image"] and "120" in fixed["numbers_in_image"]

    # 3. Compact facts compression (<< 1600 chars) + answer guard catches invented number 123456789 & false refusal
    cf = compress_facts(fixed)
    assert len(cf) <= 1600 and "315" in cf
    prompt_ans = build_answer_prompt("Kitne contributions hain?", cf)
    assert "Image facts" in prompt_ans
    flags_inv = check_answer("Total 123456789 contributions dikh rahe hain.", fixed, scr_ocr)
    assert "invented_number:123456789" in flags_inv
    flags_ref = check_answer("Image me nahi dikh raha.", fixed, scr_ocr)
    assert "refused_but_facts_exist" in flags_ref

    # 4. Real architecture diagram still gets hint='diagram'; manga locks to 'vision'; explicit code request -> 'vision_then_coding'
    assert guess_type_hint("Client -> API Gateway -> Server -> Database architecture", st_col) == "diagram"
    assert route_decision(True, "Manga character ka hairstyle aur bubble batao") == "vision"
    assert route_decision(True, "Is layout ka python script banao / iska code do") == "vision_then_coding"
    assert route_decision(False, "Express API banao") == "normal"

    # 5. Crop boxes & second pass prompt
    boxes = crop_boxes(400, 300)
    assert boxes["left"] == (0, 0, 200, 300) and boxes["top"] == (0, 0, 400, 100)
    assert "bubble_text" in second_pass_prompt(["bubble_text"], "Bubble me kya likha hai?")


def test_vision_engine_v5_end_to_end():
    """Verify vision_engine_v5: 896px token budget, analyze_image 3-pass + search verify, answer_followup, keepwarm vision lock."""
    import asyncio
    import json
    import os
    import tempfile
    from PIL import Image, ImageDraw
    import services.vision_engine_v5 as v5
    from services.dual_model_manager_safe import DualModelManagerSafe

    im = Image.new("RGB", (1221, 873), (18, 28, 48))
    ImageDraw.Draw(im).rectangle((40, 40, 500, 380), fill=(40, 180, 95))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tf:
        im.save(tf.name, format="PNG")
        tmp_path = tf.name

    try:
        # 1. Size / visual token budget: screenshot <= 736, normal photo <= 512
        prep_scr = v5.prepare_image(tmp_path, mode="direct", text_heavy=True)
        assert max(prep_scr["sent_size"]) <= 896
        assert prep_scr["visual_tokens"] <= 736
        assert prep_scr["stats"]["is_colored"] is True

        prep_norm = v5.prepare_image(tmp_path, mode="direct", text_heavy=False)
        assert prep_norm["visual_tokens"] <= 512

        # 2-tile overlap only (never 4 default tiles)
        tiles = v5.tile_top_bottom_uris(tmp_path, text_heavy=True)
        assert len(tiles) == 2

        # 2. Fake LLM testing 3-pass analyze_image + true streaming + background extract
        class FakeV5LLM:
            def __init__(self):
                self.calls = []
            def create_chat_completion(self, messages, stream=False, **kw):
                user_c = messages[1]["content"]
                txt = user_c[1]["text"] if isinstance(user_c, list) else str(user_c)
                self.calls.append((txt, kw.get("temperature"), kw.get("max_tokens"), stream))
                if stream:
                    def _gen():
                        for tok in ("Screenshot ", "me ", "315 ", "contributions."):
                            yield {"choices": [{"delta": {"content": tok}}]}
                    return _gen()
                if "Return ONLY valid JSON. First decide subject_type" in txt:
                    return {"choices": [{"message": {"content": json.dumps({
                        "subject_type": "diagram",
                        "summary": "Colored GitHub dashboard screenshot",
                        "texts": ["Contributions: 315 - left (green)", "Contributions: 315", "Followers 120"],
                        "type_specific": {"arrows": ["fake"], "ui_elements": ["Overview"]},
                    })}}]}
                if "Return ONLY JSON clues" in txt:
                    return {"choices": [{"message": {"content": json.dumps({
                        "hair": "black bun", "outfit": "dark coat", "art_style": "manga",
                        "possible_name": "Suguru Geto", "confidence": "medium",
                    })}}]}
                if "Image facts, sirf yahi sach hai" in txt:
                    return {"choices": [{"message": {"content": "Screenshot me 315 contributions aur 120 followers dikh rahe hain."}}]}
                return {"choices": [{"message": {"content": "Total 999888 contributions hain."}}]}

        fake_llm = FakeV5LLM()
        streamed = "".join(v5.stream_direct_answer(tmp_path, "Isme kya hai?", ocr_text="Followers 120", llm=fake_llm))
        assert "315 contributions" in streamed

        bg_res = v5.extract_facts_background(tmp_path, ocr_text="Followers 120\nContributions: 315", llm=fake_llm)
        assert bg_res["facts"]["subject_type"] == "screenshot" and len(bg_res["facts_compact"]) <= 1600

        res = v5.analyze_image(
            tmp_path,
            "Kitne contributions aur who character hai?",
            ocr_text="Followers 120\nContributions: 315\nSearch\nProfile",
            mode="depth",
            search_fn=lambda q: "Suguru Geto is a character from Jujutsu Kaisen",
            llm=fake_llm,
        )
        assert res["facts"]["subject_type"] == "screenshot"
        assert "arrows" not in res["facts"]
        assert len(res["facts_compact"]) <= 1600
        assert res["identity"]["verified_by_search"] is True
        assert res["route"] == "vision"

        # 3. Follow-up uses saved facts first, then falls back to image only if missing
        fu = v5.answer_followup(tmp_path, "Followers kitne hain?", res["facts"], llm=fake_llm)
        assert "120" in fu["answer"] and fu["route"] == "vision"

        # 4. Keepwarm NEVER swaps out active loaded Vision!
        v5._LLM = fake_llm
        mgr = DualModelManagerSafe()
        assert v5.is_vision_loaded() is True
        assert asyncio.run(mgr.warm("coding")) is False
    finally:
        v5._LLM = None
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_patches_v6_p0_to_p3():
    """Verify P0-P3 patches_v6: smart OCR once/hash cache/psm, cancelable BgExtractManager, pinned files, route_message, answer_needs_recheck, and SessionImages."""
    import time
    from PIL import Image
    from services.patches_v6 import (
        BgExtractManager,
        SessionImages,
        answer_needs_recheck,
        cache_key,
        choose_psm,
        ocr_once,
        pinned_model_files,
        route_message,
        should_run_ocr,
    )
    from services.image_analyzer import analyze_image_pil_and_bgr

    # P0.1: OCR skip on low-edge photo/anime, run on screenshot/edge_density>0.08, psm 11/6/7, hash cache, no duplicate OCR
    assert should_run_ocr({"edge_density": 0.02}, "unknown") is False
    assert should_run_ocr({"edge_density": 0.12}, "unknown") is True
    assert should_run_ocr({"edge_density": 0.01}, "screenshot") is True
    assert choose_psm("screenshot") == 11
    assert choose_psm("document") == 6
    assert choose_psm("screenshot", region=True) == 7

    calls = []
    def _fake_ocr(inv, psm):
        calls.append((inv, psm))
        return "" if not inv else "DARK TEXT READ SUCCESSFULLY"

    txt1 = ocr_once("h_dark_1", _fake_ocr, {"edge_density": 0.15, "background": "dark"}, "screenshot")
    assert txt1 == "DARK TEXT READ SUCCESSFULLY" and calls == [(False, 11), (True, 11)]
    # Second lookup hits _OCR_CACHE cleanly
    txt2 = ocr_once("h_dark_1", _fake_ocr, {"edge_density": 0.15, "background": "dark"}, "screenshot")
    assert txt2 == txt1 and len(calls) == 2

    # Light background with empty OCR does NOT run inverted pass; analyze_image_pil_and_bgr(..., run_ocr=False) emits no OCR
    calls_light = []
    txt_photo = ocr_once("h_photo_1", lambda inv, p: calls_light.append(inv) or "", {"edge_density": 0.02, "background": "light"}, "unknown")
    assert txt_photo == "" and calls_light == []
    im_small = Image.new("RGB", (100, 100), (20, 40, 80))
    no_ocr_res = analyze_image_pil_and_bgr(im_small, run_ocr=False)
    assert no_ocr_res["text"] == "" and no_ocr_res["facts_json"]["labels"] == []

    # P0.2: Streaming BgExtractManager cancels cleanly mid-stream on live user and restarts on re-schedule
    saved_docs = []
    def _slow_stream():
        for tok in ('{"subject_type":', ' "screenshot",', ' "summary": "done"}'):
            time.sleep(0.03)
            yield tok

    mgr = BgExtractManager(_slow_stream, lambda s: saved_docs.append(s), debounce_s=0.05)
    mgr.schedule()
    time.sleep(0.08)
    mgr.cancel_for_live_user()
    if mgr.thread:
        mgr.thread.join(timeout=1.0)
    assert mgr.pending is True and saved_docs == []

    mgr.schedule()
    if mgr.thread:
        mgr.thread.join(timeout=2.0)
    assert mgr.pending is False and len(saved_docs) == 1 and '"screenshot"' in saved_docs[0]

    # P1: Pinned model files raise clear error without 404 guess, cache_key stable
    import os
    prev_m = os.environ.get("VISION_MODEL_PATH")
    os.environ["VISION_MODEL_PATH"] = "nonexistent_missing_model.gguf"
    try:
        raised = False
        try:
            pinned_model_files()
        except FileNotFoundError as exc:
            raised = "env me sahi naam pin karo" in str(exc)
        assert raised is True
    finally:
        if prev_m is None:
            os.environ.pop("VISION_MODEL_PATH", None)
        else:
            os.environ["VISION_MODEL_PATH"] = prev_m

    assert cache_key("abc123", "  Top   Left? ", "vision_crop") == cache_key("abc123", "top left?", "vision_crop")

    # P2: Intent router (spatial crop, small code in vision, big coding to Granite, numbers, unrelated nontech) + recheck
    assert route_message("Top left corner ka color kya hai?", True, {"summary": "x"}) == "vision_crop"
    assert route_message("Is jaisa ek HTML button bana do", True, {"summary": "x"}) == "vision_small_code"
    assert route_message("Poora Express backend API banao", True, {"summary": "x"}) == "coding_big"
    assert route_message("Kitne contributions dikh rahe hain?", True, {"numbers_in_image": ["315"]}) == "compose_facts"
    assert route_message("Kitne items hain?", True, {"summary": "x"}) == "vision_direct"
    assert route_message("Aaj Delhi me ghumne ki 3 jagah batao", True, {"summary": "x"}) == "nontech"

    assert answer_needs_recheck("Total 987654 items hain", {"texts": ["315"]}) is True
    assert answer_needs_recheck("Total 315 items hain", {"texts": ["315"]}) is False
    assert answer_needs_recheck("Image me nahi dikh raha", {"texts": ["315"]}) is True

    # P3: SessionImages retains last 2 images and compares via facts_compact
    si = SessionImages(max_images=2)
    si.add("img1.jpg", "h1", '{"summary":"first"}')
    assert si.comparison_prompt("Dono me kya fark hai?") is None
    si.add("img2.jpg", "h2", '{"summary":"second"}')
    si.add("img3.jpg", "h3", '{"summary":"third"}')
    assert len(si.items) == 2 and [i["hash"] for i in si.items] == ["h2", "h3"]
    cp = si.comparison_prompt("Dono me kya fark hai?")
    assert cp and "second" in cp and "third" in cp and "first" not in cp


def test_vision_fix_v7_and_identity_search():
    """Verify vision_fix_v7 + identity_search + v6 DB cache: poisoned JSON cleanup, region colors, caption+TRAITS, route_v7, >=3 trait confirmation."""
    import tempfile
    import os
    from PIL import Image, ImageDraw
    from services.vision_fix_v7 import (
        caption_prompt,
        clean_poisoned_json,
        parse_caption,
        region_colors,
        route_v7,
        verify_identity,
        wants_json,
    )
    from services.identity_search import answer_prompt, build_query, identity_answer, verify
    from services.neon_db import get_image_identity, save_image_identity

    # 1. Poisoned JSON cleanup (Ves deleted when OCR empty, speech bubble removed on non-manga, layout resolution stripped, model confidence dropped)
    poisoned = {
        "subject_type": "anime",
        "texts": [{"text": "Ves", "position": "left"}],
        "text_present": True,
        "objects": [{"name": "speech bubble", "count": 1}, {"name": "jacket", "count": 1}],
        "layout": {"center": "896x504", "left": "window"},
        "confidence": {"overall": 0.85},
        "overall_confidence": 0.85,
    }
    cleaned = clean_poisoned_json(poisoned, ocr_text="")
    assert cleaned["texts"] == [] and cleaned["text_present"] is False
    assert [o["name"] for o in cleaned["objects"]] == ["jacket"]
    assert cleaned["layout"]["center"] == "" and cleaned["layout"]["left"] == "window"
    assert "confidence" not in cleaned and "overall_confidence" not in cleaned

    # 2. Region colors separate center vs background corners
    im = Image.new("RGB", (300, 300), (245, 245, 245))  # white corners
    ImageDraw.Draw(im).rectangle((100, 100, 200, 200), fill=(15, 35, 160))  # blue center
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tf:
        im.save(tf.name, format="PNG")
        p_col = tf.name
    try:
        rc = region_colors(p_col)
        assert "blue" in rc["center"] and "white" in rc["background"]
    finally:
        if os.path.exists(p_col):
            os.unlink(p_col)

    # 3. Caption prompt + parser + route_v7 + format lock
    assert "TRAITS:" in caption_prompt()
    cap = parse_caption("A white-haired character wearing a dark high-collar uniform and black blindfold smiling.\nTRAITS: spiky white hair, black blindfold, dark high collar uniform, smirk")
    assert "white-haired" in cap["caption"] and len(cap["traits"]) == 4

    assert route_v7("Is character ka jacket color aur expression batao", True) == "live_vision"
    assert route_v7("Ye kaun character hai aur kis anime ka hai?", True) == "identity_search"
    assert route_v7("Summary json me do", True) == "json_answer"
    assert route_v7("Is image me mood kaisa hai", True) == "live_vision"
    assert route_v7("Is image ka summary batao", True) == "caption_answer"
    assert route_v7("Batao image kaisi hai", False) == "live_vision"
    assert wants_json("JSON do") is True and wants_json("Ye kaun hai") is False

    # 4. Identity search: >=3 trait match -> confirmed, 0 match -> not_confirmed, cache skips search
    gojo_traits = ["spiky white hair", "black blindfold", "dark high collar uniform", "smirk"]
    q = build_query(gojo_traits)
    assert "spiky white hair" in q and "black blindfold" in q

    search_calls = []
    def _mock_gojo_search(query):
        search_calls.append(query)
        return [{"title": "Satoru Gojo - Jujutsu Kaisen Wiki", "snippet": "Tall man with spiky white hair, signature black blindfold, and dark high collar uniform with a smirk."}]

    ver_ok = identity_answer(gojo_traits, _mock_gojo_search)
    assert ver_ok["status"] == "confirmed" and ver_ok["trait_hits"] >= 3 and ver_ok["source"] == "search"
    assert len(search_calls) == 1
    assert verify_identity(_mock_gojo_search(q)[0]["snippet"], gojo_traits)["confirmed"] is True

    # Neon/RAM cache hit skips web search
    save_image_identity("gojo_hash_v6", ver_ok)
    cached_ver = get_image_identity("gojo_hash_v6")
    ver_cached = identity_answer(gojo_traits, _mock_gojo_search, cached=cached_ver)
    assert ver_cached["source"] == "cache" and len(search_calls) == 2  # only manual verify_identity call ran extra

    # Wrong/unrelated search result -> 0 matches -> not_confirmed (no hallucinated name!)
    ver_bad = verify([{"title": "Ves - Random Indie Character", "snippet": "Red armor warrior in desert."}], gojo_traits)
    assert ver_bad["status"] == "not_confirmed" and ver_bad["trait_hits"] == 0
    ap = answer_prompt(gojo_traits, ver_bad)
    assert "not_confirmed" in ap and "invent mat karo" in ap

    # 5. Clear human-readable text enforcement (negation-aware JSON check + no raw JSON leakage)
    from services.vision_fix_v7 import ensure_text_response, facts_to_readable_text
    from services.image_qa_guard import is_image_json_request
    from services.fix_all_v2 import clean_nontech_output
    from services.universal_image_v4 import build_answer_prompt as v4_build_answer_prompt

    neg_q = "response change karo json mat do me chahta hu text form me do"
    assert wants_json(neg_q) is False
    assert wants_json("json nahi chahiye, plain text me do") is False
    assert is_image_json_request(neg_q, "[IMAGE FACTS]") is False
    assert route_v7(neg_q, True) == "caption_answer"

    readable = facts_to_readable_text({
        "subject_type": "anime",
        "caption": "White-haired character wearing a dark high-collar uniform.",
        "traits": ["spiky white hair", "black blindfold"],
        "center_colors": ["black", "white"],
        "background_colors": ["white"],
    })
    assert "Summary:" in readable and "{" not in readable and "}" not in readable
    p_ans = v4_build_answer_prompt("Is image me kya hai?", '{"subject_type":"anime","summary":"White hair character"}')
    assert "{" not in p_ans and "Summary:" in p_ans

    raw_json_reply = '```json\n{"summary": "Dark manga portrait", "colors": ["black", "white"]}\n```'
    plain_reply = ensure_text_response(raw_json_reply, allow_json=False)
    assert "Dark manga portrait" in plain_reply and "{" not in plain_reply and "```json" not in plain_reply
    assert "{" in ensure_text_response(raw_json_reply, allow_json=True)
    cleaned_nt = clean_nontech_output('{"answer": "Ye Satoru Gojo hai", "series": "Jujutsu Kaisen"}')
    assert "Ye Satoru Gojo hai" in cleaned_nt and "Series: Jujutsu Kaisen" in cleaned_nt and "{" not in cleaned_nt


if __name__ == '__main__':
    test_validation_empty()
    test_validation_invalid_lang()
    test_validation_valid()
    test_guardrail_hardcoded()
    test_guardrail_console()
    test_mask()
    test_frontend_guard_gradient()
    test_frontend_guard_buzzword()
    test_fast_config()
    test_security_middleware()
    test_coding_model_only()
    test_dual_model_manager()
    test_safe_dual_manager_139_fix()
    test_code_validator_and_continue()
    test_verified_coding_autofix_and_stream_continue()
    test_universal_templates_and_validators()
    test_big_code_engine_5_steps()
    test_fix_all_v2_and_feedback_and_chat_ui()
    test_web_both_tavily_and_duckduckgo_fallback()
    test_16_fixes_and_neon_db()
    test_5_pipeline_fixes()
    test_notes_and_feedback_learning()
    test_p0_to_p3_fixes()
    test_image_video_and_lazy_moondream_vision()
    test_4layer_image_diagram_and_hallucination_guard()
    test_universal_vision_pipeline_and_fixes()
    test_6_universal_image_fixes_v2()
    test_depth_v3_dudo_manga_6_prompts()
    test_universal_image_v4_all_types()
    test_vision_engine_v5_end_to_end()
    test_patches_v6_p0_to_p3()
    test_vision_fix_v7_and_identity_search()
    print("ALL CODEGEN & GUARDRAIL TESTS PASSED PERFECTLY!")
