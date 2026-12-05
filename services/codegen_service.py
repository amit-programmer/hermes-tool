import time
import hashlib
import asyncio
import logging
from pathlib import Path
from services.code_validator import check_syntax
from services.guardrails import check_code
from services.fast_config import FAST_SETTINGS
from services.fast_inference import generate_fast

logger = logging.getLogger('somi.codegen')
_cache = {}
_inflight = {}
_idempotency = {}

def _validate(req):
    if not isinstance(req, dict):
        return 'Body dict hona chahiye'
    p = req.get('prompt', '')
    if not isinstance(p, str) or len(p.strip()) < 5:
        return 'Prompt kam se kam 5 char ka hona chahiye'
    if len(p) > 8000:
        return 'Prompt 8000 char se bada hai'
    lang = req.get('language', 'python')
    if lang not in ('python', 'javascript', 'typescript', 'html', 'sql'):
        return 'Language allowed nahi'
    return None

async def generate_code(req, request_id, model_manager):
    t0 = time.time()
    err = _validate(req)
    if err:
        return {
            'ok': False,
            'error_code': 'VALIDATION_FAILED',
            'message': err,
            'request_id': request_id
        }

    prompt = req['prompt'].strip()
    lang = req.get('language', 'python')
    idem = req.get('idempotency_key', '')

    if idem and idem in _idempotency:
        return {
            **_idempotency[idem],
            'source': 'idempotency',
            'elapsed_ms': int((time.time() - t0) * 1000)
        }

    cache_key = hashlib.md5(f"{lang}|{prompt.lower().strip()}".encode()).hexdigest()
    if cache_key in _cache:
        return {
            'ok': True,
            'data': _cache[cache_key],
            'source': 'cache',
            'elapsed_ms': int((time.time() - t0) * 1000),
            'request_id': request_id
        }

    if cache_key in _inflight:
        try:
            data = await _inflight[cache_key]
            return {
                'ok': True,
                'data': data,
                'source': 'promise',
                'elapsed_ms': int((time.time() - t0) * 1000),
                'request_id': request_id
            }
        except Exception:
            pass

    fut = asyncio.Future()
    _inflight[cache_key] = fut

    try:
        data = None
        src_used = 'model'
        sys_prompt_path = Path('prompts/codegen_system_prompt.md')
        sys_prompt = sys_prompt_path.read_text(encoding='utf-8') if sys_prompt_path.exists() else 'You are Somi.'
        full = f"{sys_prompt}\n\nRequirement:\n{prompt}\n\nLanguage:{lang}\nOutput: sirf code + kaise test kare 3 line."

        # 1. Fast Inference V2 (Skip if cpu_only=True to avoid 402 Router latency)
        if not FAST_SETTINGS.get("cpu_only", False):
            fast_res = await generate_fast(
                f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{full}<|im_end|>\n<|im_start|>assistant\n",
                max_tokens=FAST_SETTINGS["max_tokens_code"],
                request_id=request_id,
            )
            if fast_res.get("ok") and fast_res.get("text"):
                raw = fast_res["text"]
                issues = check_code(raw)
                if issues:
                    raw = raw + f"\n\n# Guardrail: {','.join(issues)} - fix karke dobara check karo"
                data = {'code': raw, 'language': lang, 'guardrail_issues': issues}
                src_used = 'hf_api'

        # 2. CPU GGUF Engine (n_ctx=2048, n_batch=512, max_tokens=128)
        if data is None:
            for attempt in range(2):
                try:
                    model = await asyncio.wait_for(model_manager.get_model('coding'), timeout=15)
                    messages = [
                        {'role': 'system', 'content': sys_prompt},
                        {'role': 'user', 'content': full}
                    ]
                    out = await asyncio.to_thread(
                        model.create_chat_completion,
                        messages=messages,
                        max_tokens=FAST_SETTINGS["max_tokens_code"],
                        temperature=FAST_SETTINGS["temperature"]
                    )
                    raw = out['choices'][0]['message']['content']
                    issues = check_code(raw)
                    syntax_ok, syntax_err, _ = check_syntax(raw, prompt=prompt, lang_hint=lang)
                    if not syntax_ok and syntax_err:
                        issues.append(f"Syntax error: {syntax_err}")
                    if issues:
                        raw = raw + f"\n\n# Guardrail: {','.join(issues)} - fix karke dobara check karo"
                    data = {'code': raw, 'language': lang, 'guardrail_issues': issues}
                    break
                except asyncio.TimeoutError:
                    logger.warning(f'request_id={request_id} timeout attempt={attempt}')
                    if attempt == 1:
                        data = {
                            'code': f'# Model timeout ho gaya (request_id={request_id}). Dobara try karo, chhota prompt bhejo.',
                            'language': lang,
                            'guardrail_issues': ['timeout']
                        }
                except Exception as e:
                    logger.exception(f'request_id={request_id} model_fail {e}')
                    data = {
                        'code': f'# Model execution error (request_id={request_id}): {str(e)}. Dobara try karo.',
                        'language': lang,
                        'guardrail_issues': ['fallback']
                    }
                    break

        _cache[cache_key] = data
        if idem:
            _idempotency[idem] = {'ok': True, 'data': data, 'request_id': request_id}
        fut.set_result(data)
        elapsed = int((time.time() - t0) * 1000)
        logger.info(f'request_id={request_id} code_generated elapsed_ms={elapsed} source={src_used}')
        return {
            'ok': True,
            'data': data,
            'source': src_used,
            'elapsed_ms': elapsed,
            'request_id': request_id
        }
    finally:
        _inflight.pop(cache_key, None)
