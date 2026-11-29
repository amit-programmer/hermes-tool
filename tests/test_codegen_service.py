import asyncio
import time
import sys
sys.path.insert(0, '.')

from services.codegen_service import generate_code, _cache, _idempotency

class MockModel:
    def create_chat_completion(self, messages, max_tokens, temperature):
        return {
            'choices': [{
                'message': {
                    'content': 'def sum_list(nums):\n    return sum(nums) if nums else 0'
                }
            }]
        }

class MockModelManager:
    async def get_model(self, model_type):
        return MockModel()

async def run_async_tests():
    mgr = MockModelManager()

    # 1. Validation test
    res_val = await generate_code({'prompt': 'hi', 'language': 'python'}, 'req_001', mgr)
    assert res_val['ok'] is False
    assert res_val['error_code'] == 'VALIDATION_FAILED'
    print(" 1. Validation check passed")

    # 2. Generation & caching test
    prompt_text = "ek function banao jo list ka sum kare, empty list pe 0 de"
    res1 = await generate_code({'prompt': prompt_text, 'language': 'python', 'idempotency_key': 'idem_01'}, 'req_002', mgr)
    assert res1['ok'] is True
    assert res1['source'] == 'model'
    assert 'def sum_list' in res1['data']['code']
    print(" 2. Model generation check passed")

    # 3. Cache test (same prompt without idempotency)
    t0 = time.time()
    res2 = await generate_code({'prompt': prompt_text, 'language': 'python'}, 'req_003', mgr)
    elapsed_cache = (time.time() - t0) * 1000
    assert res2['ok'] is True
    assert res2['source'] == 'cache'
    assert elapsed_cache < 20.0
    print(f" 3. Cache check passed ({elapsed_cache:.2f} ms)")

    # 4. Idempotency test (same idempotency_key)
    t0 = time.time()
    res3 = await generate_code({'prompt': prompt_text, 'language': 'python', 'idempotency_key': 'idem_01'}, 'req_004', mgr)
    elapsed_idem = (time.time() - t0) * 1000
    assert res3['ok'] is True
    assert res3['source'] == 'idempotency'
    assert elapsed_idem < 10.0
    print(f" 4. Idempotency check passed ({elapsed_idem:.2f} ms)")

    # 5. Guardrail test in codegen
    class InsecureModel:
        def create_chat_completion(self, messages, max_tokens, temperature):
            return {
                'choices': [{
                    'message': {
                        'content': 'password = "admin123"\nconsole.log(password)'
                    }
                }]
            }

    class InsecureModelManager:
        async def get_model(self, model_type):
            return InsecureModel()

    res_guard = await generate_code({'prompt': 'generate credentials script', 'language': 'python'}, 'req_005', InsecureModelManager())
    assert res_guard['ok'] is True
    assert len(res_guard['data']['guardrail_issues']) > 0
    assert 'Guardrail:' in res_guard['data']['code']
    print(f" 5. Guardrail injection check passed (issues: {res_guard['data']['guardrail_issues']})")

    print("\nALL ASYNC CODEGEN TESTS PASSED 100%!")

if __name__ == '__main__':
    asyncio.run(run_async_tests())
