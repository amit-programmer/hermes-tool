import sys
sys.path.insert(0, '.')

from services.guardrails import check_code, mask_sensitive
from services.codegen_service import _validate
from services.frontend_guard import check_frontend_ai_look
from services.fast_config import FAST_SETTINGS, should_swap
from services.security_middleware import is_blocked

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
    assert FAST_SETTINGS['max_tokens_chat'] == 256
    assert FAST_SETTINGS['history_limit'] == 4
    assert FAST_SETTINGS['doc_max_chars'] == 3000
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
    print("ALL CODEGEN & GUARDRAIL TESTS PASSED PERFECTLY!")
