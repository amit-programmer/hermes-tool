# app_codegen_endpoint.py
from pydantic import BaseModel, Field
from fastapi import Header, Request
from fastapi.responses import JSONResponse
import uuid
from services.codegen_service import generate_code

class CodeGenRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=8000)
    language: str = Field(default='python')
    idempotency_key: str | None = None
    limit: int = Field(default=1, ge=1, le=5)
    offset: int = Field(default=0, ge=0)

async def handle_generate_code(req: Request, body: CodeGenRequest, authorization: str | None, check_auth_fn, check_rate_fn, model_mgr):
    request_id = f"req_{uuid.uuid4().hex[:8]}"
    if not check_auth_fn(authorization, None):
        return JSONResponse({'ok': False, 'error_code': 'UNAUTHORIZED', 'message': 'Login chahiye', 'request_id': request_id}, status_code=401)
    ip = req.client.host if req.client else 'unknown'
    if not check_rate_fn(ip):
        return JSONResponse({'ok': False, 'error_code': 'RATE_LIMIT', 'message': 'Thoda slow karo', 'request_id': request_id}, status_code=429)
    result = await generate_code(body.model_dump(), request_id, model_mgr)
    result['pagination'] = {'limit': body.limit, 'offset': body.offset}
    return JSONResponse(result, status_code=200 if result.get('ok') else 400)
