# FAST INFERENCE V2 - Download nahi hoga, isliye 227s -> 5-10s
# Rule: Pehle HF Router Inference API (no download, GPU), fail/402 hua toh CPU GGUF fallback
# Isse /data/models download har cold-start pe nahi hoga
import os
import time
import logging

logger = logging.getLogger("somi.fast")
HF_ROUTER_URL = os.getenv("HF_INFERENCE_URL", "https://router.huggingface.co/v1/chat/completions")
HF_API_MODEL = os.getenv("HF_API_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")


async def generate_fast(prompt: str, max_tokens: int = 256, request_id: str = "req") -> dict:
    """
    1. Try HF Router Inference API (3-5 sec, no model download, no RAM load)
    2. If missing token / 402 credits / rate limit / timeout -> signal need_cpu=True for CPU GGUF fallback
    """
    t0 = time.time()
    token = (os.getenv("HF_TOKEN") or os.getenv("HF_ACCESS_TOKEN") or "").strip()
    if not token:
        return {
            "ok": False,
            "text": "",
            "source": "fallback_cpu",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "need_cpu": True,
        }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": HF_API_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }

    try:
        import httpx
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            r = await client.post(HF_ROUTER_URL, headers=headers, json=payload)
            if r.status_code == 200:
                data = r.json()
                text = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                if text:
                    elapsed = int((time.time() - t0) * 1000)
                    logger.info(f"request_id={request_id} source=hf_api elapsed_ms={elapsed}")
                    return {"ok": True, "text": text, "source": "hf_api", "elapsed_ms": elapsed}
            logger.warning(f"request_id={request_id} hf_api_status={r.status_code} fallback to CPU")
    except Exception as e:
        logger.warning(f"request_id={request_id} hf_api_fail {e} fallback to CPU")

    return {
        "ok": False,
        "text": "",
        "source": "fallback_cpu",
        "elapsed_ms": int((time.time() - t0) * 1000),
        "need_cpu": True,
    }
