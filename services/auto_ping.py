# Auto-Ping Background Service - Space ko sone se bachata hai + /v1/warmup se model warm rakhta hai
import os
import asyncio
import logging

logger = logging.getLogger("somi.autoping")


async def keep_alive_loop():
    """Periodically pings /health (keeps Space awake) and /v1/warmup (keeps model warm in RAM)."""
    interval_min = int(os.getenv("KEEP_ALIVE_INTERVAL_MIN", "10"))
    interval_sec = max(60, interval_min * 60)
    base_url = (os.getenv("HF_SPACE_URL") or "https://Amitansuranjan-testing-tool.hf.space").rstrip("/")
    health_url = os.getenv("HF_SPACE_HEALTH_URL") or f"{base_url}/health"
    warmup_url = f"{base_url}/v1/warmup"

    logger.info(f"[AutoPing] Started keep-alive + keep-warm loop (every {interval_min} min)")
    # Initial delay so server finishes startup cleanly before first ping
    await asyncio.sleep(30)

    while True:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
                r_health = await client.get(health_url)
                r_warm = await client.get(warmup_url)
                logger.info(f"[AutoPing] health={r_health.status_code}, warmup={r_warm.status_code}")
        except asyncio.CancelledError:
            logger.info("[AutoPing] Keep-alive loop stopped cleanly.")
            break
        except Exception as e:
            logger.warning(f"[AutoPing] Ping failed: {e}")
        await asyncio.sleep(interval_sec)
