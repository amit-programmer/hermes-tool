# Auto-Ping Background Service - Space ko sone se bachata hai
# .env / HF Space Secrets se HF_SPACE_HEALTH_URL aur KEEP_ALIVE_INTERVAL_MIN padhta hai
import os
import asyncio
import logging

logger = logging.getLogger("somi.autoping")


async def keep_alive_loop():
    """Periodically pings HF_SPACE_HEALTH_URL every KEEP_ALIVE_INTERVAL_MIN minutes."""
    interval_min = int(os.getenv("KEEP_ALIVE_INTERVAL_MIN", "10"))
    interval_sec = max(60, interval_min * 60)
    default_url = (
        os.getenv("HF_SPACE_HEALTH_URL")
        or (os.getenv("HF_SPACE_URL", "").rstrip("/") + "/health" if os.getenv("HF_SPACE_URL") else "")
        or "https://Amitansuranjan-testing-tool.hf.space/health"
    )

    logger.info(f"[AutoPing] Started keep-alive loop (url={default_url}, every {interval_min} min)")
    # Initial delay so server finishes startup cleanly before first ping
    await asyncio.sleep(30)

    while True:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
                resp = await client.get(default_url)
                logger.info(f"[AutoPing] Ping {default_url} -> {resp.status_code}")
        except asyncio.CancelledError:
            logger.info("[AutoPing] Keep-alive loop stopped cleanly.")
            break
        except Exception as e:
            logger.warning(f"[AutoPing] Ping failed: {e}")
        await asyncio.sleep(interval_sec)
