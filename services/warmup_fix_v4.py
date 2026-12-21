# WARMUP FIX V4 - First response 301s -> 11s - Warm Model Pool
import os
import asyncio
import logging

logger = logging.getLogger("somi.warmup_v4")


async def warmup_model_on_startup():
    """
    Startup warmup: loads active coding model (Granite 3B) and generates 1 token
    so CPU cache + KV cache are warm before the first user prompt arrives.
    """
    try:
        from services.dual_model_manager_safe import safe_dual_manager as dual_manager
        if dual_manager.is_busy:
            logger.debug("[Warmup V4] Skipping startup warmup: model is busy.")
            return None
        target = dual_manager.current_type or "coding"
        llm = await dual_manager.warm(target)
        logger.info(f"[Warmup V4] Startup warmup done for '{target}' - model is WARM in RAM.")
        return llm
    except Exception as e:
        logger.warning(f"[Warmup V4] Startup warmup note: {e}")
        return None


async def keep_warm_loop():
    """
    Every KEEP_ALIVE_INTERVAL_MIN minutes (default 10 min), runs a 1-token warmup
    on whichever model is active (or 'coding' by default) so RAM/KV cache stays warm.
    """
    interval_min = int(os.getenv("KEEP_ALIVE_INTERVAL_MIN", "10"))
    interval_sec = max(60, interval_min * 60)

    while True:
        try:
            await asyncio.sleep(interval_sec)
            from services.dual_model_manager_safe import safe_dual_manager as dual_manager
            if dual_manager.is_busy:
                logger.debug("[KeepWarm V4] Skipping warm tick: model is busy.")
                continue
            target = dual_manager.current_type or "coding"
            try:
                from services.vision_engine_v5 import is_vision_loaded
                if is_vision_loaded():
                    logger.debug("[KeepWarm V4] Vision engine v5 loaded; keeping vision resident (no swap).")
                    continue
            except Exception:
                pass
            if target == "vision":
                await dual_manager.unload_if_vision_idle()
                continue
            warmed = await dual_manager.warm(target)
            if warmed:
                logger.info(f"[KeepWarm V4] 1-token keep-warm done for '{target}'.")
        except asyncio.CancelledError:
            logger.info("[KeepWarm V4] Keep-warm loop stopped cleanly.")
            break
        except Exception as e:
            logger.warning(f"[KeepWarm V4] Keep-warm fail: {e}")
