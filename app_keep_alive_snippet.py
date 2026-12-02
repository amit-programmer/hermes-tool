# app_keep_alive_snippet.py - Reference Lifespan snippet (already wired into app.py)
from contextlib import asynccontextmanager
import asyncio
from fastapi import FastAPI
from services.auto_ping import keep_alive_loop


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(keep_alive_loop())  # Har 10 min me .env wala URL hit karega
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
