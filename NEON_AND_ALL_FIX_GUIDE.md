# Saare Issue Fix + Neon Setup - Detail Guide

## Neon Database kya hai? Kya fayda?
Neon ek Serverless Postgres hai (free tier: 0.5GB storage, Region: Singapore recommended). Space restart hone par bhi chats, feedback, aur session history save rehte hain.

## Neon Setup Steps
1. `neon.tech` par free account banao (`somi-db`, Singapore region).
2. Connection String (`postgres://...`) copy karo aur HF Space -> Settings -> Secrets me `DATABASE_URL` ke naam se save karo (`.env` me ya GitHub par mat push karo).
3. `requirements.txt` me `psycopg2-binary==2.9.9` aur `gradio==4.44.1` include hai.
4. `app.py` lifespan me `init_db()`, `handle_chat()` ke end me `save_chat()`, aur `/v1/feedback` me `save_feedback()` wired hain.

## 16 Issues & Implemented Fixes
| # | Issue | Implemented Fix |
|---|---|---|
| 1 | Pip root warning | `Dockerfile` / pip flags `--root-user-action=ignore` |
| 2 | Gradio 4.44.0 warning | `requirements.txt` updated to `gradio==4.44.1` |
| 3 | Duplicate HF_TOKEN login | Single `huggingface_hub.login()` inside `app.py` `lifespan()` |
| 4 | Model download cache | `/data/models` existence check intact |
| 5 | Cache poisoning | `CACHE_ENABLED` env switch + full `sha256(route \|\| full_prompt \|\| web_hash)` |
| 6 | Coding router misses | Added `python, html, css, javascript, java, function, code, app banao, landing page, button banao, todo, error de raha, fix karo` in `router.py` |
| 7 | Intro repeat | Shortened `NONTECH_SYSTEM` & `CODING_SYSTEM` in `services/fix_all_v2.py` |
| 8 | History leak (12 turns) | Coding/Browser capped at 2, Non-tech capped at 4; Neon history lookup when DB active |
| 9 | `<\|user\|>` token leak | `clean_special_leaks()` strips `<\|user\|>`, `<\|im_start\|>`, `<\|im_end\|>`, `<\|endoftext\|>` |
| 10 | Duplicate continue/sources | `should_continue_nontech()` skips when `. ? !` present + `dedup_sources()` deduplicates citations |
| 11 | Non-tech Hindi garbled | Non-tech uses `temperature=0.4, repeat_penalty=1.15, max_tokens=400`, Hinglish/Hindi system rules |
| 12 | Basic prompt same reply | Fixed via #5 + #7 |
| 13 | Scanner 404 log noise | Silent 404 on `/.env`, `/config`, `/openapi.json`, `/api/*` + lightweight rate guard in `block_scan()` |
| 14 | `/v1/warmup?&&&&` spam | Warmup checks path cleanly and ignores malformed query params |
| 15 | Session expiration | Neon `sessions` table + periodic `prune_old_sessions()` |
| 16 | Warmup busy logs | Downgraded skip tick log from `INFO` to `DEBUG` |
