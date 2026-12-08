"""
File: services/web_both.py
Tavily (main) + DuckDuckGo (backup) - dono ek saath
Logic: Pehle Tavily, fail hua / key nahi / limit khatam -> DuckDuckGo
HF Free par chalega, koi bhari browser nahi.
"""
import html as _html
import os
import re
from urllib.parse import quote_plus, unquote

import httpx

_LIVE_PATTERNS = (
    r"\baaj\b",
    r"\btoday\b",
    r"\blatest\b",
    r"\bcurrent(?:ly)?\b",
    r"\blive\b",
    r"\bbreaking\b",
    r"\bnews\b",
    r"\bkhabar\b",
    r"\bweather\b",
    r"\bmausam\b",
    r"\btemperature\b",
    r"\bgold\s+price\b",
    r"\bsilver\s+price\b",
    r"\bpetrol\s+price\b",
    r"\bdiesel\s+price\b",
    r"\bstock\s+price\b",
    r"\bshare\s+price\b",
    r"\bbitcoin\b",
    r"\bexchange\s+rate\b",
    r"\bscore\b",
    r"\bprice\s+kya\s+hai\b",
    r"\brate\s+kya\s+hai\b",
)
_LIVE_RE = re.compile("|".join(_LIVE_PATTERNS), re.IGNORECASE)


def needs_fresh_web(prompt: str) -> bool:
    """Detect time-sensitive queries (prices, weather, live news, scores) that need web lookup."""
    text = (prompt or "").strip()
    if not text:
        return False
    return bool(_LIVE_RE.search(text))


# ---------- TAVILY - Main, LLM ke liye bana hai ----------
def search_tavily(query: str, max_results: int = 3) -> dict:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "TAVILY_API_KEY nahi hai, DuckDuckGo par ja rahe hain"}
    try:
        with httpx.Client(timeout=10.0) as c:
            r = c.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": key,
                    "query": query,
                    "search_depth": "basic",  # basic = 1 credit
                    "max_results": max_results,
                    "include_answer": True,
                    "include_domains": [],
                },
            )
            if r.status_code == 429:
                return {"ok": False, "reason": "Tavily limit khatam, DuckDuckGo par ja rahe hain"}
            if r.status_code != 200:
                return {"ok": False, "reason": f"Tavily error {r.status_code}"}
            j = r.json()
            return {
                "ok": True,
                "source": "tavily",
                "answer": j.get("answer", ""),
                "results": [
                    {
                        "title": x.get("title", ""),
                        "url": x.get("url", ""),
                        "snippet": (x.get("content", "")[:500]),
                    }
                    for x in j.get("results", [])
                ],
            }
    except Exception as e:
        return {"ok": False, "reason": f"Tavily fail: {e}"}


# ---------- DUCKDUCKGO - Backup, Free, No Key, No Signup ----------
def search_duckduckgo(query: str, max_results: int = 3) -> dict:
    try:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        with httpx.Client(timeout=8.0, follow_redirects=True) as c:
            r = c.get(url, headers=headers)
            if r.status_code != 200:
                return {"ok": False, "reason": f"DuckDuckGo status {r.status_code}"}
            links = re.findall(r'class="result__a" href="([^"]+)"', r.text)
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', r.text)
            out = []
            for i, link in enumerate(links[:max_results]):
                m = re.search(r"uddg=([^&]+)", link)
                clean = unquote(m.group(1)) if m else link
                raw_title = re.sub(r"<[^>]+>", "", titles[i]) if i < len(titles) else "Link"
                title = _html.unescape(raw_title).strip()
                out.append({"title": title, "url": clean, "snippet": ""})
            if not out:
                return {"ok": False, "reason": "DuckDuckGo ne koi result nahi diya, thodi der baad retry karo"}
            return {"ok": True, "source": "duckduckgo", "answer": "", "results": out}
    except Exception as e:
        return {"ok": False, "reason": f"DuckDuckGo fail: {e}"}


# ---------- Page ka text lao - bina browser ke ----------
def fetch_page_text(url: str) -> str:
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as c:
            r = c.get(url, headers={"User-Agent": "Mozilla/5.0"})
            raw_html = r.text[:20000]
            text = re.sub(r"<script.*?</script>", "", raw_html, flags=re.S | re.I)
            text = re.sub(r"<style.*?</style>", "", text, flags=re.S | re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            text = _html.unescape(re.sub(r"\s+", " ", text)).strip()
            return text[:3000]
    except Exception:
        return ""


# ---------- MAIN - Dono ko jodo ----------
def search_both(query: str) -> dict:
    # 1. Pehle Tavily
    t = search_tavily(query)
    if t.get("ok"):
        return {
            "used": True,
            "source": "tavily",
            "answer": t["answer"],
            "links": t["results"],
        }
    # 2. Tavily fail hua to DuckDuckGo
    d = search_duckduckgo(query)
    if d.get("ok"):
        page_text = ""
        if d["results"] and d["results"][0].get("url"):
            page_text = fetch_page_text(d["results"][0]["url"])
        return {
            "used": True,
            "source": "duckduckgo",
            "answer": page_text,
            "links": d["results"],
            "tavily_reason": t.get("reason"),
        }
    # 3. Dono fail
    return {
        "used": False,
        "message": "fresh data nahi mila",
        "reason": f"Dono fail: Tavily={t.get('reason')} | Duck={d.get('reason')}",
    }


def format_web_context(web_res: dict) -> str:
    """Format grounded live web search answer & snippets into compact doc_text (<=1100 chars)."""
    if not web_res or not web_res.get("used"):
        return ""
    parts = [f"Live Web Source ({web_res.get('source', 'web')}):"]
    ans = (web_res.get("answer") or "").strip()
    if ans:
        parts.append(ans[:700])
    for item in (web_res.get("links") or [])[:3]:
        title = item.get("title", "Link")
        url = item.get("url", "")
        snip = (item.get("snippet") or "")[:150]
        parts.append(f"- {title} ({url}): {snip}".strip())
    return "\n".join(parts)[:1100]


def format_web_sources(web_res: dict) -> str:
    """Format deduplicated citation links appended once to live web answers (Issue #10)."""
    links = (web_res or {}).get("links") or []
    if not links:
        return ""
    src = web_res.get("source", "web")
    raw_items = []
    for item in links[:3]:
        title = (item.get("title") or item.get("url") or "Source").strip()
        url = (item.get("url") or "").strip()
        if url:
            raw_items.append(f"- {title}: {url}")
    deduped = list(dict.fromkeys(raw_items))
    if not deduped:
        return ""
    return f"\n\nSources ({src}):\n" + "\n".join(deduped)


if __name__ == "__main__":
    print(search_both("aaj Delhi ka mausam kaisa hai?"))
