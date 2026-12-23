"""
File: services/web_both.py
Tavily (main) + DuckDuckGo (backup) - dono ek saath
Logic: Pehle Tavily, fail hua / key nahi / limit khatam -> DuckDuckGo
HF Free par chalega, koi bhari browser nahi.
"""
from datetime import datetime, timezone
import html as _html
import os
import re
from urllib.parse import quote_plus, unquote

import httpx

_OFFLINE_CREATIVE_RE = re.compile(
    r"\b(?:message\s+likho|likho|essay|story|kahani|poem|shayari|interview\s+(?:tips|prep)|reels|mobile\s+reels|code\s+do|banao|explain|difference|compare)\b",
    re.IGNORECASE,
)

_PRICE_RE = re.compile(
    r"\b(?:price|rate|kimat|daam|cost|iphone|gold|silver|petrol|diesel|cng|lpg|bitcoin|btc|eth)\b",
    re.IGNORECASE,
)

_LIVE_PATTERNS = (
    r"\b(?:gold|silver|petrol|diesel|cng|lpg|iphone|laptop|phone|stock|share|bitcoin)\b.{0,25}\b(?:price|rate|kimat|daam|kya\s+hai)\b",
    r"\b(?:price|rate)\s+kya\s+hai\b",
    r"\b(?:sensex|nifty|exchange\s+rate)\b",
    r"\b(?:weather|mausam|aqi)\b",
    r"\btemperature\s+(?:today|aaj)\b",
    r"\b(?:breaking|latest)\s+news\b",
    r"\b(?:aaj\s+ki\s+(?:news|khabar)|today\s+news|news\s+headlines)\b",
    r"\b(?:live|cricket|match|ipl|world\s+cup)\s+score\b",
    r"\baaj\s+(?:sensex|nifty|gold|silver|petrol|diesel|mausam|weather|aqi)\b",
    r"\btoday\s+(?:gold|silver|petrol|weather|aqi|sensex|nifty|match|score|iphone\s+price)\b",
)
_LIVE_RE = re.compile("|".join(_LIVE_PATTERNS), re.IGNORECASE)


def needs_fresh_web(prompt: str) -> bool:
    """Detect genuinely time-sensitive queries (live prices, weather, AQI, news, scores)."""
    text = (prompt or "").strip()
    if not text:
        return False
    if _LIVE_RE.search(text):
        return True
    if _OFFLINE_CREATIVE_RE.search(text):
        return False
    return False


def _choose_fresh_days(query: str) -> int:
    """Use 7-day window for prices (week) so results aren't empty; 1-day (day) for news/AQI/Sensex/weather."""
    q = (query or "").lower()
    if _PRICE_RE.search(q) and not any(k in q for k in ("sensex", "nifty", "news", "aqi", "weather", "mausam", "score")):
        return 7
    return 1


def _append_date_context(query: str) -> str:
    """Append current Month Year (e.g. December 2026) when query has no explicit year."""
    q = (query or "").strip()
    if re.search(r"\b202\d\b", q):
        return q
    month_year = datetime.now(timezone.utc).strftime("%B %Y")
    return f"{q} {month_year}"


# ---------- TAVILY - Main, LLM ke liye bana hai ----------
def search_tavily(query: str, max_results: int = 3, days: int | None = None) -> dict:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "TAVILY_API_KEY nahi hai, DuckDuckGo par ja rahe hain"}
    window_days = days if days is not None else _choose_fresh_days(query)
    try:
        with httpx.Client(timeout=10.0) as c:
            r = c.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": key,
                    "query": query,
                    "search_depth": "basic",  # basic = 1 credit
                    "days": window_days,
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
                "days": window_days,
                "answer": j.get("answer", ""),
                "results": [
                    {
                        "title": x.get("title", ""),
                        "url": x.get("url", ""),
                        "snippet": (x.get("content", "")[:500]),
                        "published_date": (x.get("published_date") or x.get("date") or ""),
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


def search_results_list(query: str, max_results: int = 4) -> list:
    """Return structured [{"title", "snippet", "url"}] list via Tavily -> DuckDuckGo without date injection (used for character trait lookup)."""
    q = (query or "").strip()
    if not q:
        return []
    t = search_tavily(q, max_results=max_results, days=365)
    if t.get("ok") and t.get("results"):
        return t["results"]
    d = search_duckduckgo(q, max_results=max_results)
    if d.get("ok") and d.get("results"):
        return d["results"]
    return []


# ---------- MAIN - Dono ko jodo ----------
def search_both(query: str) -> dict:
    dated_query = _append_date_context(query)
    # 1. Pehle Tavily
    t = search_tavily(dated_query)
    if t.get("ok"):
        return {
            "used": True,
            "source": "tavily",
            "answer": t["answer"],
            "links": t["results"],
        }
    # 2. Tavily fail hua to DuckDuckGo
    d = search_duckduckgo(dated_query)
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
    parts = [
        f"Live Web Source ({web_res.get('source', 'web')}):",
        "Rule: Use ONLY if these results directly answer the user's question; if mismatched, ignore web data.",
    ]
    ans = (web_res.get("answer") or "").strip()
    if ans:
        parts.append(ans[:650])
    for item in (web_res.get("links") or [])[:3]:
        title = item.get("title", "Link")
        url = item.get("url", "")
        dt = (item.get("published_date") or "").strip()
        dt_part = f" [{dt}]" if dt else ""
        snip = (item.get("snippet") or "")[:140]
        parts.append(f"- {title}{dt_part} ({url}): {snip}".strip())
    return "\n".join(parts)[:1100]


def format_web_sources(web_res: dict) -> str:
    """Format deduplicated citation links (with dates when present) appended once to live web answers."""
    links = (web_res or {}).get("links") or []
    if not links:
        return ""
    src = web_res.get("source", "web")
    raw_items = []
    for item in links[:3]:
        title = (item.get("title") or item.get("url") or "Source").strip()
        dt = (item.get("published_date") or "").strip()
        dt_part = f" [{dt}]" if dt else ""
        url = (item.get("url") or "").strip()
        if url:
            raw_items.append(f"- {title}{dt_part}: {url}")
    deduped = list(dict.fromkeys(raw_items))
    if not deduped:
        return ""
    return f"\n\nSources ({src}):\n" + "\n".join(deduped)


if __name__ == "__main__":
    print(search_both("aaj Delhi ka mausam kaisa hai?"))
