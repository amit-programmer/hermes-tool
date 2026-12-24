"""
File: services/identity_search.py
Character image ka online search flow:
Vision traits nikalta hai -> traits se text search -> verify() -> identity_answer().
- route_v7() 'identity_search' de tab ye chalega (har sawal par nahi).
- search_fn(query) -> [{"title":..., "snippet":...}, ...]
- Jawab Neon me image_hash ke saath save karo, dobara search nahi hoga.
"""
STOP = {
    "anime", "male", "female", "character", "image", "style",
    "man", "woman", "boy", "girl", "person",
}


def build_query(traits):
    """Traits se search query. Aam words hatao, pehchan wale rakho."""
    keep = []
    for t in traits or []:
        words = [w for w in str(t).lower().split() if w not in STOP]
        if words:
            keep.append(" ".join(words))
    return "anime character " + " ".join(keep[:5])


def verify(results, traits):
    """Har result me kitne traits mile, gino.
    3 ya zyada match = confirmed. 1-2 = possible. 0 = confirm nahi."""
    best, best_hits = None, 0
    for r in results or []:
        text = (str(r.get("title", "")) + " " + str(r.get("snippet", ""))).lower()
        hits = 0
        for t in traits or []:
            words = [w for w in str(t).lower().split() if w not in STOP]
            if words and all(w in text for w in words):
                hits += 1
        if hits > best_hits:
            best, best_hits = r, hits
    if best_hits >= 3:
        status = "confirmed"
    elif best_hits >= 1:
        status = "possible"
    else:
        status = "not_confirmed"
    return {"status": status, "trait_hits": best_hits, "result": best}


def identity_answer(traits, search_fn, cached=None):
    """cached: Neon se purana identity, hai to search skip."""
    if isinstance(cached, dict) and cached.get("status") == "confirmed":
        return {**cached, "source": "cache"}
    query = build_query(traits)
    results = (search_fn(query) if callable(search_fn) else []) or []
    v = verify(results, traits)
    return {"source": "search", "query": query, **v}


def answer_prompt(traits, verdict):
    """Prompt with verified search title/snippet + traits — model apni taraf se naam invent nahi karega."""
    r = (verdict or {}).get("result") or {}
    return (
        "Image traits: %s\n"
        "Search result title: %s\n"
        "Search snippet: %s\n"
        "Status: %s\n"
        "Rule: confirmed hai to naam aur series pakka batao. "
        "possible hai to 'lagta hai' bolke batao. "
        "not_confirmed hai to sirf traits batao, naam invent mat karo. "
        "Jawab clear, natural plain text me do — raw JSON mat do."
        % (
            ", ".join(traits or []),
            r.get("title", ""),
            r.get("snippet", ""),
            (verdict or {}).get("status", ""),
        )
    )
