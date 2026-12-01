# FAST MODE - Response Fast Karne Ka Tarika (Bina Problem Ke)

## KYU LATE HAI? 3 Wajah:
1. Cold Start: Space sota hai, pehle request pe 2.10GB download + load = 4-5 sec + queue
2. Model Swap: 16:40 pe coding -> normal swap hua. Ek model unload + dusra load = 10-15 sec extra
3. Bada Prompt: 12-turn history + poora file + 1024 tokens = CPU ko zyada kaam

## FIX - 4 Rule:
- Rule 1: Ek Model Rakho - Coder 3B hi sab kaam karega. Normal ke liye swap mat karo.
- Rule 2: Warmup Karo - Kaam shuru karne se 1 min pehle `/v1/warmup` hit karo, ya 10 min ka cron lagao.
- Rule 3: Chhota Prompt Bhejo - History 12 se 4 karo, Doc 20000 se 3000 char, Max Tokens 1024 se 512.
- Rule 4: Cache Use Karo - Same sawal dobara mat bhejo, pehle wala cache se 0 sec me aayega.

## DAILY WORKFLOW:
- Subah: Space kholo -> `/health` check karo -> `/v1/warmup` bhejo -> 1 min wait -> phir kaam shuru
- Kaam ke time: Ek hi type ke prompt ek sath bhejo (pehle saare code, phir saare normal). Coding aur normal mix mat karo.
- Code ke liye: Specific prompt likho - `'Express me hello world API, Node 20, sirf code'` - vague mat likho `'give me express code'`.
- File ke liye: Pehle file ka summary cache karo, phir usi summary pe sawal pucho, poori file har baar mat bhejo.

## EXPECTED TIME AB:
- `hi` -> `<1ms` (fast-path)
- Same prompt dobara -> `<5ms` (cache)
- Naya normal sawal -> `8-12 sec` (Coder 3B, 512 tokens)
- Naya code -> `30-45 sec` (Coder 3B, 512 tokens) - CPU pe isse fast nahi hoga, par 1167s se 10x fast hai
- First request subah -> `+5 sec` download (agar Space soya tha)

## AGAR PHIR BHI SLOW LAGE TOH:
- Ek sath 2-3 request mat bhejo, Dedup wait karwayega
- Browser me 2 tab se same Space mat chalao
- Max Tokens 512 se zyada mat rakho
