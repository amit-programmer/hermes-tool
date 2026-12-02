# FAST WORK GUIDE - 227s se 5-10s kaise kare (Bina Problem)

## KYU 227s AAYA? (Is log se):
- Space 16:19 se 17:21 tak soya raha (1 ghanta idle) -> Cold Start
- Pehla request aate hi 2.10GB download + load -> 5 sec
- Phir CPU pe 3B model se 512 tokens generate -> 60-120 sec
- Upar se Gradio queue me wait -> Total 227s
- Isliye download har baar ho raha hai: ZeroGPU pe `/data` persist nahi hota, har nayi machine pe naya download

## FIX V2 - Download Hi Mat Karo:
1. HF Inference API use karo (`services/fast_inference.py`) - Model HF ke GPU pe chalega, tumhare Space pe download nahi hoga. Response 3-5 sec.
2. Max Tokens 512 se 256 karo - Pehla draft 256 me lo, pasand aaye toh `'aur detail de'` bolo. 256 tokens = 2x fast.
3. Streaming ON karo - Poora jawab aane ka wait mat karo, pehla token 2 sec me dikhega toh fast lagega.
4. Space ko sone mat do - `cron-job.org` (FREE) pe har 5-10 min me `https://Amitansuranjan-testing-tool.hf.space/health` ping lagao. Laptop wala `keep_alive` kaam nahi karega jab laptop band hai.
5. Kaam karne ka order: Pehle `/health` kholo (Space jaga), 1 min wait, phir `hi` -> phir code. Seedha code mat bhejo jab Space soya hai.

## DAILY WORKFLOW (Isse karo, 227s nahi aayega):
- Step 1: Space kholo, `/health` me `'ok'`/`'healthy'` aane tak wait (1-2 min)
- Step 2: `'hi'` bhejo -> `<1ms` aana chahiye, matlab Space jaag gaya
- Step 3: Chhota prompt bhejo - `'Express me hello world, Node 20, sirf code, 256 tokens'`
- Step 4: Agar aur chahiye toh bolo `'is code me POST route bhi add kar'` - poora dobara mat bhejo
- Step 5: Ek sath 2 request mat bhejo, ek khatam hone do phir dusri

## SECURITY - Bot Attack:
Logs me `GET /.env`, `/.env.local`, `/file=../.env` - Ye bots `HF_TOKEN` churaane ki koshish kar rahe hai.
Fix: `services/security_middleware.py` ko `app.py` me add karo, `/docs` ko production me band karo (`docs_url=None, openapi_url=None`).
`HF_TOKEN` ko kabhi code me mat likho, sirf Secrets me rakho.

## EXPECTED TIME V2:
- `hi` -> `<1ms`
- Same prompt dobara -> `<5ms` cache
- Naya normal (HF API) -> `3-5 sec`
- Naya code 256 tokens (HF API) -> `5-10 sec`
- Cold start (Space soya) -> `+60 sec` (sirf pehli baar, uske baad fast)
