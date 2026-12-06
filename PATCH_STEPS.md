# Somi Fix V2 - Lagane ke steps (Hinglish, 10 minute)

## 1. Exact cause - kyu non-tech break ho raha tha
1. **Stop token galat:** Qwen ka stop `<|im_end|>` hai, Granite ka `<|end_of_text|>` / `<|endinput|>` hai. Code dono ke liye same stop use kar raha tha, isliye Qwen `<|endinput|>` print kar deta tha aur `<}` par ruk jata tha.
2. **Prompt format galat:** Qwen ko ChatML `<|im_start|>` chahiye. Granite format Qwen ko diya to usne river wala hallucination diya - Ganga/Yamuna/Indus.
3. **Token floor 256 chhota tha:** 5-point compare / 1-din plan 256 token me complete nahi hota, isliye beech me `In summary, both}` par break.
4. **History pollution:** Pichhla galat jawab (rivers) history me chipak gaya, to agla prompt bhi wahi repeat karta tha. Cache key sirf shuru ke char se banti thi, to "3 jagah" aur "10 jagah" same samajh liya gaya.

## 2. Files kahan daalo
- `services/fix_all_v2.py` -> apne repo me `services/` me daalo
- `services/feedback_store.py` -> `services/` me daalo
- `templates_new/chat.html` -> `templates_new/` me daalo. `templates/index.html` ko HAATH MAT LAGAO.

## 3. app.py me 4 jagah badlo

### 3a. Import (top par)
```python
from services.fix_all_v2 import (
    build_qwen_prompt, build_granite_prompt,
    clean_nontech_output, clean_coding_output,
    detect_filename, get_cache_key,
    resolve_max_tokens_v2, is_truncated_v2, build_continue_prompt,
)
from services.feedback_store import save_feedback, get_counts
```

### 3b. handle_chat() me - prompt build + max_tokens + cache key
Purana:
```python
max_tokens = resolve_max_tokens(route, prompt)  # 256 nontech
cache_key = prompt[:30]  # GALAT
```
Naya:
```python
max_tokens = resolve_max_tokens_v2(route, user_prompt)
cache_key = get_cache_key(route, user_prompt, max_tokens)
# retry=True aaye to cache BYPASS karo
if request.get("retry"):
    cache_key = cache_key + ":retry:" + str(time.time())
```

### 3c. Route ke hisab se prompt + stop + temp
```python
if route == "nontech":
    full_prompt, stop_list = build_qwen_prompt(history, user_prompt)
    gen_kwargs = dict(temperature=0.4, repetition_penalty=1.1, stop=stop_list, max_tokens=max_tokens)
else:
    filename = detect_filename(user_prompt)
    full_prompt, stop_list = build_granite_prompt(history, user_prompt, filename)
    gen_kwargs = dict(temperature=0.1, repetition_penalty=1.15, stop=stop_list, max_tokens=max_tokens)
```

### 3d. Generate ke baad cleanup + auto-continue (NONTECH KE LIYE BHI)
```python
# pehla pass
text = model.generate(full_prompt, **gen_kwargs)
if route == "nontech":
    text = clean_nontech_output(text)
else:
    text = clean_coding_output(text, filename)

# agar kata hua hai to 1 baar continue karo - pehle sirf coding me tha, ab nontech me bhi
if is_truncated_v2(text, route):
    cont_prompt = build_continue_prompt(route, text, user_prompt)
    extra = model.generate(cont_prompt, max_tokens=300, temperature=0.3 if route=="nontech" else 0.1, stop=stop_list)
    if route == "nontech":
        text = clean_nontech_output(text + " " + clean_nontech_output(extra))
    else:
        text = clean_coding_output(text + "\n" + clean_coding_output(extra, filename), filename)
```

### 3e. Feedback + Retry endpoints (app.py ke end par, Gradio ke paas)
```python
@app.post("/v1/feedback")
async def feedback_endpoint(req: Request):
    body = await req.json()
    return save_feedback(body.get("prompt_id",""), body.get("prompt_text",""), body.get("response_text",""), body.get("rating",""), body.get("retry", False))

@app.get("/v1/feedback")
async def feedback_counts():
    return get_counts()
```

## 4. dual_model_manager_safe.py me stop fix
- Coding generate me `stop=["<|end_of_text|>", "<|end|>", "<|endinput|>"]`
- Nontech generate me `stop=["<|im_end|>", "<|endoftext|>", "<|endinput|>"]`
- Dono ko ek hi stop list mat do.

## 5. Test - alag chat, ek-ek karke
Chat 1 - Non-tech (5 prompt, ek-ek karke):
1. Delhi me ghumne ki 3 jagah batao, short me -> PASS agar 3 jagah, rivers nahi, `<|...|>` nahi
2. Delhi me ghumne ki 10 jagah batao, inke alawa jo pehle batayi thi -> PASS agar 10 NAYI jagah, repeat 0
3. Agar me Delhi me jau to sabse pehle kaha jana chahiye aur kyu -> PASS agar poora jawab, beech me break nahi
4. Delhi vs Jaipur 5 point compare -> PASS agar 5 point complete, last line conclusion se khatam
5. Delhi me 1 din ka plan 9-6, 1000 budget, khana include -> PASS agar time + khana + budget, break nahi

Chat 2 - Coding (5 prompt, ek-ek karke):
1. Express hello world, Node 20 ESM -> PASS agar `// File: app.js` upar hai, brackets closed, explanation nahi
2. Express middleware logging -> PASS agar same, cache hit 2nd baar 1-2 sec
3. 10 Express routes users+orders -> PASS agar 10 routes complete, `Here is corrected code` nahi
4. MongoDB Mongoose connectDB -> PASS agar `export const connectDB` + `// File: app.js`
5. Flask todo 3 routes -> PASS agar `# File: app.py`, 3 routes, brackets closed

## 6. UI check - templates_new/chat.html kholo
- Har prompt ke neeche: Copy, Share
- Last prompt ke neeche: Copy, Share, Edit
- Har response ke neeche: Good, Bad, Copy, Share
- Last response ke neeche: Good, Bad, Copy, Share, Retry
- Retry dabane par same prompt dobara jaye, cache bypass ho, naya jawab aaye.
