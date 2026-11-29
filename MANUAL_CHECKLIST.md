# Manual Checklist - Deploy se pehle haath se check karo
- [ ] /health -> 200 ok
- [ ] POST /chat hi -> <1ms greeting
- [ ] POST /generate_code empty -> 400 VALIDATION_FAILED
- [ ] POST /generate_code sum function -> 200 code + guardrail_issues
- [ ] Same prompt dobara -> source=cache <5ms
- [ ] Same Idempotency-Key 2 baar -> dusri baar source=idempotency
- [ ] Galat API key -> 401
- [ ] 31 req/min -> 429
- [ ] File .exe ko .pdf bolke -> 400
- [ ] Logs me password/token plain nahi
- [ ] Mobile pe UI tootta nahi
Rollback: HF Space -> Previous commit pe rollback, /data/models backup me hai.
