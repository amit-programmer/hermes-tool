# CRON SETUP - Space Ko Sone Se Kaise Rokein (FREE)

Internal `keep_alive_loop()` tabhi kaam karta hai jab container zinda ho. Agar HF Free Space sleep mode me gaya toh external ping lagana best hai:

## Option 1: cron-job.org (100% Free, Recommended)
1. [cron-job.org](https://cron-job.org) par free account banao.
2. **Create Cronjob** par click karo:
   - **Title:** `Somi HF Keep-Alive`
   - **URL:** `https://Amitansuranjan-testing-tool.hf.space/health`
   - **Schedule:** Every `5` or `10` minutes
3. Save karo — ab Space idle nahi hoga.

## Option 2: UptimeRobot (Free 5-min Monitor)
1. [uptimerobot.com](https://uptimerobot.com) par HTTP(s) Monitor add karo.
2. URL: `https://Amitansuranjan-testing-tool.hf.space/health`
3. Monitoring Interval: `5 minutes`.

## Option 3: Laptop Script
Jab laptop chalu ho toh run kar sakte ho:
```bash
python keep_alive.py
```

## Hugging Face Space Secrets Check
Space -> Settings -> Variables & Secrets me ye set rakho:
- `HF_TOKEN` = tumhara Hugging Face token
- `HF_SPACE_HEALTH_URL` = `https://Amitansuranjan-testing-tool.hf.space/health`
- `KEEP_ALIVE_INTERVAL_MIN` = `10`
