# Keep Alive - Space ko sone mat do, har 10 min me /health ping karo
# Isko apne laptop pe ya UptimeRobot / cron-job.org pe lagao - FREE hai
# URL: https://Amitansuranjan-testing-tool.hf.space/health
import time
import urllib.request

URL = "https://Amitansuranjan-testing-tool.hf.space/health"

if __name__ == "__main__":
    print(f"Keep-alive started for {URL} (interval: 600s)...")
    while True:
        try:
            resp = urllib.request.urlopen(URL, timeout=10).read()[:120]
            print(f"[{time.strftime('%H:%M:%S')}] OK: {resp.decode('utf-8', errors='ignore')}")
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] ping fail: {e}")
        time.sleep(600)  # 10 min
