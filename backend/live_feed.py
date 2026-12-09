import json
import time
from pathlib import Path
from threading import Lock
from urllib.request import Request, urlopen

URL = "https://ipos.markets/data/issues_index.json"
CACHE = Path(__file__).parent / "data" / "live_ipo_index.json"
lock = Lock()
last_attempt = 0
error = None

def live_feed():
    global last_attempt, error
    with lock:
        if time.monotonic() - last_attempt >= 900 or not last_attempt:
            last_attempt = time.monotonic()
            try:
                with urlopen(Request(URL, headers={"User-Agent": "IPOAnalytics/1.0"}), timeout=20) as response:
                    data = json.load(response)
                if not isinstance(data.get("issues"), list) or not data["issues"]:
                    raise ValueError("Unexpected IPO feed format")
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                tmp = CACHE.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(CACHE)
                error = None
            except Exception as exc:
                error = str(exc)
        data = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        records = []
        for r in data.get("issues", []):
            if r.get("offer_type") != "ipo" or r.get("partly_paid"):
                continue
            records.append({"id": r["slug"], "name": r["name"], "board": r.get("board"),
                            "stage": r.get("stage"), "date": r.get("listing"),
                            "open": r.get("open"), "close": r.get("close"),
                            "offer_price": r.get("price"), "issue_size": r.get("size"),
                            "total": r.get("sub"), "gain": r.get("gain")})
        return {"records": records, "generated": data.get("generated"), "error": error, "source": URL}
