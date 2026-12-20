"""
10_map_server.py
Serves the risk map on THIS computer and adds a working "Update recent data" button.

Why a server is needed: a page opened by double-clicking (file://) cannot start Python. This small
local server (Python standard library only, nothing to install) shows the map in your browser and,
when you click the button, runs 09_score_new_period.py in the background. When 09 finishes, the map
(outputs\\map\\kenya_vessel_risk_map.html, with the "Since study" tab) reloads with the new records.

  - Listens only on 127.0.0.1 (this computer); nobody on the network can reach it.
  - One update at a time; the page shows progress (the 09 step being run).
  - The GFW token stays in .env and is read by 09, never by the page.
  - Optional automatic refresh: --auto 24 runs 09 when the recent data are more than 24 hours old
    (checked every hour while the server is running).

Run from project root, one line at a time:
    python scripts\\10_map_server.py
    (the map opens in your browser at http://127.0.0.1:8765 - leave this window open; Ctrl+C stops it)
Options:
    --port 8765      another port if 8765 is in use
    --auto 24        refresh automatically when the recent data are older than 24 hours
    --no-browser     do not open the browser
Log of each update: outputs\\09_log.txt
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
MAP = BASE / "outputs" / "map" / "kenya_vessel_risk_map.html"
SCRIPT = BASE / "scripts" / "09_score_new_period.py"
LOG = BASE / "outputs" / "09_log.txt"
LATEST = BASE / "live" / "LATEST.txt"


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


PORT = int(arg("--port", 8765))
AUTO_H = float(arg("--auto", 0) or 0)
HOST = "127.0.0.1"
ALLOWED_ORIGINS = {f"http://{HOST}:{PORT}", f"http://localhost:{PORT}"}

state = {"state": "idle", "started": None, "finished": None, "code": None}
lock = threading.Lock()


def last_period():
    """End date of the most recent successful 'since study' run, from live\\LATEST.txt."""
    if not LATEST.exists():
        return None
    m = re.search(r"_(\d{4}-\d{2}-\d{2})\|", LATEST.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def current_step():
    """Last section heading 09 has printed (e.g. '3. PREPARATION ...')."""
    if not LOG.exists():
        return ""
    heads = re.findall(r"^(\d+b?\.\s+[A-Z][^\n]*)$", LOG.read_text(encoding="utf-8", errors="replace"), re.M)
    return re.sub(r"^\d+b?\.\s+", "", heads[-1]).split(" (")[0].capitalize()[:40] if heads else ""


def run_09(to):
    cmd = [sys.executable, "-u", str(SCRIPT)]
    if to == "recent":                       # GFW events arrive a few days late
        cmd += ["--end", (date.today() - timedelta(days=3)).isoformat()]
    print(f"[{datetime.now():%H:%M}] update started: {' '.join(cmd[2:])}", flush=True)
    with open(LOG, "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=BASE, stdout=f, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}).returncode
    with lock:
        state.update(state="done" if code == 0 else "failed", finished=time.time() * 1000, code=code)
    msg = "finished" if code == 0 else "FAILED - see outputs\\09_log.txt"
    print(f"[{datetime.now():%H:%M}] update {msg}", flush=True)


def start(to="month"):
    with lock:
        if state["state"] == "running":
            return False
        state.update(state="running", started=time.time(), finished=None, code=None)
    threading.Thread(target=run_09, args=(to,), daemon=True).start()
    return True


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/kenya_vessel_risk_map.html"):
            if not MAP.exists():
                return self.send(404, b"Map not built yet - run 08_build_risk_map.py or 09 first.", "text/plain")
            return self.send(200, MAP.read_bytes(), "text/html; charset=utf-8")
        if path == "/status":
            with lock:
                s = dict(state)
            el = int(time.time() - s["started"]) if s["state"] == "running" and s["started"] else 0
            return self.send(200, {"state": s["state"], "finished": s["finished"], "last": last_period(),
                                   "step": current_step() if s["state"] == "running" else "",
                                   "elapsed": f"{el // 60} min {el % 60:02d} s"})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        origin = self.headers.get("Origin")
        # only the map page itself may start an update (blocks other websites from triggering it)
        if self.path != "/refresh" or self.headers.get("X-Refresh") != "1" or (origin and origin not in ALLOWED_ORIGINS):
            return self.send(403, {"error": "not allowed"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
        except ValueError:
            body = {}
        to = "recent" if body.get("to") == "recent" else "month"
        if not start(to):
            return self.send(409, {"error": "An update is already running"})
        self.send(202, {"started": True})

    def log_message(self, fmt, *a):     # keep the console quiet (status is polled every few seconds)
        pass


def auto_loop():
    while True:
        age_h = (time.time() - LATEST.stat().st_mtime) / 3600 if LATEST.exists() else 1e9
        if age_h > AUTO_H and start("month"):
            print(f"[{datetime.now():%H:%M}] automatic update (recent data {age_h:.0f} h old)", flush=True)
        time.sleep(3600)


if __name__ == "__main__":
    if BASE.name.lower() in ("ext", "live"):
        raise SystemExit("Run this from the project root.")
    if not SCRIPT.exists():
        raise SystemExit("scripts\\09_score_new_period.py not found.")
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}/"
    print(f"Risk map served at {url}  (this computer only)")
    print(f"Recent data currently up to: {last_period() or 'none yet'}")
    if AUTO_H:
        print(f"Automatic update when recent data are older than {AUTO_H:g} h (checked hourly).")
        threading.Thread(target=auto_loop, daemon=True).start()
    print("Leave this window open while using the map. Ctrl+C to stop.")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
