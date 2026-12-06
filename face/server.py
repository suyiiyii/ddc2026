"""Face screen server: serves live.html + Toby's clips and relays the console's state, read-only.

The HDMI face is a separate client of the console (owner 12-07): this process only GETs /api/state and /api/events
from the console (server side, so the page needs no token and no CORS) and never sends anything to it.

    FACE_CONSOLE_URL=http://127.0.0.1:8094 FACE_CONSOLE_TOKEN=... python3 server.py --port 8095 --root /opt/ddc-arm-face
"""
import argparse
import json
import os
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

CONSOLE = os.environ.get("FACE_CONSOLE_URL", "http://127.0.0.1:8094").rstrip("/")
TOKEN = os.environ.get("FACE_CONSOLE_TOKEN", "")
KEEP = ("seq", "t", "kind", "text", "name")  # what the face needs from an event; tool results carry the whole table


def console_get(path: str):
    req = urllib.request.Request(CONSOLE + path, headers={"X-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=2) as r:
        return json.load(r)


def slim(events: list[dict]) -> list[dict]:
    out = []
    for e in events:
        s = {k: e[k] for k in KEEP if k in e}
        if isinstance(e.get("result"), dict) and "ok" in e["result"]:
            s["ok"] = bool(e["result"]["ok"])
        out.append(s)
    return out


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/face/state":
            return self._relay(lambda: console_get("/api/state"))
        if url.path == "/face/events":
            after = parse_qs(url.query).get("after")
            # no "after" (the page just (re)connected): only the newest event, so it starts from now, not the history
            return self._relay(lambda: slim(console_get(f"/api/events?after={int(after[0]) if after else -1}"))[0 if after else -1:])
        return super().do_GET()

    def _relay(self, fetch):
        try:
            body, code = json.dumps(fetch(), ensure_ascii=False).encode(), 200
        except Exception as e:  # noqa: BLE001 - console down / restarting: the page shows "offline"
            body, code = json.dumps({"offline": True, "error": str(e)}).encode(), 503
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # the page polls several times a second
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=a.root)).serve_forever()
