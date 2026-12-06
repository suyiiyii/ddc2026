"""Play a table conversation into a running console, line by line, as if overheard (POST /api/hear).

    python -m ddc.script docs/demo-script-solder.txt                       # console on http://127.0.0.1:8080
    python -m ddc.script docs/demo-script-solder.txt --url http://127.0.0.1:8098 --token "$DDC_CONSOLE_TOKEN_SIM"

A line is ``<seconds> <who>：<text>``: wait that long after the previous line, then say it (``：`` or ``:``; who
may be left out). ``#`` starts a comment. A line said while the robot speaks is retried until it is quiet.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request

LINE = re.compile(r"\s*(\d+(?:\.\d+)?)\s+(?:([^:：]{1,8})[:：])?\s*(.+)")


def parse(text: str) -> list[tuple[float, str, str]]:
    """(delay s, who, sentence) per line."""
    out = []
    for n, raw in enumerate(text.splitlines(), 1):
        if not (raw := raw.split("#", 1)[0].strip()):
            continue
        m = LINE.fullmatch(raw)
        if not m:
            raise ValueError(f"line {n}: want '<seconds> <who>：<text>', got {raw!r}")
        out.append((float(m[1]), (m[2] or "").strip(), m[3].strip()))
    return out


def hear(url: str, token: str, who: str, text: str) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/api/hear", data=json.dumps({"text": text, "who": who}).encode(),
                                 headers={"Content-Type": "application/json", "X-Token": token})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--token", default=os.environ.get("DDC_CONSOLE_TOKEN_SIM", ""))
    args = ap.parse_args(argv)
    with open(args.file, encoding="utf-8") as f:
        lines = parse(f.read())
    t0 = time.monotonic()
    for delay, who, text in lines:
        time.sleep(delay)
        while (r := hear(args.url, args.token, who, text)).get("speaking"):
            time.sleep(0.5)
        mark = "（叫到了，插话）" if r.get("joined") else "（叫到了）" if r.get("woke") else ""
        print(f"{time.monotonic() - t0:6.1f} s  {who or '-'}：{text}{mark}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
