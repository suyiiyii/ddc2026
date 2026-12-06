"""The board's catalog call made ahead of the teammate's detector (teammate.prefetch starts it; board catalog_ground.py
reads the answer). Run as his task.sh runs Python: ddc.env sourced, PYTHONPATH starting with /root/ddc-wt/console/src, so
``ddc`` here is the board's 12-05 package and this is exactly his call; DDC_CATALOG_PREFETCH=0 so it does not read its own
file. Usage: catalog_prefetch.py QUERY FRAME.png OUT.json TS. Writes OUT.json once, atomically: boxes (label, bbox, score),
[] when absent; null when the query is no catalog item or the call failed (his detector then calls as before); or error."""

import json
import os
import sys

query, frame, out, ts = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
res = {"query": query, "ts": ts, "frame": frame, "done": True}
try:
    import cv2
    from ddc.catalog_ground import ground
    from ddc.vlm import VLMDetector

    dets = ground(VLMDetector.from_env(), cv2.cvtColor(cv2.imread(frame), cv2.COLOR_BGR2RGB), query)
    res["boxes"] = None if dets is None else [[d.label, [int(v) for v in d.bbox], float(d.score)] for d in dets]
except Exception as e:  # noqa: BLE001 - any failure: his detector calls as before
    res["error"] = repr(e)
with open(out + ".tmp", "w") as f:
    json.dump(res, f, ensure_ascii=False)
os.replace(out + ".tmp", out)
print("prefetch", json.dumps(res, ensure_ascii=False), flush=True)
