#!/usr/bin/env python3
"""Mark check points by hand in the browser (5 per frame pair) and save them as JSON.

    python tools/checkpoint_tool.py data/set1_frames                 -> data/checkpoints_set1.json
    python tools/checkpoint_tool.py data/set2_frames                 -> data/checkpoints_set2.json
    python tools/checkpoint_tool.py --e7                             -> data/checkpoints_e7.json

The page shows the two frames of a pair side by side. Scroll to zoom, drag to pan, click a spot
in the left frame and then the same physical spot in the right frame. Points can be dragged to
adjust them. Coordinates are saved in pixels of the extracted frames, with pixel centres at
integer coordinates: {"0-1": [[x, y, x', y'], ...], ...}. Nothing here looks at features or
matches. The page shows a zoomed preview of both frames around every point, which is the real
check that the two clicks are the same physical spot. It also fits one homography to YOUR five
points and shows the largest residual as a hint only: five points give just 2 more equations than
the 8 unknowns, so a wrong click shows up only weakly (a 15 px mistake gives ~4 px) and the
numbers cannot tell which point is wrong (simulated in LOG.md, 2026-12-10).
"""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def adjacent_pairs(folder):
    from panorama.io_utils import list_frames
    files = list_frames(folder)
    return [{"key": f"{i}-{i + 1}", "left": files[i], "right": files[i + 1]} for i in range(len(files) - 1)]


def e7_pairs(data):
    """Reference m and last frame e (video frame numbers) exactly as experiments/e7.py chooses them."""
    from panorama.io_utils import load_summary
    folder = os.path.join(data, "set1_every60")
    s = load_summary(folder)
    if not s:
        sys.exit("run `python run.py --prepare` first (needs data/set1_every60)")
    saved = {d["src_frame"]: os.path.join(folder, d["file"]) for d in s["saved"]}
    e = max(k for k in saved if k % 60 == 0)
    m = 60 * int(round(e / 120.0))
    return [{"key": f"{m}-{e}", "left": saved[m], "right": saved[e]},
            {"key": f"0-{m}", "left": saved[0], "right": saved[m]}]


class Handler(BaseHTTPRequestHandler):
    session = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        S = self.session
        if u.path == "/":
            with open(os.path.join(HERE, "checkpoint_tool.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if u.path == "/api/session":
            existing = {}
            if os.path.exists(S["out"]):
                with open(S["out"]) as f:
                    existing = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
            pairs = [{"key": p["key"], "left_name": os.path.basename(p["left"]),
                      "right_name": os.path.basename(p["right"]), "left": f"/img?i={2 * k}",
                      "right": f"/img?i={2 * k + 1}"} for k, p in enumerate(S["pairs"])]
            return self._send(200, json.dumps({"pairs": pairs, "existing": existing, "out": S["out"],
                                               "per_pair": S["per_pair"], "title": S["title"]}))
        if u.path == "/img":
            i = int(parse_qs(u.query).get("i", ["-1"])[0])
            files = [f for p in S["pairs"] for f in (p["left"], p["right"])]
            if 0 <= i < len(files):
                with open(files[i], "rb") as f:
                    return self._send(200, f.read(), "image/jpeg" if files[i].lower().endswith("jpg") else "image/png")
        return self._send(404, "{}")

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        S = self.session
        if u.path == "/api/save":
            keys = {p["key"] for p in S["pairs"]}
            out = {k: [[round(float(v), 2) for v in row] for row in rows]
                   for k, rows in body.get("points", {}).items() if k in keys and rows}
            out["_note"] = "marked by hand with tools/checkpoint_tool.py; (x, y) in the first frame, (x', y') in the second"
            with open(S["out"], "w") as f:
                json.dump(out, f, indent=1)
            return self._send(200, json.dumps({"ok": True, "path": S["out"], "pairs": len(out) - 1}))
        if u.path == "/api/check":
            import numpy as np
            from panorama.homography import fit_homography, transfer_error
            rows = np.asarray(body.get("rows", []), float).reshape(-1, 4)
            if len(rows) < 5:
                return self._send(200, json.dumps({"max_residual": None}))
            H = fit_homography(rows[:, :2], rows[:, 2:], normalize=True)   # one H through all the points
            e = transfer_error(H, rows[:, :2], rows[:, 2:]) if H is not None else np.array([np.inf])
            m = float(np.max(e))
            return self._send(200, json.dumps({"max_residual": m if np.isfinite(m) else None}))
        return self._send(404, "{}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="frame folder (adjacent pairs)")
    ap.add_argument("--e7", action="store_true", help="the two long-range pairs used by E7")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-pair", type=int, default=5)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.e7:
        pairs = e7_pairs(a.data)
        out = a.out or os.path.join(a.data, "checkpoints_e7.json")
        title = "E7: reference frame vs. last frame (and first frame vs. reference)"
    elif a.folder:
        pairs = adjacent_pairs(a.folder)
        name = os.path.basename(os.path.normpath(a.folder)).replace("_frames", "")
        out = a.out or os.path.join(os.path.dirname(os.path.normpath(a.folder)), f"checkpoints_{name}.json")
        title = f"{name}: adjacent frame pairs"
    else:
        ap.error("give a frame folder or --e7")
    Handler.session = {"pairs": pairs, "out": os.path.abspath(out), "per_pair": a.per_pair, "title": title}
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"check-point tool: {url}\n  pairs: {[p['key'] for p in pairs]}\n  saving to: {out}\n  Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
