"""Shared helpers for the experiments: data loading, feature cache, statistics and figures."""
import csv
import json
import os
import time

import numpy as np

from panorama.io_utils import list_frames, read_color, to_gray, src_frames, load_summary, load_checkpoints

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Ctx:
    """Where the data are and where results go (set once by run.py)."""

    def __init__(self, data="data", results="results", seed=0):
        self.data = data if os.path.isabs(data) else os.path.join(ROOT, data)
        self.results = results if os.path.isabs(results) else os.path.join(ROOT, results)
        self.seed = seed
        self._sets = {}
        self._feat = {}

    # ---- paths ----
    def path(self, *p):
        return os.path.join(self.data, *p)

    def out(self, exp, *p):
        d = os.path.join(self.results, exp)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, *p)

    # ---- data ----
    def frames(self, name="set1_frames"):
        """(rgb list, gray list, file list, src frame indices) of a frame folder, cached."""
        if name not in self._sets:
            folder = self.path(name)
            files = list_frames(folder)
            rgb = [read_color(f) for f in files]
            gray = [to_gray(c) for c in rgb]
            self._sets[name] = (rgb, gray, files, src_frames(folder))
        return self._sets[name]

    def summary(self, name="set1_frames"):
        return load_summary(self.path(name))

    def checkpoints(self, fname="checkpoints_set1.json"):
        return load_checkpoints(self.path(fname))

    def has(self, *p):
        return os.path.exists(self.path(*p))

    # ---- features (cached per image and configuration) ----
    def features(self, key, gray, cfg):
        from panorama.pipeline import detect_describe
        k = (key, repr(cfg))
        if k not in self._feat:
            self._feat[k] = detect_describe(gray, cfg)
        return self._feat[k]


# --------------------------------------------------------------------------------------------
def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_jsonable)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def clean(o):
    """Recursively replace inf/nan by None so that the JSON stays valid."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def save_table(path_csv, rows, columns=None):
    """rows: list of dicts. Writes CSV and returns a markdown version of the table."""
    if not rows:
        return ""
    columns = columns or list(rows[0].keys())
    with open(path_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c)) for c in columns})
    md = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n"
    for r in rows:
        md += "| " + " | ".join(str(_fmt(r.get(c))) for c in columns) + " |\n"
    with open(path_csv.replace(".csv", ".md"), "w") as f:
        f.write(md)
    return md


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "inf" if v > 0 else ("-inf" if v < 0 else "nan")
        return round(float(v), 4)
    return v


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    p.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.titlesize": 10,
                       "axes.spines.top": False, "axes.spines.right": False})
    return p


COLORS = {"a": "#3b6ea8", "b": "#d0743c", "c": "#5a9e5a", "d": "#9b59b6", "e": "#7f7f7f", "f": "#c0392b"}


def draw_matches(img_a, img_b, pa, pb, ok=None, max_lines=150, seed=0):
    """Side-by-side image with match lines (green = correct, red = wrong)."""
    import cv2
    a = (np.clip(img_a, 0, 1) * 255).astype(np.uint8)
    b = (np.clip(img_b, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    if b.ndim == 2:
        b = np.repeat(b[..., None], 3, 2)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1]:] = b
    n = len(pa)
    idx = np.arange(n)
    if n > max_lines:
        idx = np.random.default_rng(seed).choice(n, max_lines, replace=False)
    for i in idx:
        good = True if ok is None else bool(ok[i])
        col = (40, 200, 60) if good else (230, 40, 40)
        p = (int(round(pa[i, 0])), int(round(pa[i, 1])))
        q = (int(round(pb[i, 0])) + a.shape[1], int(round(pb[i, 1])))
        cv2.line(canvas, p, q, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, q, 3, col, 1, cv2.LINE_AA)
    return canvas
