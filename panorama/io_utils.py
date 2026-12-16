"""Image/video I/O and colour conversion (the only places where OpenCV is used)."""
import glob
import json
import os

import cv2
import numpy as np


def list_frames(folder):
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"no frame_*.jpg in {folder}")
    return files


def read_color(path):
    """Colour image as float32 RGB in [0, 1]."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def to_gray(rgb):
    """Luminance in [0, 1] (colour conversion through OpenCV)."""
    u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def read_gray(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g.astype(np.float32) / 255.0


def save_rgb(path, rgb):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    u8 = np.clip(np.asarray(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        cv2.imwrite(path, u8)
    else:
        cv2.imwrite(path, cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def load_summary(folder):
    p = os.path.join(folder, "summary.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def src_frames(folder):
    """Video frame index of every saved frame (from summary.json), or 0..n-1 if unknown."""
    s = load_summary(folder)
    files = list_frames(folder)
    if s and "saved" in s:
        m = {d["file"]: d["src_frame"] for d in s["saved"]}
        return [m.get(os.path.basename(f), i) for i, f in enumerate(files)]
    return list(range(len(files)))


def load_checkpoints(path):
    """{"0-1": [[x, y, x', y'], ...]} -> {(0, 1): (5, 4) array}."""
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        a, b = (int(t) for t in k.split("-"))
        out[(a, b)] = np.asarray(v, np.float64).reshape(-1, 4)
    return out
