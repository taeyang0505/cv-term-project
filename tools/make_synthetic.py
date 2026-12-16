#!/usr/bin/env python3
"""Development aid: synthetic test videos with a known camera motion (NOT used in the report).

  python tools/make_synthetic.py --out data/synthetic

set1_synth.mp4 : a pinhole camera (HFOV 70 deg) turning 70 deg about its centre over 10 s, looking
                 at a procedurally drawn cylindrical scene -> adjacent frames differ by a pure-
                 rotation homography, so the whole pipeline can be checked before real footage.
set2_synth.mp4 : the camera walks 2.5 m sideways past a near object (1.5 m) in front of a far
                 wall (15 m) -> two planes, two motions, parallax.
OpenCV is used freely here (remap, drawing, video writing): this script only makes test input.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np


def texture(w=4200, h=1600, seed=3):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    sky = np.linspace(0.85, 0.55, h // 3)[:, None, None] * np.array([0.75, 0.85, 1.0])
    img[:h // 3] = sky
    img[h // 3:] = np.array([0.45, 0.42, 0.38])
    horizon = int(h * 0.62)
    # buildings with window grids
    x = 0
    while x < w:
        bw = int(rng.integers(120, 420))
        top = int(rng.integers(h // 6, horizon - 150))
        col = rng.uniform(0.25, 0.8, 3)
        cv2.rectangle(img, (x, top), (x + bw, horizon), col.tolist(), -1)
        ww, wh = int(rng.integers(10, 26)), int(rng.integers(14, 30))
        gx, gy = ww + int(rng.integers(8, 20)), wh + int(rng.integers(10, 22))
        wc = (col * rng.uniform(0.3, 0.6)).tolist()
        for yy in range(top + 15, horizon - wh - 10, gy):
            for xx in range(x + 10, x + bw - ww - 5, gx):
                if rng.random() < 0.85:
                    shade = [c * rng.uniform(0.7, 1.4) for c in wc]
                    cv2.rectangle(img, (xx, yy), (xx + ww, yy + wh), shade, -1)
        if rng.random() < 0.6:
            tx = x + int(rng.integers(5, max(6, bw - 120)))
            ty = top + int(rng.integers(30, max(31, horizon - top - 40)))
            cv2.rectangle(img, (tx - 6, ty - 34), (tx + 120, ty + 10), (0.95, 0.95, 0.9), -1)
            cv2.putText(img, "".join(rng.choice(list("ABCDEFGHKMNPRSTUVWXYZ0123456789"), 4)),
                        (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0.1, 0.1, 0.3), 3)
        x += bw + int(rng.integers(0, 40))
    # trees / bushes along the horizon
    for _ in range(140):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(horizon - 120, horizon + 40))
        ax, ay = int(rng.integers(15, 70)), int(rng.integers(20, 90))
        g = rng.uniform(0.15, 0.45)
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (g * 0.6, g * 1.2, g * 0.5), -1)
    # ground: paving stones
    for _ in range(2500):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(horizon, h))
        s = int(rng.integers(6, 30))
        v = rng.uniform(0.3, 0.6)
        cv2.rectangle(img, (cx, cy), (cx + s, cy + s // 2), (v, v * 0.95, v * 0.9), -1)
    # fine multi-scale texture
    noise = np.zeros((h, w), np.float32)
    for s, amp in ((2, 0.05), (6, 0.04), (20, 0.03)):
        n = rng.normal(0, 1, (h // s + 1, w // s + 1)).astype(np.float32)
        noise += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[:h, :w]
    img = np.clip(img + noise[..., None], 0, 1)
    return cv2.GaussianBlur(img, (0, 0), 0.7)


def render_rotation(tex, out, W=1920, H=1080, fps=30, seconds=11.0, sweep_deg=70.0, hfov=70.0, seed=1):
    rng = np.random.default_rng(seed)
    th, tw = tex.shape[:2]
    f = (W / 2) / np.tan(np.radians(hfov / 2))
    ft = tw / np.radians(165.0)                     # texture pixels per radian on the cylinder
    n = int(round(seconds * fps))
    t = np.linspace(0, 1, n)
    ease = np.clip(t / 0.08, 0, 1) * np.clip((1 - t) / 0.08, 0, 1)      # short ramps at both ends
    speed = ease * (1 + 0.15 * np.sin(2 * np.pi * 1.3 * t))             # uneven hand speed
    yaw = np.radians(-sweep_deg / 2 + sweep_deg * np.cumsum(speed) / np.sum(speed))
    pitch = np.radians(0.4 * np.sin(2 * np.pi * 0.37 * t * seconds) + rng.normal(0, 0.03, n).cumsum() * 0.2)
    roll = np.radians(0.3 * np.sin(2 * np.pi * 0.23 * t * seconds))
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rays = np.stack([(uu - W / 2 + 0.5) / f, (vv - H / 2 + 0.5) / f, np.ones_like(uu)], -1)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cams = []
    for i in range(n):
        cy, sy = np.cos(yaw[i]), np.sin(yaw[i])
        cp, sp = np.cos(pitch[i]), np.sin(pitch[i])
        cr, sr = np.cos(roll[i]), np.sin(roll[i])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        R = Ry @ Rx @ Rz
        cams.append(R.tolist())
        d = rays @ R.T
        phi = np.arctan2(d[..., 0], d[..., 2])
        hgt = d[..., 1] / np.sqrt(d[..., 0] ** 2 + d[..., 2] ** 2)
        mx = (tw / 2 + phi * ft).astype(np.float32)
        my = (th * 0.55 + hgt * ft).astype(np.float32)
        frame = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frame = frame * (1 + 0.01 * np.sin(i / 7.0))          # tiny exposure flicker
        vw.write(cv2.cvtColor(np.clip(frame * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    vw.release()
    K = [[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]]
    with open(os.path.splitext(out)[0] + "_camera.json", "w") as fh:
        json.dump({"K": K, "R": cams, "size": [W, H]}, fh)


def render_parallax(tex, out, W=1920, H=1080, fps=30, seconds=8.0, walk_m=2.5, hfov=70.0):
    f = (W / 2) / np.tan(np.radians(hfov / 2))
    th, tw = tex.shape[:2]
    far_z, near_z = 15.0, 1.5
    # near object: a textured board, 1.2 m wide, drawn from part of the texture
    board = cv2.resize(tex[200:1000, 2600:3400], (600, 600))
    cv2.rectangle(board, (0, 0), (599, 599), (0.1, 0.1, 0.1), 12)
    n = int(round(seconds * fps))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    px_per_m_far = f / far_z
    for i in range(n):
        tx = walk_m * i / (n - 1) - walk_m / 2                 # camera x position (m)
        # far wall: texture spans 20 m horizontally at 15 m
        s_far = px_per_m_far * 20.0 / tw
        A = np.array([[s_far, 0, W / 2 - s_far * tw / 2 - tx * px_per_m_far],
                      [0, s_far, H / 2 - s_far * th * 0.55]], np.float32)
        frame = cv2.warpAffine(tex, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # near board: 1.2 m wide, centred at x = +0.3 m, y = 0.2 m below the eye
        s_near = (f / near_z) * 1.2 / board.shape[1]
        cx = W / 2 + (0.3 - tx) * f / near_z
        cyy = H / 2 + 0.2 * f / near_z
        B = np.array([[s_near, 0, cx - s_near * board.shape[1] / 2],
                      [0, s_near, cyy - s_near * board.shape[0] / 2]], np.float32)
        nb = cv2.warpAffine(board, B, (W, H), flags=cv2.INTER_LINEAR, borderValue=(-1, -1, -1))
        m = nb[..., 0] >= 0
        frame[m] = nb[m]
        vw.write(cv2.cvtColor(np.clip(frame * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    vw.release()


def true_H(cam, src_i, src_j, long_side=1280):
    """Exact H_{j <- i} between two saved (downscaled) frames: K R_j^T R_i K^-1 in saved pixels."""
    K = np.array(cam["K"])
    W, H = cam["size"]
    s = long_side / max(W, H)
    S = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1]])     # cv2.resize mapping
    Ks = S @ K
    Ri, Rj = np.array(cam["R"][src_i]), np.array(cam["R"][src_j])
    Hm = Ks @ Rj.T @ Ri @ np.linalg.inv(Ks)
    return Hm / Hm[2, 2]


def synthetic_checkpoints(root, noise=0.4, seed=5):
    """Exact correspondences (+ click-like noise) in place of hand-marked points, for testing only."""
    rng = np.random.default_rng(seed)
    cam = json.load(open(os.path.join(root, "videos", "set1_camera.json")))

    def five(src_i, src_j, w=1280, h=720):
        Hm = true_H(cam, src_i, src_j)
        pts = []
        while len(pts) < 5:
            p = rng.uniform([20, 20], [w - 20, h - 20])
            q = Hm @ np.r_[p, 1]
            q = q[:2] / q[2]
            if 20 <= q[0] <= w - 20 and 20 <= q[1] <= h - 20:
                pts.append([*(p + rng.normal(0, noise, 2)), *(q + rng.normal(0, noise, 2))])
        return [[round(float(v), 2) for v in r] for r in pts]

    s1 = json.load(open(os.path.join(root, "set1_frames", "summary.json")))
    src = [d["src_frame"] for d in s1["saved"]]
    cps = {f"{k}-{k + 1}": five(src[k], src[k + 1]) for k in range(len(src) - 1)}
    cps["_note"] = "SYNTHETIC test data: exact correspondences + 0.4 px noise, not hand-marked"
    json.dump(cps, open(os.path.join(root, "checkpoints_set1.json"), "w"), indent=1)
    s60 = json.load(open(os.path.join(root, "set1_every60", "summary.json")))
    e = max(d["src_frame"] for d in s60["saved"] if d["src_frame"] % 60 == 0)
    m = 60 * int(round(e / 120.0))
    cp7 = {f"{m}-{e}": five(m, e), f"0-{m}": five(0, m), "_note": "SYNTHETIC test data"}
    json.dump(cp7, open(os.path.join(root, "checkpoints_e7.json"), "w"), indent=1)
    print("wrote synthetic check points for", list(cps), "and", list(cp7))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--checkpoints", action="store_true", help="write exact check points after --prepare")
    a = ap.parse_args()
    if a.checkpoints:
        synthetic_checkpoints(a.out)
        return
    os.makedirs(os.path.join(a.out, "videos"), exist_ok=True)
    tex = texture()
    cv2.imwrite(os.path.join(a.out, "texture.jpg"), cv2.cvtColor((tex * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    render_rotation(tex, os.path.join(a.out, "videos", "set1.mp4"))
    render_parallax(tex, os.path.join(a.out, "videos", "set2.mp4"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
