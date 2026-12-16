"""Steps 1b + 2 - SIFT key-point detector and SIFT descriptor, NumPy only (Lecture 6, p.75-92).

Detector (required): Gaussian scale space over >= 2 octaves, differences of Gaussians, and the
26-neighbour extrema of the DoG whose |D| is above a contrast threshold.

Descriptor (required, "exactly as in the lecture" when every option below is off):
  1. a 16 x 16 window around the key-point at its selected scale (the Gaussian image of its layer)
  2. a 36-bin (10 deg) magnitude histogram of gradient orientations -> peak = dominant orientation
  3. the window and the gradient orientations are turned by that orientation
  4. 4 x 4 cells of 8-bin (45 deg) magnitude histograms
  5. the 16 x 8 = 128 values concatenated and divided by their length

Every improvement tested in E1b is a switch in SiftConfig, so that one configuration can be
compared with another that differs in exactly one switch. Sources:
  [L04] D. Lowe, "Distinctive image features from scale-invariant keypoints", IJCV 60(2), 2004.
  [AZ12] R. Arandjelovic, A. Zisserman, "Three things everyone should know to improve object
         retrieval", CVPR 2012 (RootSIFT).
  [VLF] A. Vedaldi, B. Fulkerson, VLFeat SIFT documentation (histogram smoothing).
"""
from dataclasses import dataclass, asdict, replace
import time

import numpy as np

from .filters import gaussian_blur, central_gradients, downsample2, upsample2, bilinear_sample

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class SiftConfig:
    # ---- detector (required part) ----
    n_scales: int = 3            # s: DoG layers searched per octave (s + 3 Gaussian images)
    sigma0: float = 1.6          # blur of the first Gaussian image of every octave
    sigma_n: float = 0.5         # blur assumed to be in the input already
    n_octaves: int = 0           # 0 = as many as fit (at least 2)
    contrast_thr: float = 0.01   # keep |D| > thr (image values in [0, 1])
    border: int = 5              # ignore extrema closer than this to the edge of an octave image
    max_kp: int = 0              # 0 = keep all; otherwise the strongest |D|
    # ---- detector improvements ----
    double_image: bool = False   # [L04 3.3] upsample the input by 2 before the first octave
    subpixel: bool = False       # [L04 4] fit a 3-D quadratic (Taylor) to localise x, y, scale
    edge_ratio: float = 0.0      # [L04 4.1] reject edge responses, tr^2/det < (r+1)^2/r (r = 10)
    # ---- orientation improvements ----
    ori_gauss: bool = False      # [L04 5] Gaussian-weighted circular window, sigma = 1.5 x scale
    ori_smooth: bool = False     # [VLF] smooth the 36-bin histogram before taking the peak
    ori_interp: bool = False     # [L04 5] fit a parabola to the peak and its two neighbours
    multi_ori: bool = False      # [L04 5] one extra key-point per peak >= 80 % of the highest
    # ---- descriptor improvements ----
    desc_scale: bool = False     # window side proportional to the key-point scale (16 px at sigma0)
    desc_bilinear: bool = False  # bilinear sampling of the turned grid instead of nearest pixel
    desc_gauss: bool = False     # [L04 6.1] Gaussian weight, sigma = half the window width
    desc_trilinear: bool = False # [L04 6.1] soft binning over x, y and orientation
    desc_clip: float = 0.0       # [L04 6.1] clip the unit vector at 0.2 and renormalise
    rootsift: bool = False       # [AZ12] L1-normalise, square root (Hellinger kernel)

    def changed(self, **kw):
        return replace(self, **kw)

    def as_dict(self):
        return asdict(self)


LECTURE = SiftConfig()   # every switch off = the descriptor exactly as in Lecture 6


# --------------------------------------------------------------------------------------------
# scale space
# --------------------------------------------------------------------------------------------
def build_pyramid(gray, cfg):
    """Gaussian pyramid gauss[o] (s+3, H_o, W_o), DoG pyramid dog[o] (s+2, H_o, W_o)."""
    img = np.asarray(gray, np.float32)
    sigma_n = cfg.sigma_n
    if cfg.double_image:
        img = upsample2(img)
        sigma_n *= 2.0
    s = cfg.n_scales
    k = 2.0 ** (1.0 / s)
    sig = np.array([cfg.sigma0 * k ** i for i in range(s + 3)])
    base = gaussian_blur(img, np.sqrt(max(sig[0] ** 2 - sigma_n ** 2, 0.01)))
    n_oct = cfg.n_octaves or max(2, int(np.floor(np.log2(min(base.shape)))) - 3)
    gauss, dog = [], []
    for o in range(n_oct):
        levels = [base]
        for i in range(1, s + 3):
            levels.append(gaussian_blur(levels[-1], np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2)))
        g = np.stack(levels)
        gauss.append(g)
        dog.append(g[1:] - g[:-1])
        base = downsample2(g[s])            # blur 2*sigma0 here = sigma0 after halving
        if min(base.shape) < 2 * cfg.border + 8:
            break
    return gauss, dog, sig


def find_extrema(D, thr, border):
    """(layer, y, x) of DoG samples larger or smaller than all 26 neighbours, with |D| > thr."""
    S, H, W = D.shape
    core = D[1:S - 1, border:H - border, border:W - border]
    z, y, x = np.nonzero(np.abs(core) > thr)
    z, y, x = z + 1, y + border, x + border
    v = D[z, y, x]
    is_max = np.ones(len(v), bool)
    is_min = np.ones(len(v), bool)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                nb = D[z + dz, y + dy, x + dx]
                is_max &= v > nb
                is_min &= v < nb
    keep = is_max | is_min
    return z[keep], y[keep], x[keep]


def _derivatives(D, z, y, x):
    c = D[z, y, x]
    dx = 0.5 * (D[z, y, x + 1] - D[z, y, x - 1])
    dy = 0.5 * (D[z, y + 1, x] - D[z, y - 1, x])
    ds = 0.5 * (D[z + 1, y, x] - D[z - 1, y, x])
    dxx = D[z, y, x + 1] + D[z, y, x - 1] - 2 * c
    dyy = D[z, y + 1, x] + D[z, y - 1, x] - 2 * c
    dss = D[z + 1, y, x] + D[z - 1, y, x] - 2 * c
    dxy = 0.25 * (D[z, y + 1, x + 1] - D[z, y + 1, x - 1] - D[z, y - 1, x + 1] + D[z, y - 1, x - 1])
    dxs = 0.25 * (D[z + 1, y, x + 1] - D[z + 1, y, x - 1] - D[z - 1, y, x + 1] + D[z - 1, y, x - 1])
    dys = 0.25 * (D[z + 1, y + 1, x] - D[z + 1, y - 1, x] - D[z - 1, y + 1, x] + D[z - 1, y - 1, x])
    g = np.stack([dx, dy, ds], 1).astype(np.float64)
    h = np.stack([np.stack([dxx, dxy, dxs], 1),
                  np.stack([dxy, dyy, dys], 1),
                  np.stack([dxs, dys, dss], 1)], 1).astype(np.float64)
    return c, g, h


def refine_extrema(D, z, y, x, thr, border, n_iter=5):
    """[L04 4] Newton steps on the 3-D quadratic; returns integer location, offsets, contrast."""
    S, H, W = D.shape
    z, y, x = z.astype(np.int64).copy(), y.astype(np.int64).copy(), x.astype(np.int64).copy()
    n = len(z)
    off = np.zeros((n, 3))
    active = np.ones(n, bool)
    done = np.zeros(n, bool)
    contrast = np.zeros(n)
    for _ in range(n_iter):
        idx = np.nonzero(active)[0]
        if len(idx) == 0:
            break
        c, g, h = _derivatives(D, z[idx], y[idx], x[idx])
        det = np.linalg.det(h)
        ok = np.abs(det) > 1e-12
        o = np.zeros((len(idx), 3))
        if ok.any():
            o[ok] = -np.linalg.solve(h[ok], g[ok][..., None])[..., 0]
        conv = ok & np.all(np.abs(o) < 0.5, axis=1)
        ci = idx[conv]
        off[ci] = o[conv]
        contrast[ci] = c[conv] + 0.5 * np.sum(g[conv] * o[conv], axis=1)
        done[ci] = True
        active[ci] = False
        active[idx[~ok]] = False
        mv = idx[ok & ~conv]
        step = np.round(o[ok & ~conv]).astype(np.int64)
        x[mv] += step[:, 0]
        y[mv] += step[:, 1]
        z[mv] += step[:, 2]
        out = (z < 1) | (z > S - 2) | (y < border) | (y >= H - border) | (x < border) | (x >= W - border)
        active &= ~out
        done &= ~out
    keep = done & (np.abs(contrast) > thr)
    return z[keep], y[keep], x[keep], off[keep], contrast[keep]


def edge_mask(D, z, y, x, r):
    """[L04 4.1] True for points whose principal curvature ratio is below r (not an edge)."""
    c = D[z, y, x]
    dxx = D[z, y, x + 1] + D[z, y, x - 1] - 2 * c
    dyy = D[z, y + 1, x] + D[z, y - 1, x] - 2 * c
    dxy = 0.25 * (D[z, y + 1, x + 1] - D[z, y + 1, x - 1] - D[z, y - 1, x + 1] + D[z, y - 1, x - 1])
    tr = dxx + dyy
    det = dxx * dyy - dxy * dxy
    return (det > 0) & (tr * tr * r < (r + 1) ** 2 * det)


def detect_sift(dog, sig, cfg):
    """Key-points from the DoG pyramid. Positions are in octave pixels (xo, yo); so = scale there."""
    out = {k: [] for k in ("octave", "layer", "xo", "yo", "so", "resp")}
    s = cfg.n_scales
    for o, D in enumerate(dog):
        pre = 0.5 * cfg.contrast_thr if cfg.subpixel else cfg.contrast_thr
        z, y, x = find_extrema(D, pre, cfg.border)
        if cfg.subpixel:
            z, y, x, off, resp = refine_extrema(D, z, y, x, cfg.contrast_thr, cfg.border)
        else:
            off = np.zeros((len(z), 3))
            resp = D[z, y, x]
        if cfg.edge_ratio > 0 and len(z):
            m = edge_mask(D, z, y, x, cfg.edge_ratio)
            z, y, x, off, resp = z[m], y[m], x[m], off[m], resp[m]
        out["octave"].append(np.full(len(z), o, np.int32))
        out["layer"].append(z.astype(np.int32))
        out["xo"].append((x + off[:, 0]).astype(np.float32))
        out["yo"].append((y + off[:, 1]).astype(np.float32))
        out["so"].append((cfg.sigma0 * 2.0 ** ((z + off[:, 2]) / s)).astype(np.float32))
        out["resp"].append(np.abs(resp).astype(np.float32))
    kp = {k: np.concatenate(v) for k, v in out.items()}
    if cfg.max_kp and len(kp["resp"]) > cfg.max_kp:
        keep = np.argsort(-kp["resp"])[:cfg.max_kp]
        kp = {k: v[keep] for k, v in kp.items()}
    return kp


def to_image_coords(kp, double_image):
    """Octave pixel (xo, yo) -> input-image pixel (x, y): octave pixel i is base pixel i * 2^o."""
    f = (2.0 ** kp["octave"]) * (0.5 if double_image else 1.0)
    kp = dict(kp)
    kp["x"] = (kp["xo"] * f).astype(np.float32)
    kp["y"] = (kp["yo"] * f).astype(np.float32)
    kp["sigma"] = (kp["so"] * f).astype(np.float32)
    return kp


def level_gradients(gauss, kp):
    """Central-difference gradients of the Gaussian images that key-points live on."""
    grads = {}
    for o, l in set(zip(kp["octave"].tolist(), kp["layer"].tolist())):
        grads[(o, l)] = central_gradients(gauss[o][l])
    return grads


# --------------------------------------------------------------------------------------------
# orientation (lecture step 2)
# --------------------------------------------------------------------------------------------
def _groups(kp):
    key = kp["octave"].astype(np.int64) * 1000 + kp["layer"].astype(np.int64)
    for k in np.unique(key):
        idx = np.nonzero(key == k)[0]
        yield (int(k // 1000), int(k % 1000)), idx


GRID = np.arange(16, dtype=np.float32) - 7.5          # 16 sample offsets, -7.5 ... 7.5
GU, GV = np.meshgrid(GRID, GRID)                        # GU: x offset, GV: y offset
GU, GV = GU.ravel(), GV.ravel()


def orientation_histograms(kp, grads, cfg):
    """36-bin magnitude histograms of gradient orientations around every key-point."""
    n = len(kp["xo"])
    hist = np.zeros((n, 36), np.float64)
    for (o, l), idx in _groups(kp):
        gx, gy = grads[(o, l)]
        h, w = gx.shape
        xo, yo, so = kp["xo"][idx], kp["yo"][idx], kp["so"][idx]
        if cfg.ori_gauss:
            sw = 1.5 * so                                     # [L04 5]
            rad = np.round(3.0 * sw).astype(np.int64)
            R = int(rad.max())
            d = np.arange(-R, R + 1)
            dx, dy = np.meshgrid(d, d)
            dx, dy = dx.ravel(), dy.ravel()
            cx = np.round(xo).astype(np.int64)[:, None]
            cy = np.round(yo).astype(np.int64)[:, None]
            px, py = cx + dx[None], cy + dy[None]
            rx, ry = px - xo[:, None], py - yo[:, None]
            wgt = np.exp(-(rx ** 2 + ry ** 2) / (2 * sw[:, None] ** 2))
            wgt *= (dx[None] ** 2 + dy[None] ** 2) <= rad[:, None] ** 2
        else:                                                 # lecture: 16 x 16 square window
            px = np.floor(xo[:, None] + GU[None] + 0.5).astype(np.int64)
            py = np.floor(yo[:, None] + GV[None] + 0.5).astype(np.int64)
            wgt = np.ones(px.shape)
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        pxc, pyc = np.clip(px, 0, w - 1), np.clip(py, 0, h - 1)
        sx, sy = gx[pyc, pxc], gy[pyc, pxc]
        mag = np.sqrt(sx * sx + sy * sy) * wgt * valid
        ang = np.mod(np.arctan2(sy, sx), TWO_PI)
        b = np.minimum((ang * 36 / TWO_PI).astype(np.int64), 35)
        rows = np.repeat(np.arange(len(idx)), b.shape[1])
        hh = np.bincount(rows * 36 + b.ravel(), weights=mag.ravel(), minlength=len(idx) * 36)
        hist[idx] = hh.reshape(len(idx), 36)
    return hist


def assign_orientations(kp, grads, cfg):
    """Dominant orientation(s). Returns a new key-point dict with an 'angle' field (radians)."""
    hist = orientation_histograms(kp, grads, cfg)
    if cfg.ori_smooth:                                    # [VLF] circular [1 4 6 4 1] / 16
        k = np.array([1, 4, 6, 4, 1], np.float64) / 16
        hist = sum(k[i] * np.roll(hist, i - 2, axis=1) for i in range(5))
    left, right = np.roll(hist, 1, axis=1), np.roll(hist, -1, axis=1)
    if cfg.multi_ori:                                     # [L04 5] peaks >= 80 % of the max
        peak = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(axis=1, keepdims=True))
        kp_i, bins = np.nonzero(peak)
    else:
        kp_i = np.arange(len(hist))
        bins = np.argmax(hist, axis=1)
    centre = bins + 0.5
    if cfg.ori_interp:                                    # [L04 5] parabola through 3 bins
        l, c, r = left[kp_i, bins], hist[kp_i, bins], right[kp_i, bins]
        den = l - 2 * c + r
        delta = np.where(np.abs(den) > 1e-12, 0.5 * (l - r) / np.where(den == 0, 1, den), 0.0)
        centre = centre + np.clip(delta, -0.5, 0.5)
    angle = np.mod(centre * TWO_PI / 36, TWO_PI).astype(np.float32)
    new = {k: v[kp_i] for k, v in kp.items()}
    new["angle"] = angle
    return new


# --------------------------------------------------------------------------------------------
# descriptor (lecture steps 3-5)
# --------------------------------------------------------------------------------------------
def describe(kp, grads, cfg):
    """128-D descriptors for key-points that already carry an 'angle'."""
    n = len(kp["xo"])
    desc = np.zeros((n, 4, 4, 8), np.float64)
    if cfg.desc_trilinear:
        cxf = (GU + 8) / 4 - 0.5                  # continuous cell coordinate, centres at 0..3
        cyf = (GV + 8) / 4 - 0.5
    else:
        cxb = np.floor((GU + 8) / 4).astype(np.int64)
        cyb = np.floor((GV + 8) / 4).astype(np.int64)
    gw = np.exp(-(GU ** 2 + GV ** 2) / (2 * 8.0 ** 2)) if cfg.desc_gauss else np.ones_like(GU)
    for (o, l), idx in _groups(kp):
        gx, gy = grads[(o, l)]
        h, w = gx.shape
        th = kp["angle"][idx].astype(np.float64)
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        sp = (kp["so"][idx] / cfg.sigma0)[:, None] if cfg.desc_scale else 1.0
        X = kp["xo"][idx][:, None] + sp * (c * GU[None] - s * GV[None])     # turned grid
        Y = kp["yo"][idx][:, None] + sp * (s * GU[None] + c * GV[None])
        if cfg.desc_bilinear:
            sx = bilinear_sample(gx, X, Y)
            sy = bilinear_sample(gy, X, Y)
            valid = (X >= 0) & (X <= w - 1) & (Y >= 0) & (Y <= h - 1)
        else:
            xi = np.floor(X + 0.5).astype(np.int64)
            yi = np.floor(Y + 0.5).astype(np.int64)
            valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            xi, yi = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
            sx, sy = gx[yi, xi], gy[yi, xi]
        mag = np.sqrt(sx * sx + sy * sy) * valid * gw[None]
        rel = np.mod(np.arctan2(sy, sx) - th[:, None], TWO_PI)
        m = len(idx)
        rows = np.repeat(np.arange(m), 256)
        flat = np.zeros(m * 128)
        if cfg.desc_trilinear:
            co = rel * 8 / TWO_PI
            x0, y0, o0 = np.floor(cxf).astype(np.int64), np.floor(cyf).astype(np.int64), np.floor(co).astype(np.int64)
            fx, fy, fo = cxf - x0, cyf - y0, co - o0
            for ddx in (0, 1):
                wx = fx if ddx else 1 - fx
                xb = x0 + ddx
                for ddy in (0, 1):
                    wy = fy if ddy else 1 - fy
                    yb = y0 + ddy
                    inside = (xb >= 0) & (xb < 4) & (yb >= 0) & (yb < 4)
                    for ddo in (0, 1):
                        wo = fo if ddo else 1 - fo
                        ob = np.mod(o0 + ddo, 8)
                        wt = mag * (wx * wy * inside)[None] * wo
                        cell = (np.clip(yb, 0, 3) * 4 + np.clip(xb, 0, 3))[None]
                        b = (cell * 8 + ob).ravel()
                        flat += np.bincount(rows * 128 + b, weights=wt.ravel(), minlength=m * 128)
        else:
            ob = np.minimum((rel * 8 / TWO_PI).astype(np.int64), 7)
            b = ((cyb * 4 + cxb)[None] * 8 + ob).ravel()
            flat = np.bincount(rows * 128 + b, weights=mag.ravel(), minlength=m * 128)
        desc[idx] = flat.reshape(m, 4, 4, 8)
    d = desc.reshape(n, 128)
    d = _unit(d)
    if cfg.desc_clip > 0:
        d = _unit(np.minimum(d, cfg.desc_clip))
    if cfg.rootsift:
        d = np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-12))
    return d.astype(np.float32)


def _unit(d):
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


# --------------------------------------------------------------------------------------------
# public entry points
# --------------------------------------------------------------------------------------------
def sift(gray, cfg=LECTURE, timing=None):
    """SIFT detector + descriptor. Returns (key-point dict with x, y in image pixels, descriptors)."""
    t0 = time.perf_counter()
    gauss, dog, sig = build_pyramid(gray, cfg)
    t1 = time.perf_counter()
    kp = detect_sift(dog, sig, cfg)
    t2 = time.perf_counter()
    grads = level_gradients(gauss, kp)
    kp = assign_orientations(kp, grads, cfg)
    desc = describe(kp, grads, cfg)
    kp = to_image_coords(kp, cfg.double_image)
    t3 = time.perf_counter()
    if timing is not None:
        timing.update(pyramid=t1 - t0, detect=t2 - t1, describe=t3 - t2)
    return kp, desc


def describe_fixed_scale(gray, kp, cfg=LECTURE):
    """Describe externally detected key-points (Harris) on the image blurred to sigma0."""
    img = gaussian_blur(np.asarray(gray, np.float32),
                        np.sqrt(max(cfg.sigma0 ** 2 - cfg.sigma_n ** 2, 0.01)))
    grads = {(0, 0): central_gradients(img)}
    kp = assign_orientations(kp, grads, cfg)
    desc = describe(kp, grads, cfg)
    kp = dict(kp)
    kp["x"], kp["y"] = kp["xo"].copy(), kp["yo"].copy()
    return kp, desc
