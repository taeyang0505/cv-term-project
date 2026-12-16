"""Step 6 - warping frames onto the panorama canvas (Lecture 7, p.30-35).

inverse warping: for every canvas pixel, H^-1 gives the source location; sample it with
                 nearest-neighbour or bilinear interpolation (no holes by construction).
forward warping: push every source pixel through H; "nearest" writes the closest canvas pixel,
                 "bilinear" splats it onto the four neighbours with bilinear weights. Canvas
                 pixels that receive nothing are holes.
All warps work on the bounding box of the frame on the canvas and return (patch, mask, x0, y0).
"""
import numpy as np

from .filters import bilinear_sample
from .homography import apply_homography


def frame_corners(w, h):
    """Outer corners of a w x h frame (pixel centres at integers -> edges at -0.5, w - 0.5)."""
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def corners_w(H, w, h):
    """Homogeneous w of the mapped corners: all > 0 means the frame stays in front of the plane."""
    c = np.c_[frame_corners(w, h), np.ones(4)] @ np.asarray(H).T
    return c[:, 2]


def quad_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def canvas_layout(Hs, sizes, max_side=30000):
    """Bounding box of all warped frames. Returns dict with offset matrix T, size, per-frame info.

    If a frame corner maps behind the projection plane (w <= 0), the plane panorama is unbounded:
    `bounded` is False and that frame is reported but left out of the box.
    """
    quads, ok = [], []
    for H, (w, h) in zip(Hs, sizes):
        ws = corners_w(H, w, h)
        good = bool(np.all(ws > 1e-9))
        ok.append(good)
        quads.append(apply_homography(H, frame_corners(w, h)) if good else None)
    pts = np.concatenate([q for q in quads if q is not None])
    x0, y0 = np.floor(pts.min(axis=0))
    x1, y1 = np.ceil(pts.max(axis=0))
    W, Hh = int(x1 - x0 + 1), int(y1 - y0 + 1)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    areas = [quad_area(q) if q is not None else np.inf for q in quads]
    return {"T": T, "width": W, "height": Hh, "bounded": all(ok), "frame_ok": ok,
            "quads": [None if q is None else q - [x0, y0] for q in quads],
            "areas": areas, "too_large": max(W, Hh) > max_side}


def _bbox(H, w, h, canvas_w, canvas_h):
    q = apply_homography(H, frame_corners(w, h))
    bx0 = int(max(0, np.floor(np.nanmin(q[:, 0]))))
    by0 = int(max(0, np.floor(np.nanmin(q[:, 1]))))
    bx1 = int(min(canvas_w - 1, np.ceil(np.nanmax(q[:, 0]))))
    by1 = int(min(canvas_h - 1, np.ceil(np.nanmax(q[:, 1]))))
    return bx0, by0, bx1, by1


def footprint(H, w, h, canvas_w, canvas_h):
    """Canvas pixels whose pre-image lies inside the source frame (sample centres 0..w-1)."""
    bx0, by0, bx1, by1 = _bbox(H, w, h, canvas_w, canvas_h)
    if bx1 < bx0 or by1 < by0:
        return np.zeros((0, 0), bool), bx0, by0, None, None
    us, vs = np.meshgrid(np.arange(bx0, bx1 + 1, dtype=np.float64),
                         np.arange(by0, by1 + 1, dtype=np.float64))
    Hinv = np.linalg.inv(H)
    den = Hinv[2, 0] * us + Hinv[2, 1] * vs + Hinv[2, 2]
    sx = (Hinv[0, 0] * us + Hinv[0, 1] * vs + Hinv[0, 2]) / den
    sy = (Hinv[1, 0] * us + Hinv[1, 1] * vs + Hinv[1, 2]) / den
    inside = (den > 0) & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    return inside, bx0, by0, sx, sy


def inverse_warp(img, H, canvas_w, canvas_h, interp="bilinear"):
    """Inverse warping of `img` (h, w[, 3]) by H (frame -> canvas)."""
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    inside, bx0, by0, sx, sy = footprint(H, w, h, canvas_w, canvas_h)
    if sx is None:
        return None, inside, bx0, by0
    if interp == "nearest":
        xi = np.clip(np.floor(sx + 0.5), 0, w - 1).astype(np.int64)
        yi = np.clip(np.floor(sy + 0.5), 0, h - 1).astype(np.int64)
        patch = img[yi, xi]
    else:
        patch = bilinear_sample(img, sx.astype(np.float32), sy.astype(np.float32))
    if patch.ndim == 3:
        patch = patch * inside[..., None]
    else:
        patch = patch * inside
    return patch.astype(np.float32), inside, bx0, by0


def forward_warp(img, H, canvas_w, canvas_h, interp="nearest"):
    """Forward warping by H; returns (patch, mask_filled, footprint, x0, y0)."""
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    inside, bx0, by0, _, _ = footprint(H, w, h, canvas_w, canvas_h)
    ph, pw = inside.shape
    C = 1 if img.ndim == 2 else img.shape[2]
    vals = img.reshape(-1, C)
    ys, xs = np.mgrid[0:h, 0:w]
    dst = apply_homography(H, np.c_[xs.ravel(), ys.ravel()])
    u = dst[:, 0] - bx0
    v = dst[:, 1] - by0
    acc = np.zeros((ph * pw, C), np.float64)
    wsum = np.zeros(ph * pw, np.float64)

    def splat(ui, vi, wt):
        ok = (ui >= 0) & (ui < pw) & (vi >= 0) & (vi < ph) & (wt > 0)
        flat = vi[ok] * pw + ui[ok]
        wsum[:] += np.bincount(flat, weights=wt[ok], minlength=ph * pw)
        for c in range(C):
            acc[:, c] += np.bincount(flat, weights=wt[ok] * vals[ok, c], minlength=ph * pw)

    good = np.isfinite(u) & np.isfinite(v)
    u, v, vals = u[good], v[good], vals[good]
    if interp == "nearest":
        splat(np.floor(u + 0.5).astype(np.int64), np.floor(v + 0.5).astype(np.int64), np.ones(len(u)))
    else:                                            # bilinear splatting onto 4 neighbours
        u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fu, fv = u - u0, v - v0
        for du, dv, wt in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)),
                           (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
            splat(u0 + du, v0 + dv, wt)
    filled = wsum > 1e-8
    out = np.zeros((ph * pw, C), np.float32)
    out[filled] = (acc[filled] / wsum[filled, None]).astype(np.float32)
    out = out.reshape(ph, pw, C)
    if C == 1:
        out = out[..., 0]
    filled = filled.reshape(ph, pw) & inside
    return out, filled, inside, bx0, by0


def warp_frame(img, H, canvas_w, canvas_h, method="inverse", interp="bilinear"):
    """Uniform interface: returns (patch, valid_mask, x0, y0)."""
    if method == "forward":
        patch, filled, _, bx0, by0 = forward_warp(img, H, canvas_w, canvas_h, interp)
        return patch, filled, bx0, by0
    patch, inside, bx0, by0 = inverse_warp(img, H, canvas_w, canvas_h, interp)
    return patch, inside, bx0, by0
