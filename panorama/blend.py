"""Step 7 - blending with an alpha map (Lecture 7, p.36): out = alpha * I1 + (1 - alpha) * I2.

Frames are pasted one after another in sweep order. Where the next frame (I2) overlaps the
mosaic built so far (I1), alpha falls linearly from 1 to 0 across a band centred at the middle
of the overlap, row by row:
    band = 0          hard seam: each pixel comes from one frame only
    band = 10/50/200  linear ramp of that many pixels around the middle of the overlap
    band = "overlap"  the ramp spans the whole overlap of the row (as in the lecture)
"""
import numpy as np


def alpha_map(overlap, band, new_on_right=True):
    """Weight of the existing mosaic over a region-local overlap mask. Returns (alpha, centre)."""
    h, w = overlap.shape
    has = overlap.any(axis=1)
    a = np.argmax(overlap, axis=1).astype(np.float64)                  # first overlap column
    b = (w - 1 - np.argmax(overlap[:, ::-1], axis=1)).astype(np.float64)  # last overlap column
    c = 0.5 * (a + b)
    d = np.arange(w)[None, :] - c[:, None]
    if not new_on_right:
        d = -d
    if band == "overlap":
        width = np.maximum(b - a, 1.0)[:, None]
        alpha = np.clip(0.5 - d / width, 0.0, 1.0)
    elif float(band) <= 0:
        alpha = (d < 0).astype(np.float64)
    else:
        alpha = np.clip(0.5 - d / float(band), 0.0, 1.0)
    alpha[~has] = 0.0
    return alpha.astype(np.float32), np.where(has, c, np.nan)


def composite(warped, canvas_w, canvas_h, band="overlap", order=None, keep_steps=False):
    """Paste warped frames [(patch, mask, x0, y0), ...] in `order`, blending every overlap."""
    C = 1 if warped[0][0].ndim == 2 else warped[0][0].shape[2]
    mosaic = np.zeros((canvas_h, canvas_w, C), np.float32)
    mmask = np.zeros((canvas_h, canvas_w), bool)
    steps = []
    order = list(range(len(warped))) if order is None else order
    cols = np.arange(canvas_w)
    for j in order:
        patch, mask, x0, y0 = warped[j]
        if patch is None or mask.size == 0:
            continue
        if patch.ndim == 2:
            patch = patch[..., None]
        ph, pw = mask.shape
        R = (slice(y0, y0 + ph), slice(x0, x0 + pw))
        M = mmask[R]
        O = M & mask
        cur = mosaic[R]
        out = cur.copy()
        only = mask & ~M
        out[only] = patch[only]
        if O.any():
            # side of the new frame: compare where its pixels sit with where the mosaic sits
            new_cx = x0 + np.nonzero(mask.any(axis=0))[0].mean()
            old_cx = cols[mmask.any(axis=0)].mean()
            alpha, centre = alpha_map(O, band, new_on_right=new_cx >= old_cx)
            a3 = alpha[..., None]
            blended = a3 * cur + (1 - a3) * patch
            out[O] = blended[O]
            if keep_steps:
                steps.append({"frame": j, "x0": x0, "y0": y0, "I1": cur.copy(), "I2": patch.copy(),
                              "alpha": alpha, "overlap": O, "centre": centre,
                              "new_on_right": bool(new_cx >= old_cx)})
        mosaic[R] = out
        mmask[R] |= mask
    if C == 1:
        mosaic = mosaic[..., 0]
    return mosaic, mmask, steps
