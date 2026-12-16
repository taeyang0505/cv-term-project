"""Step 1a - Harris corner detection at a fixed scale (Lecture 6, p.53-58).

1. partial derivatives Ix, Iy (Sobel, after a small Gaussian pre-blur sigma_d)
2. second-moment matrix M at every pixel, with Gaussian weights w (sigma_i)
3. response R = det(M) - alpha * trace(M)^2
4. threshold R
5. non-maximum suppression (keep local maxima only)
"""
import numpy as np

from .filters import gaussian_blur, sobel_gradients


def harris_response(gray, sigma_d=1.0, sigma_i=2.0, alpha=0.05):
    """Harris response map R for a float image in [0, 1]."""
    g = gaussian_blur(gray, sigma_d)
    ix, iy = sobel_gradients(g)
    sxx = gaussian_blur(ix * ix, sigma_i)            # sum_w w(x,y) Ix^2
    syy = gaussian_blur(iy * iy, sigma_i)
    sxy = gaussian_blur(ix * iy, sigma_i)
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    return det - alpha * tr * tr


def nonmax_suppression(resp, radius=2):
    """Boolean map of pixels that are the strict maximum of their (2r+1)^2 neighbourhood."""
    h, w = resp.shape
    p = np.pad(resp, radius, mode="constant", constant_values=-np.inf)
    is_max = np.ones_like(resp, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            nb = p[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            is_max &= resp > nb
    return is_max


def detect_harris(gray, max_kp=2000, rel_thresh=0.001, sigma_d=1.0, sigma_i=2.0, alpha=0.05,
                  nms_radius=2, border=10):
    """Detect Harris corners. Returns a key-point dict usable by the SIFT descriptor.

    The key-points carry a fixed scale: they are described on the image blurred to sigma0 = 1.6
    (octave 0, layer 0 of a SIFT pyramid without doubling), i.e. "Harris at a fixed scale".
    """
    resp = harris_response(gray, sigma_d, sigma_i, alpha)
    cand = (resp > rel_thresh * resp.max()) & nonmax_suppression(resp, nms_radius)
    h, w = gray.shape
    cand[:border] = False
    cand[-border:] = False
    cand[:, :border] = False
    cand[:, -border:] = False
    ys, xs = np.nonzero(cand)
    r = resp[ys, xs]
    order = np.argsort(-r)
    if max_kp is not None:
        order = order[:max_kp]
    ys, xs, r = ys[order], xs[order], r[order]
    n = len(xs)
    return {
        "x": xs.astype(np.float32), "y": ys.astype(np.float32),
        "xo": xs.astype(np.float32), "yo": ys.astype(np.float32),
        "octave": np.zeros(n, np.int32), "layer": np.zeros(n, np.int32),
        "so": np.full(n, 1.6, np.float32), "sigma": np.full(n, 1.6, np.float32),
        "resp": r.astype(np.float32),
    }
