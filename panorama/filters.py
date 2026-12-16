"""Low-level image filters written with NumPy only.

Everything that the pipeline needs below the level of a "step" lives here: Gaussian kernels,
separable convolution, image gradients, and the factor-2 resampling used by the SIFT pyramid.
OpenCV is used elsewhere only for reading/writing images and colour conversion.

Coordinate convention used in the whole project: pixel centres sit at integer coordinates,
x grows to the right (columns) and y grows downward (rows), as in test_pairs.py.
"""
import numpy as np


def gaussian_kernel1d(sigma, truncate=3.0):
    """Normalised 1-D Gaussian kernel with radius ceil(truncate * sigma)."""
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def convolve1d(img, kernel, axis):
    """Correlate `img` with a 1-D `kernel` along `axis` (mirror padding, output same size)."""
    img = np.asarray(img, dtype=np.float32)
    r = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")          # mirror without repeating the edge pixel
    n = img.shape[axis]
    out = np.zeros_like(img)
    tmp = np.empty_like(img)
    for i, w in enumerate(kernel):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        np.multiply(p[tuple(sl)], np.float32(w), out=tmp)
        out += tmp
    return out


def separable_filter(img, ky, kx):
    """Apply kernel `ky` along rows (axis 0) and `kx` along columns (axis 1)."""
    return convolve1d(convolve1d(img, ky, 0), kx, 1)


def gaussian_blur(img, sigma):
    """Gaussian blur with standard deviation `sigma` (in pixels); sigma <= 0 returns a copy."""
    if sigma <= 1e-6:
        return np.asarray(img, dtype=np.float32).copy()
    k = gaussian_kernel1d(sigma)
    return separable_filter(img, k, k)


def central_gradients(img):
    """Image gradients by central differences: gx = (I[x+1]-I[x-1])/2, gy likewise."""
    img = np.asarray(img, dtype=np.float32)
    p = np.pad(img, 1, mode="edge")
    gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return gx, gy


def sobel_gradients(img):
    """Sobel derivatives (smoothing [1,2,1]/4 across, difference [-1,0,1]/2 along)."""
    smooth = np.array([1, 2, 1], np.float32) / 4.0
    diff = np.array([-1, 0, 1], np.float32) / 2.0
    gx = separable_filter(img, smooth, diff)
    gy = separable_filter(img, diff, smooth)
    return gx, gy


def magnitude_orientation(gx, gy):
    """Gradient magnitude and orientation in [0, 2*pi) (angle measured from +x toward +y)."""
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), 2 * np.pi)
    return mag.astype(np.float32), ang.astype(np.float32)


def downsample2(img):
    """Keep every second pixel: pixel (i, j) of the result is pixel (2i, 2j) of the input.

    The caller is responsible for blurring first (the SIFT pyramid takes the level whose blur
    is already 2*sigma0, so no extra anti-alias filter is needed there).
    """
    return np.ascontiguousarray(img[::2, ::2])


def upsample2(img):
    """Double the size with bilinear interpolation: new pixel j sits at old coordinate j / 2."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape
    ys = np.arange(2 * h, dtype=np.float32) / 2.0
    xs = np.arange(2 * w, dtype=np.float32) / 2.0
    return bilinear_sample(img, np.repeat(xs[None, :], 2 * h, 0), np.repeat(ys[:, None], 2 * w, 1))


def bilinear_sample(img, x, y, fill=0.0):
    """Sample `img` (H, W) or (H, W, C) at real coordinates (x, y) with bilinear interpolation.

    Points outside [0, W-1] x [0, H-1] get `fill`. Returns an array shaped like x (+ channels).
    """
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.int64), w - 2 if w > 1 else 0)
    y0 = np.minimum(np.floor(yc).astype(np.int64), h - 2 if h > 1 else 0)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax = xc - x0
    ay = yc - y0
    if img.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]
    v = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x1] * ax * (1 - ay)
         + img[y1, x0] * (1 - ax) * ay + img[y1, x1] * ax * ay)
    if img.ndim == 3:
        v = np.where(inside[..., None], v, fill)
    else:
        v = np.where(inside, v, fill)
    return v.astype(np.float32)
