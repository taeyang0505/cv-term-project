"""Step 3 - descriptor matching: nearest neighbour with Lowe's ratio test (Lecture 6, p.93-95).

phi_i = ||f_i - f'_i*|| / ||f_i - f'_i**||  (nearest / second nearest); keep phi_i < ratio.
"""
import numpy as np


def pairwise_sq_dists(a, b, block=4096):
    """Squared Euclidean distances between the rows of a (N, D) and b (M, D)."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    bb = np.sum(b * b, axis=1)[None, :]
    out = np.empty((len(a), len(b)), np.float32)
    for i in range(0, len(a), block):
        aa = a[i:i + block]
        d = np.sum(aa * aa, axis=1)[:, None] + bb - 2.0 * aa @ b.T
        out[i:i + block] = np.maximum(d, 0.0)
    return out


def match_descriptors(desc_a, desc_b, ratio=0.75, mutual=False):
    """Match every descriptor of A to its nearest neighbour in B.

    ratio : keep a match only if d1 / d2 < ratio; None = no ratio test (plain nearest neighbour)
    mutual: also require that the match is the nearest neighbour in the other direction
    Returns (K, 2) index pairs (i into A, j into B) and the (K,) ratios d1 / d2.
    """
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), np.int64), np.zeros(0)
    d2 = pairwise_sq_dists(desc_a, desc_b)
    two = np.argpartition(d2, 1, axis=1)[:, :2]
    rows = np.arange(len(d2))
    da, db = d2[rows, two[:, 0]], d2[rows, two[:, 1]]
    first = np.where(da <= db, two[:, 0], two[:, 1])
    d1 = np.sqrt(np.minimum(da, db))
    dd = np.sqrt(np.maximum(da, db))
    phi = d1 / np.maximum(dd, 1e-12)
    keep = np.ones(len(d2), bool) if ratio is None else phi < ratio
    if mutual:
        back = np.argmin(d2, axis=0)
        keep &= back[first] == rows
    m = np.stack([rows[keep], first[keep]], axis=1).astype(np.int64)
    return m, phi[keep]
