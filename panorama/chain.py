"""Step 5 - chaining: bring every frame into the coordinate system of one reference frame.

pair_H[i] maps points of frame i into frame i+1 (H_{i+1 <- i}), the same direction as the
check points ((x, y) in frame i, (x', y') in frame i+1). For a reference frame r:
    H_{r <- j} = H_{r <- r-1} ... H_{j+1 <- j}  = pair_H[r-1] ... pair_H[j]           (j < r)
    H_{r <- j} = inv(H_{j <- r})               = inv(pair_H[j-1] ... pair_H[r])      (j > r)
"""
import numpy as np


def _norm(H):
    return H / H[2, 2]


def compose(pair_H, i, j):
    """H_{j <- i} for i <= j: the product pair_H[j-1] ... pair_H[i] (identity when i == j)."""
    H = np.eye(3)
    for k in range(i, j):
        H = pair_H[k] @ H
    return _norm(H)


def chain_homographies(pair_H, ref):
    """List of 3x3 matrices H_{ref <- j} for every frame j = 0 .. len(pair_H)."""
    n = len(pair_H) + 1
    out = [None] * n
    out[ref] = np.eye(3)
    for j in range(ref - 1, -1, -1):              # frames before the reference
        out[j] = _norm(out[j + 1] @ pair_H[j])
    for j in range(ref + 1, n):                   # frames after the reference
        out[j] = _norm(out[j - 1] @ np.linalg.inv(pair_H[j - 1]))
    return out


def middle_reference(n_frames):
    return (n_frames - 1) // 2
