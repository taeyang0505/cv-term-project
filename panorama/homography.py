"""Step 4 - homography by the direct linear transform (A h = 0) inside RANSAC (Lecture 7, p.38-64).

A has two rows per match (x, y) -> (x', y'):
    [x  y  1  0  0  0  -x'x  -x'y  -x']
    [0  0  0  x  y  1  -y'x  -y'y  -y']
and h is the eigenvector of A^T A with the smallest eigenvalue (equivalently the last right
singular vector of A). Coordinate normalisation follows R. Hartley, "In defense of the
eight-point algorithm", TPAMI 1997, and Hartley & Zisserman, Multiple View Geometry, 2nd ed.,
Alg. 4.2: translate the centroid to the origin and scale the mean distance to sqrt(2).
"""
import numpy as np


def to_h(p):
    return np.c_[p, np.ones(len(p))]


def apply_homography(H, p):
    """Map (N, 2) points with H. Points that land at infinity (w ~ 0) become NaN."""
    q = to_h(np.asarray(p, np.float64)) @ np.asarray(H, np.float64).T
    w = q[:, 2:3]
    bad = np.abs(w) < 1e-12
    q = q[:, :2] / np.where(bad, 1.0, w)
    q[bad[:, 0]] = np.nan
    return q


def normalization_matrix(p):
    """Similarity T with T p centred at the origin and mean distance sqrt(2)."""
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def build_A(p, q):
    """The 2n x 9 matrix of Lecture 7, p.41."""
    x, y = p[:, 0], p[:, 1]
    xp, yp = q[:, 0], q[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([x, y, o, z, z, z, -xp * x, -xp * y, -xp], 1)
    r2 = np.stack([z, z, z, x, y, o, -yp * x, -yp * y, -yp], 1)
    A = np.empty((2 * len(p), 9))
    A[0::2], A[1::2] = r1, r2
    return A


def fit_homography(p, q, normalize=True, solver="eig"):
    """DLT homography mapping p -> q (both (n, 2), n >= 4). Returns H with H[2,2] = 1.

    solver = "eig": eigenvector of A^T A with the smallest eigenvalue (as in the lecture)
             "svd": last right singular vector of A (same vector, without squaring A)
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if len(p) < 4:
        return None
    if normalize:
        T1, T2 = normalization_matrix(p), normalization_matrix(q)
        pn, qn = apply_homography(T1, p), apply_homography(T2, q)
    else:
        pn, qn = p, q
    A = build_A(pn, qn)
    if solver == "svd":
        _, _, vt = np.linalg.svd(A)
        h = vt[-1]
    else:
        w, v = np.linalg.eigh(A.T @ A)          # eigenvalues in ascending order
        h = v[:, 0]
    H = h.reshape(3, 3)
    if normalize:
        H = np.linalg.inv(T2) @ H @ T1
    if abs(H[2, 2]) < 1e-15:
        return None
    return H / H[2, 2]


def transfer_error(H, p, q):
    """One-way reprojection distance ||H p - q|| in pixels of the second image."""
    hp = apply_homography(H, p)
    e = np.linalg.norm(hp - np.asarray(q, np.float64), axis=1)
    return np.where(np.isnan(e), np.inf, e)


def is_degenerate(pts, min_area=1.0):
    """True if any three of the four points are (nearly) collinear."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b, c = pts[i], pts[j], pts[k]
        area = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area < min_area:
            return True
    return False


def iterations_needed(inlier_ratio, sample_size=4, confidence=0.99):
    """N = log(1 - p) / log(1 - w^s): draws needed to see one all-inlier sample with prob. p."""
    w = float(inlier_ratio)
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1.0
    ws = w ** sample_size
    if ws < 1e-15:
        return np.inf
    return float(np.log(1 - confidence) / np.log(1 - ws))


def ransac_homography(p, q, n_iter=1000, tau=3.0, seed=0, normalize=True, refit=True,
                      check_degenerate=True, adaptive=False, confidence=0.99, solver="eig",
                      refit_rounds=2):
    """RANSAC: sample 4 matches, fit H (DLT), count matches with ||H p - q|| < tau, keep the best.

    refit=True refits H on all inliers of the best sample (then re-collects the inliers and
    refits again, `refit_rounds` times). Returns a dict with H (final), H4 (best 4-point model),
    inlier masks, and bookkeeping used by the experiments.
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    n = len(p)
    out = {"H": None, "H4": None, "inliers": np.zeros(n, bool), "inliers4": np.zeros(n, bool),
           "n_inliers": 0, "iters_run": 0, "best_iter": 0, "skipped_degenerate": 0,
           "n_matches": n, "history": []}
    if n < 4:
        return out
    rng = np.random.default_rng(seed)
    best_cnt, best_err = -1, np.inf
    limit = n_iter
    it = 0
    while it < limit:
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if check_degenerate and (is_degenerate(p[idx]) or is_degenerate(q[idx])):
            out["skipped_degenerate"] += 1
            continue
        H = fit_homography(p[idx], q[idx], normalize, solver)
        if H is None or not np.all(np.isfinite(H)):
            continue
        err = transfer_error(H, p, q)
        inl = err < tau
        cnt = int(inl.sum())
        score = float(np.sum(np.minimum(err, tau)))       # tie-break: smaller truncated error
        if cnt > best_cnt or (cnt == best_cnt and score < best_err):
            if cnt > best_cnt:
                out["history"].append((it, cnt))       # iteration at which the best count improved
            best_cnt, best_err = cnt, score
            out.update(H4=H, inliers4=inl, best_iter=it, sample=idx)
            if adaptive:
                limit = min(n_iter, max(it, int(np.ceil(iterations_needed(cnt / n, 4, confidence)))))
    out["iters_run"] = it
    if out["H4"] is None:
        return out
    H, inl = out["H4"], out["inliers4"]
    if refit and inl.sum() >= 4:
        for _ in range(max(1, refit_rounds)):
            H_new = fit_homography(p[inl], q[inl], normalize, solver)
            if H_new is None:
                break
            H = H_new
            inl_new = transfer_error(H, p, q) < tau
            if inl_new.sum() < 4 or np.array_equal(inl_new, inl):
                inl = inl_new if inl_new.sum() >= 4 else inl
                break
            inl = inl_new
    out["H"] = H
    out["inliers"] = transfer_error(H, p, q) < tau
    out["n_inliers"] = int(out["inliers"].sum())
    return out


def first_iteration_reaching(history, count):
    """First RANSAC iteration whose best inlier count was >= count (from out["history"])."""
    for it, c in history:
        if c >= count:
            return it
    return None


def reprojection_error(H, checkpoints):
    """Mean distance between H (x, y) and the hand-marked (x', y') for rows [x, y, x', y']."""
    c = np.asarray(checkpoints, np.float64).reshape(-1, 4)
    e = transfer_error(H, c[:, :2], c[:, 2:])
    return float(np.mean(e)), e
