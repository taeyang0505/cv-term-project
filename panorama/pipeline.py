"""The whole pipeline, one function per step.

    detect_describe  (steps 1-2)  Harris or SIFT key-points + SIFT descriptors
    match_pair       (step 3)     nearest neighbour + ratio test
    estimate_pair    (step 4)     DLT inside RANSAC (+ refit on all inliers)
    chain            (step 5)     H_{ref <- j} for every frame
    warp_all         (step 6)     inverse (or forward) warping onto one canvas
    blend_all        (step 7)     alpha-map blending of the overlaps
    stitch                        runs 1-7 on a list of frames
"""
from dataclasses import dataclass, field, replace, asdict
import time

import numpy as np

from .sift import SiftConfig, sift, describe_fixed_scale
from .harris import detect_harris
from .matching import match_descriptors
from .homography import ransac_homography
from .chain import chain_homographies, middle_reference
from .warp import canvas_layout, warp_frame
from .blend import composite
from .io_utils import to_gray

# The SIFT used by the panorama after E1b (see experiments/e1b.py for how it was chosen).
FINAL_SIFT = SiftConfig(subpixel=True, edge_ratio=10.0, ori_gauss=True, ori_smooth=True,
                        ori_interp=True, multi_ori=True, desc_scale=True, desc_bilinear=True,
                        desc_gauss=True, desc_trilinear=True, desc_clip=0.2)


@dataclass(frozen=True)
class PipelineConfig:
    detector: str = "sift"              # "sift" | "harris"
    sift: SiftConfig = FINAL_SIFT
    max_kp: int = 5000                  # cap per frame (strongest responses) to bound matching cost
    ratio: object = 0.75                # None = no ratio test
    mutual: bool = False
    ransac_iters: int = 2000
    tau: float = 3.0
    normalize: bool = True
    refit: bool = True
    check_degenerate: bool = True
    solver: str = "eig"
    adaptive: bool = False
    seed: int = 0
    reference: object = "middle"        # "middle" | "first" | frame index
    warp: str = "inverse"               # "inverse" | "forward"
    interp: str = "bilinear"            # "bilinear" | "nearest"
    band: object = 50                   # 0 | 10 | 50 | 200 | "overlap"; 50 chosen in E6

    def changed(self, **kw):
        return replace(self, **kw)


def detect_describe(gray, cfg):
    """Steps 1-2: key-points (x, y in pixels) and 128-D descriptors."""
    if cfg.detector == "harris":
        kp = detect_harris(gray, max_kp=cfg.max_kp or None)
        return describe_fixed_scale(gray, kp, cfg.sift)
    scfg = cfg.sift if not cfg.max_kp else replace(cfg.sift, max_kp=cfg.max_kp)
    return sift(gray, scfg)


def match_pair(fa, fb, cfg):
    """Step 3: (K, 2) matches between the feature sets fa = (kp, desc) and fb."""
    m, _ = match_descriptors(fa[1], fb[1], ratio=cfg.ratio, mutual=cfg.mutual)
    return m


def matched_points(fa, fb, m):
    pa = np.c_[fa[0]["x"], fa[0]["y"]][m[:, 0]].astype(np.float64)
    pb = np.c_[fb[0]["x"], fb[0]["y"]][m[:, 1]].astype(np.float64)
    return pa, pb


def estimate_pair(fa, fb, m, cfg, seed=None):
    """Step 4: RANSAC homography H_{b <- a} (maps frame a into frame b)."""
    pa, pb = matched_points(fa, fb, m)
    return ransac_homography(pa, pb, n_iter=cfg.ransac_iters, tau=cfg.tau,
                             seed=cfg.seed if seed is None else seed, normalize=cfg.normalize,
                             refit=cfg.refit, check_degenerate=cfg.check_degenerate,
                             adaptive=cfg.adaptive, solver=cfg.solver)


def resolve_reference(ref, n):
    if ref == "middle":
        return middle_reference(n)
    if ref == "first":
        return 0
    if ref == "last":
        return n - 1
    return int(ref)


def chain(pair_H, cfg):
    """Step 5: H_{ref <- j} for all frames."""
    ref = resolve_reference(cfg.reference, len(pair_H) + 1)
    return chain_homographies(pair_H, ref), ref


def warp_all(frames, Hs, cfg, max_side=12000):
    """Step 6: canvas layout and every frame warped onto it."""
    sizes = [(f.shape[1], f.shape[0]) for f in frames]
    lay = canvas_layout(Hs, sizes)
    T = lay["T"]
    scale = 1.0
    if max(lay["width"], lay["height"]) > max_side:            # render a reduced canvas
        scale = max_side / max(lay["width"], lay["height"])
        T = np.diag([scale, scale, 1.0]) @ T
    W = int(np.ceil(lay["width"] * scale))
    Hh = int(np.ceil(lay["height"] * scale))
    warped = []
    for f, H, ok in zip(frames, Hs, lay["frame_ok"]):
        if not ok:
            warped.append((None, np.zeros((0, 0), bool), 0, 0))
            continue
        warped.append(warp_frame(f, T @ H, W, Hh, cfg.warp, cfg.interp))
    lay.update(render_scale=scale, render_width=W, render_height=Hh)
    return lay, warped


def blend_all(warped, lay, cfg, keep_steps=False):
    """Step 7: alpha blending in sweep order."""
    return composite(warped, lay["render_width"], lay["render_height"], band=cfg.band,
                     keep_steps=keep_steps)


def stitch(frames, cfg, feats=None, log=print):
    """Run steps 1-7 on RGB frames (list of float arrays). Returns a dict of results."""
    t0 = time.perf_counter()
    if feats is None:
        feats = [detect_describe(to_gray(f), cfg) for f in frames]
    t1 = time.perf_counter()
    pair_H, pair_info = [], []
    for i in range(len(frames) - 1):
        m = match_pair(feats[i], feats[i + 1], cfg)
        r = estimate_pair(feats[i], feats[i + 1], m, cfg)
        if r["H"] is None:
            raise RuntimeError(f"pair {i}-{i + 1}: no homography ({len(m)} matches)")
        pair_H.append(r["H"])
        pair_info.append({"pair": f"{i}-{i + 1}", "kp_a": len(feats[i][1]), "kp_b": len(feats[i + 1][1]),
                          "matches": int(len(m)), "inliers": r["n_inliers"],
                          "inlier_ratio": r["n_inliers"] / max(1, len(m))})
        log(f"  pair {i}-{i + 1}: {len(m)} matches, {r['n_inliers']} inliers")
    t2 = time.perf_counter()
    Hs, ref = chain(pair_H, cfg)
    lay, warped = warp_all(frames, Hs, cfg)
    t3 = time.perf_counter()
    pano, mask, steps = blend_all(warped, lay, cfg)
    t4 = time.perf_counter()
    return {"panorama": pano, "mask": mask, "pair_H": pair_H, "Hs": Hs, "ref": ref,
            "layout": lay, "pairs": pair_info, "features": feats,
            "time": {"features": t1 - t0, "pairs": t2 - t1, "warp": t3 - t2, "blend": t4 - t3}}
