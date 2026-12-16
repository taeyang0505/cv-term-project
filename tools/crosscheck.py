#!/usr/bin/env python3
"""Cross-check our own implementations against OpenCV (allowed only for cross-checking, Sec. 2.2).

    python tools/crosscheck.py                    # on data/set1_frames -> results/crosscheck/
    python tools/crosscheck.py --data data/synthetic --results results_synthetic

Nothing here is used by the pipeline or by the experiments. Each line compares one of our steps
with the OpenCV function that would replace it, on the same input:

  blur      panorama.filters.gaussian_blur      vs cv2.GaussianBlur (BORDER_REFLECT_101)
  match     panorama.matching.match_descriptors vs cv2.BFMatcher knnMatch(k=2) + the same ratio test
  dlt       fit_homography on RANSAC inliers     vs cv2.findHomography(method=0) on the same points
  ransac    ransac_homography                    vs cv2.findHomography(cv2.RANSAC, same tau)
  warp      panorama.warp.inverse_warp           vs cv2.warpPerspective(INTER_LINEAR)
  sift      our final SIFT                       vs cv2.SIFT on the test_pairs.py copies
            (a reference point for E1b only; OpenCV's numbers are never used as results)
"""
import argparse
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from panorama.filters import gaussian_blur, gaussian_kernel1d          # noqa: E402
from panorama.homography import fit_homography, ransac_homography, apply_homography, transfer_error  # noqa: E402
from panorama.matching import match_descriptors                         # noqa: E402
from panorama.pipeline import PipelineConfig, matched_points, chain     # noqa: E402
from panorama.warp import canvas_layout, inverse_warp, frame_corners    # noqa: E402
from experiments.common import Ctx, save_json, save_table, clean        # noqa: E402


def corner_gap(Ha, Hb, w, h):
    """Largest distance between where two homographies send the four frame corners (px)."""
    c = frame_corners(w, h)
    return float(np.max(np.linalg.norm(apply_homography(Ha, c) - apply_homography(Hb, c), axis=1)))


def check_blur(gray, rows):
    for s in (1.0, 1.6, 3.2):
        r = len(gaussian_kernel1d(s)) // 2
        ours = gaussian_blur(gray, s)
        ref = cv2.GaussianBlur(gray, (2 * r + 1, 2 * r + 1), s, borderType=cv2.BORDER_REFLECT_101)
        rows.append({"check": f"blur sigma={s}", "ours": "gaussian_blur", "opencv": "cv2.GaussianBlur",
                     "measure": "max |difference| (image in [0,1])", "value": f"{float(np.abs(ours - ref).max()):.1e}"})


def check_match(fa, fb, ratio, rows):
    ours, _ = match_descriptors(fa[1], fb[1], ratio=ratio)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(fa[1].astype(np.float32), fb[1].astype(np.float32), k=2)
    ref = {(m.queryIdx, m.trainIdx) for m, n in (k for k in knn if len(k) == 2) if m.distance < ratio * n.distance}
    a = {tuple(x) for x in ours.tolist()}
    rows.append({"check": f"match ratio={ratio}", "ours": f"{len(a)} matches", "opencv": f"{len(ref)} matches",
                 "measure": "matches in only one of the two sets", "value": len(a ^ ref)})
    return ours


def check_dlt_ransac(fa, fb, m, cfg, size, rows):
    pa, pb = matched_points(fa, fb, m)
    w, h = size
    ours = ransac_homography(pa, pb, n_iter=cfg.ransac_iters, tau=cfg.tau, seed=0, refit=True)
    inl = ours["inliers"]
    # DLT on the same inlier set
    H_dlt = fit_homography(pa[inl], pb[inl], normalize=True)
    H_cv0, _ = cv2.findHomography(pa[inl], pb[inl], 0)
    rows.append({"check": "DLT on our RANSAC inliers", "ours": "fit_homography (normalised)",
                 "opencv": "findHomography(method=0)", "measure": "max corner gap (px)",
                 "value": corner_gap(H_dlt, H_cv0, w, h)})
    rows.append({"check": "DLT residual on inliers", "ours": f"{transfer_error(H_dlt, pa[inl], pb[inl]).mean():.3f} px",
                 "opencv": f"{transfer_error(H_cv0, pa[inl], pb[inl]).mean():.3f} px",
                 "measure": "mean transfer error, ours - OpenCV (px)",
                 "value": float(transfer_error(H_dlt, pa[inl], pb[inl]).mean() - transfer_error(H_cv0, pa[inl], pb[inl]).mean())})
    H_cvr, mask = cv2.findHomography(pa, pb, cv2.RANSAC, cfg.tau, maxIters=cfg.ransac_iters, confidence=0.999)
    rows.append({"check": f"RANSAC tau={cfg.tau}", "ours": f"{int(inl.sum())} inliers of {len(pa)}",
                 "opencv": f"{int(mask.sum())} inliers of {len(pa)}", "measure": "max corner gap (px)",
                 "value": corner_gap(ours["H"], H_cvr, w, h)})
    return ours["H"]


def check_warp(rgb, pair_H, cfg, rows):
    Hs, ref = chain(pair_H, cfg)
    sizes = [(im.shape[1], im.shape[0]) for im in rgb]
    lay = canvas_layout(Hs, sizes)
    if not lay["bounded"] or lay["too_large"]:
        rows.append({"check": "inverse warp", "ours": "-", "opencv": "-", "measure": "skipped (canvas unbounded)", "value": None})
        return
    W, Hc = lay["width"], lay["height"]
    j = 0 if ref != 0 else len(rgb) - 1         # an end frame: the most strongly warped one
    H = lay["T"] @ Hs[j]
    patch, inside, bx0, by0 = inverse_warp(rgb[j], H, W, Hc, "bilinear")
    ref = cv2.warpPerspective(rgb[j].astype(np.float32), H, (W, Hc), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ph, pw = inside.shape
    refp = ref[by0:by0 + ph, bx0:bx0 + pw]
    core = inside.copy()                          # leave out a 2-pixel band at the frame border,
    for _ in range(2):                            # where the two treat the edge differently
        core[1:, :] &= core[:-1, :]
        core[:-1, :] &= core[1:, :]
        core[:, 1:] &= core[:, :-1]
        core[:, :-1] &= core[:, 1:]
    d = np.abs(patch - refp)[core]
    rows.append({"check": f"inverse warp of frame {j} (bilinear)", "ours": "inverse_warp", "opencv": "cv2.warpPerspective",
                 "measure": "max / mean |difference| (image in [0,1])", "value": f"{d.max():.4f} / {d.mean():.5f}"})


def check_sift(gray, rows, cfg):
    from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES
    from panorama.sift import sift
    g8 = np.clip(gray * 255 + 0.5, 0, 255).astype(np.uint8)
    ref = cv2.SIFT_create()
    ka, da = sift(gray, cfg.sift)
    xa = np.c_[ka["x"], ka["y"]]
    kca, dca = ref.detectAndCompute(g8, None)
    xca = np.array([k.pt for k in kca])
    tests = [(f"scale {f}x",) + downscaled_copy(g8, f) for f in FACTORS] + \
            [(f"rot {a}",) + rotated_copy(g8, a) for a in ANGLES]
    for name, im, T in tests:
        kb, db = sift(im.astype(np.float32) / 255.0, cfg.sift)
        m, _ = match_descriptors(da, db, ratio=0.75)
        ok = correct_matches(xa, np.c_[kb["x"], kb["y"]], m, T)
        kcb, dcb = ref.detectAndCompute(im, None)
        mc, _ = match_descriptors(dca.astype(np.float32), dcb.astype(np.float32), ratio=0.75)
        okc = correct_matches(xca, np.array([k.pt for k in kcb]), mc, T)
        rows.append({"check": f"SIFT {name}", "ours": f"{int(ok.sum())} correct ({ok.mean():.2f})",
                     "opencv": f"{int(okc.sum())} correct ({okc.mean():.2f})",
                     "measure": "correct matches ours / OpenCV (reference only)",
                     "value": float(ok.sum() / max(okc.sum(), 1))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-sift", action="store_true", help="skip the slow SIFT reference comparison")
    a = ap.parse_args()
    ctx = Ctx(a.data, a.results)
    cfg = PipelineConfig()
    rgb, gray, files, _ = ctx.frames("set1_frames")
    rows = []
    check_blur(gray[0], rows)
    feats = [ctx.features(f"set1:{i}", g, cfg) for i, g in enumerate(gray)]
    pair_H = []
    for i in range(len(gray) - 1):
        m = check_match(feats[i], feats[i + 1], cfg.ratio, rows) if i == 0 else \
            match_descriptors(feats[i][1], feats[i + 1][1], ratio=cfg.ratio)[0]
        if i == 0:
            pair_H.append(check_dlt_ransac(feats[0], feats[1], m, cfg, (gray[0].shape[1], gray[0].shape[0]), rows))
        else:
            pa, pb = matched_points(feats[i], feats[i + 1], m)
            pair_H.append(ransac_homography(pa, pb, n_iter=cfg.ransac_iters, tau=cfg.tau, seed=0)["H"])
    check_warp(rgb, pair_H, cfg, rows)
    if not a.no_sift:
        check_sift(gray[len(gray) // 2], rows, cfg)
    md = save_table(ctx.out("crosscheck", "table.csv"), rows, ["check", "ours", "opencv", "measure", "value"])
    save_json(ctx.out("crosscheck", "stats.json"), clean({"frames": [os.path.basename(f) for f in files], "rows": rows,
                                                          "opencv": cv2.__version__}))
    print(md)


if __name__ == "__main__":
    main()
